#!/usr/bin/python3
"""Reversible graphics-clock idle policy for the two enrolled A100 cards.

Covers the router-managed DeepSeek backend during sustained quiet (15s) and
immediately restores full clocks on work, model switches, missing telemetry,
or service stop. Binds to llm-router.service so owned GPU experiments that
stop the router always run at full clocks.
"""

import argparse
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request


GPUS = (
    "GPU-1f51f7f3-263d-d8b8-a015-5a5bfa7c6bd0",
    "GPU-f4dcf365-3914-4c24-2550-22d0a737d102",
)
ROUTER = "http://127.0.0.1:8012/health"
DEEPSEEK_METRICS = "http://127.0.0.1:18141/metrics"
DEEPSEEK_HEALTH = "http://127.0.0.1:18141/health"
STATE = Path("/var/lib/a100-idle-clock")
IDLE_SECONDS = 15
POLL_SECONDS = 0.25
IDLE_GRAPHICS_MHZ = 390
NORMAL_GRAPHICS_MHZ = 1410
NORMAL_MEMORY_MHZ = 1512
STOP = False


def run(*args):
    return subprocess.run(args, check=True, capture_output=True, text=True, timeout=5).stdout


def notify(message):
    address = os.environ.get("NOTIFY_SOCKET")
    if address:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            sock.connect("\0" + address[1:] if address.startswith("@") else address)
            sock.sendall(message.encode())


def read_url(url):
    with urllib.request.urlopen(url, timeout=0.8) as response:
        return response.read()


def request_counts(raw):
    rows = {"running": [], "waiting": []}
    for line in raw.decode().splitlines():
        match = re.fullmatch(r'vllm:num_requests_(running|waiting)\{[^}]+\}\s+([0-9.]+)', line)
        if match:
            rows[match.group(1)].append(float(match.group(2)))
    if len(rows["running"]) != 1 or len(rows["waiting"]) != 1:
        raise RuntimeError("request gauges missing or ambiguous")
    return rows["running"][0], rows["waiting"][0]


def gpu_utilization():
    raw = run(
        "nvidia-smi", "--query-gpu=uuid,utilization.gpu",
        "--format=csv,noheader,nounits",
    )
    values = {}
    for line in raw.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 2 or fields[0] in values:
            raise RuntimeError("GPU utilization inventory malformed")
        values[fields[0]] = int(fields[1])
    if set(values) != set(GPUS):
        raise RuntimeError("Enrolled GPU identity changed")
    return values


def router_quiet(router_raw):
    health = json.loads(router_raw)
    switcher = health["switcher"]
    active = switcher.get("active_model")
    ok = (
        health.get("status") == "ok"
        and health.get("busy") is False
        and switcher.get("inflight") == 0
        and switcher.get("waiting") == 0
        and switcher.get("fault") is None
        and active == "deepseek"
    )
    return ok, active, health


def backend_quiet(active, backend_raw, util_map=None):
    if active == "deepseek":
        stripped = backend_raw.lstrip()
        if not stripped.startswith(b"{"):
            running, waiting = request_counts(backend_raw)
            return running == 0 and waiting == 0, {"running": running, "engine_waiting": waiting}
        h = json.loads(backend_raw)
        utils = gpu_utilization() if util_map is None else util_map
        max_util = max(utils.values()) if utils else 100
        quiet = (
            h.get("loaded") is True
            and h.get("busy", False) is False
            and h.get("inflight", 0) == 0
            and max_util == 0
        )
        return quiet, {"loaded": h.get("loaded"), "ds_busy": h.get("busy", False), "max_gpu_util": max_util}
    return False, {"active_model": active}


def quiet_now(router_raw, backend_raw, util_map=None):
    r_ok, active, _ = router_quiet(router_raw)
    if not r_ok:
        return False
    b_ok, _ = backend_quiet(active, backend_raw, util_map=util_map)
    return b_ok


def poll_quiet():
    router_raw = read_url(ROUTER)
    r_ok, active, health = router_quiet(router_raw)
    switcher = health["switcher"]
    details = {
        "router_busy": health.get("busy"),
        "active_model": active,
        "inflight": switcher.get("inflight"),
        "router_waiting": switcher.get("waiting"),
    }
    if not r_ok:
        return False, details
    try:
        backend_raw = read_url(DEEPSEEK_METRICS)
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
        backend_raw = read_url(DEEPSEEK_HEALTH)
    b_ok, b_details = backend_quiet(active, backend_raw)
    details.update(b_details)
    return b_ok, details


def clocks():
    raw = run(
        "nvidia-smi", "--query-gpu=uuid,clocks.current.graphics,clocks.current.memory",
        "--format=csv,noheader,nounits",
    )
    values = {}
    for line in raw.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 3 or fields[0] in values:
            raise RuntimeError("GPU clock inventory malformed")
        values[fields[0]] = (int(fields[1]), int(fields[2]))
    if set(values) != set(GPUS):
        raise RuntimeError("Enrolled GPU identity changed")
    return values


def record(status, **details):
    payload = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "status": status, "graphics_mhz": IDLE_GRAPHICS_MHZ, **details}
    pending = STATE / "status.json.tmp"
    pending.write_text(json.dumps(payload) + "\n")
    os.replace(pending, STATE / "status.json")
    print(json.dumps(payload), flush=True)


def restore():
    owned = STATE / "owned"
    if not owned.exists():
        return
    errors = []
    for gpu in GPUS:
        try:
            run("nvidia-smi", "-i", gpu, "--reset-gpu-clocks")
        except Exception as exc:
            errors.append(f"{gpu}: {exc}")
    if errors:
        raise RuntimeError("graphics clock restore failed: " + "; ".join(errors))
    owned.unlink()
    record("normal_clocks")


def lock_idle(active_model=None):
    current = clocks()
    if all(gr <= IDLE_GRAPHICS_MHZ and mem == NORMAL_MEMORY_MHZ for gr, mem in current.values()):
        # Native/override P8 already lowered graphics clocks below our idle floor.
        return False
    if any(row != (NORMAL_GRAPHICS_MHZ, NORMAL_MEMORY_MHZ) for row in current.values()):
        raise RuntimeError("unexpected existing GPU clock setting; idle policy did not take ownership")
    (STATE / "owned").write_text(str(os.getpid()) + "\n")
    try:
        for gpu in GPUS:
            run("nvidia-smi", "-i", gpu, "--lock-gpu-clocks",
                f"{IDLE_GRAPHICS_MHZ},{IDLE_GRAPHICS_MHZ}")
        if any(row != (IDLE_GRAPHICS_MHZ, NORMAL_MEMORY_MHZ) for row in clocks().values()):
            raise RuntimeError("idle GPU clock readback mismatch")
    except Exception:
        restore()
        raise
    record("idle_clocks", active_model=active_model)
    return True


def main():
    global STOP
    parser = argparse.ArgumentParser()
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    if args.restore:
        restore()
        return
    signal.signal(signal.SIGTERM, lambda *_: globals().__setitem__("STOP", True))
    signal.signal(signal.SIGINT, lambda *_: globals().__setitem__("STOP", True))
    restore()  # Recover a prior interrupted owner before any new decision.
    if any(mem != NORMAL_MEMORY_MHZ for _, mem in clocks().values()):
        raise RuntimeError("GPU memory clocks differ from enrolled state")
    quiet_since = None
    locked = False
    last_observation = 0.0
    notify("READY=1\nSTATUS=Normal GPU clocks; waiting for sustained router/model idle")
    try:
        while not STOP:
            now = time.monotonic()
            telemetry_error = None
            details = {}
            try:
                quiet, details = poll_quiet()
            except Exception as exc:
                quiet = False  # Missing telemetry must restore full performance.
                telemetry_error = type(exc).__name__
            if not quiet:
                if quiet_since is not None or locked:
                    record("idle_interrupted", telemetry_error=telemetry_error, **details)
                quiet_since = None
                if locked:
                    restore()
                    locked = False
            else:
                if quiet_since is None:
                    quiet_since = now
                elif not locked and now - quiet_since >= IDLE_SECONDS:
                    locked = lock_idle(active_model=details.get("active_model"))
                    if locked:
                        # Catch a request or model switch arriving during the two lock commands.
                        try:
                            still_quiet, _ = poll_quiet()
                        except Exception:
                            still_quiet = False
                        if not still_quiet:
                            restore()
                            locked = False
                            quiet_since = None
            if now - last_observation >= 15:
                record("observation", quiet=quiet, quiet_age_s=round(now - quiet_since, 1)
                       if quiet_since is not None else 0, locked=locked,
                       active_model=details.get("active_model"),
                       telemetry_error=telemetry_error)
                last_observation = now
            notify("WATCHDOG=1")
            time.sleep(POLL_SECONDS)
    finally:
        restore()


if __name__ == "__main__":
    main()

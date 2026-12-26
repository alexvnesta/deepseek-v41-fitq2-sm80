#!/usr/bin/env python3
"""Build a secret-scrubbed, balanced, leak-checked FITQ 2.0 personalization pack.

Produces two strictly disjoint JSONL files compatible with ``fitq convert --personalize``
and ``fitq eval --suite personal=<eval.jsonl>``:
  - ``personalize/out/personal_calib.jsonl``
  - ``personalize/out/personal_eval.jsonl``
plus a machine-readable audit receipt:
  - ``personalize/out/pack_audit.json``

Design guarantees:
  1. Explicit allowlist ONLY: never traverses ``~``, ``~/OrchestratedBiosciences``,
     ``drugadopt-archive``, or any custody / held-out / grading / credential directory.
  2. Hard path, filename, extension, and symlink denylist checked before any file open.
  3. Multi-layer secret redaction & detection (all FITQ ``session_hygiene.py`` patterns
     plus Supabase/Logfire/Cloudflare/AWS/generic high-entropy token checks). Source files
     with real credential patterns are dropped outright by default (never silently shipped).
  4. File/session-level split BEFORE coherent chunking so no two chunks of the same source
     ever span calib and eval.
  5. Exact 16-hex SHA-256 ``structured_doc_hash`` check (bit-identical to
     ``fitq.text.schema.structured_doc_hash``) plus 100-char stride-25 shingle Jaccard
     overlap guard verifying ZERO overlap between calib and eval.
  6. Optional ``--include-redacted-sessions`` mode supporting either ``fitq collect``
     staging or pre-exported chat/agent JSONL transcripts scrubbed with FITQ hygiene rules.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
from typing import Any

# ---------------------------------------------------------------------------
# Strict Allowlist & Non-Negotiable Path / File Denylist
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SourceSpec:
    domain: str
    project: str
    sub_domain: str
    root: Path
    recursive: bool = True
    allowed_exts: tuple[str, ...] = (
        ".cu", ".cuh", ".c", ".h", ".cpp", ".hpp",
        ".py", ".ts", ".tsx", ".js", ".jsx",
        ".md", ".css", ".sql", ".sh",
    )


DEFAULT_SOURCES: tuple[SourceSpec, ...] = (
    # Domain 1: CUDA / low-level serving & quantization systems
    SourceSpec(
        domain="cuda_systems",
        project="fitq-c-dsv41",
        sub_domain="cuda_kernels",
        root=Path("/Users/alex/development/fitq-c-dsv41/csrc"),
        recursive=True,
        allowed_exts=(".cu", ".cuh", ".c", ".h", ".cpp", ".hpp", ".py"),
    ),
    SourceSpec(
        domain="cuda_systems",
        project="fitq-c-dsv41",
        sub_domain="vllm_serving",
        root=Path("/Users/alex/development/fitq-c-dsv41/serve"),
        recursive=True,
        allowed_exts=(".py", ".cu", ".cuh", ".c", ".h", ".cpp", ".sh", ".md"),
    ),
    SourceSpec(
        domain="cuda_systems",
        project="fitq-c-dsv41",
        sub_domain="perf_engineering_notes",
        root=Path("/Users/alex/development/fitq-c-dsv41"),
        recursive=False,  # Top-level *.md ONLY
        allowed_exts=(".md",),
    ),
    # Domain 2: Python ML benchmarking & infrastructure
    SourceSpec(
        domain="python_ml_infra",
        project="local-llm-bench",
        sub_domain="llm_bench_runtime",
        root=Path("/Users/alex/development/local-llm-bench/src"),
        recursive=True,
        allowed_exts=(".py", ".md"),
    ),
    SourceSpec(
        domain="python_ml_infra",
        project="local-llm-bench",
        sub_domain="llm_bench_docs",
        root=Path("/Users/alex/development/local-llm-bench/docs"),
        recursive=True,
        allowed_exts=(".md",),
    ),
    # Domain 3: TypeScript / React web frontend & scientific visualization UI
    SourceSpec(
        domain="web_frontend_ts",
        project="drugadopt-dash",
        sub_domain="portal_ts_ui",
        root=Path("/Users/alex/OrchestratedBiosciences/drugadopt-dash/prototype/src"),
        recursive=True,
        allowed_exts=(".ts", ".tsx", ".css"),
    ),
    # Domain 4: Biomedical & scientific engineering documentation
    SourceSpec(
        domain="biomedical_scientific_docs",
        project="drugadopt-dash",
        sub_domain="platform_architecture_docs",
        root=Path("/Users/alex/OrchestratedBiosciences/drugadopt-dash/docs"),
        recursive=True,
        allowed_exts=(".md",),
    ),
    SourceSpec(
        domain="biomedical_scientific_docs",
        project="drugadopt-methods",
        sub_domain="biomedical_methods_docs",
        root=Path("/Users/alex/OrchestratedBiosciences/drugadopt-methods/docs"),
        recursive=True,
        allowed_exts=(".md",),
    ),
    SourceSpec(
        domain="biomedical_scientific_docs",
        project="drugadopt-evidence",
        sub_domain="evidence_store_docs",
        root=Path("/Users/alex/OrchestratedBiosciences/drugadopt-evidence/docs"),
        recursive=True,
        allowed_exts=(".md",),
    ),
)

# Hard non-negotiable path substrings (case-insensitive) — NEVER stat/open/descend.
DENY_PATH_SUBSTRINGS: tuple[str, ...] = (
    "acceptance-custody",
    "drugadopt-dash-heldout",
    "myogenex/notes",
    "grading/bmd1141-a2i",
    "drugadopt-archive",
    "release-scan",
    "release_scan",
    "wordlist",
    "word_list",
    "/.ssh/",
    "/.aws/",
    "/.gnupg/",
    "/.kube/",
    "/secrets/",
    "/credentials/",
    "/private/",
    "/vault/",
    "/wallet",
    "controlled-tier",
    "controlled_tier",
    "allofus",
    "patient_record",
    "/phi/",
    "/hipaa/",
)

SKIP_DIR_NAMES: frozenset[str] = frozenset({
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "__pycache__",
    ".next",
    ".turbo",
    ".venv",
    "venv",
    "dist",
    "build",
    "out",
    "coverage",
    "vendor",
    "fixtures",
    "snapshots",
    "__snapshots__",
    "__mocks__",
    "generated",
})

DENY_FILE_NAME_SUBSTRINGS: tuple[str, ...] = (
    ".env",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "credentials",
    "secrets",
    "keystore",
    "wallet",
    "release-scan",
    "release_scan",
    "heldout",
    "held-out",
    "custody",
)

DENY_EXTENSIONS: frozenset[str] = frozenset({
    ".env", ".pem", ".key", ".p12", ".pfx", ".jks", ".crt", ".cer", ".der",
    ".sqlite", ".sqlite3", ".db", ".parquet", ".csv", ".tsv", ".jsonl",
    ".lock", ".map", ".min.js", ".min.css", ".svg", ".png", ".jpg", ".jpeg",
    ".webp", ".gif", ".ico", ".pdf", ".woff", ".woff2", ".ttf", ".otf",
    ".bin", ".pt", ".pth", ".safetensors", ".gguf", ".fitq", ".zip", ".gz",
    ".tar", ".zst", ".vcf", ".bam", ".cram", ".bed", ".bim", ".fam",
})

# ---------------------------------------------------------------------------
# Multi-Layer Secret Redaction & Detection (matches + extends fitq/text/session_hygiene.py)
# ---------------------------------------------------------------------------

REDACTED_TOKEN = "[REDACTED_SECRET]"
IMAGE_OMITTED_TOKEN = "[image omitted]"
BINARY_OMITTED_TOKEN = "[binary omitted]"

_PEM_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.MULTILINE,
)

# High-confidence credential token patterns (same core list as fitq/text/session_hygiene.py + extras)
_SECRET_TOKEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_anthropic_stripe_sk", re.compile(r"(?<![A-Za-z0-9_])sk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_\-]{16,}(?![A-Za-z0-9_\-])")),
    ("github_token", re.compile(r"(?<![A-Za-z0-9_])(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}(?![A-Za-z0-9_])")),
    ("github_pat", re.compile(r"(?<![A-Za-z0-9_])github_pat_[A-Za-z0-9_]{20,}(?![A-Za-z0-9_])")),
    ("aws_access_key", re.compile(r"(?<![A-Za-z0-9_])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Za-z0-9_])")),
    ("google_api_key", re.compile(r"(?<![A-Za-z0-9_])AIza[0-9A-Za-z\-_]{35}(?![A-Za-z0-9_\-])")),
    ("slack_token", re.compile(r"(?<![A-Za-z0-9_])xox[baprs]-[0-9A-Za-z\-]{10,}(?![A-Za-z0-9_\-])")),
    ("hf_token", re.compile(r"(?<![A-Za-z0-9_])hf_[A-Za-z0-9]{20,}(?![A-Za-z0-9_])")),
    ("gitlab_pat", re.compile(r"(?<![A-Za-z0-9_])glpat-[A-Za-z0-9_\-]{20,}(?![A-Za-z0-9_\-])")),
    ("npm_token", re.compile(r"(?<![A-Za-z0-9_])npm_[A-Za-z0-9]{20,}(?![A-Za-z0-9_])")),
    ("pypi_token", re.compile(r"(?<![A-Za-z0-9_])pypi-[A-Za-z0-9_\-]{30,}(?![A-Za-z0-9_\-])")),
    ("xai_key", re.compile(r"(?<![A-Za-z0-9_])xai-[A-Za-z0-9_\-]{20,}(?![A-Za-z0-9_\-])")),
    ("groq_key", re.compile(r"(?<![A-Za-z0-9_])gsk_[A-Za-z0-9]{20,}(?![A-Za-z0-9_])")),
    ("supabase_key", re.compile(r"(?<![A-Za-z0-9_])(?:sbp_|sb_secret_)[A-Za-z0-9_\-]{16,}(?![A-Za-z0-9_\-])")),
    ("logfire_token", re.compile(r"(?<![A-Za-z0-9_])pylf_v[0-9]_[A-Za-z0-9_\-]{20,}(?![A-Za-z0-9_\-])")),
    ("sendgrid_key", re.compile(r"(?<![A-Za-z0-9_])SG\.[A-Za-z0-9_\-]{20,}\.[A-Za-z0-9_\-]{20,}(?![A-Za-z0-9_\-])")),
    ("jwt", re.compile(r"(?<![A-Za-z0-9_\-])eyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}(?![A-Za-z0-9_\-])")),
)

_URL_BASIC_AUTH_RE = re.compile(
    r"(://)(?!\[REDACTED_SECRET\]@)([^:@/\s\"'<>]{1,64}):([^@/\s\"'<>]{4,128})(@)",
)

_BEARER_RE = re.compile(
    r"(?i)(\bBearer\s+)(?!\[REDACTED_SECRET\])([A-Za-z0-9\-._~+/=]{16,})",
)

_ENV_ASSIGN_RE = re.compile(
    r"(?i)(\b[A-Z0-9_]*(?:SECRET|TOKEN|PASSWORD|PASSWD|API_KEY|APIKEY|PRIVATE_KEY|ACCESS_KEY|AUTH_KEY)[A-Z0-9_]*"
    r"\s*[=:]\s*)([\"']?)(?!\[REDACTED_SECRET\])([^\"'\s,;}\]\n`]{8,})(\2)",
)

_SENSITIVE_JSON_KEY_RE = re.compile(
    r"(?i)(?:^|_|-)(?:secrets?|tokens?|passwords?|passwd|api_?keys?|private_?keys?|access_?keys?|auth_?tokens?)(?:$|_|-)",
)

_DATA_IMAGE_RE = re.compile(r"data:image/[A-Za-z0-9.+-]+;base64,[A-Za-z0-9+/=]{64,}")
_DATA_BINARY_RE = re.compile(r"data:[A-Za-z0-9.+-]+/[A-Za-z0-9.+-]+;base64,[A-Za-z0-9+/=]{256,}")

_THINK_BLOCK_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE),
    re.compile(r"<thought>[\s\S]*?</thought>", re.IGNORECASE),
    re.compile(r"<\|begin_of_thought\|>[\s\S]*?<\|end_of_thought\|>"),
    re.compile(r"<\|thought_start\|>[\s\S]*?<\|thought_end\|>"),
    re.compile(r"<\|think\|>[\s\S]*?<\|/think\|>"),
    re.compile(r"<\|channel\|>analysis<\|message\|>[\s\S]*?<\|end\|>"),
)
_UNCLOSED_THINK_RE = re.compile(
    r"(?:<think>|<thought>|<\|begin_of_thought\|>|<\|thought_start\|>|<\|think\|>)[\s\S]*$",
    re.IGNORECASE,
)
_STRAY_CLOSE_THINK_RE = re.compile(
    r"</think>|</thought>|<\|end_of_thought\|>|<\|thought_end\|>|<\|/think\|>",
    re.IGNORECASE,
)

# Benign placeholder tokens/values commonly found in documentation or typed code
_PLACEHOLDER_VALUE_RE = re.compile(
    r"(?i)^(?:"
    r"[\$\{</]|"
    r"true|false|none|null|undefined|string|number|boolean|optional|required|unknown|any|"
    r"placeholder|changeme|example|dummy|sample|test|mock|fake|redacted|"
    r"your[_-]?.*|my[_-]?.*|<.*>|\[.*\]|\.\.\.|xxx+|000+|123456|"
    r"process\.env\..*|os\.environ.*|os\.getenv.*|env\..*|import\.meta\.env\..*|"
    r"secret|token|password|apikey|api_key|bearer|authorization|header|cookie|session"
    r")$"
)

# Typical TypeScript/Python identifier or type expression (not a literal credential)
_CODE_EXPR_RE = re.compile(
    r"^(?:[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*|\(\)|\[[^\]]*\])+|"
    r"[A-Za-z_][A-Za-z0-9_]*\|[A-Za-z_| ]+|"
    r"[a-z]+(?:_[a-z0-9]+)+|"
    r"[a-z]+(?:-[a-z0-9]+)+|"
    r"[A-Z][A-Z0-9_]+|"
    r"[a-z]+[A-Z][A-Za-z0-9]*)$"
)

_LOCAL_HOME_PATH_RE = re.compile(r"/Users/[A-Za-z0-9._-]+/")


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts: dict[str, int] = defaultdict(int)
    for ch in s:
        counts[ch] += 1
    n = float(len(s))
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _is_likely_real_secret_value(val: str) -> bool:
    """Return True if an env/assignment value looks like a real secret rather than code/docs."""
    v = val.strip()
    if len(v) < 8 or v == REDACTED_TOKEN:
        return False
    if _PLACEHOLDER_VALUE_RE.match(v):
        return False
    if v.startswith(("$", "{", "<", "/", "./", "../", "http://", "https://", "process.env", "os.environ", "os.getenv")):
        return False
    if _CODE_EXPR_RE.match(v):
        return False
    # Check character-class richness + entropy for literal credentials
    has_digit = any(c.isdigit() for c in v)
    has_lower = any(c.islower() for c in v)
    has_upper = any(c.isupper() for c in v)
    classes = int(has_digit) + int(has_lower) + int(has_upper)
    ent = shannon_entropy(v)
    if len(v) >= 20 and classes >= 2 and ent >= 3.8:
        return True
    if len(v) >= 12 and classes == 3 and ent >= 3.5:
        return True
    return False


def scan_and_redact_secrets(text: str) -> tuple[str, list[str]]:
    """Detect and redact secrets. Returns ``(redacted_text, list_of_finding_kinds)``."""
    if not text:
        return text, []
    findings: list[str] = []
    out = text

    def _sub(label: str, pat: re.Pattern[str], repl: Any, s: str) -> str:
        nonlocal findings
        n_hits = 0

        def _cb(m: re.Match[str]) -> str:
            nonlocal n_hits
            if callable(repl):
                res = repl(m)
                if res != m.group(0):
                    n_hits += 1
                return res
            n_hits += 1
            return m.expand(repl)

        new_s = pat.sub(_cb, s)
        if n_hits:
            findings.extend([label] * n_hits)
        return new_s

    out = _sub("pem_private_key", _PEM_PRIVATE_KEY_RE, REDACTED_TOKEN, out)

    def _bearer_repl(m: re.Match[str]) -> str:
        tok = m.group(2)
        if not _is_likely_real_secret_value(tok) and len(tok) < 28:
            return m.group(0)
        return f"{m.group(1)}{REDACTED_TOKEN}"

    out = _sub("bearer_token", _BEARER_RE, _bearer_repl, out)

    def _url_auth_repl(m: re.Match[str]) -> str:
        user, pw = m.group(2), m.group(3)
        if user.lower() in ("user", "username", "postgres", "admin") and (
            pw.lower() in ("pass", "password", "postgres", "secret", "changeme")
            or pw.startswith(("$", "{", "<"))
        ):
            return m.group(0)
        return f"{m.group(1)}{REDACTED_TOKEN}{m.group(4)}"

    out = _sub("url_basic_auth", _URL_BASIC_AUTH_RE, _url_auth_repl, out)

    for label, pat in _SECRET_TOKEN_PATTERNS:
        out = _sub(label, pat, REDACTED_TOKEN, out)

    def _env_repl(m: re.Match[str]) -> str:
        val = m.group(3)
        if not _is_likely_real_secret_value(val):
            return m.group(0)
        return f"{m.group(1)}{m.group(2)}{REDACTED_TOKEN}{m.group(4)}"

    out = _sub("env_secret_assign", _ENV_ASSIGN_RE, _env_repl, out)
    return out, findings


def fitq_strict_secret_hits(text: str) -> list[str]:
    """Run exact FITQ ``session_hygiene.py`` regex audit against emitted text."""
    hits: list[str] = []
    if _PEM_PRIVATE_KEY_RE.search(text):
        hits.append("pem_private_key")
    for label, pat in _SECRET_TOKEN_PATTERNS:
        if pat.search(text):
            hits.append(label)
    for m in _BEARER_RE.finditer(text):
        tok = m.group(2)
        if tok != REDACTED_TOKEN and _is_likely_real_secret_value(tok):
            hits.append("bearer_token")
    for m in _URL_BASIC_AUTH_RE.finditer(text):
        user, pw = m.group(2), m.group(3)
        if not (
            user.lower() in ("user", "username", "postgres", "admin")
            and (pw.lower() in ("pass", "password", "postgres", "secret", "changeme") or pw.startswith(("$", "{", "<")))
        ):
            hits.append("url_basic_auth")
    for m in _ENV_ASSIGN_RE.finditer(text):
        if _is_likely_real_secret_value(m.group(3)):
            hits.append("env_secret_assign")
    return hits


def redact_json_value(val: Any, *, key_hint: str | None = None) -> tuple[Any, list[str]]:
    if isinstance(val, str):
        red, finds = scan_and_redact_secrets(val)
        if not finds and key_hint and _SENSITIVE_JSON_KEY_RE.search(key_hint):
            if _is_likely_real_secret_value(red):
                return REDACTED_TOKEN, ["sensitive_json_key"]
        return red, finds
    if isinstance(val, dict):
        out_d: dict[str, Any] = {}
        all_f: list[str] = []
        for k, v in val.items():
            ks = str(k)
            nv, f = redact_json_value(v, key_hint=ks)
            out_d[ks] = nv
            all_f.extend(f)
        return out_d, all_f
    if isinstance(val, list):
        out_l: list[Any] = []
        all_f = []
        for item in val:
            ni, f = redact_json_value(item, key_hint=key_hint)
            out_l.append(ni)
            all_f.extend(f)
        return out_l, all_f
    return val, []


def scrub_home_paths(text: str) -> str:
    return _LOCAL_HOME_PATH_RE.sub("~/", text)


# ---------------------------------------------------------------------------
# FITQ-Exact Hashing & Shingling (bit-identical to fitq/text/schema.py & ingest.py)
# ---------------------------------------------------------------------------

def normalize_doc_text(text: str) -> str:
    return " ".join(str(text).split())


def doc_text_hash(text: str) -> str | None:
    norm = normalize_doc_text(text)
    if not norm:
        return None
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def structured_doc_hash(doc: dict[str, Any]) -> str | None:
    """Bit-identical to ``fitq.text.schema.structured_doc_hash``."""
    msgs = doc.get("messages")
    if isinstance(msgs, list) and msgs:
        parts: list[str] = []
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role", "")).strip().lower()
            rc = str(m.get("reasoning_content", "") or "")
            content = str(m.get("content", "") or "")
            tc = m.get("tool_calls") or m.get("function_call")
            tc_s = json.dumps(tc, sort_keys=True, separators=(",", ":")) if tc else ""
            parts.append(f"{role}:{rc}\n{content}\n{tc_s}")
        return doc_text_hash("\n".join(parts))
    text = doc.get("text")
    if isinstance(text, str):
        return doc_text_hash(text)
    return None


def dedup_shingles(text: str, *, k: int = 100, stride: int = 25) -> set[str]:
    """Matches ``fitq/text/ingest.py`` ``_dedup_shingles``."""
    norm = normalize_doc_text(text)
    if len(norm) < k:
        return {norm} if norm else set()
    return {norm[i : i + k] for i in range(0, len(norm) - k + 1, stride)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return float(inter) / float(len(a | b))


def estimate_tokens(text: str) -> int:
    # Conservative char/4 estimate aligned with FITQ collect heuristics
    return max(1, (len(text) + 3) // 4)


# ---------------------------------------------------------------------------
# Safe Allowlisted File Discovery & Coherent Slicing
# ---------------------------------------------------------------------------

def is_path_denied(p: Path) -> bool:
    low = str(p).lower().replace("\\", "/")
    for sub in DENY_PATH_SUBSTRINGS:
        if sub in low:
            return True
    name_low = p.name.lower()
    if name_low.startswith(".env") or ".env." in name_low:
        return True
    for bad in DENY_FILE_NAME_SUBSTRINGS:
        if bad in name_low:
            return True
    for ext in DENY_EXTENSIONS:
        if name_low.endswith(ext):
            return True
    return False


def is_clean_text_source(text: str) -> bool:
    if "\x00" in text:
        return False
    lines = text.splitlines()
    if not lines:
        return False
    # Reject minified or huge single-line generated blobs
    max_len = max(len(l) for l in lines)
    avg_len = len(text) / max(1, len(lines))
    if max_len > 2500 and avg_len > 300:
        return False
    return True


def slice_coherent_text(
    text: str,
    *,
    header: str,
    max_chunk_chars: int = 14_000,
    min_chunk_chars: int = 1_200,
    max_chunks_per_file: int = 3,
) -> list[str]:
    """Slice a large coherent file on clean line/blank-line boundaries without splitting lines."""
    body = text.strip()
    if len(body) <= max_chunk_chars:
        return [f"{header}{body}\n"]

    lines = body.splitlines(keepends=True)
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for line in lines:
        if cur_len + len(line) > max_chunk_chars and cur_len >= min_chunk_chars:
            chunks.append("".join(cur).strip())
            cur = []
            cur_len = 0
            if len(chunks) >= max_chunks_per_file:
                break
        cur.append(line)
        cur_len += len(line)
    if cur and len(chunks) < max_chunks_per_file:
        tail = "".join(cur).strip()
        if len(tail) >= min_chunk_chars or not chunks:
            chunks.append(tail)

    n = len(chunks)
    if n == 1:
        return [f"{header}{chunks[0]}\n"]
    return [f"{header.rstrip()} (part {i + 1}/{n})\n\n{ch}\n" for i, ch in enumerate(chunks)]


@dataclass
class SourceDocument:
    domain: str
    project: str
    sub_domain: str
    rel_path: str
    session_id: str
    chunks: list[str]
    est_tokens: int
    shingles: set[str]


def discover_source_docs(
    sources: tuple[SourceSpec, ...],
    *,
    min_file_tokens: int = 200,
    max_chunk_chars: int = 14_000,
    max_chunks_per_file: int = 3,
    drop_secret_files: bool = True,
) -> tuple[list[SourceDocument], dict[str, Any]]:
    docs: list[SourceDocument] = []
    stats: dict[str, Any] = {
        "sources_checked": 0,
        "files_seen": 0,
        "files_skipped_denied": 0,
        "files_skipped_symlink": 0,
        "files_skipped_short_or_binary": 0,
        "files_dropped_secret_hit": [],
        "files_redacted_count": 0,
        "secret_findings_raw": defaultdict(int),
        "missing_roots": [],
    }

    for spec in sources:
        stats["sources_checked"] += 1
        if is_path_denied(spec.root):
            raise RuntimeError(f"Refusing denied source root: {spec.root}")
        if not spec.root.is_dir():
            stats["missing_roots"].append(str(spec.root))
            continue
        root_resolved = spec.root.resolve()
        if is_path_denied(root_resolved):
            raise RuntimeError(f"Refusing denied resolved source root: {root_resolved}")

        candidate_files: list[Path] = []
        if spec.recursive:
            for dirpath, dirnames, filenames in os.walk(spec.root, followlinks=False):
                dp = Path(dirpath)
                # Prune hidden, build, and denied directories BEFORE os.walk descends
                kept_dirs: list[str] = []
                for d in sorted(dirnames):
                    if d.startswith(".") or d in SKIP_DIR_NAMES:
                        continue
                    subp = dp / d
                    if subp.is_symlink() or is_path_denied(subp):
                        stats["files_skipped_denied"] += 1
                        continue
                    kept_dirs.append(d)
                dirnames[:] = kept_dirs
                for fn in sorted(filenames):
                    p = dp / fn
                    if p.suffix.lower() in spec.allowed_exts:
                        candidate_files.append(p)
        else:
            for p in sorted(spec.root.iterdir()):
                if p.is_file() and not p.is_symlink() and p.suffix.lower() in spec.allowed_exts:
                    candidate_files.append(p)

        for p in candidate_files:
            stats["files_seen"] += 1
            if p.is_symlink():
                stats["files_skipped_symlink"] += 1
                continue
            if is_path_denied(p):
                stats["files_skipped_denied"] += 1
                continue
            try:
                resolved = p.resolve()
                resolved.relative_to(root_resolved)
            except (OSError, ValueError):
                stats["files_skipped_symlink"] += 1
                continue
            if is_path_denied(resolved):
                stats["files_skipped_denied"] += 1
                continue

            try:
                raw_bytes = p.read_bytes()
            except OSError:
                continue
            if len(raw_bytes) < min_file_tokens * 3 or len(raw_bytes) > 1_500_000:
                stats["files_skipped_short_or_binary"] += 1
                continue
            try:
                raw_text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                stats["files_skipped_short_or_binary"] += 1
                continue
            if not is_clean_text_source(raw_text):
                stats["files_skipped_short_or_binary"] += 1
                continue

            redacted, findings = scan_and_redact_secrets(raw_text)
            if findings:
                for f in findings:
                    stats["secret_findings_raw"][f] += 1
                rel_display = f"{spec.project}/{p.relative_to(spec.root)}"
                if drop_secret_files:
                    stats["files_dropped_secret_hit"].append({"file": rel_display, "findings": sorted(set(findings))})
                    continue
                stats["files_redacted_count"] += 1

            clean_text = scrub_home_paths(redacted)
            if estimate_tokens(clean_text) < min_file_tokens:
                stats["files_skipped_short_or_binary"] += 1
                continue

            rel_path = str(p.relative_to(spec.root))
            sid = hashlib.sha256(f"{spec.project}:{spec.sub_domain}:{rel_path}".encode("utf-8")).hexdigest()[:16]
            header = f"# Project: {spec.project} | Domain: {spec.domain} | File: {rel_path}\n\n"
            chunks = slice_coherent_text(
                clean_text,
                header=header,
                max_chunk_chars=max_chunk_chars,
                max_chunks_per_file=max_chunks_per_file,
            )
            tot_tok = sum(estimate_tokens(c) for c in chunks)
            sh = dedup_shingles("\n".join(chunks))
            docs.append(
                SourceDocument(
                    domain=spec.domain,
                    project=spec.project,
                    sub_domain=spec.sub_domain,
                    rel_path=rel_path,
                    session_id=sid,
                    chunks=chunks,
                    est_tokens=tot_tok,
                    shingles=sh,
                )
            )

    stats["secret_findings_raw"] = dict(sorted(stats["secret_findings_raw"].items()))
    return docs, stats


# ---------------------------------------------------------------------------
# Optional Redacted Sessions Mode (--include-redacted-sessions)
# ---------------------------------------------------------------------------

def _scrub_chat_record(
    obj: dict[str, Any],
    *,
    max_tool_chars: int = 2048,
    max_system_chars: int = 4096,
    min_tokens: int = 200,
) -> tuple[dict[str, Any] | None, list[str]]:
    raw_msgs = obj.get("messages")
    if not isinstance(raw_msgs, list) or not raw_msgs:
        return None, []
    findings: list[str] = []
    clean_msgs: list[dict[str, Any]] = []
    has_assistant = False

    for m in raw_msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", "")).strip().lower()
        if role not in ("system", "user", "assistant", "tool"):
            continue
        content = m.get("content", "")
        if isinstance(content, list):
            parts: list[str] = []
            for blk in content:
                if isinstance(blk, str):
                    parts.append(blk)
                elif isinstance(blk, dict):
                    btype = str(blk.get("type", "")).lower()
                    if btype in ("thinking", "redacted_thinking", "reasoning", "thought"):
                        continue
                    if btype in ("image", "image_url", "input_image"):
                        parts.append(IMAGE_OMITTED_TOKEN)
                        continue
                    txt = blk.get("text")
                    if isinstance(txt, str):
                        parts.append(txt)
            content_str = "\n".join(parts)
        else:
            content_str = str(content or "")

        # Strip foreign hidden thinking traces & base64 blobs
        for pat in _THINK_BLOCK_RES:
            content_str = pat.sub("", content_str)
        content_str = _UNCLOSED_THINK_RE.sub("", content_str)
        content_str = _STRAY_CLOSE_THINK_RE.sub("", content_str)
        content_str = _DATA_IMAGE_RE.sub(IMAGE_OMITTED_TOKEN, content_str)
        content_str = _DATA_BINARY_RE.sub(BINARY_OMITTED_TOKEN, content_str)

        # Redact secrets and scrub local home path
        content_str, f1 = scan_and_redact_secrets(content_str)
        findings.extend(f1)
        content_str = scrub_home_paths(content_str).strip()

        if role == "tool" and len(content_str) > max_tool_chars:
            content_str = content_str[:max_tool_chars].rstrip() + "\n...[truncated]"
        elif role == "system" and len(content_str) > max_system_chars:
            content_str = content_str[:max_system_chars].rstrip() + "\n...[truncated]"

        msg_out: dict[str, Any] = {"role": role, "content": content_str}
        if role == "assistant" and m.get("tool_calls"):
            tc_clean, f2 = redact_json_value(m["tool_calls"])
            findings.extend(f2)
            msg_out["tool_calls"] = tc_clean
            has_assistant = True
        if role == "assistant" and content_str:
            has_assistant = True
        if role == "tool" and m.get("name"):
            msg_out["name"] = str(m["name"])
        if content_str or msg_out.get("tool_calls"):
            clean_msgs.append(msg_out)

    if not has_assistant or len(clean_msgs) < 2:
        return None, findings

    tot_chars = sum(len(str(m.get("content", ""))) for m in clean_msgs)
    if (tot_chars // 4) < min_tokens:
        return None, findings

    out_rec: dict[str, Any] = {
        "messages": clean_msgs,
        "category": str(obj.get("category") or "agent_sessions").strip() or "agent_sessions",
        "project": str(obj.get("project") or "redacted_sessions").strip() or "redacted_sessions",
        "sub_domain": str(obj.get("sub_domain") or "redacted_agent_session").strip(),
    }
    if obj.get("tools"):
        tools_clean, f3 = redact_json_value(obj["tools"])
        findings.extend(f3)
        if isinstance(tools_clean, list) and tools_clean:
            out_rec["tools"] = tools_clean
    sid = obj.get("session_id")
    if isinstance(sid, str) and sid.strip():
        out_rec["session_id"] = sid.strip()
    else:
        dh = structured_doc_hash(out_rec)
        if dh:
            out_rec["session_id"] = f"sess_{dh}"
    return out_rec, findings


def load_redacted_sessions(
    *,
    sessions_jsonl: Path | None,
    fitq_bin: str | None,
    project_filters: list[str],
    days: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    meta: dict[str, Any] = {"enabled": True, "source": None, "loaded": 0, "redactions": 0, "dropped": 0}
    src_path = sessions_jsonl
    tmp_dir: tempfile.TemporaryDirectory[str] | None = None

    try:
        if src_path is None:
            if not fitq_bin:
                raise RuntimeError(
                    "--include-redacted-sessions requires either --sessions-jsonl PATH or --fitq-bin PATH"
                )
            tmp_dir = tempfile.TemporaryDirectory(prefix="fitq_collect_stage_")
            src_path = Path(tmp_dir.name) / "collected_sessions.jsonl"
            cmd = [fitq_bin, "collect", "-o", str(src_path), "--days", str(days), "-y"]
            for proj in project_filters:
                cmd.extend(["--project", proj])
            for bad in ("acceptance-custody", "drugadopt-dash-heldout", "MyoGenex", "bmd1141"):
                cmd.extend(["--exclude-project", bad])
            subprocess.run(cmd, check=True)
            meta["source"] = "fitq_collect"
        else:
            if is_path_denied(src_path) or is_path_denied(src_path.resolve()):
                raise RuntimeError(f"Refusing denied sessions file: {src_path}")
            meta["source"] = str(src_path.name)

        if src_path.is_file():
            with src_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        meta["dropped"] += 1
                        continue
                    if not isinstance(obj, dict):
                        meta["dropped"] += 1
                        continue
                    cleaned, finds = _scrub_chat_record(obj)
                    meta["redactions"] += len(finds)
                    if cleaned is None:
                        meta["dropped"] += 1
                        continue
                    records.append(cleaned)
            meta["loaded"] = len(records)
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()
    return records, meta


# ---------------------------------------------------------------------------
# Balanced Selection, Disjoint Calib/Eval Split & Strict Verification
# ---------------------------------------------------------------------------

def deduplicate_docs(docs: list[SourceDocument], jaccard_thresh: float = 0.65) -> list[SourceDocument]:
    kept: list[SourceDocument] = []
    seen_hashes: set[str] = set()
    for d in docs:
        h = doc_text_hash("\n".join(d.chunks))
        if not h or h in seen_hashes:
            continue
        dup = False
        for k in kept:
            if k.domain == d.domain and jaccard(d.shingles, k.shingles) >= jaccard_thresh:
                dup = True
                break
        if not dup:
            seen_hashes.add(h)
            kept.append(d)
    return kept


def select_balanced_split(
    docs: list[SourceDocument],
    *,
    target_calib_tokens_per_domain: int,
    target_eval_tokens_per_domain: int,
    min_calib_docs_per_domain: int,
    min_eval_docs_per_domain: int,
    eval_fraction: float,
    seed: int,
) -> tuple[list[SourceDocument], list[SourceDocument]]:
    rng = random.Random(seed)
    by_dom_sub: dict[str, dict[str, list[SourceDocument]]] = defaultdict(lambda: defaultdict(list))
    for d in docs:
        by_dom_sub[d.domain][d.sub_domain].append(d)

    calib_docs: list[SourceDocument] = []
    eval_docs: list[SourceDocument] = []

    for dom in sorted(by_dom_sub.keys()):
        sub_map = by_dom_sub[dom]
        # Deterministic stratified interleave across sub_domains
        ordered: list[SourceDocument] = []
        sub_keys = sorted(sub_map.keys())
        for sk in sub_keys:
            sub_map[sk].sort(key=lambda x: x.rel_path)
            rng.shuffle(sub_map[sk])
        pos = {sk: 0 for sk in sub_keys}
        while True:
            progressed = False
            for sk in sub_keys:
                if pos[sk] < len(sub_map[sk]):
                    ordered.append(sub_map[sk][pos[sk]])
                    pos[sk] += 1
                    progressed = True
            if not progressed:
                break

        # Split at file/document level FIRST: every Nth doc to eval pool, rest to calib pool
        eval_pool: list[SourceDocument] = []
        calib_pool: list[SourceDocument] = []
        eval_stride = max(4, int(round(1.0 / max(0.05, eval_fraction))))
        for idx, d in enumerate(ordered):
            if idx % eval_stride == (eval_stride - 1):
                eval_pool.append(d)
            else:
                calib_pool.append(d)

        # Select calib docs up to token budget (respecting minimum distinct doc count)
        dom_calib: list[SourceDocument] = []
        dom_calib_tok = 0
        for d in calib_pool:
            if dom_calib_tok >= target_calib_tokens_per_domain and len(dom_calib) >= min_calib_docs_per_domain:
                break
            dom_calib.append(d)
            dom_calib_tok += d.est_tokens

        # Select strictly disjoint eval docs (also reject near-shingle neighbors of calib!)
        dom_eval: list[SourceDocument] = []
        dom_eval_tok = 0
        for d in eval_pool:
            if dom_eval_tok >= target_eval_tokens_per_domain and len(dom_eval) >= min_eval_docs_per_domain:
                break
            if any(jaccard(d.shingles, c.shingles) >= 0.45 for c in dom_calib):
                continue
            dom_eval.append(d)
            dom_eval_tok += d.est_tokens

        calib_docs.extend(dom_calib)
        eval_docs.extend(dom_eval)

    return calib_docs, eval_docs


def docs_to_jsonl_records(docs: list[SourceDocument]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for d in docs:
        for ch in d.chunks:
            records.append(
                {
                    "text": ch,
                    "category": d.domain,
                    "project": d.project,
                    "sub_domain": d.sub_domain,
                    "session_id": d.session_id,
                }
            )
    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def audit_outputs(calib_path: Path, eval_path: Path) -> dict[str, Any]:
    """Re-read emitted JSONL files and assert ZERO secrets, ZERO denied paths, ZERO overlap."""
    def _load(p: Path) -> tuple[list[dict[str, Any]], set[str], set[str], list[set[str]], dict[str, Any]]:
        recs: list[dict[str, Any]] = []
        hashes: set[str] = set()
        sids: set[str] = set()
        shingles_list: list[set[str]] = []
        by_cat: dict[str, dict[str, Any]] = defaultdict(lambda: {"records": 0, "distinct_sessions": set(), "est_tokens": 0})
        secret_hits: list[dict[str, Any]] = []
        denied_hits: list[dict[str, Any]] = []
        total_tokens = 0

        with p.open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise AssertionError(f"{p}:{lineno}: expected JSON object")
                if not (("text" in obj and isinstance(obj["text"], str) and obj["text"].strip())
                        or ("messages" in obj and isinstance(obj["messages"], list) and obj["messages"])):
                    raise AssertionError(f"{p}:{lineno}: missing valid text or messages field")
                dh = structured_doc_hash(obj)
                if not dh:
                    raise AssertionError(f"{p}:{lineno}: empty structured_doc_hash")
                hashes.add(dh)
                sid = str(obj.get("session_id") or dh)
                sids.add(sid)

                raw_str = obj["text"] if isinstance(obj.get("text"), str) else json.dumps(obj["messages"], ensure_ascii=False)
                toks = estimate_tokens(raw_str)
                total_tokens += toks
                cat = str(obj.get("category") or "general")
                by_cat[cat]["records"] += 1
                by_cat[cat]["distinct_sessions"].add(sid)
                by_cat[cat]["est_tokens"] += toks
                shingles_list.append(dedup_shingles(raw_str))

                shits = fitq_strict_secret_hits(raw_str)
                if shits:
                    secret_hits.append({"line": lineno, "kinds": shits})
                low = raw_str.lower()
                for bad in ("acceptance-custody", "drugadopt-dash-heldout", "myogenex/notes", "grading/bmd1141-a2i"):
                    if bad in low:
                        denied_hits.append({"line": lineno, "pattern": bad})
                recs.append(obj)

        by_cat_summary = {
            k: {
                "records": v["records"],
                "distinct_sessions": len(v["distinct_sessions"]),
                "est_tokens": v["est_tokens"],
            }
            for k, v in sorted(by_cat.items())
        }
        summary = {
            "path": str(p),
            "bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "records": len(recs),
            "distinct_sessions": len(sids),
            "unique_doc_hashes": len(hashes),
            "est_tokens": total_tokens,
            "by_category": by_cat_summary,
            "secret_hits": secret_hits,
            "denied_path_hits": denied_hits,
        }
        return recs, hashes, sids, shingles_list, summary

    _, c_hashes, c_sids, c_shingles, c_sum = _load(calib_path)
    _, e_hashes, e_sids, e_shingles, e_sum = _load(eval_path)

    hash_overlap = sorted(c_hashes & e_hashes)
    sid_overlap = sorted(c_sids & e_sids)
    near_dups = 0
    for es in e_shingles:
        if any(jaccard(es, cs) >= 0.50 for cs in c_shingles):
            near_dups += 1

    audit = {
        "calib": c_sum,
        "eval": e_sum,
        "overlap": {
            "structured_doc_hash_overlap": len(hash_overlap),
            "session_id_overlap": len(sid_overlap),
            "shingle_jaccard_ge_0_50_pairs": near_dups,
        },
        "pass": (
            len(c_sum["secret_hits"]) == 0
            and len(e_sum["secret_hits"]) == 0
            and len(c_sum["denied_path_hits"]) == 0
            and len(e_sum["denied_path_hits"]) == 0
            and len(hash_overlap) == 0
            and len(sid_overlap) == 0
            and near_dups == 0
            and c_sum["distinct_sessions"] >= 32
            and c_sum["est_tokens"] >= 250_000
        ),
    }
    return audit


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_out_dir = Path(__file__).resolve().parent / "out"
    p = argparse.ArgumentParser(
        description="Build secret-scrubbed, balanced FITQ 2.0 personal_calib.jsonl + disjoint personal_eval.jsonl."
    )
    p.add_argument("--out-dir", type=Path, default=default_out_dir, help="Output directory (default: personalize/out)")
    p.add_argument("--calib-tokens-per-domain", type=int, default=165_000, help="Target estimated calib tokens per domain (default: 165000)")
    p.add_argument("--eval-tokens-per-domain", type=int, default=35_000, help="Target estimated eval tokens per domain (default: 35000)")
    p.add_argument("--min-calib-docs-per-domain", type=int, default=20, help="Minimum distinct calib docs per domain (default: 20)")
    p.add_argument("--min-eval-docs-per-domain", type=int, default=8, help="Minimum distinct eval docs per domain (default: 8)")
    p.add_argument("--eval-fraction", type=float, default=0.20, help="Fraction of source files reserved for disjoint eval pool (default: 0.20)")
    p.add_argument("--seed", type=int, default=42, help="Deterministic shuffle seed (default: 42)")
    p.add_argument("--redact-instead-of-drop", action="store_true", help="Keep source files after redacting secret hits instead of dropping the whole file")
    p.add_argument("--include-redacted-sessions", action="store_true", help="Also merge scrubbed coding-agent sessions (requires --sessions-jsonl or --fitq-bin)")
    p.add_argument("--sessions-jsonl", type=Path, default=None, help="Pre-exported chat/agent JSONL file to scrub and merge")
    p.add_argument("--fitq-bin", type=str, default=None, help="Path to fitq executable to invoke 'fitq collect' into a temp staging file")
    p.add_argument("--session-project", action="append", default=[], help="Project filter passed to 'fitq collect --project' (repeatable)")
    p.add_argument("--session-days", type=int, default=90, help="Lookback window passed to 'fitq collect --days' (default: 90)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    docs, discovery_stats = discover_source_docs(
        DEFAULT_SOURCES,
        drop_secret_files=not args.redact_instead_of_drop,
    )
    docs = deduplicate_docs(docs)

    calib_docs, eval_docs = select_balanced_split(
        docs,
        target_calib_tokens_per_domain=args.calib_tokens_per_domain,
        target_eval_tokens_per_domain=args.eval_tokens_per_domain,
        min_calib_docs_per_domain=args.min_calib_docs_per_domain,
        min_eval_docs_per_domain=args.min_eval_docs_per_domain,
        eval_fraction=args.eval_fraction,
        seed=args.seed,
    )

    calib_records = docs_to_jsonl_records(calib_docs)
    eval_records = docs_to_jsonl_records(eval_docs)

    sessions_meta: dict[str, Any] = {"enabled": False}
    if args.include_redacted_sessions:
        sess_recs, sessions_meta = load_redacted_sessions(
            sessions_jsonl=args.sessions_jsonl,
            fitq_bin=args.fitq_bin,
            project_filters=args.session_project,
            days=args.session_days,
        )
        # Chronological holdout: newest 20% to eval, older 80% to calib (strictly disjoint by session_id)
        if sess_recs:
            n_eval = max(1, int(round(len(sess_recs) * args.eval_fraction)))
            seen_eval_sids = {r["session_id"] for r in sess_recs[-n_eval:]}
            for r in sess_recs[:-n_eval]:
                if r["session_id"] not in seen_eval_sids:
                    calib_records.append(r)
            eval_records.extend(sess_recs[-n_eval:])

    calib_path = args.out_dir / "personal_calib.jsonl"
    eval_path = args.out_dir / "personal_eval.jsonl"
    audit_path = args.out_dir / "pack_audit.json"

    write_jsonl(calib_path, calib_records)
    write_jsonl(eval_path, eval_records)

    audit = audit_outputs(calib_path, eval_path)
    audit["discovery"] = discovery_stats
    audit["sessions"] = sessions_meta
    audit["config"] = {
        "seed": args.seed,
        "calib_tokens_per_domain": args.calib_tokens_per_domain,
        "eval_tokens_per_domain": args.eval_tokens_per_domain,
        "eval_fraction": args.eval_fraction,
        "drop_secret_files": not args.redact_instead_of_drop,
    }
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(json.dumps({
        "pass": audit["pass"],
        "calib_records": audit["calib"]["records"],
        "calib_distinct_sessions": audit["calib"]["distinct_sessions"],
        "calib_est_tokens": audit["calib"]["est_tokens"],
        "calib_by_category": audit["calib"]["by_category"],
        "eval_records": audit["eval"]["records"],
        "eval_distinct_sessions": audit["eval"]["distinct_sessions"],
        "eval_est_tokens": audit["eval"]["est_tokens"],
        "eval_by_category": audit["eval"]["by_category"],
        "overlap": audit["overlap"],
        "calib_secret_hits": len(audit["calib"]["secret_hits"]),
        "eval_secret_hits": len(audit["eval"]["secret_hits"]),
        "files_dropped_secret_hit": len(discovery_stats["files_dropped_secret_hit"]),
        "out_dir": str(args.out_dir),
    }, indent=2))

    if not audit["pass"]:
        print("ERROR: Personalization pack audit FAILED!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""One-shot Lamport all-reduce for the SM80 mHC boundaries at two TP ranks.

vLLM 0.35.0's `AmpereAllReduce` is a push-based two-shot: a rank scatters each fragment of
its partial row to the rank that owns it, the owner sums the copies and stores the sum
into every rank's gather slot, and each rank polls its gather slots. At two ranks that is
two sequential store-then-poll hops over PCIe for one row of traffic per rank. The decode
profile of 2026-12-20 counts 87 of these launches per solo step (1.20 ms, 12 us median per
call; 2.63 ms at 24 rows), and at 61 KB per call the cost is the two hops, not the bytes.

With VLLM_DSV41_AMPERE_ONE_SHOT_TP2=1 and exactly two ranks, every thread instead stores
its sanitized fragment of the whole row straight into the peer's gather slot for
(generation, row, fragment), polls its own gather slot for the peer's fragment, and adds
the two in FP32: the same row of traffic, one hop. The bits are the two-shot's, because
the two-shot's owner computes, for each destination rank, that rank's own sanitized BF16
values plus the peer's in FP32, rounds once to BF16 and replaces negative zeros, and the
one-shot runs the same instructions on the same two operands in the same order.

The switch is a compile-time parameter of the three kernel classes and part of the three
kernel cache keys, so all five kernels (the plain all-reduce, and the collapsing and
finalizing ones with and without the stream mean) recompile when it is on. Unset (or 0)
the patched file compiles the unpatched kernels from the unpatched cache keys and launches
them with the unpatched arguments; the scatter and gather slots, the generations and the
mailbox size do not change either way. The two-shot's body is not edited, only renamed
(`reduce_row` -> `two_shot_row`) behind a compile-time dispatch.

Both ranks must run the same protocol, or each would poll a slot the other never stores
into (the poll has no timeout). They read the same environment, and the constructor also
carries the setting on the collective it already issues (the MIN all-reduce of the CTA
count, now three int32 instead of one) so that a mismatch raises on every rank at startup.
Each rank logs one INFO line naming its protocol.

  python3 patch_ampere_one_shot_tp2.py --apply | --check | --revert [--vllm-root DIR]
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from overlay_patch import FilePatch, Overlay, main  # noqa: E402

MARKER = "# ampere-one-shot-tp2: patched"
ENV = "VLLM_DSV41_AMPERE_ONE_SHOT_TP2"
TARGET = "models/deepseek_v41/nvidia/specialized_decode/ampere/all_reduce.py"
# all_reduce.py of vllm-dsv41-fitq:0.35.0-sm80-vo1-sw3 (0.35.0 plus the CTA-count MIN sync).
PRISTINE_SHA256 = "bdd0daf66423e75ee5944c4c0f791f21694548b285020d7f8e677ddff106bd10"
BACKUP_SUFFIX = ".orig-ampere-one-shot-tp2"

DOCSTRING_ANCHOR = "`TwoShotAllReducePostCollapse` is the same all-reduce followed, in the\n"
DOCSTRING_NEW = (
    "At two ranks the two shots send half a row twice. With `one_shot` (two\n"
    f"ranks only, `{ENV}=1`) every thread stores its\n"
    "sanitized fragment of the whole row into the peer's gather slot instead,\n"
    "polls its own gather slot for the peer's fragment and adds the two in FP32:\n"
    "the same bytes on the wire, one store-then-poll instead of two, and the\n"
    "same bits (see `TwoShotAllReduce.one_shot_row`).\n"
    "\n"
)

IMPORTS_OLD = "from functools import cache\n\nimport cuda.bindings.driver as cuda\n"
IMPORTS_NEW = "import os\n" + IMPORTS_OLD

LOGGER_OLD = (
    "from vllm.platforms import current_platform\n"
    "\n"
    "from .codecs import f32_from_bits, load_s32, load_u32, store_u32\n"
)
LOGGER_NEW = "from vllm.logger import init_logger\n" + LOGGER_OLD

CONSTANTS_OLD = "# BF16 values per fragment (one 16-byte store) and bytes per fragment.\n"
CONSTANTS_NEW = (
    f"{MARKER}\n"
    "logger = init_logger(__name__)\n"
    "\n"
    "# Set to 1 on every rank, two ranks reduce in one hop (`one_shot_row`);\n"
    "# unset or 0 keeps the two-shot protocol. Read once, by `AmpereAllReduce`.\n"
    f'ONE_SHOT_ENV = "{ENV}"\n'
    "\n"
) + CONSTANTS_OLD

BASE_INIT_OLD = (
    "    def __init__(self, hidden: int, world: int, capacity: int):\n"
    "        assert hidden % (VEC * world) == 0\n"
    "        self.hidden = hidden\n"
    "        self.world = world\n"
    "        self.capacity = capacity\n"
)
BASE_INIT_NEW = (
    "    def __init__(\n"
    "        self, hidden: int, world: int, capacity: int, one_shot: bool = False\n"
    "    ):\n"
    "        assert hidden % (VEC * world) == 0\n"
    "        # The one-shot protocol is written for two ranks (`one_shot_row`).\n"
    "        assert not one_shot or world == 2\n"
    "        self.hidden = hidden\n"
    "        self.world = world\n"
    "        self.capacity = capacity\n"
    "        # A compile-time choice: a kernel holds one protocol's code only.\n"
    "        self.one_shot = one_shot\n"
)

REDUCE_ROW_OLD = '''\
    @cute.jit
    def reduce_row(
        self,
        partial: list,
        peers: Int64,
        rank: Int32,
        generation: Int32,
        row: Int32,
        tid: Int32,
        words: cute.Tensor,
    ):
        """The three phases for row `row` (one CTA), from thread `tid`'s
        fragment of this rank's partial row (four packed words), leaving its
        fragment of the reduced row in `words`."""
        world = self.world
'''
REDUCE_ROW_NEW = '''\
    @cute.jit
    def reduce_row(
        self,
        partial: list,
        peers: Int64,
        rank: Int32,
        generation: Int32,
        row: Int32,
        tid: Int32,
        words: cute.Tensor,
    ):
        """The all-reduce of row `row` (one CTA), from thread `tid`'s
        fragment of this rank's partial row (four packed words), leaving its
        fragment of the reduced row in `words`: the two-shot protocol, or
        with `one_shot` the one-shot one, chosen when the kernel compiles."""
        if cutlass.const_expr(self.one_shot):
            self.one_shot_row(partial, peers, rank, generation, row, tid, words)
        else:
            self.two_shot_row(partial, peers, rank, generation, row, tid, words)

    @cute.jit
    def one_shot_row(
        self,
        partial: list,
        peers: Int64,
        rank: Int32,
        generation: Int32,
        row: Int32,
        tid: Int32,
        words: cute.Tensor,
    ):
        """`two_shot_row` at two ranks in one hop: thread `tid` stores its
        sanitized fragment into the peer's gather slot, polls its own gather
        slot for the peer's fragment and adds the two.

        The bits are `two_shot_row`'s. There, the owner of a fragment
        polls both ranks' sanitized copies, and the lane that serves rank
        `d` adds the two in FP32 (the butterfly at two lanes), rounds the
        sum to BF16, replaces negative zeros and stores it into `d`'s
        gather slot, which `d` reads back unchanged. Rank `d` does exactly
        that here with the same two operands: negative zeros are replaced
        before the sum and again after the rounding, and -0, subnormals,
        infinities and NaNs go through the same instructions. The order of
        the two operands is the compiler's in both protocols and does not
        change an FP32 sum: the GPU returns the canonical NaN for any NaN
        operand, which the two-shot already needs for its two lanes (one
        adds the copies in each order) to give both ranks the same bits.

        The slot is `gather_slot(generation, row, tid)` of the peer's
        mailbox, the one `two_shot_row` has the fragment's owner store the
        reduced fragment into. Its discipline does not change: one store per
        call of the row (from the peer's thread `tid`, unconditionally at
        the start of the row), then one poll by this rank's thread `tid`,
        which resets it to the sentinel before the row's generation advances.
        The peer stores into the same generation of the row again three calls
        of the row later; that kernel starts only after the peer's two calls
        in between completed, and their polls waited for this rank's stores
        of those two calls, which this rank's stream issues after this call
        (and its reset) completed. So a slot is never stored into while it
        holds an unread fragment, whatever the row counts of the calls in
        between (a call of fewer rows leaves the other rows' generations and
        slots alone, on both ranks alike). A kernel compiled with
        `one_shot` contains no `two_shot_row`, and `AmpereAllReduce`
        compiles every kernel of a mailbox with the same setting, so no
        two-shot store or poll shares the mailbox; the scatter slots stay
        sentinels. The row order of a call and its one CTA per SM (see the
        module docstring) are unchanged: a row still waits only for the same
        row on the peer."""
        slot = self.gather_slot(generation, row, tid)
        own = [sanitize_negative_zero_u32(word) for word in partial]
        store_fragment(load_u64(peers + Int64(Int32(1) - rank) * 8) + slot, own)
        poll(load_u64(peers + Int64(rank) * 8) + slot, words)
        sums = [
            (bf16_low(own[i // 2]) if i % 2 == 0 else bf16_high(own[i // 2]))
            + (bf16_low(words[i // 2]) if i % 2 == 0 else bf16_high(words[i // 2]))
            for i in range(VEC)
        ]
        reduced = [
            sanitize_negative_zero_u32(pack_bf16x2(sums[2 * i], sums[2 * i + 1]))
            for i in range(4)
        ]
        for i in cutlass.range_constexpr(4):
            words[i] = reduced[i]

    @cute.jit
    def two_shot_row(
        self,
        partial: list,
        peers: Int64,
        rank: Int32,
        generation: Int32,
        row: Int32,
        tid: Int32,
        words: cute.Tensor,
    ):
        """The three phases for row `row` (one CTA), from thread `tid`'s
        fragment of this rank's partial row (four packed words), leaving its
        fragment of the reduced row in `words`."""
        world = self.world
'''

COLLAPSE_INIT_OLD = (
    "    def __init__(self, hidden: int, world: int, capacity: int, write_aux: bool):\n"
    "        super().__init__(hidden, world, capacity)\n"
)
COLLAPSE_INIT_NEW = (
    "    def __init__(\n"
    "        self,\n"
    "        hidden: int,\n"
    "        world: int,\n"
    "        capacity: int,\n"
    "        write_aux: bool,\n"
    "        one_shot: bool = False,\n"
    "    ):\n"
    "        super().__init__(hidden, world, capacity, one_shot)\n"
)

FINALIZE_INIT_OLD = (
    "    def __init__(\n"
    "        self, hidden: int, world: int, capacity: int, write_aux: bool, top_k: int\n"
    "    ):\n"
    "        super().__init__(hidden, world, capacity, write_aux)\n"
)
FINALIZE_INIT_NEW = (
    "    def __init__(\n"
    "        self,\n"
    "        hidden: int,\n"
    "        world: int,\n"
    "        capacity: int,\n"
    "        write_aux: bool,\n"
    "        top_k: int,\n"
    "        one_shot: bool = False,\n"
    "    ):\n"
    "        super().__init__(hidden, world, capacity, write_aux, one_shot)\n"
)

KERNEL_OLD = (
    "def _kernel(device_index: int, hidden: int, world: int, capacity: int):\n"
    '    """`TwoShotAllReduce` compiled for a device and shape."""\n'
    "    with torch.accelerator.device_index(device_index):\n"
    "        return cute.compile(\n"
    "            TwoShotAllReduce(hidden, world, capacity),\n"
)
KERNEL_NEW = (
    "def _kernel(\n"
    "    device_index: int, hidden: int, world: int, capacity: int, one_shot: bool = False\n"
    "):\n"
    '    """`TwoShotAllReduce` compiled for a device, shape and protocol."""\n'
    "    with torch.accelerator.device_index(device_index):\n"
    "        return cute.compile(\n"
    "            TwoShotAllReduce(hidden, world, capacity, one_shot),\n"
)

COLLAPSE_KERNEL_OLD = (
    "def _collapse_kernel(\n"
    "    device_index: int, hidden: int, world: int, capacity: int, write_aux: bool\n"
    "):\n"
    '    """`TwoShotAllReducePostCollapse` compiled for a device and variant."""\n'
    "    with torch.accelerator.device_index(device_index):\n"
    "        return cute.compile(\n"
    "            TwoShotAllReducePostCollapse(hidden, world, capacity, write_aux),\n"
)
COLLAPSE_KERNEL_NEW = (
    "def _collapse_kernel(\n"
    "    device_index: int,\n"
    "    hidden: int,\n"
    "    world: int,\n"
    "    capacity: int,\n"
    "    write_aux: bool,\n"
    "    one_shot: bool = False,\n"
    "):\n"
    '    """`TwoShotAllReducePostCollapse` compiled for a device, variant and\n'
    '    protocol."""\n'
    "    with torch.accelerator.device_index(device_index):\n"
    "        return cute.compile(\n"
    "            TwoShotAllReducePostCollapse(\n"
    "                hidden, world, capacity, write_aux, one_shot\n"
    "            ),\n"
)

FINALIZE_KERNEL_OLD = (
    "    write_aux: bool,\n"
    "    top_k: int,\n"
    "):\n"
    '    """`TwoShotAllReduceFinalizePostCollapse` compiled for a device and\n'
    '    variant."""\n'
    "    with torch.accelerator.device_index(device_index):\n"
    "        return cute.compile(\n"
    "            TwoShotAllReduceFinalizePostCollapse(\n"
    "                hidden, world, capacity, write_aux, top_k\n"
    "            ),\n"
)
FINALIZE_KERNEL_NEW = (
    "    write_aux: bool,\n"
    "    top_k: int,\n"
    "    one_shot: bool = False,\n"
    "):\n"
    '    """`TwoShotAllReduceFinalizePostCollapse` compiled for a device,\n'
    '    variant and protocol."""\n'
    "    with torch.accelerator.device_index(device_index):\n"
    "        return cute.compile(\n"
    "            TwoShotAllReduceFinalizePostCollapse(\n"
    "                hidden, world, capacity, write_aux, top_k, one_shot\n"
    "            ),\n"
)

SETUP_OLD = (
    "        # The most CTAs a call launches, one per SM (see the module docstring).\n"
    "        # Sync MIN across ranks for asymmetric SM GPUs (e.g. 126 vs 108 SMs).\n"
    "        local_ctas = current_platform.num_compute_units(device.index)\n"
    "        cta_min = torch.tensor([local_ctas], dtype=torch.int32, device=device)\n"
    "        dist.all_reduce(cta_min, op=dist.ReduceOp.MIN, group=group)\n"
    "        self.ctas = int(cta_min.item())\n"
    "        self.kernel = _kernel(device.index, hidden, self.world, capacity)\n"
    "        self.collapse_kernels = [\n"
    "            _collapse_kernel(device.index, hidden, self.world, capacity, write_aux)\n"
    "            for write_aux in (False, True)\n"
    "        ]\n"
)
SETUP_NEW = (
    "        # The protocol switch, read once. Every rank must run the same\n"
    "        # protocol: a one-shot rank and a two-shot rank would each poll slots\n"
    "        # the other never stores into, and the poll has no timeout.\n"
    '        setting = os.environ.get(ONE_SHOT_ENV, "").strip() or "0"\n'
    '        if setting not in ("0", "1"):\n'
    '            raise ValueError(f"{ONE_SHOT_ENV} must be 0 or 1, got {setting!r}")\n'
    "        requested = int(setting)\n"
    "        # The most CTAs a call launches, one per SM (see the module docstring).\n"
    "        # Sync MIN across ranks for asymmetric SM GPUs (e.g. 126 vs 108 SMs).\n"
    "        # The same all-reduce carries the lowest and the highest setting of\n"
    "        # the ranks, so that a mismatch raises on every rank here.\n"
    "        local_ctas = current_platform.num_compute_units(device.index)\n"
    "        cta_min = torch.tensor(\n"
    "            [local_ctas, requested, -requested], dtype=torch.int32, device=device\n"
    "        )\n"
    "        dist.all_reduce(cta_min, op=dist.ReduceOp.MIN, group=group)\n"
    "        ctas, lowest, negated_highest = cta_min.tolist()\n"
    "        self.ctas = int(ctas)\n"
    "        if lowest != -negated_highest:\n"
    "            raise RuntimeError(\n"
    '                f"{ONE_SHOT_ENV} differs across the TP ranks (this rank, "\n'
    '                f"{self.rank}, has {requested}); set it identically on all of them."\n'
    "            )\n"
    "        self.one_shot = requested == 1 and self.world == 2\n"
    "        logger.info(\n"
    '            "DSV4.1 Ampere all-reduce: rank %d of %d runs the %s Lamport "\n'
    '            "protocol (%s=%d%s).",\n'
    "            self.rank,\n"
    "            self.world,\n"
    '            "one-shot" if self.one_shot else "two-shot",\n'
    "            ONE_SHOT_ENV,\n"
    "            requested,\n"
    '            ", ignored: one-shot needs exactly two ranks"\n'
    "            if requested and not self.one_shot\n"
    '            else "",\n'
    "        )\n"
    "        # Passed only when set: without it the cache keys, and so the\n"
    "        # kernels, are those of the two-shot-only file.\n"
    "        protocol = (True,) if self.one_shot else ()\n"
    "        self.kernel = _kernel(device.index, hidden, self.world, capacity, *protocol)\n"
    "        self.collapse_kernels = [\n"
    "            _collapse_kernel(\n"
    "                device.index, hidden, self.world, capacity, write_aux, *protocol\n"
    "            )\n"
    "            for write_aux in (False, True)\n"
    "        ]\n"
)

FINALIZE_SETUP_OLD = (
    "                _finalize_kernel(\n"
    "                    device.index, hidden, self.world, capacity, write_aux, top_k\n"
    "                )\n"
)
FINALIZE_SETUP_NEW = (
    "                _finalize_kernel(\n"
    "                    device.index,\n"
    "                    hidden,\n"
    "                    self.world,\n"
    "                    capacity,\n"
    "                    write_aux,\n"
    "                    top_k,\n"
    "                    *protocol,\n"
    "                )\n"
)

PATCHES = [
    FilePatch(
        target=TARGET,
        pristine_sha256=PRISTINE_SHA256,
        marker=MARKER,
        backup_suffix=BACKUP_SUFFIX,
        edits=[
            ("module docstring", DOCSTRING_ANCHOR, DOCSTRING_NEW + DOCSTRING_ANCHOR),
            ("import os", IMPORTS_OLD, IMPORTS_NEW),
            ("import the logger", LOGGER_OLD, LOGGER_NEW),
            ("marker, logger and switch name", CONSTANTS_OLD, CONSTANTS_NEW),
            ("one_shot parameter of TwoShotAllReduce", BASE_INIT_OLD, BASE_INIT_NEW),
            ("compile-time dispatch and one_shot_row", REDUCE_ROW_OLD, REDUCE_ROW_NEW),
            (
                "one_shot parameter of TwoShotAllReducePostCollapse",
                COLLAPSE_INIT_OLD,
                COLLAPSE_INIT_NEW,
            ),
            (
                "one_shot parameter of TwoShotAllReduceFinalizePostCollapse",
                FINALIZE_INIT_OLD,
                FINALIZE_INIT_NEW,
            ),
            ("cache key of _kernel", KERNEL_OLD, KERNEL_NEW),
            ("cache key of _collapse_kernel", COLLAPSE_KERNEL_OLD, COLLAPSE_KERNEL_NEW),
            ("cache key of _finalize_kernel", FINALIZE_KERNEL_OLD, FINALIZE_KERNEL_NEW),
            ("switch, mismatch guard, log line and kernels", SETUP_OLD, SETUP_NEW),
            ("finalize kernels", FINALIZE_SETUP_OLD, FINALIZE_SETUP_NEW),
        ],
    ),
]

OVERLAY = Overlay(name="ampere_one_shot_tp2", patches=PATCHES)

if __name__ == "__main__":
    sys.exit(main(OVERLAY))

"""Parser tests on the media trace. Run from project root:
    PYTHONPATH=src .venv/bin/python tests/test_media.py
"""
import gzip
import struct

import numpy as np

import parse_trace as PT

TRACE = "data/raw/media/media_0_trace.gz"
BR = {3, 4, 5, 9, 10, 11}


def ref_parse(path, n):
    """Straightforward pure-Python parser written from the spec, for cross-checking."""
    pcs, tk, idx = [], [], []
    with gzip.open(path, "rb") as f:
        rd = f.read
        for i in range(n):
            pc = struct.unpack("<Q", rd(8))[0]
            t = rd(1)[0]
            if t in (1, 2):
                rd(10)
                if t == 2:
                    rd(1)
            taken = 0
            if t in BR:
                taken = rd(1)[0]
                if taken:
                    rd(8)
            n_in = rd(1)[0]
            rd(n_in)
            regs = rd(rd(1)[0]) if True else b""
            for r in regs:
                rd(16 if 32 <= r <= 63 else 8)
            if t == 3:
                pcs.append(pc); tk.append(taken); idx.append(i)
    return np.array(pcs, np.uint64), np.array(tk, np.uint8), np.array(idx, np.uint64)


def test_matches_reference():
    n = 300_000
    r = PT.parse_trace(TRACE, max_instr=n)
    pc, tk, ix = ref_parse(TRACE, n)
    assert r["n_instr"] == n and not r["hit_eof"]
    assert (r["pc"] == pc).all() and (r["taken"] == tk).all() and (r["instr_idx"] == ix).all()
    print("ok reference parser agrees on", n, "instr,", len(pc), "cond branches")


def test_chunk_boundaries():
    n = 500_000
    big = PT.parse_trace(TRACE, max_instr=n)
    old = PT.CHUNK
    try:
        for c in (4096, 100_003):  # tiny, odd-sized chunks force records to straddle boundaries
            PT.CHUNK = c
            small = PT.parse_trace(TRACE, max_instr=n)
            for k in ("pc", "taken", "instr_idx"):
                assert (big[k] == small[k]).all(), (c, k)
            assert small["n_instr"] == big["n_instr"]
    finally:
        PT.CHUNK = old
    print("ok chunk-size independence")


def test_truncation_prefix_and_invariants():
    a = PT.parse_trace(TRACE, max_instr=200_000)
    b = PT.parse_trace(TRACE, max_instr=400_000)
    m = len(a["pc"])
    assert (b["pc"][:m] == a["pc"]).all() and (b["instr_idx"][:m] == a["instr_idx"]).all()
    for r, n in ((a, 200_000), (b, 400_000)):
        assert r["n_instr"] == n
        assert (np.diff(r["instr_idx"].astype(np.int64)) > 0).all() and r["instr_idx"].max() < n
        assert set(np.unique(r["taken"])) <= {0, 1}
        assert (r["pc"] % 4 == 0).all()  # AArch64: 4-byte aligned
    print("ok truncation prefix + monotonic idx + aligned pcs")


if __name__ == "__main__":
    test_matches_reference()
    test_chunk_boundaries()
    test_truncation_prefix_and_invariants()
    print("ALL PASSED")

"""Parser + simulator tests on the media trace. Run from project root:
    PYTHONPATH=src .venv/bin/python tests/test_media.py
"""
import gzip
import struct

import numpy as np

import parse_trace as PT
import predictors as P
from sim import evaluate, load_trace, run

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


def test_simulator_synthetic():
    pc = np.array([0x1000, 0x1004] * 8, np.uint64)
    tk = np.array([1, 0] * 8, np.uint8)
    idx = np.arange(16, dtype=np.uint64) * 10
    m, per = evaluate(np.ones(16, np.uint8), pc, tk, idx, 160, warmup=False)
    assert (m["TP"], m["FP"], m["TN"], m["FN"]) == (8, 8, 0, 0)
    assert m["mispred_rate"] == 0.5 and m["recall"] == 1.0 and m["precision"] == 0.5
    assert abs(m["mpki"] - 1000 * 8 / 160) < 1e-12
    assert per.execs.tolist() == [8, 8] and per.mispreds.tolist() == [0, 8]
    m, _ = evaluate(np.ones(16, np.uint8), pc, tk, idx, 160)  # warm-up: second half only
    assert m["branches"] == 8 and abs(m["mpki"] - 1000 * 4 / 80) < 1e-12
    # perfect predictor
    m, _ = evaluate(tk.copy(), pc, tk, idx, 160)
    assert m["mispred_rate"] == 0 and m["f1"] == 1.0
    # bimodal hand trace: one branch N,N,N,N from init 2 -> preds 1,0,0,0
    p = P.bimodal(np.full(4, 0x1000, np.uint64), np.zeros(4, np.uint8), 16)
    assert p.tolist() == [1, 0, 0, 0], p
    # gshare learns alternating T,N
    t = np.array([1, 0] * 200, np.uint8)
    p = P.gshare(np.full(400, 0x1000, np.uint64), t, 4)
    assert (p[-100:] == t[-100:]).all()
    print("ok simulator synthetic cases")


def test_simulator_on_media():
    pc, tk, idx, n = tr = load_trace("data/parsed/media_0_trace.npz")
    for fn, args in ((P.always_taken, ()), (P.bimodal, (4096,)), (P.gshare, (12,))):
        m, per = run(fn, tr, *args)
        scored = int((idx >= n // 2).sum())
        assert m["branches"] == scored == m["TP"] + m["FP"] + m["TN"] + m["FN"]
        assert per.execs.sum() == scored and per.mispreds.sum() == m["FP"] + m["FN"]
        assert per.taken.sum() == m["TP"] + m["FN"]
        assert abs(m["mpki"] - 1000 * (m["FP"] + m["FN"]) / (n - n // 2)) < 1e-9
        assert (per.mispreds <= per.execs).all()
    at = run(P.always_taken, tr)[0]
    assert abs(at["accuracy"] - tk[idx >= n // 2].mean()) < 1e-12  # always-taken acc == taken rate
    # bigger bimodal table can only reduce aliasing: 64 entries should be worse than 4096
    assert run(P.bimodal, tr, 64)[0]["mispred_rate"] > run(P.bimodal, tr, 4096)[0]["mispred_rate"]
    print("ok simulator invariants on media (bimodal 64 vs 4096 sanity)")


if __name__ == "__main__":
    test_matches_reference()
    test_chunk_boundaries()
    test_truncation_prefix_and_invariants()
    test_simulator_synthetic()
    test_simulator_on_media()
    print("ALL PASSED")

"""Unit tests for predictors on tiny hand-checked and synthetic streams. Run: PYTHONPATH=src pytest tests"""
import numpy as np

import predictors as P
import sim
import synthetic as S


def u64(*v):
    return np.array(v, np.uint64)


def test_bimodal_hand_checked():
    # one branch, counter starts at 2 (weakly taken): T T N N N N
    pc, t = u64(*[4] * 6), np.array([1, 1, 0, 0, 0, 0], np.uint8)
    # counters: 2->3 ->3 ->2 ->1 ->0 ->0 ; predictions use counter BEFORE update: 2,3,3,2,1,0
    assert list(P.run_bimodal(pc, t, 16)) == [1, 1, 1, 1, 0, 0]


def test_gshare_hand_checked():
    # 4 entries -> 2-bit history. History starts 00, index = (pc>>2 ^ ghr) & 3. pc=4 -> pc>>2 = 1.
    pc, t = u64(4, 4, 4), np.array([0, 0, 1], np.uint8)
    # i0: idx=1^0=1 counter 2 -> pred 1; actual 0 -> counter 1; ghr=0
    # i1: idx=1 counter 1 -> pred 0; actual 0 -> counter 0; ghr=0
    # i2: idx=1 counter 0 -> pred 0
    assert list(P.run_gshare(pc, t, 4)) == [1, 0, 0]


def test_always_taken():
    pc, t = S.constant_stream(10, 0)
    assert P.run_always_taken(pc, t).sum() == 10


def test_perceptron_learns_constant_branch():
    pc, t = S.constant_stream(2000, 1)
    pred, _ = P.run_perceptron(pc, t, 16, 8, P.paper_theta(8))
    assert (pred[50:] == 1).all()
    pc, t = S.constant_stream(2000, 0)
    pred, _ = P.run_perceptron(pc, t, 16, 8, P.paper_theta(8))
    assert (pred[50:] == 0).all()


def test_perceptron_learns_alternating_branch():
    pc, t = S.alternating_stream(4000)
    pred, _ = P.run_perceptron(pc, t, 16, 8, P.paper_theta(8))
    assert (pred[500:] == t[500:]).mean() > 0.99
    assert (P.run_bimodal(pc, t, 16)[500:] == t[500:]).mean() < 0.6  # no history -> cannot do it


def test_weights_stay_in_8_bit_range():
    pc, t = S.constant_stream(5000, 1)
    _, W = P.run_perceptron(pc, t, 4, 8, 10_000)  # huge theta -> trains every time
    assert W.max() == 127 and W.min() >= -128


def test_xor_is_not_linearly_learnable():
    pc, t, c = S.xor_stream(20000)
    start = len(pc) // 2
    perc = P.run_perceptron(pc, t, 64, 8, P.paper_theta(8))[0]
    gsh = P.run_gshare(pc, t, 256)
    assert 0.40 < S.accuracy_on(perc, t, c, start) < 0.60   # near chance on C
    assert S.accuracy_on(gsh, t, c, start) > 0.95           # table of history patterns learns it


def test_metrics_confusion_matrix():
    pred, t = np.array([1, 1, 0, 0], np.uint8), np.array([1, 0, 0, 1], np.uint8)
    m = sim.metrics(pred, t, np.ones(4, bool), 2000)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (1, 1, 1, 1)
    assert m["mr"] == 0.5 and m["mpki"] == 1000 * 2 / 1000  # window = 2000 - 1000 instructions

import numpy as np, ecg_core as c
def sig():
    N = c.FS * 20; x = 0.6 * np.sin(2 * np.pi * 0.2 * np.arange(N) / c.FS)
    for b in range(c.FS, N - c.FS, round(.8 * c.FS)): x[b - 10:b + 11] += np.exp(-np.arange(-10, 11) ** 2 / 8)
    return x
def test_detect():
    assert abs(len(c.detect(c.detrend(sig()))) - 22) <= 2
def test_analyze():
    m = {"classes": list("NSVFQ"), "threshold": .7, "layers": [{"W": np.random.randn(5, 112).tolist(), "b": [0] * 5}]}
    _, _, b = c.analyze(m, sig(), c.FS); assert len(b) > 10 and abs(sum(b[0][f"p_{k}"] for k in "NSVFQ") - 1) < 1e-6

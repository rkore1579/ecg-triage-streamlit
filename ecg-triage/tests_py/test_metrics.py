import numpy as np, ecg_metrics as m
def test_metrics_basics():
    y = np.array([0] * 90 + [2] * 10); P = np.eye(5)[y] * .9 + .025
    s = m.summarize(y, np.zeros(100, int), P); assert s["accuracy"] == .9 and s["recall"]["V"] == 0 and s["macro_f1"] < .4  # always-N looks good on accuracy, bad on macro-F1
    assert m.summarize(y, y, P)["macro_f1"] > .39 and m.calibration(P, y)["ece"] < .1
    assert m.threshold_sweep(P, y)[0]["abnormal_caught"] == 1.0

"""Evaluation helpers (numpy + scikit-learn only, no torch) so metrics can be tested independently of training."""
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, matthews_corrcoef, precision_recall_fscore_support, roc_auc_score)

def summarize(y, pred, P=None, classes=("N", "S", "V", "F", "Q")):
    k = range(len(classes)); pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=k, zero_division=0)
    _, _, wf1, _ = precision_recall_fscore_support(y, pred, labels=k, average="weighted", zero_division=0)
    d = {"accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred), "macro_precision": pr.mean(),
         "macro_recall": rc.mean(), "macro_f1": f1.mean(), "weighted_f1": wf1, "mcc": matthews_corrcoef(y, pred),
         "recall": dict(zip(classes, map(float, rc))), "precision": dict(zip(classes, map(float, pr)))}
    if P is not None:
        try: d["auroc_macro_ovr"] = roc_auc_score(y, P, multi_class="ovr", average="macro", labels=list(k))
        except ValueError: d["auroc_macro_ovr"] = None
    return {a: (float(b) if isinstance(b, (float, np.floating)) else b) for a, b in d.items()}

def calibration(P, y, bins=10):
    """Expected calibration error of the top-class confidence. Softmax scores are NOT calibrated probabilities; this measures how far off."""
    conf, ok = P.max(1), P.argmax(1) == y; edges = np.linspace(.2, 1, bins + 1); rows, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            rows.append({"lo": float(lo), "hi": float(hi), "n": int(m.sum()), "confidence": float(conf[m].mean()), "accuracy": float(ok[m].mean())})
            ece += m.mean() * abs(conf[m].mean() - ok[m].mean())
    return {"ece": float(ece), "bins": rows}

def threshold_sweep(P, y, ths=(.5, .6, .7, .8, .9)):
    conf, pr = P.max(1), P.argmax(1); out = []
    for t in ths:
        flag = (conf < t) | (pr != 0)
        out.append({"threshold": t, "flagged_fraction": float(flag.mean()), "abnormal_caught": float(flag[y != 0].mean()),
                    "normal_flagged": float(flag[y == 0].mean()), "flag_precision": float((y[flag] != 0).mean()) if flag.any() else None})
    return out

def leakage_demo(Ztr, Ytr, Zte, Yte, classes=("N", "S", "V", "F", "Q"), seed=0):
    """Same model (class-balanced logistic regression), two protocols on clean data:
    (a) random 50/50 beat split of all records pooled -> the SAME patients appear in train and test (leaky);
    (b) inter-patient split (train DS1 patients, test DS2 patients). Shows how the leak inflates scores."""
    from sklearn.linear_model import LogisticRegression
    Z, Y = np.vstack([Ztr, Zte]), np.r_[Ytr, Yte]; idx = np.random.default_rng(seed).permutation(len(Y)); h = len(Y) // 2
    a, b = idx[:h], idx[h:]
    leaky = LogisticRegression(max_iter=300, class_weight="balanced").fit(Z[a], Y[a])
    honest = LogisticRegression(max_iter=300, class_weight="balanced").fit(Ztr, Ytr)
    return {"model": "Logistic regression (class-balanced), all features",
            "random_beat_split": summarize(Y[b], leaky.predict(Z[b]), None, classes),
            "inter_patient": summarize(Yte, honest.predict(Zte), None, classes)}

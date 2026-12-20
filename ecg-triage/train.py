"""Train the beat classifier on MIT-BIH (PhysioNet, via wfdb) and export everything the static site needs.
Run:  python train.py        -> writes site/model.json, site/metrics.json, site/demo.json
Split: inter-patient DS1 (train) / DS2 (test) of de Chazal et al. 2004. Paced records 102,104,107,217 excluded.
Classes: AAMI EC57 -> N, S, V, F, Q.  Preprocessing here MUST match site/index.html (ma/detrend/features)."""
import json, os, time, datetime, numpy as np, wfdb, torch, torch.nn as nn, sklearn
from sklearn.linear_model import LogisticRegression
from ecg_metrics import summarize, calibration, threshold_sweep, leakage_demo
from sklearn.metrics import classification_report, confusion_matrix, f1_score, recall_score

CLASSES = ["N", "S", "V", "F", "Q"]
MAP = {**dict.fromkeys("NLRej", "N"), **dict.fromkeys("AaJS", "S"), **dict.fromkeys("VE", "V"), "F": "F", **dict.fromkeys("/fQ", "Q")}
DS1 = [101,106,108,109,112,114,115,116,118,119,122,124,201,203,205,207,208,209,215,220,223,230]
DS2 = [100,103,105,111,113,117,121,123,200,202,210,212,213,214,219,221,222,228,231,232,233,234]
DEMO = [(200, "PVCs, ventricular bigeminy"), (214, "ventricular + fusion beats"), (232, "supraventricular beats"), (100, "mostly normal")]
THRESH = 0.70  # below this max-probability a beat is flagged "needs human review"
OUT = "site"; os.makedirs(OUT, exist_ok=True)

from ecg_core import FS, PRE, POST, ma, detrend, noisy, feats

RAW = {}
def load(r):
    if r not in RAW:
        rec = wfdb.rdrecord(str(r), pn_dir="mitdb"); ann = wfdb.rdann(str(r), "atr", pn_dir="mitdb")
        x = rec.p_signal[:, rec.sig_name.index("MLII")]
        m = [(s, c) for s, c in zip(ann.sample, ann.symbol) if c in MAP]
        RAW[r] = (x, np.array([s for s, _ in m]), np.array([CLASSES.index(MAP[c]) for _, c in m]))
    return RAW[r]

def build(recs, snr=None, seed=0):
    rng = np.random.default_rng(seed); X, Y = [], []
    for r in recs:
        x, pk, lab = load(r)
        if snr: x = noisy(x, snr, rng)
        f, keep = feats(detrend(x), pk); X.append(f); Y.append(lab[keep])
    return np.vstack(X), np.concatenate(Y)

def predict(net, X, mu, sd):
    with torch.no_grad(): return torch.softmax(net(torch.tensor((X - mu) / sd)), 1).numpy()

if __name__ == "__main__":
    t0 = time.time(); torch.manual_seed(0)
    # Training data: clean + noise-augmented copy of every DS1 record (SNR drawn from 6-24 dB)
    Xc, Yc = build(DS1); Xn, Yn = build(DS1, snr=int(np.random.default_rng(1).integers(6, 25)), seed=1)
    Xn2, Yn2 = build(DS1, snr=12, seed=2)
    X = np.vstack([Xc, Xn, Xn2]); Y = np.r_[Yc, Yn, Yn2]
    mu, sd = X.mean(0), X.std(0) + 1e-6
    counts = np.bincount(Y, minlength=5)
    # Imbalance: N is ~90% of beats. (1) class-weighted loss, weight=sqrt(max/count); (2) class-balanced sampling of batches
    # (50% uniform-over-class, 50% natural) so F/S/Q are seen often; (3) macro-F1, not accuracy, as the headline metric.
    cw = torch.tensor(np.sqrt(counts.max() / counts), dtype=torch.float32)
    net = nn.Sequential(nn.Linear(X.shape[1], 64), nn.ReLU(), nn.Dropout(.2), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 5))
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4); lossf = nn.CrossEntropyLoss(weight=cw)
    Xt, Yt = torch.tensor((X - mu) / sd), torch.tensor(Y)
    p_cls = 1.0 / counts[Y]; p_cls /= p_cls.sum(); rng = np.random.default_rng(0)
    EPOCHS, BATCH, hist = 25, 256, []
    for ep in range(EPOCHS):
        net.train(); tot = 0.0
        for _ in range(len(Y) // 256):
            idx = np.r_[rng.choice(len(Y), 128), rng.choice(len(Y), 128, p=p_cls)]
            opt.zero_grad(); loss = lossf(net(Xt[idx]), Yt[idx]); loss.backward(); opt.step(); tot += loss.item()
        hist.append(round(tot / (len(Y) // 256), 5))
    net.eval()

    Xe, Ye = build(DS2); P = predict(net, Xe, mu, sd); pr = P.argmax(1)
    rep = classification_report(Ye, pr, labels=range(5), target_names=CLASSES, output_dict=True, zero_division=0)
    # Baselines on the same features/split: (1) always-N, (2) RR-interval-only logistic regression (no morphology),
    # (3) logistic regression on all features (linear model, class-balanced). Shows what the MLP adds.
    Z = (X - mu) / sd
    lr_rr = LogisticRegression(max_iter=300, class_weight="balanced").fit(Z[:, -4:], Y)
    lr_all = LogisticRegression(max_iter=300, class_weight="balanced").fit(Z, Y)
    BL = [("Always predict Normal", "Majority-class rule; shows why accuracy is misleading", lambda Xq: np.zeros(len(Xq), int)),
          ("Logistic regression, RR intervals only", "4 rhythm features, no waveform shape", lambda Xq: lr_rr.predict(((Xq - mu) / sd)[:, -4:])),
          ("Logistic regression, all features", "Linear model on the same 112 features", lambda Xq: lr_all.predict((Xq - mu) / sd))]
    rob = []; blr = {n: [] for n, _, _ in BL}
    for snr in [None, 24, 18, 12, 6]:
        Xs, Ys = build(DS2, snr=snr, seed=7); ps = predict(net, Xs, mu, sd).argmax(1)
        rob.append({"snr_db": snr, "macro_f1": f1_score(Ys, ps, average="macro", labels=range(5), zero_division=0),
                    "recall": {c: float(v) for c, v in zip(CLASSES, recall_score(Ys, ps, labels=range(5), average=None, zero_division=0))}})
        for n, _, fn in BL: blr[n].append({"snr_db": snr, "macro_f1": float(f1_score(Ys, fn(Xs), average="macro", labels=range(5), zero_division=0))})
    conf = P.max(1); mine = summarize(Ye, pr, P, CLASSES)
    metrics = {"classes": CLASSES, "split": "inter-patient: train DS1, test DS2", "threshold": THRESH,
               "train_counts": dict(zip(CLASSES, map(int, counts))), "test_counts": dict(zip(CLASSES, map(int, np.bincount(Ye, minlength=5)))),
               "report": {c: {k: rep[c][k] for k in ("precision", "recall", "f1-score", "support")} for c in CLASSES},
               "macro_f1": rep["macro avg"]["f1-score"], "accuracy": rep["accuracy"],
               "confusion": confusion_matrix(Ye, pr, labels=range(5)).tolist(),
               "flagged_fraction": float(((conf < THRESH) | (pr != 0)).mean()),
               "abnormal_caught_by_flag": float((((conf < THRESH) | (pr != 0))[Ye != 0]).mean()),
               "robustness": rob, "summary": mine, "calibration": calibration(P, Ye), "threshold_sweep": threshold_sweep(P, Ye),
               "baselines": [{"name": n, "description": d, "summary": summarize(Ye, fn(Xe), None, CLASSES), "robustness": blr[n]} for n, d, fn in BL],
               "params": {"model": "MLP 112-64-32-5, ReLU, dropout 0.2 after layer 1", "trainable_parameters": int(sum(p.numel() for p in net.parameters())),
                          "optimizer": "Adam", "learning_rate": 1e-3, "weight_decay": 1e-4, "epochs": EPOCHS, "batch_size": BATCH,
                          "steps_per_epoch": len(Y) // 256, "loss": "cross-entropy, class weights = sqrt(max_count / count)",
                          "batch_sampling": "50% natural + 50% class-balanced", "seed": 0, "input_features": int(X.shape[1]),
                          "beat_window": f"{PRE} samples before + {POST} after R peak at {FS} Hz (0.25 s / 0.35 s), every 2nd sample",
                          "rr_features": "previous RR, next RR, previous/local-mean, next/local-mean",
                          "preprocessing": "baseline removal: cascaded moving averages 0.2 s then 0.6 s; per-beat median/peak scaling",
                          "noise_augmentation": "DS1 trained on clean + two noisy copies (random SNR 6-24 dB, 12 dB); wander + muscle artefact",
                          "review_threshold": THRESH, "classes": "AAMI EC57 N,S,V,F,Q", "lead": "MLII"},
               "data": {"source": "MIT-BIH Arrhythmia Database (PhysioNet) via wfdb", "train_records": DS1, "test_records": DS2,
                        "excluded_records": [102, 104, 107, 217], "train_beats_incl_augmentation": int(len(Y)), "test_beats": int(len(Ye)),
                        "mapping": "N: N,L,R,e,j; S: A,a,J,S; V: V,E; F: F; Q: /,f,Q"},
               "training_loss": hist,
               "leakage_demo": leakage_demo((Xc - mu) / sd, Yc, (Xe - mu) / sd, Ye, CLASSES),
               "run": {"trained_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "seconds": round(time.time() - t0),
                       "torch": torch.__version__, "sklearn": sklearn.__version__, "numpy": np.__version__, "wfdb": wfdb.__version__}}
    json.dump(metrics, open(f"{OUT}/metrics.json", "w"), indent=1)
    W = [(m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy()) for m in net if isinstance(m, nn.Linear)]
    W[0] = (W[0][0] / sd[None, :], W[0][1] - (W[0][0] / sd[None, :]) @ mu)  # fold standardisation into layer 1
    json.dump({"classes": CLASSES, "threshold": THRESH, "layers": [{"W": np.round(w, 5).tolist(), "b": np.round(b, 5).tolist()} for w, b in W]},
              open(f"{OUT}/model.json", "w"))
    demos = []
    for r, note in DEMO:
        x, pk, lab = load(r); a, b = 30 * FS, 60 * FS; m = (pk >= a) & (pk < b)
        demos.append({"name": f"MIT-BIH {r}", "note": note, "fs": FS, "signal": np.round(x[a:b], 3).tolist(),
                      "truth": [{"i": int(p - a), "c": CLASSES[l]} for p, l in zip(pk[m], lab[m])]})
    json.dump(demos, open(f"{OUT}/demo.json", "w"))
    print(json.dumps({"summary": metrics["summary"], "baselines": [{b["name"]: b["summary"]["macro_f1"]} for b in metrics["baselines"]]}, indent=1))

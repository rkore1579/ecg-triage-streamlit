"""Signal processing + inference (numpy only). Shared by train.py and streamlit_app.py; mirrors site/dsp.js."""
import numpy as np
FS, PRE, POST = 360, 90, 126

def ma(x, w):  # centred moving average, edge-replicated
    p = np.pad(x, (w // 2, w - 1 - w // 2), mode="edge"); c = np.cumsum(np.insert(p, 0, 0))
    return (c[w:] - c[:-w]) / w
def detrend(x): return x - ma(ma(x, 72), 216)  # baseline-wander removal

def noisy(x, snr, rng):  # half baseline wander, half muscle-like artefact
    n = np.var(x) / 10 ** (snr / 10); t = np.arange(len(x)) / FS
    bw = sum(np.sin(2 * np.pi * rng.uniform(.1, .5) * t + rng.uniform(0, 6.28)) for _ in range(3)); bw *= np.sqrt(n / 2 / np.var(bw))
    em = np.r_[0, np.diff(rng.standard_normal(len(x)))]; em *= np.sqrt(n / 2 / np.var(em))
    return x + bw + em

def resample(x, fs):
    x = np.asarray(x, float)
    return x if fs == FS else np.interp(np.arange(int((len(x) - 1) * FS / fs) + 1) * fs / FS, np.arange(len(x)), x)

def detect(y):  # derivative-energy QRS detector, adaptive threshold per 4 s block
    n = len(y); g = np.zeros(n); g[1:] = np.diff(y) ** 2; G = ma(g, 54); thr = np.zeros(n); B = FS * 4
    for b in range(0, n, B):
        e = min(n, b + B); mx = G[b:e].max(); i = np.arange(max(1, b), e - 1)
        pk = np.sort(G[i][(G[i] > G[i - 1]) & (G[i] >= G[i + 1]) & (G[i] > .1 * mx)])
        thr[b:e] = .4 * (pk[len(pk) // 2] if len(pk) else mx)
    i = np.arange(1, n - 1); cand = i[(G[i] > G[i - 1]) & (G[i] >= G[i + 1]) & (G[i] > thr[i])]; out = []
    for c in cand:
        a, b = max(0, c - 40), min(n - 1, c + 40); bi = a + int(np.argmax(np.abs(y[a:b + 1])))
        if out and bi - out[-1] < 72:
            if abs(y[bi]) > abs(y[out[-1]]): out[-1] = bi
        else: out.append(bi)
    return np.array(out, int)

def feats(y, pk):
    X, keep = [], []
    for i, p in enumerate(pk):
        if p - PRE < 0 or p + POST > len(y): continue
        w = y[p - PRE:p + POST]; w = w - np.median(w); w = w / (np.abs(w).max() + 1e-6)
        pre = (p - pk[i - 1]) / FS if i > 0 else .8
        post = (pk[i + 1] - p) / FS if i < len(pk) - 1 else .8
        seg = pk[max(0, i - 5):i + 6]; loc = np.diff(seg).mean() / FS if len(seg) > 1 else .8
        X.append(np.r_[w[::2], min(pre, 2), min(post, 2), min(pre / loc, 3), min(post / loc, 3)]); keep.append(i)
    return np.array(X, np.float32), keep

def forward(model, X):
    a = np.atleast_2d(X)
    for k, L in enumerate(model["layers"]):
        a = a @ np.array(L["W"]).T + np.array(L["b"])
        if k < len(model["layers"]) - 1: a = np.maximum(a, 0)
    e = np.exp(a - a.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)

def analyze(model, x, fs, thr=None, snr=None, seed=7):
    """Returns (raw_360hz, cleaned, beats list-of-dicts). A beat needs review if predicted non-N or confidence < thr."""
    thr = model["threshold"] if thr is None else thr; cl = model["classes"]
    raw = resample(x, fs)
    if snr: raw = noisy(raw, snr, np.random.default_rng(seed))
    y = detrend(raw); pk = detect(y); X, keep = feats(y, pk)
    P = forward(model, X) if len(X) else np.zeros((0, len(cl))); beats = []
    for p, k in zip(P, keep):
        c = int(p.argmax()); beats.append({"sample": int(pk[k]), "time_s": round(pk[k] / FS, 3), "class": cl[c],
            "confidence": float(p[c]), "needs_review": bool(c != 0 or p[c] < thr), **{f"p_{n}": float(v) for n, v in zip(cl, p)}})
    return raw, y, beats

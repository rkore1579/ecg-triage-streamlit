"""ECG beat triage: Streamlit research demo. NOT a diagnostic tool."""
import json, os, re, tempfile
from pathlib import Path
import numpy as np, pandas as pd, plotly.graph_objects as go, requests, streamlit as st
import ecg_core as core

SITE = Path(os.environ.get("ECG_SITE_DIR", Path(__file__).parent / "site"))
COL = {"N": "#2a8f6a", "S": "#c27c00", "V": "#d0342c", "F": "#7a4fd0", "Q": "#5a6b78"}
NAME = {"N": "Normal", "S": "Supraventricular", "V": "Ventricular", "F": "Fusion", "Q": "Other"}
st.set_page_config(page_title="ECG Beat Triage", page_icon="🫀", layout="wide")

st.warning("**Research demo only.** This is not a diagnostic tool or medical device and must not be used for medical decisions. "
           "It highlights beats a human should look at; it does not say what is wrong with a heart.")
st.title("ECG beat triage")
st.caption("Finds each heartbeat, labels it normal / supraventricular / ventricular / fusion / other, and flags beats for human review. Trained on MIT-BIH.")

@st.cache_resource
def _read(path, mtime):  # keyed on mtime, so a changed file is re-read and a missing file is never cached
    return json.loads(Path(path).read_text())
def load(name):
    p = SITE / name
    return _read(str(p), p.stat().st_mtime) if p.exists() else None
model, demos, metrics = load("model.json"), load("demo.json"), load("metrics.json")
if model is None:
    st.error("`site/model.json` not found. Train once (GitHub Actions → **Train model**, or `python train.py`), commit `site/*.json`, and redeploy.")
    st.code(f"Looking in: {SITE.resolve()}\nFolder exists: {SITE.exists()}\nContents: {sorted(p.name for p in SITE.iterdir()) if SITE.exists() else 'n/a'}\nApp folder contents: {sorted(p.name for p in Path(__file__).parent.iterdir())}")
    st.stop()

with st.sidebar:
    st.header("Input")
    src = st.radio("Source", ["Demo record", "Upload CSV", "Upload WFDB (.hea + .dat)"])
    fs, truth, x, label = core.FS, None, None, ""
    if src == "Demo record" and demos:
        d = demos[st.selectbox("Record", range(len(demos)), format_func=lambda i: f"{demos[i]['name']}: {demos[i]['note']}")]
        x, truth, label = np.array(d["signal"], float), d["truth"], d["name"]
    elif src == "Upload CSV":
        fs = st.number_input("Sampling rate (Hz)", 50, 2000, 360)
        f = st.file_uploader("CSV (one signal column, or time,signal)", type=["csv", "txt"])
        if f:
            df = pd.read_csv(f, sep=None, engine="python")
            if not pd.to_numeric(df.columns[0], errors="coerce") == pd.to_numeric(df.columns[0], errors="coerce"):  # header present
                hit = [c for c in df.columns if re.search(r"mlii|ecg|lead|v5|v1|signal", str(c), re.I)]
                col = hit[0] if hit else df.columns[1 if df.shape[1] > 1 else 0]
            else:  # no header: first row was data
                f.seek(0); df = pd.read_csv(f, sep=None, engine="python", header=None); col = 1 if df.shape[1] > 1 else 0
            x, label = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(float), f.name
    else:
        fl = st.file_uploader("Select .hea and .dat together", type=["hea", "dat"], accept_multiple_files=True)
        hea = next((f for f in fl if f.name.endswith(".hea")), None); dat = next((f for f in fl if f.name.endswith(".dat")), None)
        if hea and dat:
            import wfdb
            with tempfile.TemporaryDirectory() as t:
                base = Path(hea.name).stem; (Path(t) / hea.name).write_bytes(hea.getvalue()); (Path(t) / dat.name).write_bytes(dat.getvalue())
                rec = wfdb.rdrecord(str(Path(t) / base))
            ch = next((i for i, n in enumerate(rec.sig_name) if "MLII" in n.upper() or n.upper() == "II"), 0)
            x, fs, label = rec.p_signal[:, ch], int(rec.fs), base
    st.header("Settings")
    thr = st.slider("Review threshold (confidence below this → flag)", .5, .95, float(model["threshold"]), .05)
    snr = st.selectbox("Add test noise (baseline wander + muscle artefact)", [None, 24, 18, 12, 6], format_func=lambda v: "None" if v is None else f"{v} dB SNR")
    with st.expander("Optional: local LLM summary (Ollama)"):
        st.caption("Only works where Ollama is reachable (your own machine), not on Streamlit Cloud. Only beat counts are sent, never the waveform.")
        use_llm = st.checkbox("Enable"); host = st.text_input("Ollama URL", "http://localhost:11434"); mname = st.text_input("Model", "llama3.2")

tab1, tab2, tab3 = st.tabs(["Analysis", "Model performance", "About"])
with tab1:
    if x is None or len(x) < 3 * fs:
        st.info("Pick a demo record or upload at least 3 seconds of ECG.")
    else:
        raw, y, beats = core.analyze(model, x, fs, thr, snr)
        B = pd.DataFrame(beats)
        if B.empty: st.warning("No beats detected."); st.stop()
        if truth and fs == core.FS:
            ts = np.array([t["i"] for t in truth]); tc = [t["c"] for t in truth]
            B["annotation"] = [tc[int(np.abs(ts - s).argmin())] if np.abs(ts - s).min() <= 36 else "" for s in B["sample"]]
        n_rev = int(B.needs_review.sum()); dur = len(raw) / core.FS
        c = st.columns(2 + 5)
        c[0].metric("Beats", len(B)); c[1].metric("Need review", n_rev)
        for k, cl in enumerate("NSVFQ"): c[2 + k].metric(NAME[cl], int((B["class"] == cl).sum()))
        t = np.arange(len(y)) / core.FS; step = max(1, len(y) // 40000)
        fig = go.Figure()
        for r in B[B.needs_review | (B["class"] != "N")].head(800).itertuples():
            fig.add_vrect(x0=r.time_s - .25, x1=r.time_s + .35, fillcolor=COL[r._3], opacity=.18, line_width=2 if r.needs_review else 0, line_dash="dash", line_color="#c98a00", layer="below")
        fig.add_scatter(x=t[::step], y=(raw - np.median(raw))[::step], line=dict(color="#c4cdd1", width=1), name="raw input", hoverinfo="skip")
        fig.add_scatter(x=t[::step], y=y[::step], line=dict(color="#1a1a1f", width=1.4), name="baseline-corrected", hoverinfo="skip")
        fig.add_scatter(x=B.time_s, y=y[B["sample"].to_numpy()], mode="markers+text", text=B["class"], textposition="top center",
                        marker=dict(color=[COL[k] for k in B["class"]], size=9, line=dict(color="white", width=1)), name="beats",
                        customdata=np.c_[B["class"], (B.confidence * 100).round(0), B.needs_review], hovertemplate="%{x:.2f}s  %{customdata[0]}  %{customdata[1]}% conf. review=%{customdata[2]}<extra></extra>")
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="#fffafa", legend=dict(orientation="h", y=1.08),
                          xaxis=dict(title="seconds", range=[0, min(10, dur)], rangeslider=dict(visible=True), gridcolor="#f3c6c6", dtick=.2, minor=dict(dtick=.04, showgrid=True, gridcolor="#f9e0e0")),
                          yaxis=dict(showticklabels=False, gridcolor="#f3c6c6"))
        st.plotly_chart(fig, width="stretch")
        st.caption("Shaded = non-normal or low confidence. Dashed outline = **needs human review**. Drag the slider under the plot to scroll; box-zoom to inspect a beat.")
        left, right = st.columns([3, 2])
        view = B[["time_s", "class", "confidence", "needs_review"] + (["annotation"] if "annotation" in B else [])]
        left.dataframe(view.style.format({"confidence": "{:.0%}"}).apply(lambda r: ["background-color:#fff1d6;color:#1b1200" if r.needs_review else ""] * len(r), axis=1), height=300, width="stretch")
        flagged = B[B.needs_review]
        if len(flagged):
            i = right.selectbox("Inspect flagged beat", flagged.index, format_func=lambda i: f"{B.time_s[i]:.2f}s  {B['class'][i]}  {B.confidence[i]:.0%}")
            right.bar_chart(pd.Series({NAME[k]: B.loc[i, f"p_{k}"] for k in "NSVFQ"}))
        if use_llm:
            if st.button("Generate plain-language summary"):
                prompt = (f"You summarise the output of a research ECG beat-triage tool for a reader. Recording {dur:.0f}s, {len(B)} beats, {n_rev} flagged for human review. "
                          f"Predicted class counts: {B['class'].value_counts().to_dict()} (N normal, S supraventricular, V ventricular, F fusion, Q other). "
                          f"First flagged beat times (s): {flagged.time_s.head(15).tolist()}. Write 3-4 plain sentences. Do NOT diagnose or give medical advice; say a clinician must review flagged beats and that this is a research demo.")
                try:
                    r = requests.post(f"{host}/api/generate", json={"model": mname, "prompt": prompt, "stream": False}, timeout=90); r.raise_for_status()
                    st.info(r.json()["response"])
                except Exception as e: st.error(f"Ollama not reachable: {e}")
with tab2:
    if not metrics: st.info("No metrics.json yet. Run the training workflow.")
    else:
        st.write(f"Inter-patient split (train DS1 / test DS2). Macro-F1 **{metrics['macro_f1']:.1%}**, accuracy {metrics['accuracy']:.1%}. "
                 f"The review flag catches **{metrics['abnormal_caught_by_flag']:.1%}** of truly abnormal beats while flagging {metrics['flagged_fraction']:.1%} of all beats.")
        cls = metrics["classes"]
        st.subheader("Per-class precision / recall")
        st.dataframe(pd.DataFrame(metrics["report"]).T.rename(columns={"f1-score": "f1"}).style.format({"precision": "{:.1%}", "recall": "{:.1%}", "f1": "{:.1%}", "support": "{:.0f}"}), width="stretch")
        st.subheader("Confusion matrix (rows true, columns predicted)")
        cm = np.array(metrics["confusion"]); st.plotly_chart(go.Figure(go.Heatmap(z=cm / np.maximum(cm.sum(1, keepdims=True), 1), x=cls, y=cls, text=cm, texttemplate="%{text}", colorscale="Teal", zmin=0, zmax=1, showscale=False)).update_layout(height=380, yaxis=dict(autorange="reversed")), width="stretch")
        st.subheader("Robustness to baseline wander + muscle artefact")
        st.dataframe(pd.DataFrame([{"SNR": "clean" if r["snr_db"] is None else f"{r['snr_db']} dB", "macro-F1": r["macro_f1"], **{f"{k} recall": v for k, v in r["recall"].items()}} for r in metrics["robustness"]]).set_index("SNR").style.format("{:.1%}"), width="stretch")
        st.caption(f"Class imbalance — training beats: {metrics['train_counts']}. Handled with sqrt-inverse-frequency loss weights and class-balanced batches; macro-F1 is the headline metric. Evaluation uses annotated beat positions to isolate the classifier.")
with tab3:
    st.markdown("""**Pipeline:** baseline removal → derivative-energy QRS detector → beat window + RR features → small MLP (numpy inference).
**Review flag:** predicted non-normal *or* confidence below the threshold.
**Limitations:** single lead, one database, softmax confidence is not calibrated, rare classes (S, F) are weakest, the detector is simple and can miss beats in heavy noise.
Data: Moody & Mark, MIT-BIH Arrhythmia Database, PhysioNet. **Not a medical device.**""")

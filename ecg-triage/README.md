# ECG Beat Triage (research demo)

**Live demo:** https://ecg-triage-app-kvmzhs8bc8bzavcq8naoct.streamlit.app/

> **Not a medical device. Not for diagnosis or treatment decisions.** It ranks beats for a human to look at; it never replaces a clinician.

Detects heartbeats in an ECG segment, classifies each into AAMI classes (N normal, S supraventricular, V ventricular, F fusion, Q other), highlights abnormal stretches on the waveform, and shows a confidence plus a **needs human review** flag (non-N prediction *or* confidence < 0.70). Inference runs entirely in the browser, so nothing is uploaded.

## Deploy (GitHub Pages)
1. Push this repo to GitHub (`main`).
2. Settings → Pages → Source: **GitHub Actions**.
3. The workflow downloads MIT-BIH from PhysioNet, trains, writes `site/model.json`, `metrics.json`, `demo.json`, and publishes `site/`. The live URL appears in the workflow run.

Local: `pip install -r requirements.txt && python train.py && python -m http.server -d site`.

## Method
- **Data:** MIT-BIH Arrhythmia DB (`wfdb`, lead MLII, 360 Hz). Paced records 102/104/107/217 excluded.
- **Split:** inter-patient (DS1 train / DS2 test, de Chazal 2004). No patient appears in both, so scores are not inflated by beat-level leakage.
- **Pipeline:** baseline removal (cascaded 0.2 s/0.6 s moving averages) → derivative-energy QRS detector → 0.25 s pre / 0.35 s post window + RR features (previous, next, relative to local mean) → 112→64→32→5 MLP.
- **Class imbalance:** N is ~90% of beats. Handled with sqrt-inverse-frequency loss weights and half-class-balanced batches; macro-F1 and per-class precision/recall are reported instead of accuracy.
- **Noise robustness:** training includes copies corrupted with baseline wander and muscle artefact (SNR 12 dB and random 6–24 dB). `metrics.json` reports macro-F1 and per-class recall on DS2 at clean/24/18/12/6 dB. The page also lets you inject the same noise into any loaded signal.
- **Review flag:** `needs_review = predicted ≠ N or max softmax < 0.70`. The metrics file reports what fraction of true abnormal beats this catches and how much of the recording gets flagged.

## Limitations
- Robustness and per-class tables use annotated R-peak positions (isolates the classifier); the in-browser detector is simpler (not evaluated separately here) and can miss/add beats on very noisy data.
- Single lead, one database, 47 patients. Confidence is a softmax score, not a calibrated probability. S and F are rare and weakest.
- CSV: one column of samples (or `time,signal`); set the sampling rate. WFDB: select `.hea` and `.dat` together (formats 212 and 16).

## Run as a Node.js app (no dependencies)
```bash
git clone <your-repo-url> && cd ecg-triage
# one-time: get the trained model (either run the "Train model" workflow in the Actions tab and pull, or train locally)
npm run train          # needs Python; downloads MIT-BIH, writes site/model.json, metrics.json, demo.json
npm start              # http://localhost:3000
npm test               # signal-processing tests
```
- **GitHub Codespaces:** Code → Codespaces → Create. The devcontainer runs `npm start` and opens port 3000.
- **API:** `POST /api/analyze` with `{"signal":[...],"fs":250,"threshold":0.7}` returns beats, classes, confidences and `needs_review`. `GET /api/health` reports whether a model is loaded.
- **CLI:** `node cli.js recording.csv --fs 250 [--json]`.
- `site/dsp.js` is shared by the browser, server and CLI, and must stay in sync with `train.py` preprocessing.
- **Workflows:** `CI` runs tests; `Train model` (manual) trains and commits the model files; `Train and deploy demo` publishes GitHub Pages.

## Streamlit app (free deploy on Streamlit Community Cloud)
1. Run the **Train model** workflow (Actions tab) so `site/model.json`, `metrics.json`, `demo.json` are committed. `git pull` afterwards.
2. https://share.streamlit.io → New app → pick this repo, branch `main`, main file `streamlit_app.py` → Deploy. It installs `requirements.txt` automatically (training deps live in `requirements-train.txt`).
3. Local: `pip install -r requirements.txt && streamlit run streamlit_app.py`.
4. Optional Ollama summaries work only when Ollama is reachable (local run), not on Streamlit Cloud.

## Metrics reported (`site/metrics.json`, shown in the app's "Model performance" tab)
Macro/weighted F1, balanced accuracy, MCC, macro AUROC, per-class precision/recall, confusion matrix, noise robustness (clean/24/18/12/6 dB), calibration (ECE + reliability curve), review-threshold trade-off, **three baselines** (always-Normal; logistic regression on RR intervals only; logistic regression on all features), full hyperparameters, data splits/record lists, training-loss curve, and run info (library versions, seconds, timestamp).

## Evaluation protocol (avoiding the leakage trap)
Beats from one patient look alike, so a random beat-level split puts the same patient in train and test and gives fake near-perfect accuracy. This project uses the **inter-patient DS1/DS2 split** (22 train patients, 22 different test patients) and reports **minority-class recall and precision (V, S)** as headline metrics rather than overall accuracy. The app's "Model performance" tab includes a **leakage demo** (same model, random vs inter-patient split) so the inflation is visible. Also reported: per-class precision/recall, confusion matrix, class-imbalance handling (sqrt-inverse-frequency loss weights + class-balanced batches), calibration (ECE + reliability curve), and robustness to baseline wander and muscle artefact.

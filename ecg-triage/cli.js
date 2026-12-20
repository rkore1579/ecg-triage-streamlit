#!/usr/bin/env node
// Usage: node cli.js recording.csv [--fs 250] [--threshold 0.7] [--json]
const fs = require("fs"), path = require("path"), dsp = require("./site/dsp.js");
const a = process.argv.slice(2), file = a.find(x => !x.startsWith("--") && isNaN(+x));
const opt = (n, d) => { const i = a.indexOf("--" + n); return i >= 0 ? +a[i + 1] : d; };
if (!file) { console.error("Usage: node cli.js file.csv [--fs 360] [--threshold 0.7] [--json]"); process.exit(1); }
const model = JSON.parse(fs.readFileSync(path.join(__dirname, "site/model.json"), "utf8"));
const rows = fs.readFileSync(file, "utf8").split(/\r?\n/).map(l => l.trim()).filter(Boolean).map(l => l.split(/[,;\t]/));
let col = rows[0].length > 1 ? 1 : 0;
if (rows[0].some(v => isNaN(parseFloat(v)))) { const k = rows[0].findIndex(h => /mlii|ecg|lead|v5|v1|signal/i.test(h)); if (k >= 0) col = k; rows.shift(); }
const x = rows.map(r => parseFloat(r[col])).filter(v => !isNaN(v));
const out = dsp.analyze(model, x, opt("fs", 360), a.includes("--threshold") ? opt("threshold") : undefined);
if (a.includes("--json")) return console.log(JSON.stringify(out, null, 1));
console.log(out.disclaimer, `\n${out.beats_found} beats in ${out.duration_s}s, ${out.needs_review} need human review (threshold ${out.threshold})`);
for (const b of out.beats.filter(b => b.needs_review)) console.log(`${b.time.toFixed(2).padStart(7)} s  ${b.class}  ${(b.confidence * 100).toFixed(0)}%`);

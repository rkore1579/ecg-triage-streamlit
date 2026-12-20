const test = require("node:test"), assert = require("node:assert");
const dsp = require("../site/dsp.js");
// Synthetic ECG: gaussian QRS every 0.8 s + strong baseline wander
const FS = 360, N = FS * 20, x = new Array(N).fill(0).map((_, i) => 0.6 * Math.sin(2 * Math.PI * 0.2 * i / FS));
for (let b = FS; b < N - FS; b += Math.round(0.8 * FS)) for (let k = -10; k <= 10; k++) x[b + k] += Math.exp(-(k * k) / 8);
test("detrend removes baseline wander", () => {
  const y = dsp.detrend(Float64Array.from(x)), rest = y.slice(2 * FS, 2 * FS + 100);
  assert.ok(Math.abs(rest.reduce((a, b) => a + b, 0) / rest.length) < 0.2);
});
test("detector finds ~1 beat per 0.8 s", () => {
  const pk = dsp.detect(dsp.detrend(Float64Array.from(x))), expected = Math.floor((20 - 2) / 0.8);
  assert.ok(Math.abs(pk.length - expected) <= 2, `found ${pk.length}, expected ~${expected}`);
});
test("analyze returns normalised probabilities and review flags", () => {
  const rnd = () => Math.random() - 0.5, W = Array.from({ length: 5 }, () => Array.from({ length: 112 }, rnd));
  const model = { classes: ["N", "S", "V", "F", "Q"], threshold: 0.7, layers: [{ W, b: [0, 0, 0, 0, 0] }] };
  const r = dsp.analyze(model, x, FS);
  assert.ok(r.beats_found > 10 && r.disclaimer);
  for (const b of r.beats) assert.ok(Math.abs(Object.values(b.probabilities).reduce((a, c) => a + c, 0) - 1) < 0.01);
});
test("resample changes length to 360 Hz", () => assert.strictEqual(dsp.resample(new Array(500).fill(1), 250).length, 719));

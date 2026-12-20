// Zero-dependency server: static site + JSON API.  npm start  ->  http://localhost:3000
const http = require("http"), fs = require("fs"), path = require("path");
const dsp = require("./site/dsp.js");
const ROOT = path.join(__dirname, "site"), PORT = process.env.PORT || 3000, MAX = 20e6;
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".json": "application/json", ".css": "text/css" };
let model = null;
try { model = JSON.parse(fs.readFileSync(path.join(ROOT, "model.json"), "utf8")); }
catch { console.warn("site/model.json missing: run `npm run train` (or the 'Train model' GitHub workflow). The API will return 503."); }
const send = (res, code, obj) => { res.writeHead(code, { "Content-Type": "application/json" }); res.end(JSON.stringify(obj)); };

http.createServer((req, res) => {
  const url = new URL(req.url, "http://x");
  if (url.pathname === "/api/health") return send(res, 200, { ok: true, model_loaded: !!model });
  if (url.pathname === "/api/analyze" && req.method === "POST") {
    if (!model) return send(res, 503, { error: "Model not trained yet. Run `npm run train`." });
    let size = 0; const chunks = [];
    req.on("data", c => { size += c.length; if (size > MAX) { send(res, 413, { error: "Payload too large" }); req.destroy(); } else chunks.push(c); });
    req.on("end", () => {
      try {
        const { signal, fs: rate = 360, threshold } = JSON.parse(Buffer.concat(chunks));
        if (!Array.isArray(signal) || signal.length < 3 * rate || !(rate >= 50 && rate <= 2000)) return send(res, 400, { error: "Send {signal:number[] (>=3 s), fs:50-2000, threshold?:0-1}" });
        send(res, 200, dsp.analyze(model, signal.map(Number), rate, threshold));
      } catch (e) { send(res, 400, { error: "Invalid JSON: " + e.message }); }
    });
    return;
  }
  let p = path.normalize(decodeURIComponent(url.pathname)).replace(/^(\.\.[/\\])+/, "");
  if (p === "/" || p === path.sep) p = "/index.html";
  const file = path.join(ROOT, p);
  if (!file.startsWith(ROOT)) return send(res, 403, { error: "Forbidden" });
  fs.readFile(file, (err, buf) => err ? send(res, 404, { error: "Not found" }) : (res.writeHead(200, { "Content-Type": TYPES[path.extname(file)] || "application/octet-stream" }), res.end(buf)));
}).listen(PORT, () => console.log(`ECG triage demo on http://localhost:${PORT}  (research demo, not a diagnostic tool)`));

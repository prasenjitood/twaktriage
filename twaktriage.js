/* TwakTriage core: preprocessing, metadata encoding, model, triage.
   Everything runs inside the browser; no image or answer leaves the device. */
(function () {
  "use strict";
  const ORT_VERSION = "1.20.1";
  const ORT_BASE = "https://cdn.jsdelivr.net/npm/onnxruntime-web@" + ORT_VERSION + "/dist/";
  const TT = {};
  let cfg = null, session = null, ortLoading = null;
  const MOCK = new URLSearchParams(location.search).get("mock") === "1";
  TT.isMock = MOCK;

  TT.scriptVersion = "1.2 (area resize)";
  TT.loadConfig = async function (base) {
    base = base || "model/";
    const r = await fetch(base + "config.json", { cache: "no-cache" });
    if (!r.ok) throw new Error("config.json not found (" + r.status + ")");
    cfg = await r.json();
    cfg._base = base;
    return cfg;
  };
  TT.config = function () { return cfg; };

  function loadScript(src) {
    return new Promise((res, rej) => {
      const s = document.createElement("script");
      s.src = src; s.async = true; s.crossOrigin = "anonymous";
      s.onload = res; s.onerror = () => rej(new Error("Could not load " + src));
      document.head.appendChild(s);
    });
  }

  TT.loadModel = async function (onStatus) {
    if (MOCK || session) return;
    if (!ortLoading) ortLoading = loadScript(ORT_BASE + "ort.min.js");
    if (onStatus) onStatus("runtime");
    await ortLoading;
    ort.env.wasm.wasmPaths = ORT_BASE;
    ort.env.wasm.numThreads = 1;
    if (onStatus) onStatus("model");
    session = await ort.InferenceSession.create(cfg._base + "twaktriage.onnx", { executionProviders: ["wasm"] });
  };

  /* OpenCV INTER_AREA weights for one axis (same as cv::resize area tables): list of [srcIndex, weight] per output pixel. */
  function areaTab(ssize, dsize) {
    const scale = ssize / dsize, tab = [];
    for (let dx = 0; dx < dsize; dx++) {
      const fsx1 = dx * scale, fsx2 = fsx1 + scale, cellW = Math.min(scale, ssize - fsx1);
      let sx1 = Math.ceil(fsx1), sx2 = Math.floor(fsx2);
      sx2 = Math.min(sx2, ssize - 1); sx1 = Math.min(sx1, sx2);
      const row = [];
      if (sx1 - fsx1 > 1e-3) row.push([sx1 - 1, (sx1 - fsx1) / cellW]);
      for (let sx = sx1; sx < sx2; sx++) row.push([sx, 1 / cellW]);
      if (fsx2 - sx2 > 1e-3) row.push([sx2, Math.min(Math.min(fsx2 - sx2, 1), cellW) / cellW]);
      tab.push(row);
    }
    return tab;
  }

  /* Area-average resize of RGBA pixels (n x n) to S x S, rounded to 0..255 like OpenCV. Returns Uint8ClampedArray RGBA. */
  function resizeArea(src, n, S) {
    const tab = areaTab(n, S), tmp = new Float32Array(n * S * 3), out = new Uint8ClampedArray(S * S * 4);
    for (let y = 0; y < n; y++) {                     // horizontal pass
      const ro = y * n * 4, to = y * S * 3;
      for (let dx = 0; dx < S; dx++) {
        let r = 0, g = 0, b = 0;
        for (const [sx, w] of tab[dx]) { const p = ro + sx * 4; r += src[p] * w; g += src[p + 1] * w; b += src[p + 2] * w; }
        const q = to + dx * 3; tmp[q] = r; tmp[q + 1] = g; tmp[q + 2] = b;
      }
    }
    for (let dy = 0; dy < S; dy++) {                  // vertical pass
      for (let dx = 0; dx < S; dx++) {
        let r = 0, g = 0, b = 0;
        for (const [sy, w] of tab[dy]) { const q = (sy * S + dx) * 3; r += tmp[q] * w; g += tmp[q + 1] * w; b += tmp[q + 2] * w; }
        const o = (dy * S + dx) * 4;
        out[o] = Math.round(r); out[o + 1] = Math.round(g); out[o + 2] = Math.round(b); out[o + 3] = 255;
      }
    }
    return out;
  }

  /* Centre square crop -> size x size (OpenCV INTER_AREA, done in JavaScript so every browser gives the same pixels)
     -> Float32 CHW in [0,1]; also returns the horizontally flipped copy. */
  TT.imageToTensor = function (img) {
    const S = cfg.input_size, MAXN = 3072;
    const w = img.naturalWidth || img.width, h = img.naturalHeight || img.height;
    const s = Math.min(w, h), sx = Math.floor((w - s) / 2), sy = Math.floor((h - s) / 2);
    const n = Math.min(s, MAXN);                     // very large photos: first shrink to 3072 px (keeps memory low on phones)
    const big = document.createElement("canvas"); big.width = n; big.height = n;
    const bg = big.getContext("2d", { willReadFrequently: true });
    bg.imageSmoothingEnabled = true; bg.imageSmoothingQuality = "high";
    bg.drawImage(img, sx, sy, s, s, 0, 0, n, n);     // n === s for normal photos: an exact 1:1 copy, no browser resampling
    const d = resizeArea(bg.getImageData(0, 0, n, n).data, n, S);
    big.width = 1; big.height = 1;                   // free memory
    const c = document.createElement("canvas"); c.width = S; c.height = S;
    c.getContext("2d").putImageData(new ImageData(d, S, S), 0, 0);
    const m = S * S, x = new Float32Array(3 * m), xf = new Float32Array(3 * m);
    for (let yy = 0; yy < S; yy++) {
      for (let xx = 0; xx < S; xx++) {
        const i = yy * S + xx, j = yy * S + (S - 1 - xx), p = 4 * i;
        for (let ch = 0; ch < 3; ch++) {
          const v = d[p + ch] / 255;
          x[ch * m + i] = v;
          xf[ch * m + j] = v;
        }
      }
    }
    return { x: x, xf: xf, canvas: c };
  };

  /* answers: {age: number|null, region: "FACE"|null, symptoms: {itch: 1|0|null, ...}} */
  TT.encodeMeta = function (answers) {
    const m = cfg.meta, v = [];
    const age = (answers.age === null || answers.age === undefined || answers.age === "" || isNaN(Number(answers.age))) ? null : Number(answers.age);
    v.push(age === null ? 0 : (age - m.age_mean) / m.age_std, age === null ? 1 : 0);
    for (const s of m.symptoms) {
      const a = answers.symptoms ? answers.symptoms[s] : null;
      if (a === 1 || a === 0) v.push(a, 0); else v.push(0, 1);
    }
    for (const r of m.regions) v.push(answers.region === r ? 1 : 0);
    return Float32Array.from(v);
  };

  function softmaxT(z, T) {
    const a = Array.from(z, (t) => t / T), mx = Math.max.apply(null, a);
    const e = a.map((t) => Math.exp(t - mx)), s = e.reduce((p, q) => p + q, 0);
    return e.map((t) => t / s);
  }

  function mockLogits(x, meta) {           // only for interface testing (?mock=1)
    const n = x.length / 3; const mean = [0, 0, 0];
    for (let ch = 0; ch < 3; ch++) { let s = 0; for (let i = 0; i < n; i++) s += x[ch * n + i]; mean[ch] = s / n; }
    const out = [];
    for (let k = 0; k < 6; k++) out.push(3 * Math.sin(7 * mean[0] + 3 * mean[1] + 5 * mean[2] + k * 1.3) + 0.3 * meta[k % meta.length]);
    return out;
  }

  /* Returns {probs[6], set[codes], level: "red"|"yellow"|"green", top} */
  TT.predict = async function (tensor, metaVec) {
    const S = cfg.input_size, D = metaVec.length;
    let L1, L2;
    if (MOCK) {
      L1 = mockLogits(tensor.x, metaVec); L2 = mockLogits(tensor.xf, metaVec);
    } else {
      const img = new Float32Array(2 * 3 * S * S);
      img.set(tensor.x, 0); img.set(tensor.xf, 3 * S * S);
      const meta = new Float32Array(2 * D); meta.set(metaVec, 0); meta.set(metaVec, D);
      const out = await session.run({ image: new ort.Tensor("float32", img, [2, 3, S, S]), meta: new ort.Tensor("float32", meta, [2, D]) });
      const z = out.logits.data;
      L1 = Array.from(z.slice(0, 6)); L2 = Array.from(z.slice(6, 12));
    }
    const p1 = softmaxT(L1, cfg.temperature), p2 = softmaxT(L2, cfg.temperature);
    const probs = p1.map((v, i) => (v + p2[i]) / 2);
    return TT.triage(probs);
  };

  TT.triage = function (probs) {
    const C = cfg.conformal, R = cfg.triage, codes = cfg.classes.map((c) => c.code);
    let top = 0; probs.forEach((p, i) => { if (p > probs[top]) top = i; });
    let set = [];
    probs.forEach((p, i) => {
      const q = (!R && C.q_scc !== undefined && i === C.scc_index) ? C.q_scc : C.q;
      if (1 - p <= q) set.push(i);
    });
    if (set.length === 0) set = [top];
    let level, risk = null;
    if (R) {                                  // v1.1: cancer-risk rule
      risk = R.cancer_idx.reduce((s, i) => s + probs[i], 0);
      const benign = R.benign_idx.reduce((s, i) => s + probs[i], 0);
      level = risk >= R.t_red ? "red" : benign >= R.green_min_benign ? "green" : "yellow";
    } else {                                  // v1.0 rule
      const groups = set.map((i) => cfg.classes[i].group);
      level = groups.includes("cancer") ? "red" : (groups.includes("precancer") || set.length > 1) ? "yellow" : "green";
    }
    return { probs: probs, set: set.map((i) => codes[i]), setIdx: set, level: level, risk: risk, top: codes[top] };
  };

  window.TwakTriage = TT;
})();

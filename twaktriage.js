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

  /* Centre square crop -> size x size -> Float32 CHW in [0,1]; also returns the horizontally flipped copy. */
  TT.imageToTensor = function (img) {
    const S = cfg.input_size;
    const w = img.naturalWidth || img.width, h = img.naturalHeight || img.height;
    const s = Math.min(w, h), sx = Math.floor((w - s) / 2), sy = Math.floor((h - s) / 2);
    // shrink in halving steps first (closer to area averaging than a single big resize)
    let src = img, sw = s, sh = s, ox = sx, oy = sy;
    while (sw / 2 >= S * 1.5) {
      const c = document.createElement("canvas");
      c.width = Math.round(sw / 2); c.height = Math.round(sh / 2);
      const g = c.getContext("2d"); g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high";
      g.drawImage(src, ox, oy, sw, sh, 0, 0, c.width, c.height);
      src = c; sw = c.width; sh = c.height; ox = 0; oy = 0;
    }
    const c = document.createElement("canvas");
    c.width = S; c.height = S;
    const g = c.getContext("2d", { willReadFrequently: true });
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high";
    g.drawImage(src, ox, oy, sw, sh, 0, 0, S, S);
    const d = g.getImageData(0, 0, S, S).data;
    const n = S * S, x = new Float32Array(3 * n), xf = new Float32Array(3 * n);
    for (let yy = 0; yy < S; yy++) {
      for (let xx = 0; xx < S; xx++) {
        const i = yy * S + xx, j = yy * S + (S - 1 - xx), p = 4 * i;
        for (let ch = 0; ch < 3; ch++) {
          const v = d[p + ch] / 255;
          x[ch * n + i] = v;
          xf[ch * n + j] = v;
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

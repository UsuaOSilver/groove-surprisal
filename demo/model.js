// Forward pass of groove_surprisal.neural.DrumLM in plain JavaScript (no dependencies).
// Pre-norm transformer encoder with a causal mask, ReLU feed-forward, LayerNorm eps 1e-5.

const STEPS_PER_BAR = 16, N_SYMBOLS = 8, BOS = 8;

export function loadModel(buffer, manifest, config) {
  const all = new Float32Array(buffer);
  const W = {};
  for (const w of manifest) {
    const size = w.shape.reduce((a, b) => a * b, 1);
    W[w.name] = { data: all.subarray(w.offset, w.offset + size), shape: w.shape };
  }
  return { W, cfg: config };
}

// y[t] = x[t] @ M^T + b, with M of shape (out, in) as in torch.nn.Linear
function linear(x, T, inDim, M, b, outDim) {
  const y = new Float32Array(T * outDim);
  for (let t = 0; t < T; t++) {
    const xo = t * inDim, yo = t * outDim;
    for (let o = 0; o < outDim; o++) {
      let s = b ? b[o] : 0;
      const mo = o * inDim;
      for (let i = 0; i < inDim; i++) s += x[xo + i] * M[mo + i];
      y[yo + o] = s;
    }
  }
  return y;
}

function layerNorm(x, T, D, g, b) {
  const y = new Float32Array(T * D);
  for (let t = 0; t < T; t++) {
    const o = t * D;
    let mean = 0;
    for (let i = 0; i < D; i++) mean += x[o + i];
    mean /= D;
    let v = 0;
    for (let i = 0; i < D; i++) v += (x[o + i] - mean) ** 2;
    const inv = 1 / Math.sqrt(v / D + 1e-5);
    for (let i = 0; i < D; i++) y[o + i] = (x[o + i] - mean) * inv * g[i] + b[i];
  }
  return y;
}

function attention(x, T, D, H, p) {
  const qkv = linear(x, T, D, p.in_w, p.in_b, 3 * D);
  const hd = D / H, scale = 1 / Math.sqrt(hd);
  const out = new Float32Array(T * D);
  const scores = new Float32Array(T);
  for (let h = 0; h < H; h++) {
    for (let t = 0; t < T; t++) {
      const q = t * 3 * D + h * hd;
      let max = -Infinity;
      for (let u = 0; u <= t; u++) {
        const k = u * 3 * D + D + h * hd;
        let s = 0;
        for (let i = 0; i < hd; i++) s += qkv[q + i] * qkv[k + i];
        scores[u] = s * scale;
        if (scores[u] > max) max = scores[u];
      }
      let z = 0;
      for (let u = 0; u <= t; u++) { scores[u] = Math.exp(scores[u] - max); z += scores[u]; }
      const o = t * D + h * hd;
      for (let u = 0; u <= t; u++) {
        const v = u * 3 * D + 2 * D + h * hd, a = scores[u] / z;
        for (let i = 0; i < hd; i++) out[o + i] += a * qkv[v + i];
      }
    }
  }
  return linear(out, T, D, p.out_w, p.out_b, D);
}

// symbols: Int array of 0..7 (bit 0 bass drum, bit 1 snare, bit 2 hi-hat), starting on a downbeat.
// Returns log-probabilities, (T, 8), as an array of Float32Array.
export function logProbs(model, symbols) {
  const { W, cfg } = model, D = cfg.d_model, H = cfg.n_heads;
  const T = Math.min(symbols.length, cfg.max_len);
  let x = new Float32Array(T * D);
  const sym = W["symbol.weight"].data, met = W["metric.weight"].data, idx = W["index.weight"].data;
  for (let t = 0; t < T; t++) {
    const prev = t === 0 ? BOS : symbols[t - 1], m = t % STEPS_PER_BAR;
    for (let i = 0; i < D; i++) x[t * D + i] = sym[prev * D + i] + met[m * D + i] + idx[t * D + i];
  }
  for (let l = 0; l < cfg.n_layers; l++) {
    const k = (n) => W[`body.layers.${l}.${n}`].data;
    const a = attention(layerNorm(x, T, D, k("norm1.weight"), k("norm1.bias")), T, D, H, {
      in_w: k("self_attn.in_proj_weight"), in_b: k("self_attn.in_proj_bias"),
      out_w: k("self_attn.out_proj.weight"), out_b: k("self_attn.out_proj.bias"),
    });
    for (let i = 0; i < x.length; i++) x[i] += a[i];
    const h = linear(layerNorm(x, T, D, k("norm2.weight"), k("norm2.bias")), T, D, k("linear1.weight"), k("linear1.bias"), 4 * D);
    for (let i = 0; i < h.length; i++) if (h[i] < 0) h[i] = 0;
    const f = linear(h, T, 4 * D, k("linear2.weight"), k("linear2.bias"), D);
    for (let i = 0; i < x.length; i++) x[i] += f[i];
  }
  const logits = linear(layerNorm(x, T, D, W["norm.weight"].data, W["norm.bias"].data), T, D,
    W["head.weight"].data, W["head.bias"].data, N_SYMBOLS);
  const out = [];
  for (let t = 0; t < T; t++) {
    const row = logits.subarray(t * N_SYMBOLS, (t + 1) * N_SYMBOLS);
    const max = Math.max(...row);
    let z = 0;
    for (const v of row) z += Math.exp(v - max);
    out.push(Float32Array.from(row, (v) => v - max - Math.log(z)));
  }
  return out;
}

// rows: three arrays of 0/1 (bass drum, snare, hi-hat) of equal length.
export function toSymbols(rows) {
  return rows[0].map((_, t) => rows[0][t] | (rows[1][t] << 1) | (rows[2][t] << 2));
}

// Joint surprisal per step (bits) and per-instrument surprisal from the marginals.
export function surprisal(model, rows) {
  const sym = toSymbols(rows), lp = logProbs(model, sym);
  const joint = lp.map((r, t) => -r[sym[t]] / Math.LN2);
  const inst = [0, 1, 2].map((k) => lp.map((r, t) => {
    let p = 0;
    for (let s = 0; s < N_SYMBOLS; s++) if ((s >> k) & 1) p += Math.exp(r[s]);
    const observed = rows[k][t] ? p : 1 - p;
    return -Math.log2(Math.max(observed, 1e-12));
  }));
  return { joint, inst };
}

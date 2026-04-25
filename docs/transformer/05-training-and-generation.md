# 05 — Training and Generation

This doc covers the **pretraining** harness (data → forward → loss → backward → step) and the **generation** loop (KV-cache-driven autoregressive sampling). RLHF training is *separate* and lives in docs 07–09.

## Pretraining loop

### Pseudocode

```ts
const cfg: GPTConfig = { vocabSize: 65, blockSize: 256, nLayer: 6,
                          nHead: 6, nEmbed: 384, dropout: 0.1, bias: true };
const model = new GPT(cfg);

const { decay, noDecay } = splitParamGroups(model);
const opt    = new Adam(decay,   { lr: 6e-4, beta1: 0.9, beta2: 0.95, weightDecay: 0.1 });
const optND  = new Adam(noDecay, { lr: 6e-4, beta1: 0.9, beta2: 0.95, weightDecay: 0   });

const sched = new CosineWarmup({ warmupSteps: 2000, totalSteps: 50_000,
                                  peakLr: 6e-4, minLr: 6e-5 });

for (let step = 0; step < 50_000; step++) {
  const lr = sched.lrAtStep(step);
  opt.lr = lr; optND.lr = lr;

  opt.zeroGrad();
  optND.zeroGrad();

  const { x, y } = data.getBatch('train', /*B=*/8, cfg.blockSize);
  // x, y: number[][] of shape [8, 256]; y is x shifted left by 1.

  const { loss } = model.forward(x, y);
  loss!.backward();

  const gradNorm = opt.step(/*maxGradNorm=*/1.0);
  optND.step(/*maxGradNorm=*/1.0);

  if (step % 100 === 0) {
    console.log(`step=${step} lr=${lr.toFixed(5)} loss=${loss!.item().toFixed(4)} gn=${gradNorm.toFixed(2)}`);
  }
}
```

Three things to flag, all justified below:
1. **Two optimizers** instead of one — we apply weight decay to weights only, not biases / LN scales.
2. **`Adam.lr` is mutated** on the optimizer object — there's no `set_lr`, but `lr` is a public field and `clipAndStep` reads it each step.
3. **`maxGradNorm=1.0`** uses Adam's built-in clipping. We pass it to *both* optimizers; they'll each compute their own norm over their own param subset. **This is not the same as global clipping over all params**, but it's close enough for our scale. (Strictly correct global clipping would require unifying into one optimizer or computing `gradNorm` once across both groups before stepping.)

### Param groups (decay vs no-decay)

GPT-3 (and well-tuned transformer training in general) excludes biases and LayerNorm γ/β from weight decay.

```ts
import { Module, Parameter } from '../module.js';
import { Tensor } from '../tensor.js';

export function splitParamGroups(model: Module): { decay: Parameter<Tensor>[]; noDecay: Parameter<Tensor>[] } {
  const decay: Parameter<Tensor>[] = [];
  const noDecay: Parameter<Tensor>[] = [];
  for (const [name, p] of model.namedParameters()) {
    // bias scalars and LN gamma/beta have ndim==1; weights have ndim>=2
    if (name.endsWith('bias') || name.endsWith('gamma') || name.endsWith('beta')
        || (p.value as Tensor).shape.length < 2) {
      noDecay.push(p);
    } else {
      decay.push(p);
    }
  }
  return { decay, noDecay };
}
```

This is heuristic but matches nanoGPT's logic. Edge case: Embedding weights have `ndim==2` so they get decay — which matches GPT-3 (yes, embedding weight decay is on).

### Cosine LR scheduler

```ts
export interface CosineWarmupCfg {
  warmupSteps: number;   // linear ramp from 0 → peakLr
  totalSteps:  number;   // after which we hold at minLr
  peakLr:      number;
  minLr:       number;
}

export class CosineWarmup {
  constructor(private cfg: CosineWarmupCfg) {}

  lrAtStep(step: number): number {
    const { warmupSteps, totalSteps, peakLr, minLr } = this.cfg;
    if (step < warmupSteps) return peakLr * (step + 1) / warmupSteps;
    if (step >= totalSteps) return minLr;
    const t = (step - warmupSteps) / (totalSteps - warmupSteps);   // 0..1
    const cos = 0.5 * (1 + Math.cos(Math.PI * t));                  // 1..0
    return minLr + (peakLr - minLr) * cos;
  }
}
```

Pure function; no state. The training loop calls it every step.

### Data loader (sequence corpus)

For pretraining we want a memory-mapped style "dataset" where each batch picks B random offsets and reads `T+1` consecutive tokens.

```ts
export class SequenceDataset {
  // tokens: Uint16Array (or Uint32Array if vocab > 65535)
  constructor(private tokens: Uint16Array, private blockSize: number) {}

  /** Returns x, y of shape [B, T] where y is x shifted by 1. */
  getBatch(B: number): { x: number[][]; y: number[][] } {
    const T = this.blockSize;
    const x: number[][] = [];
    const y: number[][] = [];
    const N = this.tokens.length - T - 1;
    for (let b = 0; b < B; b++) {
      const off = Math.floor(Math.random() * N);
      const xRow: number[] = [];
      const yRow: number[] = [];
      for (let t = 0; t < T; t++) {
        xRow.push(this.tokens[off + t]);
        yRow.push(this.tokens[off + t + 1]);
      }
      x.push(xRow);
      y.push(yRow);
    }
    return { x, y };
  }
}
```

For Tinyshakespeare (~1.1M chars), char-level vocab fits in `Uint16Array` easily. For BPE (50K vocab) we'd switch to `Uint32Array`.

### What a checkpoint looks like

The framework has **no built-in serialization**. We'll add a tiny helper:

```ts
export function dumpModel(model: Module): { [name: string]: { shape: number[]; data: number[] } } {
  const out: any = {};
  for (const [name, p] of model.namedParameters()) {
    const t = p.value as Tensor;
    out[name] = { shape: [...t.shape], data: Array.from(t.toFloat32()) };
  }
  return out;
}

export function loadModel(model: Module, dump: { [name: string]: { shape: number[]; data: number[] } }): void {
  for (const [name, p] of model.namedParameters()) {
    const entry = dump[name];
    if (!entry) throw new Error(`missing parameter: ${name}`);
    const t = p.value as Tensor;
    if (JSON.stringify(t.shape) !== JSON.stringify(entry.shape))
      throw new Error(`shape mismatch for ${name}`);
    // Copy data into the existing tensor — preserves id so optimizer state is intact
    const buf = t.toFloat32();
    for (let i = 0; i < buf.length; i++) buf[i] = entry.data[i];
  }
}
```

⚠️ `loadModel` mutates the underlying Float32Array directly. This works because `t.toFloat32()` on the web backend returns the live buffer (we should verify). For native, we'd need a `setData(id, data)` op. **Recommendation:** ship `dumpModel` as JSON-only for now; add native support later. Files will be ~40MB for the nano model in JSON form (we can use base64 of Float32Array bytes for ~10× smaller).

## Generation

### The big question — KV cache or not?

Two paths:

1. **Naïve**: at each step, recompute the *entire* prefix's attention. O(T²) per token, O(T³) total for T tokens.
2. **KV-cache**: store K, V from previous tokens. At step t, compute Q only for the new token and attend across cached K/V. O(T) per step, O(T²) total.

For a usable interactive demo, we want #2. The framework's `KvCache` (nn.ts:112) gives us the building block — but it operates **per attention block**. We need a `BlockKvCache` that holds one `KvCache` per layer.

### Sampler primitives

```ts
export type Sampler = (logits: Float32Array, vocabSize: number) => number;

export const greedy: Sampler = (logits) => {
  let argmax = 0; let max = logits[0];
  for (let i = 1; i < logits.length; i++) if (logits[i] > max) { max = logits[i]; argmax = i; }
  return argmax;
};

export function temperatureSampler(temp: number): Sampler {
  return (logits) => {
    const probs = softmaxStable(logits, temp);
    return categorical(probs);
  };
}

export function topKSampler(k: number, temp = 1.0): Sampler {
  return (logits) => {
    const idx = topKIndices(logits, k);
    const z = idx.map(i => logits[i] / temp);
    const p = softmaxStable(z);
    return idx[categorical(p)];
  };
}

export function topPSampler(p: number, temp = 1.0): Sampler { /* nucleus */ }
```

These operate on `Float32Array` (no autograd), pulled out of the final logits via `logits.toFloat32()`. They **return a single token id**.

### Generation loop

```ts
export interface GenerateOpts {
  maxNewTokens: number;
  sampler: Sampler;
  prompt: number[];          // 1D token ids
  stopAt?: number[];         // optional EOS tokens
}

export async function generate(model: GPT, opts: GenerateOpts): Promise<number[]> {
  model.eval();
  const cache = new GPTKvCache(model.cfg);   // wraps one KvCache per block

  // 1) Prefill: run full forward over the prompt to populate caches
  const out = model.forwardWithCache(/*idx=*/[opts.prompt], cache, /*reset=*/true);
  let lastLogits = out.logits.toFloat32();
  const lastTokenLogits = sliceLastT(lastLogits, model.cfg.vocabSize);
  let next = opts.sampler(lastTokenLogits, model.cfg.vocabSize);

  const generated = [...opts.prompt, next];

  // 2) Decode loop: feed one token at a time
  for (let i = 0; i < opts.maxNewTokens - 1; i++) {
    const out = model.forwardWithCache(/*idx=*/[[next]], cache, /*reset=*/false);
    const probs = out.logits.toFloat32();
    next = opts.sampler(probs, model.cfg.vocabSize);
    generated.push(next);
    if (opts.stopAt && opts.stopAt.includes(next)) break;
  }

  return generated;
}
```

The two paths through `forwardWithCache` differ in attention:

- **Prefill (T > 1):** call `flashAttention(q, k, v, scale, causal=true)` over the full prompt. Then *also* push K, V into the per-block cache so future decode steps see them.
- **Decode (T = 1):** call `cache.decodeStep(q, k, v, scale)` for each block. The framework's `KvCache.decodeStep` handles the cross-attention against accumulated K/V.

### Glue we need to add

1. `GPTKvCache` — holds `KvCache[]` (one per block), constructor takes `cfg`.
2. `Block.forwardWithCache(x, cache_for_this_block, isPrefill)` — variant of `forward()` that uses the cache during the attention sublayer.
3. `GPT.forwardWithCache(idx, cache, reset)` — orchestrates prefill + decode.

Estimated ~150 LOC across these three additions.

## Evaluation harness

For pretraining we periodically estimate loss on a held-out split. Pseudocode:

```ts
function estimateLoss(model: GPT, dataset: SequenceDataset, B: number, iters: number): number {
  model.eval();
  let total = 0;
  for (let i = 0; i < iters; i++) {
    const { x, y } = dataset.getBatch(B);
    const { loss } = model.forward(x, y);
    total += loss!.item();
  }
  model.train();
  return total / iters;
}
```

Two bits of complexity: (a) we should disable dropout (`model.eval()` already handles it), (b) we should disable autograd via the framework's `noGradStart()`/`noGradEnd()` calls (exposed in `web/native.ts:42-43`) to avoid recording the tape — saves memory and CPU during eval.

## Mixed precision (parking)

The framework has `GradScaler` wired but is FP32-only end-to-end today. We'll **not** enable mixed precision in v1. If/when we do, the loop becomes:

```ts
const scaler = new GradScaler();
const scaled = scaler.scaleLoss(loss);
scaled.backward();
const { gradNorm, skipped } = scaler.unscaleAndStep(opt, /*maxGradNorm=*/1.0);
```

Keep this in mind as a doc-10 follow-up; it doesn't change the v1 plan.

---

### Self-review

This doc straddles three audiences: implementer (needs pseudocode), reviewer (needs decisions), and operator (needs hyperparams). I think the order — loop → param groups → schedule → data → checkpoint → generation → eval → mixed-prec — flows from "most important" (training will not work without it) to "nice to have." The biggest lurking bug-magnet is **two-optimizer global-clip semantics**; I called it out explicitly in the loop section but didn't elevate it to its own subsection. Acceptable given doc 10 will list it as an open question.

The "checkpoint" section is the weakest — `dumpModel`/`loadModel` is hand-wavy because the framework doesn't have a serialization story. I'd rather ship a stub and iterate than pretend it's solved.







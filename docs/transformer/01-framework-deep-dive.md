# 01 — Framework Deep Dive

A function-by-function tour of the production library. The goal is that by the end you can read any line of `src/` and know what it does, what its shape contract is, and which transformer component it will (or won't) plug into.

## Repo layout

```
src/
├── index.ts          ← Node entry: loads native backend, re-exports
├── index.web.ts      ← Browser entry: loads pure-JS backend, re-exports
├── tensor.ts         ← Tensor class (250 LOC) — thin wrapper over native ids
├── module.ts         ← Module + Parameter base (103 LOC) — Proxy auto-registration
├── nn.ts             ← Modules + functional ops (264 LOC)
├── optimizer.ts      ← SGD, Adam (=AdamW), GradScaler (120 LOC)
├── native-loader.ts  ← Platform/CUDA detection, .node binary loader (111 LOC)
└── web/              ← Pure-JS implementation of `native` (no Rust required)
    ├── ops.ts        ← All ops + their backwards (1686 LOC, the workhorse)
    ├── tape.ts       ← Topological backward driver (71 LOC)
    ├── store.ts      ← TensorStore: Float32Array + shape/strides/grad map
    ├── optimizer.ts  ← clipAndStep / scaleGrads / zeroGrad (76 LOC)
    └── native.ts     ← Rebundles ops.ts + optimizer.ts as a `webNative` shim
test/
├── run.ts            ← Sequential suite runner (custom, not Jest/Vitest)
├── helpers.ts        ← assert, assertClose, section, summarize
└── *.test.ts         ← Tests imported from ../dist/index.js (build first!)
examples/xor.js       ← The only example (and it has a small bug — see below)
```

The repo also contains a separate `toy/` directory which is a pedagogical scalar-and-tensor framework with its own GPU/worker backends. **It does not share code with `src/`** and is not on the path to a transformer; we'll treat it as out of scope.

## How the two backends compose

```
       user code  →  Tensor methods  →  `native.<op>(id, …) → newId`
                                              ↑
                          ┌───────────────────┴────────────────────┐
                          │                                        │
              src/index.ts loads                       src/index.web.ts loads
              loadNative() → Rust .node                webNative (pure JS)
```

`src/tensor.ts:1-5` exports a top-level `let native: any` and a setter `_setNative(backend)`. Both entry files call `_setNative(...)` at import time. **Every Tensor method is a thin wrapper around `native.<op>(...)` that returns a new tensor id.** This is the integration seam — adding a new op means (a) implementing it in `web/ops.ts` and (b) implementing it in Rust if you also want native acceleration.

## `src/tensor.ts` — the Tensor class

A Tensor in this framework is **not** a JS-side array. It's a numeric *id* that points into the backend's tensor store, plus a cached `shape: number[]`. All numeric data lives behind `native.toFloat32(id)`.

### Lifecycle

| Method | Line | What it does |
|--------|------|-------------|
| `constructor(id, shape?)` | 13–16 | If shape isn't given, fetches it from `native.tensorShape(id)`. |
| `free()` | 66–68 | Drops the underlying storage. The web backend simply removes from a `Map`; native frees Rust-side. **Not used in any test or example today** — JS GC + the assumption of short scripts means leaks are not policed. |
| `clone()` / `detach()` | 223–231 | Both copy data via `toFloat32` and re-allocate. They are **identical**: neither preserves autograd linkage in the web backend. `detach()` on the native backend likely also drops grad linkage — consistent. Use `detach()` when you want intent-clear code. |

### Creation (static)

| Method | Backend symbol | Notes |
|--------|----------------|-------|
| `Tensor.zeros(shape)` | `native.zeros` | All-zeros, `requiresGrad=false`. |
| `Tensor.ones(shape)` | `native.ones` | All-ones. |
| `Tensor.rand(shape)` | `native.randTensor` | Uniform in `[0,1)`. |
| `Tensor.randn(shape)` | `native.randnTensor` | Standard normal. |
| `Tensor.fromFloat32(data, shape)` | `native.fromFloat32` | Copies `Float32Array` into store. |

There is **no `Tensor.normal(mean, std, shape)` and no `Tensor.fill(value, shape)`** — the helper `randRange(shape, min, max)` in `nn.ts:238` builds on `rand` to give a uniform `[min,max]`. For GPT-3 init (Gaussian σ=0.02) we'll need either a small helper or `randn().mul(0.02)`.

### Arithmetic / elementwise

`add`, `sub`, `mul`, `div` accept `Tensor | number`. Scalar paths:
- `add(s)`/`sub(s)` allocate a `[1]` tensor and broadcast (line 99–113).
- `mul(s)` uses dedicated `native.mulScalar` (line 117) — slightly faster.
- `div(s)` rewrites to `mul(1/s)` (line 182).

Then `neg`, `exp`, `log`, `pow(exponent: number)`, plus elementwise `relu` and `sigmoid` — all chainable. `Tanh` is **not a tensor method**; it's expressed as `2σ(2x) − 1` in the `Tanh` *module* (`nn.ts:42`). Adequate for the rare use, but slightly numerically lossier than a true tanh; for transformers we don't use tanh except possibly in GELU's tanh-approximation form (which lives inside `gelu()` already).

### Reductions

| Method | Line | Behavior |
|--------|------|----------|
| `sum(dim?)` | 146–149 | Without `dim` → scalar `[1]`. With `dim` → keeps reduced dim as size 1 (see web `rawSumAlongDim`, `web/ops.ts:160`). **Not keepdim-vs-squeeze configurable.** |
| `mean(dim?)` | 151–154 | Same convention as `sum`. |
| `max(dim)` | 156–158 | Returns values only; **no `argmax`**. We'll need argmax for greedy decoding — see doc 05. |

### Comparisons (no gradient)

`lt`, `gt`, `eq`, `isClose(other, tol)` — return 0/1 floats. They're not tape-tracked (web `ops.ts:752–790` skips the tape record). Useful for masking utilities; we'll likely build a small `argmax`/`topK` on top.

### Layout

- `view(...shape)` — reshape, must produce same total size. The native backend accepts a `-1` placeholder in some shapes; the web backend's `view` (`ops.ts:792`) does **not** support `-1`. **Don't use `-1`** in module code that needs to run on the web backend.
- `permute(...dims)` — dim reorder. Cheap on web (just stride/shape rewrite, see `ops.ts:827`).
- `contiguous()` — materialize. Cheap if already contiguous; otherwise re-strides into a new buffer.

### Linear algebra

- `matmul(other)` — broadcasted batched matmul. Web implementation in `web/ops.ts:126-158` handles N-D batch dims via `broadcastShapes`. Backward is `gradA = grad @ Bᵀ`, `gradB = Aᵀ @ grad`, with a final `rawUnbroadcast` to fold any broadcasted batch dims (line 905–926). **This is exactly what we need for attention's `Q @ Kᵀ` and `attn @ V`.**

### Convolution and pooling

`conv1d(weight, stride, padding)`, `conv2d(...)`, plus functional `avgpool2d` / `maxpool2d`. **None of these are needed for a vanilla GPT-3.** Mentioned only so we don't accidentally try to reuse them.

### Autograd surface

- `setRequiresGrad(bool)` — flips a flag in the backend store. After this, ops involving the tensor get recorded on the tape.
- `backward()` — runs the tape's reverse pass; on the web backend this seeds a ones tensor of the same shape as `loss` (`web/tape.ts:26-27`). **The loss does not have to be a scalar** — but for typical training it should be, otherwise the seed is `ones_like(loss)` which is rarely what you want.
- `grad` — getter returning the gradient tensor or `null`. Each `backward()` call **accumulates** into existing grads (`web/store.ts:131-135`); you must call `optimizer.zeroGrad()` before the next forward.
- `requiresGrad()` — returns `true` iff `getGrad(id) != null` (note: this is "has a grad slot," not "is a leaf with `requires_grad=True`" in the PyTorch sense). For our purposes this is fine.

## `src/module.ts` — Module + Parameter

`Module` (lines 3–74) is **not** an interface you implement; it's a class with Proxy magic. The constructor (line 8–20) returns a `Proxy` whose `set` trap inspects every assignment:

- If you assign a `Module` instance to a property → it's added to `_modules`.
- If you assign a `BaseParameter` → added to `_parameters`.
- Everything else → normal property.

So this works:

```ts
class Block extends Module {
  ln1!: LayerNorm;
  attn!: CausalSelfAttention;
  constructor(cfg: GPTConfig) {
    super();
    this.ln1 = new LayerNorm(cfg.nEmbed);   // auto-registered as submodule
    this.attn = new CausalSelfAttention(cfg);
  }
}
```

Then `block.parameters()` (line 23) recurses through `_modules` and concatenates everything. `namedParameters()` (line 37) does the same with dotted names like `attn.qkv.weight`.

**Caveats for transformer code:**
1. **Parameters in arrays/maps are NOT auto-registered.** If you do `this.blocks = [block1, block2, ...]`, only `this.blocks` (the array) is set — the array isn't a `Module` and the Proxy ignores it. **Workaround:** loop and assign as `this.blocks_0 = ...; this.blocks_1 = ...;` or implement a tiny `ModuleList` helper that overrides `parameters()` and `namedParameters()` (recommended — see doc 04).
2. **`Module<P extends BaseParameter>` is generic** but every concrete module today uses the default `Parameter<Tensor>`. The genericity exists because `Parameter<T>` is generic over value type (e.g. could hold a number). Don't over-think it for transformer code.
3. **`train()`/`eval()`** flip `this.training` and recurse. The framework only uses `training` to gate dropout; other modules ignore it.

## `src/nn.ts` — Modules + functional ops

### Built-in Modules

```
Linear(inFeatures, outFeatures)     ← y = x @ W + b
ReLU                                 ← y = relu(x)
Sigmoid, Tanh                        ← y = σ(x), 2σ(2x)−1
Embedding(vocabSize, embedDim)       ← y[b,t] = W[idx[b,t]]
Conv1d, Conv2d                       ← (not needed for GPT)
```

**`Linear`** (lines 8–26): weight shape **`[inFeatures, outFeatures]`** (note: not `[out, in]` like PyTorch). Initialized with `randRange([…], -bound, bound)` where `bound = 1/√inFeatures`. This matches Kaiming-uniform with `a=√5`. **For GPT-3 we want N(0, 0.02)**, so we'll override the init in our wrapper modules.

**`Embedding`** (lines 46–71): weight shape `[vocabSize, embedDim]`, init `±1/√embedDim`. The `forward(indices: number[][])` API takes a JS-side `number[][]` (batch × seqLen of ints), **not a Tensor**. It returns a `[batch, seqLen, embedDim]` tensor. Implication: token indices live in JS-land, never in a Tensor. **For positional embeddings** we need to either (a) reuse `Embedding` with `indices = [[0,1,2,…,T-1]]*B`, or (b) hold position weights as a plain Parameter and slice. Option (a) is simpler and compatible with the existing Embedding backward.

### Functional ops

| Function | Signature | Notes |
|----------|-----------|-------|
| `softmax(x, dim=-1)` | line 77 | Numerically stable (max subtract). Backward in `web/ops.ts:972-994` is the textbook `s ⊙ (g − sᵀg)`. **No mask argument** — masking is done by adding `−∞` to logits before calling. |
| `logsoftmax(x, dim=-1)` | line 167 | Implemented as `softmax(x).log()` — numerically suspect for very negative logits, but acceptable; we mostly use `crossEntropyLoss` which is fused-stable. |
| `gelu(x)` | line 81 | `native.gelu` — exact erf-based GELU on the web backend (`web/ops.ts:554-590`). The native backend is the same per the test (`gelu(0)≈0`, `gelu(2)>1.5`, `gelu(-2)<=0`). |
| `dropout(x, rate, inference)` | line 85 | If `inference || rate==0` returns x as-is. Otherwise inverted-scaling dropout. Note the **weird third arg name `inference`** — when training pass `false`, when evaluating pass `true`. Mentally this is "skip dropout?" |
| `layerNorm(x, gamma, beta, eps=1e-5)` | line 157 | Applies LN over the **last dim only** (web `ops.ts:1075`). Backward fully implemented (`ops.ts:1102-1141`). Both `gamma` and `beta` participate in autograd if they have `requiresGrad`. |
| `residualLayerNorm(x, residual, gamma, beta, eps)` | line 149 | Fused `layerNorm(x + residual)`. We *might* use this in the post-LN path; modern GPT-3 is **pre-LN** so the fusion isn't a fit unless we're willing to restructure. Prefer plain `layerNorm` for clarity. |
| `biasGelu(x, bias)` | line 153 | Fused `gelu(x + bias)`. Could shave a kernel in the MLP — see doc 04 for the trade-off. |
| `crossEntropyLoss(logits, targets: number[][])` | line 90 | Fused stable log-softmax + NLL. Returns shape `[1]`. **Targets are JS `number[][]`, not a Tensor.** Internally flattens to `[BT, V]` (line 96). |
| `flashAttention(q, k, v, scale, causal=true)` | line 107 | The headline op. `q/k/v` shape `[B, H, T, D]`. Returns `[B, H, T, D]`. With `causal=true` it builds the mask internally (web `ops.ts:1171-1173`). Backward returns grads to all three inputs. **No support for arbitrary attention masks** (e.g. padding mask). For pretraining on packed sequences this is fine; for fine-tuning with pad tokens we'll need a workaround (see doc 03). |
| `KvCache` | line 112 | Inference-only fixed-capacity cache. Has `decodeStep(q, k, v, scale)` (1-token decode), `append(k, v)`, `length()`, `reset()`. **Not a training-time module.** Quantization to int8 is opt-in (line 119). |
| `mseLoss(pred, target)` | line 161 | Mean over (last two dims via two `meanOp` calls). Slightly idiosyncratic — for our use cases just `pred.sub(target).pow(2).mean()` works. |

### Helpers

- `randRange(shape, min, max)` (line 238) — uniform `[min,max]`, sets `requiresGrad=true` on the result. **Important quirk**: it auto-flips `requiresGrad`, so any tensor created via `randRange` is a learnable parameter by default. The existing `Linear`/`Embedding`/`Conv*` rely on this. Our new modules should too.
- `tile(x, reps)` (line 251) — `np.tile`-style. Useful if we ever broadcast position embeddings manually, but `Embedding` already handles batching.

## `src/optimizer.ts` — SGD, Adam, GradScaler

### `Adam` (lines 38–70) — already AdamW

Constructor takes a config object: `new Adam(params, { lr=6e-4, beta1=0.9, beta2=0.95, eps=1e-8, weightDecay=0 })`. Note: **the API is `(params, opts)`, not `(params, lr)`**. The lone example `examples/xor.js:25` calls `new Adam(model.parameters(), 0.01)` which silently destructures `0.01` as `{}` and **the `0.01` is ignored** — this is a real bug in the example. (Convergence still happens, just at the default 6e-4.)

The `step(maxGradNorm=0)` method delegates to `native.clipAndStep(...)`. Pseudocode (web impl `web/optimizer.ts:5-53`):

```
gradNorm = sqrt(Σ ||g||²)                       # over all parameters
clipCoeff = (maxGradNorm > 0 && gradNorm > maxGradNorm)
            ? maxGradNorm / (gradNorm + 1e-6)
            : 1.0
for each param p:
  g = grad[p] * clipCoeff
  m = β1·m + (1-β1)·g
  v = β2·v + (1-β2)·g²
  m̂ = m / (1-β1^t)
  v̂ = v / (1-β2^t)
  p = p · (1 - lr·weightDecay) - lr · m̂ / (√v̂ + eps)   # decoupled weight decay = AdamW
return gradNorm
```

This is **AdamW with built-in global gradient clipping**. The decay is the decoupled form (Loshchilov & Hutter), not the L2-in-grad form. Returning `gradNorm` is convenient for logging.

**Implication for GPT-3 pretraining:** we don't need to write our own optimizer. Beta defaults (0.9, 0.95) already match the GPT-3 paper. We do need:
- A learning-rate scheduler (cosine with warmup) — the Adam class has no `set_lr` method, but `lr` is a public field, so we can mutate it before each step. **Suggested:** add a tiny `LRScheduler` helper.
- A way to apply weight decay to *some* parameters only (GPT-3 excludes biases and LayerNorm scales). The current Adam applies `weightDecay` uniformly. **Suggested:** create two `Adam` instances — one with decay, one without — and step both. (Or extend the optimizer; see doc 03.)

### `SGD` (lines 14–36)

Pure Python-equivalent SGD: `p = p - lr*grad`. Uses `native.zeroGrad` but updates parameters via `p.value.sub(grad.mul(lr))` then `p.update(...)`. **Important:** unlike Adam, `SGD.step()` returns nothing, and replaces `p.value` with a new Tensor each step. This means **the original Tensor's id changes**, and `requiresGrad` must be reset on the new tensor — which `update()` doesn't do. **Don't use SGD for training** in this framework as currently written; it'll silently stop tracking gradients after step 1. (We don't need SGD for GPT-3 anyway.)

### `GradScaler` (lines 72–119)

Standard mixed-precision loss scaler: scale loss → backward → unscale grads → step (skip on overflow) → grow/backoff scale. The framework is FP32-only today, so `GradScaler` is mostly a no-op in terms of dynamic range, but the API is wired up. **For GPT-3 pretraining we'd want this only if we add bf16/fp16 paths**, which we won't in v1.

## `src/native-loader.ts` — backend selection

Detects platform + arch + CUDA driver, then tries (in priority order):

1. CUDA-prebuilt npm pkg (Linux/Windows only, gated on `libcuda.so` / `nvcuda.dll`).
2. WebGPU-prebuilt npm pkg.
3. CPU-only npm pkg.
4. Locally-compiled `.node` file under `src/native/`.

If nothing is found it throws with a hint to either install or `cargo build`. **Behavioral implication for our work:** the test suite imports from `../dist/index.js` which calls `loadNative()`. If the user has only built the TS (`npm run build`), the test harness will fail to import. There's no test of the **web** entry point (`index.web.ts`) — adding one would be valuable since our transformer needs to work portably.

## `src/web/` — pure-JS backend

### `web/store.ts` — TensorStore

A `Map<id, TensorEntry>` where `TensorEntry = { data: Float32Array, shape, strides, offset, requiresGrad, gradId }`. Highlights:

- `alloc(data, shape)` → new id (line 66). **Always copies**? Looking again: it stores the passed `data` directly. So tensor *creation* via `fromFloat32` copies (the wrapper does `new Float32Array(data)`), but internal allocations may share buffers. Our op implementations always allocate fresh `Float32Array`s, so this is fine.
- `getContiguousData(id)` (line 93) — returns the Float32Array if contiguous, else materializes a contiguous copy. Most ops call this on inputs.
- `accumulateGrad(id, gradData)` (line 131) — `this.grad += gradData`. Lazily allocates the grad tensor on first call.
- `broadcastShapes(a, b)` (line 46) — NumPy semantics. Used by `add`/`sub`/`mul`/`div` and by `matmul` for batch dims.

### `web/tape.ts` — backward driver

A simple list of `TapeEntry { outputId, inputIds, backward(gradOutId) → gradInIds }`. On `backward(lossId)`:

1. Seed `grad[lossId] = ones_like(loss)`.
2. Walk entries in reverse insertion order (which is topo order because each op appends after its inputs are produced).
3. For each entry, call its `backward(gradOut)` to get input grads, accumulate into `gradMap`.
4. After the walk, write each `gradMap` entry into the corresponding tensor's grad slot **only if `requiresGrad` is true**.
5. Clear the tape.

**Important:** the tape is **global and disabled during backward** (`enabled = false` re-entry guard, line 22). After `backward()` returns, the tape is empty — so you cannot call `backward()` twice on the same loss without re-running the forward. This is a sane choice but means we can't do gradient checkpointing or double-backward.

### `web/ops.ts` — every op + its backward

This is the largest file. Every exported function has the same shape:

```ts
export function someOp(...inputIds, ...args): outputId {
  // 1. read input data via store.getContiguousData(...)
  // 2. compute output Float32Array
  // 3. allocResult(out, shape, ...inputIds)  // sets requiresGrad if any input does
  // 4. if (tape.enabled && needsGrad(...inputIds))
  //      tape.record({outputId, inputIds, backward: gId => [gA, gB, ...] })
}
```

The backward closures capture the saved tensors they need (`new Float32Array(...)` copies — important for correctness; the forward's data may be reused). Notable implementations:

- `matmul` (line 897) — `gradA = grad @ Bᵀ`; `gradB = Aᵀ @ grad`; both `rawUnbroadcast`-ed to the original shape. Handles N-D batch.
- `softmax` (line 933) — saves the output, computes `gradIn = s ⊙ (g − Σ(g·s))`.
- `layernormOp` (line 1069) — saves `xHat`, `invStd`, `gamma`. Backward (line 1108) is the standard centered formula. Both `gamma` and `beta` get gradients.
- `flashAttention` (line 1146) — naive O(T²) implementation in the web backend (the "flash" name applies to the native CUDA path). Saves `attn` weights, Q, K, V; backward reconstructs gradients with explicit mask zeroing for causal positions (line 1261).
- `crossEntropyLoss` (line 1298) — fused; saves `probs` and `targets`. Backward is `(probs − onehot) / BT`.
- `embeddingForward` (line 999) — gather-style; backward scatter-adds into `gradW` for repeated indices (line 1021–1025).

**Observation:** every op we need for GPT-3 has a complete forward + backward in `web/ops.ts`. We don't need to add any low-level ops to support the model — only modules and a training harness.

### `web/optimizer.ts`

Three exported functions: `clipAndStep`, `scaleGrads`, `zeroGrad`. AdamW state (`m`, `v` per param id) lives in a module-level `Map<number, ...>` (line 3) — survives across calls because optimizer state must persist between steps.

⚠️ **Subtle landmine:** the AdamW state is keyed by param tensor *id*. If you ever replace a parameter with a *new* tensor (e.g. as `SGD.step()` does, or via `Parameter.update()`), the optimizer will silently start fresh state for the new id and you'll lose momentum/variance. Adam doesn't trigger this because it mutates `paramData` in place (line 49). **For our transformer code we should never replace `parameter.value` after construction** — only mutate via the optimizer. This is also true on the native backend if it follows the same pattern.

## `test/` — conventions

- **Custom runner**, not Jest/Vitest. `test/run.ts` imports each `*.test.ts` sequentially. `test/loader.js` rewrites `.js` → `.ts` so we can author tests as TypeScript.
- **Helpers** (`test/helpers.ts`): `assert(cond, msg)`, `assertClose(a, b, tol=1e-4, msg)`, `section(name)`, `skip(msg)`. **No `describe`/`it`/`beforeEach`** — just top-level statements.
- **Tests import from `../dist/index.js`** — must `npm run build` first. The native loader runs at import, so on a system without prebuilt binaries you'll get an error before any test asserts.
- **No numerical-gradient checking utility.** `assertClose` with hand-tuned tolerance is the entire toolchain. For our new modules we should add a `gradCheck(fn, params, eps=1e-3, tol=1e-2)` helper (see doc 06).

Conditional skip pattern (from `test/native.test.ts:13`):

```ts
if (typeof native.flashAttention === 'function') {
  // run test
} else {
  skip('flashAttention not available in CPU build');
}
```

We'll mirror this for transformer tests so they pass on CPU-only builds.

## `examples/xor.js` — the lone example

It demonstrates: build a 2-layer MLP, train with Adam, mean-squared-error loss, 1000 epochs. Uses the **JS file extension** (not TS) and imports from `../dist/index.js`. Two issues worth noting:

1. `new Adam(model.parameters(), 0.01)` — see optimizer section above. The 0.01 lr is silently ignored. It still converges because the default 6e-4 is sane for this tiny problem.
2. `loss.backward()` is called but `optimizer.zeroGrad()` is called *after* `optimizer.step()` (line 38–39) — this is the standard pattern but means **the first iteration has no preceding zeroGrad**. With Adam this doesn't matter because the parameters start at construction with empty grads, but it's a footgun if reused. We should use `optimizer.zeroGrad()` *before* the forward in our transformer training loop.

## What this means for the transformer

Recap of the integration seams we'll use:

| Seam | How we hook in |
|------|---------------|
| Tensor + autograd | Use as-is. Build modules out of `matmul`, `softmax`, `gelu`, `layerNorm`, `flashAttention`, `Embedding`, `crossEntropyLoss`. |
| Module system | Subclass `Module`. Use Proxy auto-registration. Add a `ModuleList` helper for the layer stack. |
| Init | Override `Linear` weight init for GPT-style N(0, 0.02). Keep `Embedding` init similar. Custom helper `Tensor.normal(shape, mean, std)` would be nice. |
| Optimizer | Use `Adam` as-is for AdamW. Add a tiny LR scheduler. Split params into decay/no-decay groups. |
| KV cache | Use `KvCache` as-is for generation. |
| Tests | Custom runner; add a `gradCheck` helper. |

End of deep dive. Continue to `02-gpt3-architecture.md` for what we're building, then `03-gap-analysis.md` for the diff between what we have and what we need.

---

### Self-review (for me, visible to you)

What I'd improve about this doc on a second pass: it's ~500 lines and assumes the reader will scan for relevant sections. The **critical landmines** are scattered (Adam constructor signature, ModuleList parameter registration, view's no-`-1`, embedding's JS-array indices, AdamW state keyed by id, no mask in flashAttention). I added a *Landmines* aggregate at the top of doc 03 (gap-analysis) so they're not buried; if you want them duplicated *here* at the top, say the word and I'll add a "Pitfalls reference" box. The depth is right for a reviewer who'll touch the code; for a casual reader doc 00 already gives the TL;DR.














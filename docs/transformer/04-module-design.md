# 04 — Module Design

Concrete designs for each new module, with shape contracts, parameter lists, and forward signatures. **Code shown is the intended API**, not necessarily compile-ready (that's the implementation step).

For every module we list:
- Constructor signature
- Parameters (shapes, init)
- Forward signature (input/output shapes)
- Notes on framework quirks

## 0. Helpers

### `init.ts`

```ts
import { Tensor } from '../tensor.js';

/** Sample N(mean, std) of given shape, mark as parameter (requiresGrad=true). */
export function initNormal(shape: number[], mean = 0, std = 0.02): Tensor {
  const t = Tensor.randn(shape);
  // randn is N(0,1); scale and shift in-place via existing ops:
  const scaled = mean === 0 ? t.mul(std) : t.mul(std).add(mean);
  scaled.setRequiresGrad(true);
  return scaled;
}

export function initZeros(shape: number[]): Tensor {
  const t = Tensor.zeros(shape);
  t.setRequiresGrad(true);
  return t;
}

export function initOnes(shape: number[]): Tensor {
  const t = Tensor.ones(shape);
  t.setRequiresGrad(true);
  return t;
}
```

**Note:** `mul(std)` allocates a new tensor — the original `randn` result becomes garbage. The new tensor is what we return.

### `module_list.ts`

`Module`'s Proxy doesn't recurse through arrays (see doc 03 landmine #4). We need a tiny helper:

```ts
import { Module, BaseParameter } from '../module.js';

export class ModuleList<M extends Module = Module> extends Module {
  modules_: M[];

  constructor(modules: M[]) {
    super();
    this.modules_ = modules;
    // Manually register so parameters() / namedParameters() walk them
    modules.forEach((m, i) => { (this as any)[`m_${i}`] = m; });
  }

  forEach(fn: (m: M, i: number) => void): void {
    this.modules_.forEach(fn);
  }

  get(i: number): M { return this.modules_[i]; }
  length(): number { return this.modules_.length; }
}
```

Why two storage paths (`modules_` array + `m_${i}` properties)? Because the Proxy auto-registers when we set `this.m_${i} = m`, which puts each module in `_modules` so `parameters()` and `namedParameters()` recurse through it. The `modules_` array is just so users can iterate ergonomically.

## 1. `LayerNormModule`

The framework has a *functional* `layerNorm(x, gamma, beta, eps)`; this module wraps it with parameters.

```ts
import { Module, Parameter } from '../module.js';
import { Tensor } from '../tensor.js';
import { layerNorm } from '../nn.js';
import { initOnes, initZeros } from './init.js';

export class LayerNormModule extends Module {
  gamma!: Parameter<Tensor>;
  beta!:  Parameter<Tensor>;
  eps:    number;

  constructor(nFeatures: number, eps = 1e-5) {
    super();
    this.gamma = new Parameter(initOnes([nFeatures]),  'gamma');
    this.beta  = new Parameter(initZeros([nFeatures]), 'beta');
    this.eps   = eps;
  }

  forward(x: Tensor): Tensor {
    return layerNorm(x, this.gamma.value, this.beta.value, this.eps);
  }
}
```

- **Input shape:** `[..., nFeatures]` — LayerNorm operates on the last dim.
- **Output shape:** same as input.
- **Parameters:** 2 — `gamma [C]`, `beta [C]`.

## 2. `Linear` (we're keeping the existing one)

The shipped `Linear` (nn.ts:8) uses Kaiming-uniform init. For GPT-3 we want N(0, 0.02). Two options:

- **(A)** Subclass and re-init after construction:
  ```ts
  class GPTLinear extends Linear {
    constructor(inFeatures: number, outFeatures: number, std = 0.02, bias = true) {
      super(inFeatures, outFeatures);
      // Replace existing tensors with new init
      const w = initNormal([inFeatures, outFeatures], 0, std);
      this.weight = new Parameter(w, 'weight');
      if (!bias) {
        // throw away the bias by replacing with a frozen zero tensor not added to params
        // (clunky; option B is cleaner if we want bias-free)
      }
    }
  }
  ```
- **(B)** Reimplement directly (~12 lines):
  ```ts
  export class Linear extends Module {
    weight!: Parameter<Tensor>;
    bias?:   Parameter<Tensor>;
    constructor(inF: number, outF: number, opts: { bias?: boolean; std?: number } = {}) {
      super();
      const { bias = true, std = 0.02 } = opts;
      this.weight = new Parameter(initNormal([inF, outF], 0, std), 'weight');
      if (bias) this.bias = new Parameter(initZeros([outF]), 'bias');
    }
    forward(x: Tensor): Tensor {
      const y = x.matmul(this.weight.value);
      return this.bias ? y.add(this.bias.value) : y;
    }
  }
  ```

**Recommendation:** option B in `src/nn/linear.ts`. It's clearer and gives us optional bias for residual projections that GPT sometimes uses bias-free. We don't replace the framework's `Linear`; we add a new one used only in transformer code.

## 3. `CausalSelfAttention`

```ts
import { Module, Parameter } from '../module.js';
import { Tensor } from '../tensor.js';
import { flashAttention, dropout } from '../nn.js';
import { Linear } from './linear.js';

export interface MHAConfig {
  nEmbed: number;     // C
  nHead:  number;     // H
  dropout: number;
  bias:   boolean;    // bias on QKV and proj
  residStdScale: number;  // for the residual-projection init = 0.02 / sqrt(2*n_layer)
}

export class CausalSelfAttention extends Module {
  qkv!:  Linear;
  proj!: Linear;
  cfg:   MHAConfig;

  constructor(cfg: MHAConfig) {
    super();
    if (cfg.nEmbed % cfg.nHead !== 0) throw new Error('nEmbed must be divisible by nHead');
    this.cfg = cfg;
    this.qkv  = new Linear(cfg.nEmbed, 3 * cfg.nEmbed, { bias: cfg.bias, std: 0.02 });
    this.proj = new Linear(cfg.nEmbed, cfg.nEmbed,    { bias: cfg.bias, std: cfg.residStdScale });
  }

  forward(x: Tensor): Tensor {
    const [B, T, C] = x.shape;
    const H = this.cfg.nHead;
    const D = C / H;

    // Project to Q,K,V in one matmul: [B,T,3C]
    const qkv = this.qkv.forward(x);

    // Split last dim into 3 contiguous chunks of size C using slice-by-view.
    // Framework has no slice op — use view + permute trick:
    // qkv: [B,T,3,C] → permute to [3,B,T,C] then take each chunk via view trick.
    const qkv4 = qkv.view(B, T, 3, C);                  // [B,T,3,C]
    const qkvP = qkv4.permute(2, 0, 1, 3).contiguous(); // [3,B,T,C]
    // Use `view` to peel off one tensor at a time. Since framework lacks slice,
    // we must allocate three tensors via toFloat32. Costly but correct.
    // → BLOCKER. See "Slicing" note below.

    // ... after slicing we have q,k,v: [B,T,C]
    // q.view(B,T,H,D).permute(0,2,1,3) → [B,H,T,D]
    // k same, v same
    // attn = flashAttention(q,k,v, scale=1/sqrt(D), causal=true) → [B,H,T,D]
    // out = attn.permute(0,2,1,3).contiguous().view(B,T,C)
    // y = this.proj(out)
    // y = dropout(y, cfg.dropout, !this.training)
    // return y
  }
}
```

### ⚠️ Slicing — the design problem

The framework has **no slice / index_select / chunk op** that's autograd-aware. We need to split a `[B, T, 3C]` tensor into three `[B, T, C]` tensors. Three approaches:

**Option A — Three separate Linear projections.** Don't fuse QKV. Cost: 3 matmul launches instead of 1. On the web backend that's irrelevant; on the native backend, modest. Pro: zero new code. Con: doesn't match GPT-2/3 reference implementations.

**Option B — Use the existing `permute` to put the "3" dim first, then `view` to split.** Doesn't quite work because `view` requires the result to share the underlying data layout, and after permute the strided tensor is non-contiguous in the slot we want. We'd need a `contiguous()` then a slice op.

**Option C — Add a `chunk(dim, n)` op to `web/ops.ts` (and call out to native if available).** ~40 lines for forward + backward in JS. On native this is `tensor.split()` if it exists; otherwise a Rust addition. **Recommendation:** add `chunk` as a small framework PR alongside the transformer PR. It's a generally useful op.

**Option D — Avoid splitting; do `Q = qkv[..., 0:C]` via a custom op.** Same cost as C.

**Decision recommendation:** **Option A for v1 of the model code** (three Linears for Q, K, V). It works today with zero framework changes. We can switch to fused QKV (Option C) as an optimization once the model is correct end-to-end.

Updated forward (Option A):

```ts
forward(x: Tensor): Tensor {
  const [B, T, C] = x.shape;
  const H = this.cfg.nHead;
  const D = C / H;

  const q = this.qProj.forward(x).view(B, T, H, D).permute(0, 2, 1, 3).contiguous();
  const k = this.kProj.forward(x).view(B, T, H, D).permute(0, 2, 1, 3).contiguous();
  const v = this.vProj.forward(x).view(B, T, H, D).permute(0, 2, 1, 3).contiguous();
  // q, k, v: [B, H, T, D]

  const scale = 1 / Math.sqrt(D);
  const attnOut = flashAttention(q, k, v, scale, true);     // [B, H, T, D]

  const merged = attnOut.permute(0, 2, 1, 3).contiguous()
                        .view(B, T, C);                      // [B, T, C]

  const y = this.proj.forward(merged);
  return dropout(y, this.cfg.dropout, !this.training);
}
```

- **Parameters:** 4 Linears (Q, K, V, proj) → 8 tensors with bias=true, 4 without. With C=384, that's ~600K params per attention block.
- **Input shape:** `[B, T, C]`. **Output shape:** `[B, T, C]`.
- **Note on `cfg.residStdScale`:** this only applies to `proj`'s weight (the residual stream output). Q/K/V weights get the standard 0.02.

## 4. `MLP`

```ts
import { Module } from '../module.js';
import { Tensor } from '../tensor.js';
import { gelu, dropout } from '../nn.js';
import { Linear } from './linear.js';

export interface MLPConfig {
  nEmbed: number;
  dropout: number;
  bias: boolean;
  residStdScale: number;
}

export class MLP extends Module {
  fc!:   Linear;   // [C → 4C]
  proj!: Linear;   // [4C → C]
  cfg:   MLPConfig;

  constructor(cfg: MLPConfig) {
    super();
    this.cfg  = cfg;
    this.fc   = new Linear(cfg.nEmbed, 4 * cfg.nEmbed, { bias: cfg.bias, std: 0.02 });
    this.proj = new Linear(4 * cfg.nEmbed, cfg.nEmbed, { bias: cfg.bias, std: cfg.residStdScale });
  }

  forward(x: Tensor): Tensor {
    let y = this.fc.forward(x);
    y = gelu(y);
    y = this.proj.forward(y);
    return dropout(y, this.cfg.dropout, !this.training);
  }
}
```

Could fuse the bias + GELU using `biasGelu(x, bias)` from `nn.ts:153` — saves an add. **Recommendation:** skip the fusion in v1 for code clarity; revisit if profiling shows it matters.

- **Input/Output:** `[B, T, C]`.
- **Parameters:** 4 (2 weights + 2 biases). Heavy: ~2× attention's parameter count (`4C·C` + `C·4C` = `8C²`).

## 5. `Block` (TransformerBlock)

```ts
export interface BlockConfig extends MHAConfig, MLPConfig {}

export class Block extends Module {
  ln1!:  LayerNormModule;
  attn!: CausalSelfAttention;
  ln2!:  LayerNormModule;
  mlp!:  MLP;

  constructor(cfg: BlockConfig) {
    super();
    this.ln1  = new LayerNormModule(cfg.nEmbed);
    this.attn = new CausalSelfAttention(cfg);
    this.ln2  = new LayerNormModule(cfg.nEmbed);
    this.mlp  = new MLP(cfg);
  }

  forward(x: Tensor): Tensor {
    x = x.add(this.attn.forward(this.ln1.forward(x)));   // x + attn(LN(x))
    x = x.add(this.mlp.forward(this.ln2.forward(x)));    // x + mlp(LN(x))
    return x;
  }
}
```

This is **pre-LN** (LN before each sublayer, not after the residual add). Matches GPT-2/3.

- **Input/Output:** `[B, T, C]`.
- **Parameters:** ~12C² + biases per block (8C² in MLP, 4C² in attention).

## 6. `GPT` (the full model)

```ts
import { Module, Parameter } from '../module.js';
import { Tensor } from '../tensor.js';
import { Embedding, dropout, crossEntropyLoss } from '../nn.js';
import { LayerNormModule } from './layernorm.js';
import { Block } from './block.js';
import { ModuleList } from './module_list.js';

export interface GPTConfig {
  vocabSize:  number;
  blockSize:  number;        // max context T
  nLayer:     number;
  nHead:      number;
  nEmbed:     number;
  dropout:    number;
  bias:       boolean;
}

export class GPT extends Module {
  cfg:    GPTConfig;
  tokEmb!: Embedding;
  posEmb!: Embedding;
  blocks!: ModuleList<Block>;
  lnf!:   LayerNormModule;

  constructor(cfg: GPTConfig) {
    super();
    this.cfg = cfg;
    const residStdScale = 0.02 / Math.sqrt(2 * cfg.nLayer);

    this.tokEmb = new Embedding(cfg.vocabSize, cfg.nEmbed);
    this.posEmb = new Embedding(cfg.blockSize, cfg.nEmbed);

    const blockCfg = {
      nEmbed: cfg.nEmbed, nHead: cfg.nHead,
      dropout: cfg.dropout, bias: cfg.bias,
      residStdScale,
    };
    const blocks: Block[] = [];
    for (let i = 0; i < cfg.nLayer; i++) blocks.push(new Block(blockCfg));
    this.blocks = new ModuleList(blocks);

    this.lnf = new LayerNormModule(cfg.nEmbed);

    // Optional: replace tokEmb/posEmb init with our N(0, 0.02) — see notes
  }

  /**
   * @param idx token indices, shape [B, T]
   * @param targets optional next-token targets, shape [B, T] (used for loss)
   * @returns { logits: [B, T, V], loss?: [1] }
   */
  forward(idx: number[][], targets?: number[][]): { logits: Tensor; loss?: Tensor } {
    const B = idx.length;
    const T = idx[0].length;
    if (T > this.cfg.blockSize) throw new Error(`seq len ${T} > blockSize ${this.cfg.blockSize}`);

    // Build position indices [[0..T-1], ...] B times
    const posIdx: number[][] = [];
    const row: number[] = []; for (let t = 0; t < T; t++) row.push(t);
    for (let b = 0; b < B; b++) posIdx.push(row);

    let x = this.tokEmb.forward(idx).add(this.posEmb.forward(posIdx));   // [B,T,C]
    x = dropout(x, this.cfg.dropout, !this.training);

    this.blocks.forEach((blk) => { x = blk.forward(x); });

    x = this.lnf.forward(x);                             // [B,T,C]

    // Tied head: logits = x @ tokEmb.weight^T → [B,T,V]
    const wT = this.tokEmb.weight.value.permute(1, 0).contiguous();   // [C, V]
    const logits = x.matmul(wT);                                       // [B,T,V]

    if (targets) {
      const loss = crossEntropyLoss(logits, targets);
      return { logits, loss };
    }
    return { logits };
  }
}
```

**Notes on the GPT class:**

- **Token + position embeddings sum.** Both are `Embedding(...)` so the sum is `[B,T,C] + [B,T,C]`. The position embedding is shared across batch (its weight `[T_max, C]` is looked up at the same indices for every row). Cost is negligible.

- **Tied output head.** `tokEmb.weight.value.permute(1,0).contiguous()` materializes a transposed copy *every forward pass*. Two costs:
  1. A new tensor allocation per forward (~`V * C * 4` bytes — for V=50K, C=384, that's 75MB per forward; **this is unacceptable for training**).
  2. The matmul backward's `gradB` flows back to the transposed view, but the original `tokEmb.weight` is what the optimizer updates — so we need the gradient to land on the original weight, not the transposed materialization.

  ⚠️ **This is a real design problem.** Two options:

  **Option A — Add a `matmul_at_b` op** that computes `x @ Bᵀ` without materializing Bᵀ. The web backend's matmul backward already does this internally (`rawTransposeLastTwo` in `web/ops.ts:87`); we just need to expose it. ~30 lines.

  **Option B — Don't tie embeddings in v1.** Use a separate `Linear(C, V, bias=false)` for the head. Cost: V·C extra parameters (75MB at the V=50K case). **For nano-GPT (vocab=65 chars), tied vs. untied is negligible.**

  **Recommendation:** Option B for v1 (just use a separate head Linear), document the savings from tying in doc 10 as a follow-up. If the user pushes back, we add `matmul_at_b`.

- **Final LayerNorm before the head** (GPT-2 / GPT-3 detail; the pre-LN structure means the residual stream coming out of the last block hasn't been normalized yet).

- **Dropout placement.** Embedding dropout is applied to `(tokEmb + posEmb)`. Per-block dropout lives inside `CausalSelfAttention.proj` and `MLP.proj`. There's no attention-weight dropout (we punted on it).

- **`forward(idx, targets?)`** returns both logits and (optionally) loss. The user can ignore loss for inference. Style matches nanoGPT's PyTorch code.

## 7. Parameter count sanity check

For `GPTConfig { vocabSize=65 (char), blockSize=256, nLayer=6, nHead=6, nEmbed=384, bias=true }`:

| Component | Params |
|-----------|--------|
| tokEmb | 65 · 384 = 25K |
| posEmb | 256 · 384 = 98K |
| Per block: ln1 (γ+β) | 768 |
| Per block: attn (qkv 3·384² + biases + proj 384² + bias) | 4·384² + 4·384 = 591K |
| Per block: ln2 | 768 |
| Per block: mlp (384→1536 + 1536→384, with biases) | 2·4·384² + 4·384 + 384 = 1.18M |
| Per block total | ~1.78M |
| 6 blocks | 10.7M |
| Final LN | 768 |
| Head (untied, separate Linear with bias=false) | 65 · 384 = 25K |
| **Total** | **~10.85M** |

This is the right ballpark for a tiny GPT trainable on a CPU/MPS in minutes-to-hours.

## 8. KV-cache integration (inference)

For generation we want incremental decoding. The framework provides `KvCache.decodeStep(q, k, v, scale)` for *single-token* decoding.

Plan: add a `forwardWithCache(token: number[][], cache: BlockKvCache)` method to `Block` that:
1. Computes `q, k, v` for the *new token only* (T=1 in the QKV).
2. Calls `cache.decodeStep(q, k, v, scale)` to get the attended output for the new position. This internally appends `k, v` to the cache and attends across all cached positions plus the new one.
3. Returns the output `[B, H, 1, D]` reshaped to `[B, 1, C]`, then runs the residual + MLP path.

`GPT` would maintain a `BlockKvCache` per block in a generation context (a small wrapper around `KvCache[]`). See doc 05 for the full generation loop.

---

### Self-review

I considered making `GPT` a single file vs. one file per module. One file per module makes individual unit testing easier (can mock siblings), and it matches how nanoGPT/transformers code is usually organized for review. Keeping the split.

The biggest risk in this doc is the "tied embeddings" punt — Option B is *easy* but breaks fidelity to GPT-3. I've called it out explicitly in doc 10 as Q3 so we don't ship without acknowledging it. The slicing decision (Option A: three separate Q/K/V Linears) is also documented.

What I'd add on a second pass: per-module **shape assertions** in pseudocode form (`assert q.shape === [B, H, T, D]`). They'd help reviewers reason about the chain. I'm not adding them inline because they'd swell the doc; instead doc 06 (`testing-strategy.md`) covers shape testing as a first-class concern.








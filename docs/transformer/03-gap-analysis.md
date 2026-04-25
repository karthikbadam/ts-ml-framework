# 03 — Gap Analysis

What the framework already provides ✓, what we need to build ✗, and what is on the fence ⚠️. Reviewers: this is the doc to scrutinize. If anything in the "✓ already there" column is mis-classified, the implementation plan in doc 04 will be wrong.

## Cheat-sheet

| Layer | Component | Status | Where |
|-------|-----------|--------|-------|
| **Tensor** | Allocation, indexing, broadcasting | ✓ | `src/tensor.ts`, `src/web/store.ts` |
| | `matmul` (batched, broadcast batch dims) | ✓ | `tensor.ts:208`, web `ops.ts:897` |
| | `permute`, `view`, `contiguous` | ✓ | tensor.ts:193-203 |
| | Gaussian init `randn(...).mul(std)` | ✓ | tensor.ts:92 |
| | Helper for **N(0, 0.02) init** | ✗ | trivial wrapper, doc 04 |
| **Activations** | `gelu` | ✓ | nn.ts:81 |
| | `relu`, `sigmoid`, `tanh` | ✓ | tensor.ts/nn.ts |
| | `softmax(x, dim)` | ✓ | nn.ts:77 |
| **Normalization** | `LayerNorm` (functional) | ✓ | nn.ts:157 |
| | **`LayerNorm` Module wrapper** with γ/β params | ✗ | trivial wrapper, doc 04 |
| | `RMSNorm` | ✗ | not needed for GPT-3 |
| **Embeddings** | `Embedding(vocab, dim)` | ✓ | nn.ts:46 |
| | Indices as `number[][]` (not Tensor) | ⚠️ | API quirk; we adapt around it |
| | **Position embedding** (just reuse `Embedding`) | ✗→✓ | wrap in GPT model class |
| **Attention** | `flashAttention(q, k, v, scale, causal)` shape `[B,H,T,D]` | ✓ | nn.ts:107 |
| | **`MultiHeadAttention` Module wrapper** | ✗ | doc 04 |
| | **Attention dropout** (post-softmax weights) | ✗ | not exposed; recommend skip — see below |
| | **Padding-aware mask** (non-causal) | ✗ | only `causal` flag; see below |
| **Loss / heads** | `crossEntropyLoss(logits, targets: number[][])` | ✓ | nn.ts:90 |
| | **Tied embedding head** | ✗→trivial | `x.matmul(emb.weight.permute(1,0))` |
| **Optimizer** | AdamW (decoupled decay) | ✓ | optimizer.ts:38 (already AdamW) |
| | Built-in global gradient clipping | ✓ | `step(maxGradNorm)` |
| | **Param groups (decay vs no-decay)** | ✗ | use two `Adam` instances |
| | **LR scheduler (warmup + cosine)** | ✗ | tiny class, doc 05 |
| **Module system** | Auto-register submodules / params | ✓ | module.ts Proxy |
| | **`ModuleList`** for repeated blocks | ✗ | tiny helper, doc 04 |
| | `train()`/`eval()` mode flag | ✓ | module.ts:61 |
| **Inference** | `KvCache` with int8 quant option | ✓ | nn.ts:112 |
| | **`generate(prompt, maxNewTokens, sampler)`** loop | ✗ | doc 05 |
| | `argmax` / top-k / top-p sampling | ✗ | implement in JS over `toFloat32()` |
| **Data** | Tokenizer | ✗ | open question (doc 10) |
| | Sequence dataloader (`get_batch(split)`) | ✗ | doc 05 |
| **Tests** | `assert`, `assertClose`, `section`, `skip` | ✓ | test/helpers.ts |
| | **Numerical gradient checker** | ✗ | useful addition, doc 06 |
| **Mixed precision** | `GradScaler` API | ✓ but no FP16 path | optimizer.ts:72 |

## Landmines (read before writing any code)

These are non-obvious behaviors of the existing framework that would cause hours of confusion if discovered while debugging. They are **not bugs to fix** — they are the contract we're working against.

1. **`new Adam(params, lr)` silently ignores `lr`.** Constructor signature is `(params, opts)`. Always pass `{ lr: ... }`. (`optimizer.ts:46-50`, exemplified by the buggy `examples/xor.js:25`.)

2. **`Embedding.forward` takes `number[][]`, not a Tensor.** Token indices live in JS-land. Implication: when implementing the GPT model, the input is a JS array of arrays, not a Tensor. (`nn.ts:59`)

3. **`crossEntropyLoss` likewise takes JS targets** (`number[][]`). Shape constraint: `BT × 1`. Internally flattened. (`nn.ts:90-100`)

4. **`Module` does NOT auto-register children inside arrays / objects / Maps.** `this.blocks = [b1, b2, ...]` registers the array (which is *not* a Module so the Proxy ignores it entirely) — `block.parameters()` returns nothing. **You must either** (a) assign each child as a separate property `this.block_0 = ...` or (b) use a `ModuleList` helper (doc 04) that overrides `parameters()` and `namedParameters()`.

5. **`view(...)` does not support `-1`** in the web backend. Either compute the shape explicitly or call `contiguous()` first and pass exact dims.

6. **`flashAttention` has no mask argument** other than the boolean `causal`. For padding-aware fine-tuning we either (a) pre-pad to fixed length and accept the wasted compute, (b) pack sequences with no pad tokens (use `<eos>` resets), or (c) implement a non-flash attention path in TS that takes a mask. **Recommendation:** for pretraining and SFT on packed sequences we use `causal=true` as-is; for any masked-language-style loss we add a manual attention path (~30 lines, doc 04).

7. **`flashAttention` has no attention-dropout.** GPT-3 uses 0.1 on the post-softmax weights. We have two options: (a) skip — modern public GPT clones (nanoGPT) often do, and the effect at our scale is small; (b) implement a TS-side attention for training (slower but exposes the mask). **Recommendation:** skip in v1, add a flag in v2.

8. **`Adam.step()` mutates `param.value` in place** (web `optimizer.ts:49`). If we ever assign a new tensor to `param.value`, the optimizer state (m, v) becomes orphaned because it's keyed by tensor id. **Never replace `param.value` post-construction.**

9. **The tape is single-shot.** After `loss.backward()`, the tape is cleared. Cannot call `backward()` twice; cannot do double-backward, gradient checkpointing, or higher-order grads. For RLHF we need to be careful about computing log-probs *with* and *without* gradients — see doc 07.

10. **Tests import from `../dist/index.js`.** Always `npm run build` first. The native loader runs at module-init time, so on a CPU-only system without the prebuilt addon the suite errors before any test runs. **Recommendation:** add a parallel `index.web.ts` test path (or a `WEB_BACKEND=1` env switch) so the transformer code can be exercised without native binaries.

11. **`SGD.step()` is broken-ish** (replaces `param.value` with a fresh Tensor that doesn't carry `requiresGrad`). Don't use SGD; we don't need it.

12. **`logsoftmax = softmax(x).log()`** (nn.ts:167) — this is numerically poor for very negative logits. For PPO/GRPO we'll need stable per-token log-probs; recommend implementing a proper `log_softmax` that does `x - logsumexp(x, dim)` directly. ~10 lines.

## What we will *add* to the framework

Strictly minimal. Nothing in `src/native/` (Rust). Nothing in `src/web/ops.ts`. Everything goes in **new files** that import the existing primitives.

```
src/
  nn/
    layernorm.ts     ← LayerNormModule (wraps nn.layerNorm)
    mha.ts           ← CausalSelfAttention (wraps flashAttention)
    mlp.ts           ← MLP (Linear → gelu → Linear)
    block.ts         ← TransformerBlock (LN, MHA, MLP, residuals)
    gpt.ts           ← GPT model (embeddings + blocks + final LN + tied head)
    init.ts          ← initNormal_(t, std), initZero_(t)
    module_list.ts   ← ModuleList helper
  optim/
    schedule.ts      ← CosineWarmup scheduler
    param_groups.ts  ← split decay vs no-decay
  data/
    tokenizer.ts     ← interface; concrete impls (char, BPE) — see doc 10
    dataloader.ts    ← get_batch(split, B, T)
  generation/
    sampler.ts       ← greedy / temperature / top-k / top-p
    generate.ts      ← generate(prompt, maxNewTokens, sampler)
  rlhf/
    sft.ts           ← supervised fine-tune helper
    reward_model.ts  ← scalar-head wrapper around GPT
    ppo.ts           ← PPO trainer (doc 08)
    grpo.ts          ← GRPO trainer (doc 09)
    log_probs.ts     ← stable per-token log-prob for sequences

test/
  transformer.test.ts        ← shapes, parameter counts, forward determinism
  attention.test.ts          ← MHA equivalence to a manual reference
  generation.test.ts         ← sampler shapes, generate-then-loss roundtrip
  rlhf.test.ts               ← reward-model shape, ppo-step direction, grpo group-relative
examples/
  train_gpt.ts               ← character-level tiny GPT trainer
  generate_gpt.ts            ← load a checkpoint, generate
docs/transformer/            ← this directory (already created)
```

No changes to existing files. The only edit we may need to existing code is in `src/index.ts` / `src/index.web.ts` to **re-export** the new modules — and that's optional (the user can import from subpaths).

## Risks and unknowns

| Risk | Severity | Mitigation |
|------|---------|-----------|
| `flashAttention` numerics drift on web vs native backend | Medium | Add a parity test (doc 06) that runs both (when available) and asserts assertClose. |
| Web backend matmul is O(BHTD²) JS — too slow for nano-GPT (10M params, ctx 256) | Medium | Web backend is for correctness/portability; pretraining requires native. Document this. |
| Memory (Float32Array allocation per op) — long contexts may OOM | Low at our scale | At nano size and ctx=256, peak is ~50MB. Larger requires native. |
| Tape clears after `backward()` blocks RLHF "compute logprobs both with and without grads" pattern | Medium | Use **two separate forward passes** (one in `tape.enabled=false` mode for ref-policy logprobs, one in tape mode for current policy). Use `noGradStart()/noGradEnd()` exposed in `web/native.ts`. |
| Single-process means rollouts and updates serialize | Low (this is fine for v1) | Document; multi-process is out of scope |
| Loss for autoregressive LM uses `crossEntropyLoss(logits, targets: number[][])` — but the API allocates and flattens internally; no obvious way to mask-out positions | Low | All positions count equally for pretraining; for SFT we'll need a per-token loss → see doc 07 (it's straightforward via `logsoftmax + gather + mean`). |

## What is *not* a gap

Worth saying explicitly:

- **AdamW** — already implemented (decoupled decay = AdamW). No new optimizer needed.
- **Gradient clipping** — built into `Adam.step(maxGradNorm)`.
- **GELU** — already exact erf form.
- **Causal attention** — already correct (`flashAttention(..., causal=true)` masks `j > i`).
- **KV cache** — already implemented including int8 quant.
- **Backward through everything we use** — every op we need has a complete autograd implementation in `web/ops.ts`.

This is a **lot** less greenfield than it might look from the outside.

---

### Self-review

I tightened this doc once already by promoting "Landmines" from buried bullet points to a numbered list at the top. Two more things bother me:

(a) The "Risks and unknowns" table mixes runtime risks (perf) with correctness risks (numerics). For a reviewer, severity ≠ urgency. I'm leaving it because the *Mitigation* column makes it actionable.

(b) The `What we will add` tree is prescriptive — a reviewer might disagree with the directory layout (e.g. flat `src/transformer.ts` instead of `src/nn/*.ts`). I'm flagging it explicitly in `10-open-questions.md` as Q4. Good.

The doc now functions as the source of truth for "what is the work?" — which is the point.





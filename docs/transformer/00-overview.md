# GPT-3 Style Transformer — Review Pack

> **Status:** planning / review only. No code in `src/` is changed by this pack.
> **Reference architecture:** GPT-3 (decoder-only, pre-LN, learned absolute position embeddings, GELU MLP, tied embeddings, AdamW with warmup→cosine decay).

This directory contains a deep walkthrough of the existing framework and a concrete, reviewable plan for adding a GPT-3 style transformer. It is split across files so each can be reviewed independently:

| # | File | What's inside |
|---|------|----------------|
| 0 | `00-overview.md` | This file. Read first. |
| 1 | `01-framework-deep-dive.md` | File-by-file walkthrough of `src/`, `src/web/`, tests, examples. Function-level explanations. |
| 2 | `02-gpt3-architecture.md` | The exact GPT-3 architecture we're targeting. Shapes, inits, hyperparams, ablations. |
| 3 | `03-gap-analysis.md` | What the framework already provides vs. what we still need to build. |
| 4 | `04-module-design.md` | Concrete module designs (`CausalSelfAttention`, `MLP`, `Block`, `GPT`) with shape contracts. |
| 5 | `05-training-and-generation.md` | Pre-training loop (AdamW, cosine LR, grad clip, mixed precision) and KV-cache generation. |
| 6 | `06-testing-strategy.md` | Test files to add and what each one verifies. |
| 7 | `07-rlhf-overview.md` | Why RLHF, the SFT → RM → RL pipeline, KL-anchoring intuition, what the framework is missing. |
| 8 | `08-ppo-design.md` | PPO-on-LMs design: actor/critic/reference policies, advantages, clipped surrogate, value loss, KL penalty. |
| 9 | `09-grpo-design.md` | GRPO design (DeepSeek R1 / RLVR-style): no critic, group-relative advantages, verifiable rewards. |
| 10 | `10-open-questions.md` | Decisions I want your input on before any code is written. |

---

## TL;DR

The repo is **further along than it looks**:

- `Tensor` + autograd, `matmul`, `softmax`, `gelu`, `layerNorm`, `flashAttention(Q,K,V, scale, causal)`, `crossEntropyLoss`, `Embedding`, `Adam` (with weight decay = AdamW), gradient clipping, `GradScaler`, and `KvCache` are **already implemented** in both the native (Rust) backend and the pure-JS `web/` fallback.
- The big missing pieces are not low-level kernels. They are **module wrappers and a training/generation harness**: `MultiHeadAttention` block (currently you'd call `flashAttention` directly), positional embeddings, the GPT block / model classes, an LR scheduler, a tokenizer-agnostic dataloader, and a sampling loop.

A modest GPT-3-style nano model (~10M params, 6 layers × 6 heads × 384 dim, ctx 256, char- or BPE-tokenized) can be built on top of what exists today **without touching Rust**.

## What I recommend reviewing first

1. `03-gap-analysis.md` — if you disagree with what I'm calling "missing," everything downstream changes.
2. `04-module-design.md` — module shapes and forward signatures. This is where bugs hide.
3. `07-open-questions.md` — four decisions I need from you (tokenizer choice, parameter init scheme, dropout policy, weight tying mechanism).

## The full pipeline these docs cover

```
              docs 02–06                docs 07–09
   ┌────────────────────────────┐   ┌────────────────────────┐
   │  pretrain (next-token CE)  │   │  SFT  →  RM  →  PPO    │   ← classic 3-stage RLHF
   │     on raw token corpus    │   │              GRPO      │   ← critic-free variant
   └────────────────────────────┘   └────────────────────────┘
            uses GPT model              reuses GPT model +
            + AdamW + KvCache           adds reward model,
                                        ref/old policies, KL
```

`07-rlhf-overview.md` is the bridge: it explains how the same `GPT` module from doc 04 plays each of the four roles (policy, ref policy, old policy, value head host) and what extra plumbing is needed (multi-pass forward, log-prob computation, sequence-level rewards, on-policy rollouts).

## What's deliberately out of scope here

- Distributed / multi-GPU training (the framework is single-process)
- Mixture-of-experts, sparse attention, FlashAttention-2 IO-aware tiling (the existing `flashAttention` is a straightforward implementation; tiling lives in the Rust backend if at all)
- BPE tokenizer training from scratch — see `07-open-questions.md` for the recommendation
- Loading external GPT-2 / GPT-3 checkpoints — possible later, not part of this plan

## Conventions in these docs

- **Shape notation:** `[B, T, C]` = batch × time × channels. For attention internals: `[B, H, T, D]` (H heads, D head dim, with `H*D = C`).
- **Citations** to source files use `path/to/file.ts:line`.
- **Code snippets** show the *intended API*, not necessarily what compiles today.

# 02 — GPT-3 Style Architecture (the reference)

This doc pins down exactly what "GPT-3 style" means in this plan. We're not training the 175B model — we're targeting the **architectural recipe** (Brown et al., 2020) at sizes that make sense for a TS framework on a single GPU/CPU. Everything in docs 03–05 will reference this spec.

## The model in one diagram

```
input_ids: [B, T] (int)         positions: 0..T-1
       │                            │
       │                            │
       ▼                            ▼
  Embedding(V, C)             Embedding(T_max, C)     ← learned absolute positions
       │  [B,T,C]                   │  [B,T,C]
       └────────── + ───────────────┘
                   │
                   ▼   (optional embed dropout, GPT-3 uses 0.1)
              ┌────────┐
              │  Block │  × n_layer
              └────────┘
                   │
                   ▼
              LayerNorm           (final pre-LN)
                   │  [B,T,C]
                   ▼
            Linear(C → V)         (tied to token embedding: weight = embed.weight^T)
                   │  [B,T,V]
                   ▼
              softmax/CE         (cross-entropy vs. next-token target)
```

A **Block** (pre-LN variant, which is GPT-2/3):

```
x  ──┬──→ LN ──→ CausalSelfAttention ──→ + ──→ ──┐
     │                                  │       │
     └──────────────────────────────────┘       │
                                                ▼
                                  ──→ LN ──→ MLP ──→ +  ──→ y
                                                │       │
                                                └───────┘
```

## CausalSelfAttention — what it computes

Given `x: [B, T, C]`:

```
qkv  = x @ W_qkv + b_qkv         W_qkv: [C, 3C]      → [B, T, 3C]
q, k, v = split(qkv, 3, dim=-1)                       → 3 × [B, T, C]
q = q.view(B, T, H, D).permute(0,2,1,3)               → [B, H, T, D]
k = ...                                                → [B, H, T, D]
v = ...                                                → [B, H, T, D]
out = flashAttention(q, k, v, scale=1/√D, causal=true) → [B, H, T, D]
out = out.permute(0,2,1,3).contiguous().view(B, T, C)  → [B, T, C]
out = out @ W_proj + b_proj                            → [B, T, C]
```

Where `H = num_heads`, `D = C / H`. GPT-3 uses `H = C / 64` (so `D = 64`) at all scales. Notes:

- **Single fused QKV projection** is the common implementation choice (not three separate Linears) — saves a matmul launch and matches the original GPT-2/3 code.
- **The split + reshape + permute dance** is so each head sees `[B, T, D]` slices. The framework's `permute` is cheap; the subsequent `contiguous()` materializes once.
- **`flashAttention(causal=true)` already applies the lower-triangular mask** internally (web `ops.ts:1171-1173`). We don't build the mask ourselves.
- **Attention dropout** (on the post-softmax weights) is *inside* the attention op in vanilla GPT-3 (drop on attn weights, p=0.1). Our `flashAttention` doesn't expose this. Two options: (a) skip attention dropout (the GPT-2 code in nanoGPT actually has it but at p=0; not catastrophic to drop), or (b) implement a non-flash attention path in TS for training and only use `flashAttention` for inference. **Recommendation:** skip it for v1, add a flag later. See doc 03.
- **Residual dropout** (on the projection output, p=0.1) — straightforward, applied after `W_proj`.

## MLP — what it computes

```
y = x @ W_fc  + b_fc      W_fc:   [C, 4C]   → [B, T, 4C]
y = gelu(y)                                  → [B, T, 4C]
y = y @ W_proj + b_proj   W_proj: [4C, C]   → [B, T, C]
y = dropout(y, p_resid)                      → [B, T, C]
```

GPT-3 uses **4× expansion** universally. GELU is the exact erf-based form (matches the framework's `gelu`).

## The Block (pre-LN)

```
def block_forward(x):
    x = x + sa_drop(self.attn(self.ln1(x)))   # sa_drop: residual dropout
    x = x + mlp_drop(self.mlp(self.ln2(x)))
    return x
```

Pre-LN means LayerNorm is applied to the *input* of each sublayer, not after the residual add. Matters for stability — GPT-3 paper says training without it diverges at scale. We'll use pre-LN unconditionally.

## Token + position embeddings

```
tok_emb  = Embedding(vocab_size, n_embed)         # [V, C]
pos_emb  = Embedding(max_seq_len, n_embed)         # [T_max, C]
x = tok_emb(input_ids) + pos_emb([[0..T-1]] * B)  # [B, T, C]
x = dropout(x, p_embd)                             # GPT-3: 0.1
```

GPT-3 uses **learned absolute** position embeddings (not sinusoidal, not RoPE, not ALiBi). Period. We'll match that for now and note RoPE as a later extension in doc 10.

## Final layer — tied embeddings

GPT-2/3 ties the output projection's weight to the token embedding:

```
logits = layernorm(x) @ tok_emb.weight^T   # [B, T, V]
```

i.e. there's no separate `lm_head` parameter. This **halves the parameter count of the embedding/unembedding layer** at typical V (50K) × C (768) sizes. Implementation in this framework: re-use `tok_emb.weight` directly via `matmul` against its transpose. We don't need a separate `Linear`.

## Initialization (GPT-3 paper, §B)

| Tensor | Init |
|--------|------|
| Token embeddings | N(0, 0.02) |
| Position embeddings | N(0, 0.01) — note the smaller std |
| Linear weights (general) | N(0, 0.02) |
| LayerNorm gamma | 1 |
| LayerNorm beta | 0 |
| Biases | 0 |
| **Residual projections** (the second matmul of attn and MLP) | N(0, 0.02 / √(2·n_layer)) |

That last row matters: it scales down the residual contributions so the residual stream variance doesn't blow up with depth. In implementation:

```ts
// after creating each block:
init_residual_(block.attn.proj.weight, std = 0.02 / Math.sqrt(2 * n_layer));
init_residual_(block.mlp.proj.weight,  std = 0.02 / Math.sqrt(2 * n_layer));
```

We need a small `init_normal(tensor, mean, std)` helper because the framework only ships `randRange` (uniform). Two-line implementation: `randn(shape).mul(std).add(mean)` with `setRequiresGrad(true)`. See doc 04.

## Hyperparameters (GPT-3 family + our targets)

| Model | n_layer | n_embed | n_head | n_params | Trainable here? |
|-------|---------|---------|--------|----------|-----------------|
| GPT-3 Small | 12 | 768 | 12 | 125M | No (too big for single CPU) |
| GPT-3 Medium | 24 | 1024 | 16 | 350M | No |
| GPT-3 Large | 24 | 1536 | 16 | 760M | No |
| **nanoGPT-tier** | **6** | **384** | **6** | **~10M** | **Yes** ← v1 target |
| Tiny test | 2 | 64 | 2 | ~50K | Yes (used in unit tests) |

We'll parameterize a `GPTConfig` so the same code runs at all sizes.

```ts
interface GPTConfig {
  vocabSize:   number;
  blockSize:   number;   // a.k.a. context length T_max
  nLayer:      number;
  nHead:       number;
  nEmbed:      number;   // C; D = C / nHead
  dropout:     number;   // residual + embedding dropout (set 0 for inference)
  biasInLinear:boolean;  // GPT-2 uses bias=true; you can set false for slight perf
}
```

## Training hyperparameters (GPT-3 paper)

| Knob | Value | Notes |
|------|-------|-------|
| Optimizer | AdamW | β1=0.9, β2=0.95, eps=1e-8 |
| Weight decay | 0.1 | Applied to weights only (not biases or LN γ/β) |
| Peak LR | 6e-4 (Small) — 1.6e-4 (175B) | Scaled with size |
| Warmup | linear, ~375M tokens | We'll use ~2000 steps |
| Decay | cosine to 10% of peak | Over the full training horizon |
| Grad clipping | 1.0 (global L2) | Available out-of-the-box via `Adam.step(maxGradNorm=1.0)` |
| Batch size (tokens) | 0.5M → 3.2M | We'll use 8 sequences × 256 tokens = 2048 tokens |
| Dropout | 0.1 throughout | Some implementations omit; we default to 0.1 with override |

## Loss

```
logits[:, :-1, :].view(B*(T-1), V)    # exclude last position (no target)
targets = input_ids[:, 1:]            # shift left
loss = crossEntropyLoss(logits, targets)
```

Standard next-token prediction. The framework's `crossEntropyLoss(logits, targets: number[][])` matches this signature **except** that targets are JS-side `number[][]` — so we pass `Array.from(input_ids.slice(:,1:))`. Doc 05 covers the data loader that produces `input_ids` and the targets together.

## What we are NOT doing (vs. real GPT-3)

| Feature | Reason for skipping |
|---------|---------------------|
| Sparse / locally-banded attention (every other layer in 175B) | Not needed at our scales; framework lacks the kernels |
| BPE tokenizer trained on Common Crawl | We'll either use char-level or import a pre-built tokenizer (doc 10) |
| Mixed precision (bf16) | Framework is FP32 only |
| ZeRO / pipeline parallel | Single-process |
| Gradient checkpointing | Tape doesn't support it (web/tape.ts:21–67 clears the tape after one backward) |
| Learning-rate warmup-resume from checkpoint | Out of scope for v1 |

Net: we're building **architectural-faithful GPT-3** at small scale, not a re-implementation of the training infra.

---

### Self-review

This file states the spec but doesn't motivate the *choices* enough — a future maintainer might wonder why "pre-LN" or "tied embeddings." I considered adding a "why each choice" column but it would balloon the doc; for a reviewer who already knows the literature, the references in the GPT-3 paper plus the parenthetical "matters for stability" comments are sufficient. The diagrams compress the model nicely; the hyperparameter table covers the bridge to doc 05. I'll leave it tight rather than padding.





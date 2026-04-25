# 10 — Open Questions for Review

Decisions I'd like your input on before any code is written. I've made a recommendation for each so we can default to it if you agree, but every one of these is reversible — they shape the v1 implementation, not the long-term design.

---

## Q1. Tokenizer: char-level, byte-BPE, or import?

**Why this matters:** the tokenizer choice determines vocab size (which determines embedding/head parameter count and final-layer matmul cost), and it changes what data we can train on without preprocessing.

**Options:**

- **(a) Char-level** — `vocab ≈ 65–256`. Trivial to implement (`Set<char>`). Trains well on Tinyshakespeare. Generalizes poorly to subword-rich corpora (long sequences, can't reuse public weights).
- **(b) byte-BPE** trained on a small corpus — `vocab = 1k–8k`. We'd need to ship a BPE trainer (~200 LOC). Lets us match nanoGPT setups.
- **(c) Import a pre-trained tokenizer** (GPT-2's, e.g. via `tiktoken` shipped as JSON). `vocab = 50257`. Largest realistic at our compute budget; matches public checkpoints if we ever load them.
- **(d) Defined interface, plug both** — `interface Tokenizer { encode, decode, vocabSize }`, ship char-level as default, BPE as optional.

**Recommendation:** **(d)** with char-level as the default for v1. It keeps the demo path simple and lets us swap in BPE later without touching the model code. 1 day of work for the interface + char tokenizer; BPE can be a follow-up.

---

## Q2. Tied embeddings: implement now or punt?

**Why this matters:** GPT-3 ties `lm_head.weight` to `tokEmb.weight^T`. Doing this naively (materializing the transpose every forward) costs ~75MB allocation per step at V=50K. We need a `matmul_at_b` op (matmul against a transposed B without materializing) to do tying right.

**Options:**

- **(a) Tie now**, add `matmul_at_b` to the framework (~30 LOC web + Rust additions if we want native).
- **(b) Don't tie in v1**, use a separate `Linear(C, V)` for the head. At our nano scale (vocab=65) the param savings are negligible.

**Recommendation:** **(b) for v1**. We're not loading public checkpoints. Add `matmul_at_b` and tying when we move to vocab=50K (i.e. once we adopt BPE).

---

## Q3. Init strategy: override Linear or add a new one?

**Why this matters:** the framework's `Linear` uses uniform Kaiming init (~`±1/√fan_in`). GPT-3 uses N(0, 0.02). We have to override this somewhere.

**Options:**

- **(a) Subclass** — `class GPTLinear extends Linear { /* re-init weight */ }`.
- **(b) Add a new** `Linear` in `src/nn/linear.ts` that takes init parameters in the constructor.
- **(c) Patch the existing** `Linear` to accept an init option. (Backwards compatible if the option has a default.)

**Recommendation:** **(b)**. Subclasses are awkward in JS (have to override post-construction), and patching shipped code is more invasive than necessary. A purpose-built `Linear` for the transformer is clean.

---

## Q4. Directory layout for new code

**Options:**

- **(a) Flat** — `src/transformer.ts`, `src/rlhf.ts`. Pros: easy to find. Cons: large files (~2000 LOC for the transformer alone).
- **(b) Subdirs** — `src/nn/{linear,layernorm,mha,mlp,block,gpt}.ts`, `src/optim/`, `src/data/`, `src/rlhf/`. Pros: smaller files, easier review. Cons: more files, more imports.
- **(c) Single new top-level `src/transformer/`** with a flat structure inside.

**Recommendation:** **(b)**. Doc 03 specifies it concretely; it scales to RLHF code which has independent concerns. Each file under 250 LOC.

---

## Q5. RLHF ordering: PPO or GRPO first?

**Options:**

- **(a) GRPO first**, PPO follow-up. Doc 09 makes this case. Faster to working demo (verifier task), fewer modules.
- **(b) PPO first**, GRPO follow-up. Closer to canonical RLHF (InstructGPT). Demonstrates value-model training.
- **(c) Ship both at once** — they share most utilities (clamp/min/log_softmax/gather). ~530+310 LOC, doable.

**Recommendation:** **(a)** for the v1 PR, **(c)** as the medium-term goal. If we ship one, GRPO has fewer moving parts and demonstrates the alignment principle equally well.

---

## Q6. Web-backend testing for the transformer

**Why this matters:** the existing test suite imports from `../dist/index.js` which loads the **native** backend. On systems without a prebuilt `.node` file, even pure-TS tests fail. The web backend (`index.web.ts`) is a complete reimplementation in JS.

**Options:**

- **(a) Status quo** — tests run on native only. CI uses the prebuilt CUDA/CPU images.
- **(b) Add a parallel test path** — `WEB_BACKEND=1 npm test` swaps the import to `../dist/index.web.js`. Same tests run; some may need backend conditional skips for things only on native.
- **(c) Always run both** in CI for the new transformer test files.

**Recommendation:** **(b)**. Web-backend coverage is the only way to keep the transformer code portable — if a future change accidentally relies on a native-only op, we'd find out only at deploy time. ~20 LOC change in `test/run.ts` to switch import paths based on env.

---

## Q7. Mixed-precision training in v1?

**Why this matters:** the framework has `GradScaler` wired but is FP32-only end to end. Adding FP16/BF16 storage and casts is a several-day project (kernel, cast ops, store mods) and is genuinely useful for larger models, but doesn't change the architectural correctness story.

**Options:**

- **(a) FP32 only in v1.** Document as a follow-up.
- **(b) Add bf16 path simultaneously.** Substantial extra work in the Rust backend.

**Recommendation:** **(a)**. We're at 10M params; FP32 is plenty fast on a CPU/GPU at this scale.

---

## Q8. Slicing op (`chunk` / `split`) — add now?

**Why this matters:** for fused QKV projection in attention (doc 04 §3), we need to split a `[B, T, 3C]` tensor into three `[B, T, C]` tensors. The framework lacks any slice op.

**Options:**

- **(a) Skip fusion**, use 3 separate Q/K/V Linears. Identical numerics, ~3× kernel launches. Web backend doesn't care; native backend pays slightly.
- **(b) Add `chunk(dim, n)`** to the framework. ~40 LOC web + Rust if we want both backends. General-purpose op, useful elsewhere.

**Recommendation:** **(a) in v1**, **(b) as a generic framework PR** later. The gain from fusion at our scale doesn't justify a framework op addition in the same PR as the model.

---

## Q9. Save / load format

**Why this matters:** doc 05 punts on this. We need *something* in v1 (otherwise long training runs can't be resumed).

**Options:**

- **(a) JSON of {name → {shape, data: number[]}}**. Trivial; ~40MB for nano-GPT, slow to parse.
- **(b) Custom binary** — concatenated Float32Array buffers with a header. ~10MB, fast.
- **(c) safetensors format**. Standard, works with HF. ~150 LOC for our writer/reader; pays off if we ever interoperate.

**Recommendation:** **(a)** for v1 (acceptable at our scale), **(c)** as a follow-up when we start saving larger models.

---

## Q10. Attention dropout — implement custom path?

**Why this matters:** GPT-3 uses 0.1 attention dropout (on post-softmax weights). The framework's `flashAttention` doesn't expose this. To get it we'd write a non-flash TS-side attention path that's slower but more flexible.

**Options:**

- **(a) Skip attention dropout** in v1. NanoGPT actually does this; minimal effect at our scale.
- **(b) Implement a "manual" attention path** (matmul + mask + softmax + dropout + matmul) for training. Use `flashAttention` only in eval/generation. ~80 LOC + tests.
- **(c) Add a `dropout_p` param to `flashAttention`.** Touches Rust + web backend. More work.

**Recommendation:** **(a) for v1**. Add the manual path (b) as needed.

---

## Q11. Two-optimizer global gradient clipping

**Why this matters:** with decay/no-decay param groups (doc 05), we have *two* `Adam` instances. Each `step(maxGradNorm)` computes its own per-group norm. This is technically not the same as a single global L2-clip across all params.

**Options:**

- **(a) Live with per-group clipping.** Tiny correctness cost at our scale.
- **(b) Implement true global clipping** — compute total gradient norm across both groups before either steps. Requires ~30 LOC new code (a `clipGradNormGlobal(params, maxNorm)` helper that scales `g` in-place).
- **(c) Use one optimizer with internal grouping.** Would require modifying `Adam` to accept per-param weight-decay multipliers.

**Recommendation:** **(b)**. The helper is small, gives correct behavior, and is reusable. Add to `src/optim/clip.ts`.

---

## Q12. PPO/GRPO log-prob computation correctness

**Why this matters:** Per-token log-probs from a forward pass are gather-style. We need `log_softmax(logits, -1)[b, t, target[b, t+1]]`. Two correctness questions:

(a) The framework's `softmax(logits).log()` (which is what `logsoftmax` does, nn.ts:167) is **numerically poor** for very negative logits. We should add `logSoftmaxStable` that computes `x - logsumexp(x, dim)` directly. ~30 LOC.

(b) Gather is needed and is currently absent. ~50 LOC for op + backward.

**Recommendation:** **add both**, share between PPO and GRPO. They are necessary for training stability — `logSoftmax(softmax(x).log())` will produce `-Infinity` for sufficiently negative logits, breaking RL training.

---

## Q13. RLVR demo task

**Why this matters:** picking the demonstration task for GRPO determines what verifier we ship.

**Options:**

- **(a) Arithmetic** — "What is 47 + 13?" → "60". Trivial verifier (parse + compare). Easy to make a small dataset by enumeration.
- **(b) String reversal / palindrome detection** — even simpler task; verifier is one line.
- **(c) Code execution sandbox** — too heavy for v1.

**Recommendation:** **(a)**. Arithmetic gives a curve that goes from ~0% (random char-level model) to >90% with a few thousand GRPO steps — a satisfying demo.

---

## Summary table — recommended defaults

| Q | Topic | Default if you say nothing |
|---|-------|----------------------------|
| 1 | Tokenizer | Char-level + interface for swap |
| 2 | Tied embeddings | Untied in v1 |
| 3 | Init strategy | New `Linear` in `src/nn/linear.ts` |
| 4 | Directory layout | Subdirs (`src/nn/`, `src/optim/`, `src/rlhf/`, `src/data/`) |
| 5 | RLHF order | GRPO first, PPO follow-up |
| 6 | Web-backend tests | Add `WEB_BACKEND=1` switch |
| 7 | Mixed precision | FP32 only |
| 8 | Slice/chunk op | Use 3 Linears, no framework op |
| 9 | Save/load | JSON in v1, safetensors later |
| 10 | Attention dropout | Skip |
| 11 | Global grad-clip | Add helper |
| 12 | log_softmax + gather | Add both, shared |
| 13 | RLVR demo task | Arithmetic |

If you reply with just "looks good" or specific overrides, I can convert the docs into the implementation PR.

---

### Self-review

This doc is the highest-leverage output of the planning effort. A reviewer can scan the recommendation column and either (a) agree and let me proceed, or (b) flag specific Q numbers to debate. That's the user experience I want.

I considered presenting the questions in two groups ("must-decide-now" vs. "nice-to-discuss"), but the line is fuzzy — Q2 (tying) is "now or later" rather than "yes/no", so the table works fine. Adding effort estimates per question would help with prioritization but every recommendation is already implementable in 1-2 days, so I left them off.

The questions were extracted from real decision points scattered across docs 01–09. If a question feels missing, it's likely because the underlying choice doesn't actually have alternatives at our scale (e.g., "should Block use pre-LN or post-LN?" — pre-LN is the only sane choice, no question).
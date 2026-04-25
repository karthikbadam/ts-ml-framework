# 07 — RLHF Overview (SFT → RM → PPO/GRPO)

This doc is the bridge between the pretrained GPT (docs 02–05) and the policy-optimization recipes (docs 08 PPO, 09 GRPO). The goal is to align a base language model with human (or programmatic) preferences without ruining its language modeling.

## The classic 3-stage pipeline

```
                       ┌──────────────────────────────┐
                       │  base GPT (pretrained on     │
                       │  next-token CE — see doc 05) │
                       └──────────────┬───────────────┘
                                      │
                                      ▼
       Stage 1   ┌─────────────────────────────────────────────────────┐
       SFT       │  Fine-tune on (prompt, completion) demonstrations.  │
                 │  Same architecture, same loss (CE), masked so we    │
                 │  only score the completion tokens.                  │
                 └────────────────────────┬────────────────────────────┘
                                          │
                                          ▼
       Stage 2   ┌────────────────────────────────────────────────────┐
       RM        │  Train a Reward Model: GPT body + scalar head.     │
                 │  Loss: pairwise preference (Bradley-Terry).        │
                 │  Output: scalar reward per completion.             │
                 └────────────────────────┬───────────────────────────┘
                                          │
                                          ▼
       Stage 3   ┌─────────────────────────────────────────────────────┐
       PPO       │  RL fine-tune the SFT model. Reward = RM(prompt+y)  │
                 │  − β · KL(policy ‖ ref). PPO clips the policy ratio.│
                 └─────────────────────────────────────────────────────┘
```

GRPO (doc 09) replaces stage 3: the **policy is updated using group-relative advantages instead of a learned value function**, so we don't need a critic. It's the recipe behind DeepSeek-R1 and most "RL with verifiable rewards" (RLVR) work.

## Why RLHF after pretraining?

Pretraining produces a model that **completes text plausibly**. RLHF produces a model that **does what you want**. The intermediate stages are needed because:

- **Pretraining alone** has no notion of "good output"; it just predicts.
- **SFT alone** has no notion of "preferred output among alternatives"; it imitates a single demonstration.
- **PPO/GRPO** optimizes a scalar reward signal, but reward models trained on preferences often have brittle out-of-distribution behavior — hence the **KL anchor** to a frozen reference policy.

## The four roles GPT plays

| Role | Description | Trained? | Used for |
|------|-------------|----------|----------|
| **Base** | The pretrained next-token model | yes (in doc 05) | starting point |
| **Reference policy (π_ref)** | A frozen copy of the SFT model | **no** | KL anchor in PPO/GRPO |
| **Policy (π_θ)** | The model being optimized | yes | rollouts and loss |
| **Old policy (π_old)** | Snapshot from previous PPO update | **no** (snapshot) | importance ratio in PPO clip |
| **Reward model (RM)** | GPT body + scalar head | yes (in stage 2) | scoring rollouts |
| **Value model / critic (V_φ)** | (PPO only) GPT body + scalar head | yes | advantage estimation in PPO |

For GRPO, the value model disappears. For verifiable rewards (math/code), the RM also disappears (reward = a programmatic check). Memory implication: at PPO time we have **policy + ref + old + value + RM** = 5 model copies in memory (some can be 1-instance with `eval()` and shared parameters). At GRPO time with verifiable rewards we have **policy + ref** = 2.

## What pretraining gives us, and what's still missing

| Already in the framework / our pretraining work | Still needed |
|--------------------------------------------------|---------------|
| GPT model class + training loop | Per-token log-prob computation (with stable `log_softmax`) |
| AdamW + cosine LR | A way to forward without recording the tape (for ref/old policy passes) |
| Generation loop with KV cache | A way to **clone** a model into a frozen copy |
| Cross-entropy for next-token | A scalar reward head wrapping GPT |
| | Pairwise preference loss for RM training |
| | KL(P‖Q) approximation for two policies on the same tokens |
| | PPO objective (clipped surrogate + value loss + entropy bonus) |
| | GRPO objective (group-relative advantage + clipped surrogate) |
| | Rollout buffer / experience buffer abstraction |

## Stage 1 — Supervised Fine-Tuning (SFT)

```
For each (prompt, completion) pair:
  tokens = encode(prompt + completion)            # [1, T]
  targets = shift(tokens, by=1)                   # [1, T]
  mask = [0]*len(prompt) + [1]*(len(completion))  # [1, T] — only score completion
  logits = model.forward(tokens).logits           # [1, T, V]
  loss = masked_ce(logits, targets, mask)         # scalar
```

### `masked_ce` — what's needed

The framework's `crossEntropyLoss` does *not* take a mask. Adding one would require either:

- **(A)** Modify the existing op (touches `web/ops.ts:1298` + native if any). Risky.
- **(B)** Add a separate `maskedCrossEntropyLoss(logits, targets, mask)` that's a thin TS wrapper:
  ```ts
  export function maskedCrossEntropyLoss(logits: Tensor, targets: number[][], mask: number[][]): Tensor {
    // logits: [B,T,V], targets/mask: number[][] of [B,T]
    const lp = logSoftmaxStable(logits, -1);            // [B,T,V]
    const gathered = gatherTargets(lp, targets);        // [B,T] — log p(target)
    const maskTensor = tensorFromNumber2D(mask);        // [B,T] (no grad)
    const masked = gathered.mul(maskTensor);            // zero out non-completion
    const totalMask = sumOf(mask);                      // scalar (JS-side)
    return masked.sum().mul(-1 / totalMask);            // mean over scored positions
  }
  ```
  We do need `gatherTargets` and a stable `logSoftmaxStable` — both new utilities. ~50 LOC together.

**Recommendation:** Option B. Doesn't touch the existing op; lets us reuse the gather utility for PPO/GRPO log-prob computation.

### What `gatherTargets` does

Picks `lp[b, t, targets[b][t]]` for each (b, t). Forward is a JS loop that fills a Float32Array of shape `[B, T]`. Backward scatters gradient `g[b, t]` back to position `(b, t, targets[b][t])`. ~30 LOC, classic gather/scatter pattern.

### SFT data format

We assume a JSONL file:
```json
{"prompt": "What is 2+2?", "completion": " 4"}
```

The dataloader tokenizes both and produces:
- `tokens` = `BOS + tok(prompt) + tok(completion) + EOS`
- `mask` = `[0..0, 1..1, 1]` — 1 for completion + EOS, 0 for prompt
- `targets` = `tokens[1:]`

Truncate or skip examples whose total length exceeds `blockSize`.

## Stage 2 — Reward Model

A reward model is **GPT-with-a-scalar-head** trained on pairwise preferences `(prompt, chosen, rejected)` via the Bradley-Terry loss:

```
loss = -log σ(r(prompt + chosen) - r(prompt + rejected))
```

where `r(x)` is the scalar output for sequence `x`.

### Architecture

```ts
export class RewardModel extends Module {
  body!: GPT;          // shared transformer body (no LM head)
  scalarHead!: Linear; // [nEmbed → 1]

  constructor(cfg: GPTConfig) {
    super();
    this.body = new GPT(cfg);
    // We bypass body's tied head; we want hidden states.
    this.scalarHead = new Linear(cfg.nEmbed, 1, { bias: false, std: 0.02 });
  }

  /** Returns a scalar reward per sequence: [B]. */
  forward(idx: number[][]): Tensor {
    const h = this.body.hiddenStatesFinal(idx);     // [B, T, C]  ← see note
    // Take the LAST non-pad token's hidden state per row (or just position T-1 if all padded right)
    const lastH = sliceLastT(h);                     // [B, C]
    return this.scalarHead.forward(lastH).view(-1);  // [B]
  }
}
```

**Note:** `GPT.forward` returns logits, not hidden states. We need to add `GPT.hiddenStatesFinal(idx) → [B,T,C]` that runs everything *except* the final tied head. Trivial — refactor the existing forward into two halves.

### Training loop

```ts
for (const batch of preferenceData) {
  const rChosen   = rm.forward(batch.chosen);    // [B]
  const rRejected = rm.forward(batch.rejected);  // [B]
  const diff = rChosen.sub(rRejected);           // [B]
  const loss = sigmoid(diff).log().mean().neg(); // -log σ(diff)
  loss.backward();
  opt.step();
}
```

⚠️ `sigmoid(diff).log()` is numerically unstable for `diff << 0` (loss blows up). The stable form is `softplus(-diff) = log(1 + exp(-diff))`, computed via `(-diff).exp().add(1).log()`. **Add a `softplus` helper** (~5 LOC).

### Reward model gotchas

- **Reward hacking:** the policy can find sequences that score high on the RM but are degenerate. Mitigation: KL anchor (PPO/GRPO).
- **Distribution shift:** the RM was trained on demonstrations and human preferences; the policy will explore beyond that distribution. Mitigation: clip the contribution of out-of-distribution scores; or refresh the RM periodically.
- **Scalar collapse:** rewards drift toward extremes during training. Mitigation: normalize rewards within a batch (subtract mean, divide std) before computing advantages.

## Per-token log-prob computation

Both PPO and GRPO require computing `log π(y_t | x, y_<t)` for each token in a sampled rollout. This is the most subtle part of RLHF in any framework.

```ts
/** Returns per-token log-probs: [B, T-1] (we score positions 1..T-1). */
export function sequenceLogProbs(
  model: GPT, tokens: number[][], withGrad: boolean
): Tensor {
  if (!withGrad) noGradStart();
  try {
    const { logits } = model.forward(tokens);             // [B, T, V]
    // Shift: logits[:, :-1, :] predicts tokens[:, 1:]
    const lp = logSoftmaxStable(logits, -1);              // [B, T, V]
    const targets = tokens.map(row => row.slice(1));      // number[][] of [B, T-1]
    // gather lp at index (t-1, target[t]), i.e. score the prediction at position t
    const scored = gatherTargets(sliceTime(lp, 0, -1), targets); // [B, T-1]
    return scored;
  } finally {
    if (!withGrad) noGradEnd();
  }
}
```

`noGradStart` / `noGradEnd` are exposed in `web/native.ts:42-43`. They globally toggle tape recording, so all ops between them skip the tape. Use this for π_ref and π_old.

**Critical implementation detail:** in PPO/GRPO we typically need the log-probs from **two separate forward passes** in the same training step:
1. π_ref(y) — compute once, cache (no grad).
2. π_θ(y) — compute fresh each gradient step (with grad).

The framework's tape is global and single-shot (doc 03 landmine #9), so we can't have one big "macro forward" that contains both. We do them as two separate calls. Cost: 2× the forward FLOPs of one model pass per gradient step.

## KL divergence approximation

For two distributions `p, q` over the vocabulary at each token position, we want a per-token KL. Two options:

- **Exact KL:** `Σ_v p(v) (log p(v) - log q(v))` — requires a vector of size V per position; we have it (it's `softmax(logits)` of each).
- **Sample KL estimator (Schulman):** `KL ≈ exp(log_q - log_p) - (log_q - log_p) - 1`, evaluated at sampled tokens. One scalar per position.

For PPO with KL penalty applied per token, the **sample estimator** is cheaper and standard. We'll use it.

```ts
function tokenwiseKL(logProbsP: Tensor, logProbsQ: Tensor): Tensor {
  // both [B, T] — log-probs at the *sampled* tokens
  const r = logProbsQ.sub(logProbsP);  // log(q/p) at sampled token
  // Schulman's k3 estimator: KL ≈ (exp(r) - 1) - r
  return r.exp().sub(1).sub(r);
}
```

Numerically: this estimator is non-negative in expectation but individual samples can be negative. For training, summing/averaging across many tokens converges fine.

## Tape & no-grad pattern (critical)

Doc 03 landmine #9 says: the tape clears after `backward()`. For RLHF this is fine *if* we do operations in the right order:

```
1) ROLLOUT (no grad): 
   noGradStart()
   sample tokens via greedy/temperature using model.forward(...)
   logProbsRef = sequenceLogProbs(refModel, tokens, withGrad=false)
   logProbsOld = sequenceLogProbs(model,    tokens, withGrad=false)   # snapshot
   reward = rewardModel.forward(tokens)
   advantages = compute(reward, logProbsRef, ...)  # scalar/tensor, no grad
   noGradEnd()

2) UPDATE (with grad), repeated K times for PPO:
   logProbsNew = sequenceLogProbs(model, tokens, withGrad=true)
   ratio  = (logProbsNew - logProbsOld).exp()
   loss   = ppo_objective(ratio, advantages, ...)
   loss.backward()
   opt.step(); opt.zeroGrad()
```

The `withGrad=true` path *records the tape* for just the `logProbsNew` computation (and downstream) — `logProbsOld` and `logProbsRef` are pre-computed numbers that don't need gradients.

This is the sequence that PPO and GRPO will both follow. Detailed in docs 08–09.

## Memory budget at our scale

For nano-GPT (10M params, FP32):
- One model copy: ~40MB params + ~40MB Adam state (m + v) = 80MB
- Two policies (current + ref) = 160MB during PPO
- Plus rollout activations: per token, ~`B*T*C*nLayer*sizeof(float)*const` ≈ 50MB at our default
- Plus the value model (PPO only): another 80MB

So **PPO uses ~250MB**, **GRPO uses ~120MB** for nano-GPT. Both fit easily on a laptop. At 125M-param GPT-3-Small scale, multiply by 12 — still feasible on a 16GB GPU.

---

### Self-review

This doc spans a lot of ground (SFT, RM, log-probs, KL, tape, memory). For a reviewer who already knows RLHF, much of this is restatement; for a reviewer who doesn't, the framework-specific bits (tape clearing, JS-side targets, no-grad pattern) are the new information. I'm leaving the restatement because docs 08 and 09 reference these definitions and I'd rather have them in one place than scatter.

Two things I'd improve on a second pass:
1. **A small concrete example** of one full PPO step (numbers, not just shapes) would make the abstract pipeline concrete. I considered adding it here but it duplicates doc 08; instead doc 08 starts with one.
2. **Reward normalization** is mentioned only as a gotcha. Doc 09 covers it more carefully (GRPO normalizes within a group).




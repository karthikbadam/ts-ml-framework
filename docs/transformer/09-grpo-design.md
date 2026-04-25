# 09 — GRPO Design (critic-free policy optimization)

GRPO ("Group Relative Policy Optimization", DeepSeek 2024) drops the value model. Instead of bootstrapping advantages with a learned `V_φ`, it generates **G completions per prompt** and uses the **group-relative reward** as the advantage. This is the recipe behind DeepSeek-R1, and is the dominant choice in the "RLVR" (RL with verifiable rewards) regime where rewards come from a programmatic check (math correctness, code execution).

## What GRPO actually is

For each prompt `x_i` in a batch:

1. Sample `G` completions `{y_i^1, ..., y_i^G}` from the current policy (`G=4..16` typical).
2. Compute scalar reward `R_i^g` for each completion. (Either an RM, or a verifier function for RLVR.)
3. **Group-relative advantage**:
   ```
   A_i^g = (R_i^g - mean_g(R_i)) / (std_g(R_i) + ε)
   ```
   This is the same scalar advantage assigned to **every token** of completion `g`.
4. Standard PPO-style clipped surrogate:
   ```
   L_clip = -mean over t in completion( min( ratio * A, clip(ratio, 1-ε_clip, 1+ε_clip) * A ) )
   ```
5. **KL penalty** to a reference policy. Two choices:
   - **In the reward** (token-level shaping, like PPO): `r_t -= β · KL_t`. But since GRPO uses a single scalar advantage per completion, this folds into `R_i^g` before the group normalization.
   - **In the loss** (sequence-level): `L_total = L_clip + β · mean(KL)`. DeepSeek's GRPO paper uses this form.
6. Update.

No value model, no GAE, no per-token value bootstrapping. The advantage is **constant across the completion's tokens** (zero-variance approximation that works because rewards are sparse anyway).

## Worked example

Suppose: prompt `x_i`, `G=4` completions with rewards `[0.9, 0.1, 0.0, 0.0]` (only the first one is correct).

```
mean = 0.25, std = 0.39
A_i = [(0.9-0.25)/0.39, (0.1-0.25)/0.39, (0.0-0.25)/0.39, (0.0-0.25)/0.39]
    = [+1.67, -0.38, -0.64, -0.64]
```

Token-level: every token of completion 1 gets advantage +1.67; every token of completion 2 gets -0.38; etc.

The PPO-Clip loss then encourages tokens with positive advantage and discourages tokens with negative advantage, while the clip prevents catastrophic policy moves.

## Why this works (intuition)

- **No variance from the value head.** PPO's GAE relies on a learned V; if V is wrong, advantages are noisy and the policy moves in bad directions. Removing V removes that error source.
- **Group baseline is a strong, free baseline.** For each prompt, the reward distribution among its G samples gives an unbiased per-prompt baseline. Subtracting it removes prompt-difficulty variance.
- **Fits verifiable rewards.** When the reward is binary (pass/fail) or sparse, GAE adds little. Group-relative advantage uses the comparative information directly.
- **One fewer model in memory.** Only `policy + ref` instead of `policy + ref + value + RM`.

## Differences from PPO

| Aspect | PPO | GRPO |
|--------|-----|------|
| Value model | yes | **no** |
| Advantage | GAE (per-token, bootstrapped) | group-relative scalar (constant across tokens) |
| Samples per prompt | 1 | G (typically 4–16) |
| KL penalty | per-token reward shaping | sequence-level loss term |
| Memory | 4 models (policy, ref, value, RM) | 2 models (policy, ref) |
| Compute per update | O(1 forward) | O(G forwards for rollout, then 1 for update) |
| Stability | sensitive to V quality | sensitive to G; fewer knobs overall |
| Ideal regime | dense rewards, learned RM | sparse / verifiable rewards |

## GRPO loss

```ts
export interface GRPOConfig {
  G:            number;    // group size, e.g. 8
  epsilon:      number;    // clip range, 0.2
  beta:         number;    // KL coefficient, 0.04 (DeepSeek)
  klEstimator: 'k1' | 'k3';  // 'k3' = Schulman; default
}

export function grpoLoss(
  logProbsNew:   Tensor,    // [B*G, T-1] WITH GRAD
  logProbsOld:   Tensor,    // [B*G, T-1] no grad (frozen at rollout)
  logProbsRef:   Tensor,    // [B*G, T-1] no grad
  advantages:    Tensor,    // [B*G] no grad — broadcast across tokens
  mask:          Tensor,    // [B*G, T-1] no grad
  cfg: GRPOConfig,
): Tensor {
  // Per-token clipped surrogate
  const advBroadcast = advantages.view(-1, 1);                     // [B*G, 1] — broadcasts along T-1
  const ratio = logProbsNew.sub(logProbsOld).exp();                // [B*G, T-1]
  const unclipped = ratio.mul(advBroadcast);
  const clipped   = clamp(ratio, 1 - cfg.epsilon, 1 + cfg.epsilon).mul(advBroadcast);
  const surr      = elementwiseMin(unclipped, clipped);            // [B*G, T-1]

  // Token mask & masked mean over completion tokens
  const totalMask = sumOf(mask);
  const Lpolicy   = surr.mul(mask).sum().mul(-1.0 / totalMask);

  // KL term: per-token sample estimator, masked mean
  const kl = (cfg.klEstimator === 'k3')
    ? schulmanK3(logProbsNew, logProbsRef)   // exp(r) - r - 1
    : logProbsNew.sub(logProbsRef);          // k1 (biased but cheap)
  const Lkl = kl.mul(mask).sum().mul(1.0 / totalMask);

  return Lpolicy.add(Lkl.mul(cfg.beta));
}
```

⚠️ The `advantages.view(-1, 1)` broadcast: framework's `view` doesn't accept `-1` (doc 03 landmine #5). We compute the dim explicitly: `advantages.view(advantages.size, 1)`. Same effect.

⚠️ `schulmanK3(logProbsNew, logProbsRef)` is `(logProbsRef - logProbsNew).exp().sub(1).sub(logProbsRef.sub(logProbsNew))` — non-trivial chain. We'd put it in a small helper. Note that for the loss term we need `KL(π_θ ‖ π_ref)`, so Schulman's k3 is `(ref/θ).exp() - (ref/θ) - 1` evaluated at sampled tokens... actually there's a sign trap here. Let me be explicit:

Given that we sampled `y_t` from `π_old` (≈ `π_θ` at start of update), and we want an unbiased estimator of `KL(π_θ(·|x) ‖ π_ref(·|x))` at the sampled token:
```
r = log π_ref(y_t|x) - log π_θ(y_t|x)
KL_θ_ref ≈ exp(r) - r - 1                  # Schulman's k3, non-negative in expectation
```
which expands to:
```
exp(logProbsRef - logProbsNew) - (logProbsRef - logProbsNew) - 1
```

Worth a unit test (`KL(π, π) == 0` when `logProbsNew == logProbsRef`).

## Rollout phase

```ts
async function rolloutGRPO(
  policy: GPT, rewardFn: (tokens: number[][]) => Float32Array,
  prompts: number[][], G: number, maxNewTokens: number, sampler: Sampler,
): Promise<{ tokens: number[][]; advantages: Float32Array; promptLen: number[] }> {
  // For each prompt, generate G completions
  const allTokens: number[][] = [];
  const allPromptLens: number[] = [];
  noGradStart();
  try {
    for (const prompt of prompts) {
      for (let g = 0; g < G; g++) {
        const tokens = await generate(policy, { prompt, maxNewTokens, sampler });
        allTokens.push(tokens);
        allPromptLens.push(prompt.length);
      }
    }
    // Score
    const rewards = rewardFn(allTokens);                 // [B*G]

    // Group-relative advantage
    const B = prompts.length;
    const advantages = new Float32Array(B * G);
    for (let i = 0; i < B; i++) {
      const slice = rewards.subarray(i * G, (i + 1) * G);
      let mean = 0; for (let g = 0; g < G; g++) mean += slice[g]; mean /= G;
      let varAcc = 0; for (let g = 0; g < G; g++) varAcc += (slice[g] - mean) ** 2;
      const std = Math.sqrt(varAcc / G + 1e-8);
      for (let g = 0; g < G; g++) advantages[i * G + g] = (slice[g] - mean) / std;
    }

    return { tokens: allTokens, advantages, promptLen: allPromptLens };
  } finally {
    noGradEnd();
  }
}
```

Notes:
- Tokens have variable length per row. We pad to the max in the batch (with a pad token that doesn't matter as long as we mask) before forwarding through the policy in the update phase.
- For verifiable rewards (RLVR), `rewardFn` is a JS function: `tokens → 0.0 or 1.0` after running a verifier. Doc 10 covers what verifiers we'd ship.
- For RM-based rewards, `rewardFn(tokens)` runs a forward pass through `RewardModel`, with `noGradStart()` already in effect.

## Update phase

```ts
async function grpoUpdate(
  policy: GPT, refPolicy: GPT, opt: Adam,
  rolled: { tokens: number[][]; advantages: Float32Array; promptLen: number[] },
  cfg: GRPOConfig,
): Promise<{ policyLoss: number; klMean: number }> {
  const padded = padTokens(rolled.tokens);                        // [BG, T] with pad token
  const mask   = buildCompletionMask(padded.tokens, rolled.promptLen);

  // Pre-compute (once, no grad) the old & ref log-probs
  noGradStart();
  const logProbsOld = perTokenLogProbBuf(policy,    padded.tokens);   // Float32Array [BG, T-1]
  const logProbsRef = perTokenLogProbBuf(refPolicy, padded.tokens);
  noGradEnd();

  for (let epoch = 0; epoch < cfg.nEpochs ?? 1; epoch++) {
    opt.zeroGrad();
    // With grad
    const { logits } = policy.forward(padded.tokens);
    const logProbsNew = gatherLogProbsWithGrad(logits, padded.tokens);  // [BG, T-1]

    const loss = grpoLoss(
      logProbsNew, asTensor(logProbsOld), asTensor(logProbsRef),
      asTensor(rolled.advantages), asTensor(mask), cfg,
    );
    loss.backward();
    opt.step(/*maxGradNorm=*/1.0);
  }
}
```

DeepSeek's GRPO uses **only 1 update epoch per rollout** (different from PPO which typically does 4). With group sampling already providing variance reduction, the single-epoch policy gradient is well-conditioned. Optional knob: `cfg.nEpochs`.

## Implementation tasks

| Task | LOC |
|------|-----|
| `clamp`, `elementwiseMin`, `softplus` | (shared with PPO; 60) |
| `logSoftmaxStable`, `gatherTargets` | (shared with PPO; 80) |
| Group-relative advantage compute | 30 |
| `grpoLoss` + `schulmanK3` helper | 60 |
| Rollout loop (G samples per prompt) | 100 |
| Verifier interface + 1-2 example verifiers (math) | 80 |
| Training script (`examples/grpo.ts`) | 120 |
| Tests (`test/rlhf.test.ts` GRPO portion) | 60 |
| **Total GRPO net (after PPO)** | **~310** |

If we ship PPO and GRPO together, the framework additions (clamp/min/softplus/logSoftmax/gather) are shared and we save ~140 LOC.

## RLVR — verifiable rewards

A natural target task: **arithmetic**. The verifier is just JS:

```ts
function arithmeticVerifier(prompt: string, completion: string): number {
  // prompt: "What is 47 + 13?\nAnswer:"
  // Parse the prompt for the operation, evaluate, compare to completion.
  const m = prompt.match(/What is (\d+) ([+\-*]) (\d+)\?/);
  if (!m) return 0;
  const a = parseInt(m[1]), b = parseInt(m[3]), op = m[2];
  const expected = op === '+' ? a+b : op === '-' ? a-b : a*b;
  // strip the answer from the completion
  const got = parseInt(completion.trim());
  return got === expected ? 1.0 : 0.0;
}
```

This is enough to demonstrate GRPO end-to-end on a small task. After SFT on a few correct examples, the policy can be GRPO-tuned to achieve much higher accuracy with no preference data.

## Stability and tuning

- **G**: 4–16. Larger G → lower-variance advantage estimate → more samples needed → more compute. 8 is a common default.
- **β** (KL): 0.04 in DeepSeek. Higher → more conservative. If the policy collapses (low entropy, repeats), increase β.
- **Length normalization**: when completion lengths vary, the masked mean already does the right thing per token — no extra normalization needed.
- **Entropy bonus**: GRPO papers don't typically use one. Add only if collapse is a problem.
- **Repeated prompts**: training on the same set of prompts multiple times is fine because the policy keeps changing.

## Comparison: when to choose what

| Scenario | Choose |
|----------|--------|
| Have a learned RM, want maximum stability | **PPO** |
| Have verifiable rewards (math, code, format) | **GRPO** |
| Memory-constrained | **GRPO** (no value model) |
| Cold-start tuning, high variance is acceptable | **GRPO** (group baseline > random) |
| Need fine-grained per-token credit assignment | **PPO** (GAE provides this) |
| Reward is sparse (e.g. only at terminal) | **GRPO** (per-token advantage from GAE adds little anyway) |

For our framework's first RL implementation, **I recommend starting with GRPO**: simpler code, fewer moving parts, naturally fits a verifier-style demo task. PPO can come second.

---

### Self-review

This doc is the right length — GRPO genuinely *is* simpler than PPO, so the doc should reflect that. The KL sign confusion ("which direction?") is a common bug in GRPO implementations and I called it out explicitly with the algebraic expansion. Good.

What I'd want a careful reviewer to push back on: the recommendation to **ship GRPO before PPO** is opinionated. It's right for a teaching-and-RLVR codebase, possibly wrong if the user's primary need is preference-based RLHF (in which case PPO is the path). I list this as Q5 in the open-questions doc.

I avoided pseudocode for `gatherLogProbsWithGrad` because it's the same construction as in PPO and was already pseudocoded in doc 07. Could have linked more explicitly; deferring the link to be in the index.




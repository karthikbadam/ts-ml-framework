# 08 — PPO Design (RL fine-tuning of an LM)

PPO (Schulman et al., 2017) adapted for language models, à la Ouyang et al. 2022 ("InstructGPT") and the open-source TRL library. We'll implement a **clipped-surrogate PPO with KL penalty against a frozen reference policy and a learned value head**.

## A worked example (one update step)

Suppose: `B=2, T=8, V=17`. Prompt is `[2, 3]` (length 2). Sampled completion is `[5, 9, 0, 4, 11, 7]` (length 6). Full token sequence is `[2, 3, 5, 9, 0, 4, 11, 7]` (length 8).

```
1. Rollout phase (no grad)

   tokens = [[2,3,5,9,0,4,11,7], ...]                  # [B=2, T=8]
   logProbsRef[b,t]  = log π_ref(token_{t+1} | tokens_{<=t})  # [B, T-1]=[2,7]
   logProbsOld[b,t]  = log π_θ_old (...)                       # [B, T-1]
   reward[b]         = scalar from RM(tokens)                   # [B]
   values[b,t]       = V_φ(tokens_{<=t})                        # [B, T-1]
   
   # Per-token reward signal: reward at last completion token only,
   # plus KL penalty everywhere:
   r_token[b, t] = -β * KL_t(b)               for t in completion
   r_token[b, T_last_completion] += reward[b] # terminal reward
   
   # GAE advantages
   delta[b,t] = r_token[b,t] + γ * values[b,t+1] - values[b,t]
   advantages[b,t] = Σ_{l>=0} (γλ)^l * delta[b,t+l]   # GAE-λ
   returns[b,t]    = advantages[b,t] + values[b,t]
   
   # Mask: 1 for completion tokens, 0 for prompt
   mask[b,t] = 1 if t in completion else 0
   
   # Normalize advantages per batch (across all valid positions):
   adv_norm = (advantages - mean) / (std + 1e-8)        # masked stats

2. Update phase (K epochs, mini-batches)

   for k in 1..K:
     logProbsNew[b,t] = log π_θ(token_{t+1} | tokens_{<=t})  # WITH GRAD
     ratio[b,t]       = exp(logProbsNew - logProbsOld)        # [B, T-1]
     unclipped        = ratio * adv_norm
     clipped          = clamp(ratio, 1-ε, 1+ε) * adv_norm
     L_policy         = -mean( mask * min(unclipped, clipped) )
     
     valuesNew[b,t]   = V_φ(...)                              # WITH GRAD
     L_value          = mean( mask * (valuesNew - returns)² )
     
     entropy[b,t]     = -Σ_v π_θ(v|...) log π_θ(v|...)        # use sample-based proxy
     L_ent            = -mean( mask * entropy )
     
     L = L_policy + c_v * L_value + c_e * L_ent
     L.backward()
     opt.step(maxGradNorm=1.0)
     opt.zeroGrad()
```

**ε=0.2, c_v=0.5, c_e=0.0..0.01, β=0.02, γ=1.0, λ=0.95** are typical for LM RLHF.

## Module designs

### `ValueModel`

Same shape as `RewardModel` (doc 07): GPT body + scalar head, but per-token instead of per-sequence. Often the value head **shares the GPT body** with the policy and only a scalar head is separate. This saves memory and FLOPs but couples gradients.

```ts
export class ValueHead extends Module {
  head!: Linear;
  constructor(nEmbed: number) {
    super();
    this.head = new Linear(nEmbed, 1, { bias: true, std: 0.02 });
  }
  /** h: [B, T, C] → values: [B, T] */
  forward(h: Tensor): Tensor {
    return this.head.forward(h).view(h.shape[0], h.shape[1]);
  }
}
```

We attach a `ValueHead` to the policy's GPT body. Forward pass computes hidden states once, then returns *both* logits (for log-probs) and values (for value loss):

```ts
class PPOActorCritic extends Module {
  policy!: GPT;
  vhead!: ValueHead;
  constructor(cfg: GPTConfig) {
    super();
    this.policy = new GPT(cfg);
    this.vhead  = new ValueHead(cfg.nEmbed);
  }
  forwardWithValues(idx: number[][]): { logits: Tensor; values: Tensor } {
    const h = this.policy.hiddenStatesFinal(idx);   // [B, T, C]
    const lnH = this.policy.lnf.forward(h);          // [B, T, C]
    const wT = this.policy.tokEmb.weight.value.permute(1, 0).contiguous();
    const logits = lnH.matmul(wT);                   // [B, T, V]
    const values = this.vhead.forward(lnH);          // [B, T]
    return { logits, values };
  }
}
```

Note we apply `lnf` *before* the value head — empirically this is what TRL/InstructGPT do. Also: **the value head's parameters get updated alongside the policy in the same `Adam`** (because they're all in `this.parameters()` due to module registration). Some implementations use separate optimizers; we'll start with a single one.

### `RolloutBuffer`

Holds the on-policy data for one PPO update.

```ts
export interface Rollout {
  tokens:        number[][];         // [B, T]
  promptLen:     number[];           // [B] — first promptLen[b] are prompt
  logProbsOld:   Float32Array;       // [B, T-1] flattened
  logProbsRef:   Float32Array;       // [B, T-1] flattened
  values:        Float32Array;       // [B, T-1] flattened
  rewards:       Float32Array;       // [B] — terminal reward
  advantages?:   Float32Array;       // [B, T-1], computed in postprocess
  returns?:      Float32Array;       // [B, T-1], computed in postprocess
  mask:          Float32Array;       // [B, T-1] — 1 for completion positions
}
```

All fields are typed arrays (not Tensors) since they don't need gradients. We materialize Tensors on demand inside the update loop.

### `compute_advantages` (GAE-λ)

```ts
export function computeGAE(
  values: Float32Array,    // [B, T-1] per-token V_φ
  rewards: Float32Array,   // [B, T-1] per-token reward (KL-shaped + terminal)
  mask:   Float32Array,    // [B, T-1]
  B: number, T: number,
  gamma = 1.0, lambda = 0.95,
): { advantages: Float32Array; returns: Float32Array } {
  const advantages = new Float32Array(B * (T - 1));
  const returns    = new Float32Array(B * (T - 1));
  for (let b = 0; b < B; b++) {
    let lastAdv = 0;
    for (let t = T - 2; t >= 0; t--) {
      const i = b * (T - 1) + t;
      const m = mask[i];
      const nextV = (t + 1 < T - 1) ? values[i + 1] : 0;
      const delta = rewards[i] + gamma * nextV * m - values[i];
      lastAdv = delta + gamma * lambda * lastAdv * m;
      advantages[i] = lastAdv;
      returns[i]    = lastAdv + values[i];
    }
  }
  return { advantages, returns };
}
```

Standard GAE. Mask zeroes out advantage propagation across episode boundaries (for our setup, each row is one episode and the mask is 1 only on completion tokens).

### PPO loss

```ts
export function ppoLoss(
  logProbsNew: Tensor,    // [B, T-1] (with grad)
  logProbsOld: Tensor,    // [B, T-1] (no grad — from buffer)
  advantages:  Tensor,    // [B, T-1] (no grad)
  values:      Tensor,    // [B, T-1] (with grad)
  returns:     Tensor,    // [B, T-1] (no grad)
  mask:        Tensor,    // [B, T-1] (no grad)
  cfg: { epsilon: number; cValue: number; cEnt: number },
  entropy?:    Tensor,    // [B, T-1] optional, no grad
): Tensor {
  const ratio    = logProbsNew.sub(logProbsOld).exp();          // [B, T-1]
  const unclipped = ratio.mul(advantages);
  const clipped   = clamp(ratio, 1 - cfg.epsilon, 1 + cfg.epsilon).mul(advantages);
  const surrogate = elementwiseMin(unclipped, clipped);          // [B, T-1]
  const Lpolicy   = surrogate.mul(mask).sum().mul(-1.0 / sumOf(mask));

  const vDiff   = values.sub(returns);
  const Lvalue  = vDiff.mul(vDiff).mul(mask).sum().mul(1.0 / sumOf(mask));

  let L = Lpolicy.add(Lvalue.mul(cfg.cValue));
  if (entropy && cfg.cEnt > 0) {
    const Lent = entropy.mul(mask).sum().mul(-1.0 / sumOf(mask));
    L = L.add(Lent.mul(cfg.cEnt));
  }
  return L;
}
```

Required new ops (not in framework):
- `clamp(t, low, high)` — elementwise clip. Implement as `min(max(t, low), high)` using existing `lt`/`gt` masks. **Or** add a native `clampOp(id, low, high)`. ~20 LOC for the JS wrapper using existing primitives:
  ```ts
  // clamp(t, lo, hi) = (t * (t >= lo) + lo * (t < lo)) thresholded above with hi similarly
  // Or: use t.add(lo - t) when below lo, etc. Simplest: implement as a one-shot op.
  // We'll just add `clampOp` to web/ops.ts (~30 LOC with backward).
  ```
- `elementwiseMin(a, b)` — pointwise min with autograd. Add a small op (~25 LOC).

`sumOf(mask)` is JS-side (no grad needed) — just `mask.toFloat32().reduce(...)`.

### KL-shaped per-token rewards

The full reward signal we feed into GAE combines (a) terminal RM reward and (b) per-token KL penalty:

```ts
export function shapeRewards(
  rmReward: Float32Array,        // [B]
  logProbsOld: Float32Array,     // [B, T-1]
  logProbsRef: Float32Array,     // [B, T-1]
  mask: Float32Array,            // [B, T-1]
  beta: number,                  // KL coefficient (0.02 typical)
  B: number, T: number,
): Float32Array {
  const out = new Float32Array(B * (T - 1));
  for (let b = 0; b < B; b++) {
    let lastT = -1;
    for (let t = 0; t < T - 1; t++) {
      const i = b * (T - 1) + t;
      if (mask[i] === 0) continue;
      const klEst = (logProbsOld[i] - logProbsRef[i]); // surrogate: log(π_old/π_ref) at sampled token
      // (Schulman k1: KL ≈ log(π_old/π_ref). Cheap; biased; works in practice.)
      out[i] = -beta * klEst;
      lastT = t;
    }
    if (lastT >= 0) out[b * (T - 1) + lastT] += rmReward[b];
  }
  return out;
}
```

Note we use **k1 KL estimator** (`log(π_old/π_ref)`) at the rollout token here, not k3. K1 is biased but works fine for the per-token shaping signal — InstructGPT uses this exact form.

### Rollout phase

```ts
async function rollout(
  policy: PPOActorCritic, refPolicy: GPT, rm: RewardModel,
  prompts: number[][], maxNewTokens: number, sampler: Sampler,
): Promise<Rollout> {
  const cache = new GPTKvCache(policy.policy.cfg);
  noGradStart();
  try {
    // 1) Sample completions one at a time using the cache
    const tokens: number[][] = prompts.map(p => [...p]);
    const promptLen = prompts.map(p => p.length);
    // Prefill prompts then decode loop:
    // (omitted, identical to doc 05 generation, except per-batch)

    // 2) Re-run forward over full sequences to get per-token log-probs and values
    //    (the cache-decoded path doesn't easily yield all logits; cleanest is a single
    //     full forward over the assembled tokens)
    const { logits, values } = policy.forwardWithValues(tokens);
    const logProbsOld = perTokenLogProb(logits, tokens);          // [B, T-1] Float32Array
    const valuesArr   = values.toFloat32();                        // [B, T-1] (slice last col)

    // 3) Reference policy forward
    const refLogits = refPolicy.forward(tokens).logits;
    const logProbsRef = perTokenLogProb(refLogits, tokens);

    // 4) Reward model
    const rmReward = rm.forward(tokens).toFloat32();               // [B]

    // 5) Mask
    const mask = buildCompletionMask(tokens, promptLen);

    return { tokens, promptLen, logProbsOld, logProbsRef,
             values: valuesArr, rewards: rmReward, mask } as Rollout;
  } finally {
    noGradEnd();
  }
}
```

The "two forwards" pattern (sample then re-run) is wasteful but simple. Optimization (later): cache the policy's logits during sampling. The framework's KV cache returns hidden states sufficient for next-token prediction but not for *all positions' logits*; we'd need a small change to the `forwardWithCache` shape or to compute logits incrementally.

### Update phase

```ts
async function ppoUpdate(
  policy: PPOActorCritic, opt: Adam, rollout: Rollout, cfg: PPOConfig,
): Promise<{ policyLoss: number; valueLoss: number; klMean: number }> {
  const { B, T } = inferShape(rollout);
  const shapedR = shapeRewards(rollout.rewards, rollout.logProbsOld, rollout.logProbsRef,
                                rollout.mask, cfg.beta, B, T);
  const { advantages, returns } = computeGAE(rollout.values, shapedR, rollout.mask, B, T,
                                              cfg.gamma, cfg.lambda);
  // Normalize advantages
  const advNorm = normalizeMasked(advantages, rollout.mask);

  for (let epoch = 0; epoch < cfg.nEpochs; epoch++) {
    for (const mini of miniBatches(rollout, advNorm, returns, cfg.miniBatchSize)) {
      opt.zeroGrad();
      const { logits, values } = policy.forwardWithValues(mini.tokens);
      const logProbsNew = perTokenLogProbWithGrad(logits, mini.tokens);
      const loss = ppoLoss(
        logProbsNew, asTensor(mini.logProbsOld),
        asTensor(mini.advantages), values, asTensor(mini.returns),
        asTensor(mini.mask), cfg,
      );
      loss.backward();
      opt.step(/*maxGradNorm=*/1.0);
    }
  }
  // ... return diagnostics
}
```

Hyperparameters (PPOConfig): `nEpochs=4, miniBatchSize=B/4 to B, epsilon=0.2, beta=0.02, cValue=0.5, cEnt=0.0, gamma=1.0, lambda=0.95`.

## Implementation tasks (estimated)

| Task | LOC |
|------|-----|
| `clamp` op + backward | 30 |
| `elementwiseMin` op + backward | 25 |
| `softplus` helper (existing exp+log+add) | 5 |
| `logSoftmaxStable` (uses logsumexp) | 30 |
| `gatherTargets` op + backward | 50 |
| `RewardModel`, `ValueHead`, `PPOActorCritic` | 80 |
| `RolloutBuffer`, `computeGAE`, `shapeRewards` | 80 |
| `ppoLoss`, training loop, sampling utilities | 150 |
| Tests (`test/rlhf.test.ts` PPO portion) | 80 |
| **Total PPO** | **~530** |

For comparison: GRPO is ~150 fewer LOC because it has no value head and no GAE.

## Stability tips (matter at our scale)

- **Adv normalization** within each batch (subtract masked mean, divide masked std) is cheap and keeps PPO stable when reward magnitudes drift.
- **Reward whitening** across rollouts (running mean/std) is helpful but optional.
- **KL early stopping**: if mean KL across a minibatch exceeds 1.5× target (e.g. 0.01 target, stop at 0.015), break out of the inner update loop early. Prevents the policy from running away.
- **Adaptive β** (Heess-style): if KL too high, increase β; if too low, decrease. Optional; usually fine to fix β.

## What we are skipping in v1

- **Adaptive KL** — fix β, log mean KL.
- **PPO-Penalty** (the alternative formulation) — we're doing PPO-Clip only.
- **Value-clipping** — TRL has it; small effect at our scale.
- **Mini-batch shuffling across epochs** — we'll just iterate the rollout K times in order.

---

### Self-review

The worked example at the top sets the stage well. The two areas where this doc is shallowest are (1) **how exactly we compute `logProbsNew` with grad** (the sequence is "forward → logSoftmax → gather"; I have the pieces but the code expression `perTokenLogProbWithGrad(logits, tokens)` is hand-waved) and (2) **mini-batch construction** when each rollout has variable-length completions — I assumed fixed-length packing, which is fine for v1 but will surprise a careful reader.

Adding both would push this doc past readability. The implementation will reveal whether either bites. I noted both in `10-open-questions.md`.

The "Implementation tasks LOC" table is calibration: ~530 LOC total for PPO. That's a 1-2 day implementation for someone fluent in the framework. Sets expectations.






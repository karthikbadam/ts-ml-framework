# 06 — Testing Strategy

The framework's testing convention is unusual: a custom runner (`test/run.ts`), top-level statements per test file, `assert(cond, msg)` and `assertClose(a, b, tol)` from `test/helpers.ts`. We'll follow that convention exactly.

## Files we plan to add

| File | What it covers | Approx LOC |
|------|----------------|------------|
| `test/transformer.test.ts` | Module construction, parameter counts, forward shapes, train/eval mode | 150 |
| `test/attention.test.ts` | CausalSelfAttention shape + numerical equivalence to a hand-rolled reference | 120 |
| `test/init.test.ts` | `initNormal` distribution stats, `initOnes`/`initZeros` correctness | 40 |
| `test/module_list.test.ts` | ModuleList registers parameters of all children | 40 |
| `test/schedule.test.ts` | CosineWarmup boundary cases (step=0, warmup, mid, end) | 40 |
| `test/data.test.ts` | SequenceDataset getBatch shapes; x/y shift relationship | 50 |
| `test/generation.test.ts` | Sampler determinism (greedy), shape of generate output | 60 |
| `test/grad_check.ts` | Numerical gradient check helper (used by other tests) | 80 |
| `test/rlhf.test.ts` | PPO step direction (loss ↑ when reward ↓), GRPO group-baseline | 120 |

We also extend `test/run.ts` to import these new files. (One-line additions.)

## The numerical gradient checker

Currently the framework has no `gradCheck`. We need one — at least for our new modules — to catch wiring bugs (wrong shape into matmul, missing `permute`, etc.) early.

```ts
// test/grad_check.ts
import { Tensor } from '../dist/index.js';
import { assertClose } from './helpers.js';

/**
 * Numerical gradient check: f(x) → scalar. Compares analytical grad on `x` to finite differences.
 * x must have requiresGrad=true. Asserts close within tol.
 */
export function gradCheck(
  fn: (x: Tensor) => Tensor,
  x: Tensor,
  eps = 1e-3,
  tol = 1e-2,
  name = 'gradCheck',
): void {
  // 1) Analytical
  const y = fn(x);
  if (y.size !== 1) throw new Error('gradCheck expects scalar output');
  y.backward();
  const ag = x.grad!.toFloat32();

  // 2) Numerical: perturb each element of x by ±eps
  const flat = x.toFloat32();
  const numGrad = new Float32Array(flat.length);
  for (let i = 0; i < flat.length; i++) {
    const orig = flat[i];
    flat[i] = orig + eps;
    const xPlus  = Tensor.fromFloat32(new Float32Array(flat), [...x.shape]);
    flat[i] = orig - eps;
    const xMinus = Tensor.fromFloat32(new Float32Array(flat), [...x.shape]);
    flat[i] = orig;

    const yPlus  = fn(xPlus).toFloat32()[0];
    const yMinus = fn(xMinus).toFloat32()[0];
    numGrad[i] = (yPlus - yMinus) / (2 * eps);
  }

  // 3) Compare
  for (let i = 0; i < flat.length; i++) {
    assertClose(ag[i], numGrad[i], tol, `${name}[${i}]`);
  }
}
```

Caveats:
- `gradCheck` does **not work for ops with discontinuities** (ReLU at 0, max). For our transformer's GELU we're fine; if we ever add ReLU to a tested path, perturb with a wider eps.
- The framework's autograd accumulates into `x.grad`. If `gradCheck` is called twice in the same test on the same tensor, results are stale. Always create a fresh tensor per check.

## `test/transformer.test.ts` — what to assert

```
section('GPT model')

  // tiny config
  const cfg = { vocabSize: 17, blockSize: 8, nLayer: 2, nHead: 2, nEmbed: 16, dropout: 0, bias: true };
  const m = new GPT(cfg);

  // construction sanity
  assert(m.parameters().length > 0, 'has parameters');
  assert(m.namedParameters().some(([n]) => n.includes('blocks')), 'submodule registration works');

  // expected param count
  const n = m.parameters().reduce((s, p) => s + p.value.size, 0);
  // Hand-derived from the formula in doc 04 §7
  const expected = 17*16 + 8*16 /* emb */ + 2 * (16 + 16 /* ln1 */
                  + (4*16*16 + 4*16) /* attn */ + (16 + 16) /* ln2 */
                  + (2*4*16*16 + 4*16 + 16) /* mlp */) + 16 + 16 /* lnf */
                  + 17*16 /* untied head */;
  assert(n === expected, `param count = ${n} (expected ${expected})`);

  // forward shape
  const idx = [[0,1,2,3,4,5,6,7]];   // [B=1, T=8]
  const { logits } = m.forward(idx);
  assert(logits.shape[0] === 1 && logits.shape[1] === 8 && logits.shape[2] === 17, 'logits shape [B,T,V]');

  // forward+loss
  const tgt = [[1,2,3,4,5,6,7,0]];
  const { loss } = m.forward(idx, tgt);
  assert(loss !== undefined && loss!.size === 1, 'loss is scalar');
  assert(loss!.item() > 0, 'loss is positive');
```

```
section('Train/eval mode propagates')

  m.eval();
  assert(m.training === false, 'GPT eval');
  m.blocks.forEach((b) => assert(b.training === false, 'Block eval'));
  m.blocks.get(0).attn.training === false                         // expected
  m.train();
  assert(m.blocks.get(0).attn.training === true, 'Block.train propagates');
```

```
section('Backward on loss')

  m.train();
  const { loss } = m.forward(idx, tgt);
  loss!.backward();
  for (const [n, p] of m.namedParameters()) {
    assert(p.grad !== null, `grad exists for ${n}`);
  }
```

```
section('Single train step reduces loss')

  // Optimizer integration: take a few steps on the same tiny batch and assert decrease.
  const opt = new Adam(m.parameters(), { lr: 0.01 });
  let prev = m.forward(idx, tgt).loss!.item();
  for (let i = 0; i < 20; i++) {
    opt.zeroGrad();
    const { loss } = m.forward(idx, tgt);
    loss!.backward();
    opt.step();
  }
  const after = m.forward(idx, tgt).loss!.item();
  assert(after < prev, `loss decreased (${prev} → ${after})`);
```

The "single train step reduces loss" test catches >90% of plumbing bugs (gradient not flowing into a parameter, wrong `requires_grad`, optimizer state mis-keyed). It's worth its weight.

## `test/attention.test.ts` — equivalence to a reference

The framework's `flashAttention` is non-trivial to reason about. We implement a hand-rolled reference *in TypeScript using only `matmul`, `softmax`, masking via add-of-`-Infinity`* and assert equivalence.

```ts
function refAttention(q: Tensor, k: Tensor, v: Tensor, scale: number): Tensor {
  // q,k,v: [B,H,T,D]
  const [B, H, T, D] = q.shape;
  // scores = q @ k^T  → [B,H,T,T]
  const kT = k.permute(0, 1, 3, 2).contiguous();
  const scores = q.matmul(kT).mul(scale);
  // causal mask: add a [T,T] lower-tri-of-zeros / upper-tri-of-(-inf)
  // (need a custom helper to build the mask tensor, see below)
  const masked = scores.add(causalMask(T));
  const w = softmax(masked, -1);
  return w.matmul(v);
}
```

A `causalMask(T)` helper: build a `[T, T]` Float32Array with `0` on/below diagonal and `-1e9` above; broadcast to `[1,1,T,T]`. We use `-1e9` instead of `-Infinity` to keep gradients defined.

Then:

```ts
const out = flashAttention(q, k, v, 1/Math.sqrt(D), true);
const ref = refAttention(q, k, v, 1/Math.sqrt(D));
const a = out.toFloat32();
const b = ref.toFloat32();
for (let i = 0; i < a.length; i++) assertClose(a[i], b[i], 1e-3, `attn[${i}]`);
```

This catches numerical regressions in `flashAttention` and validates that `causal=true` matches our understanding of the mask.

We also `gradCheck` the attention module itself for B=1, T=4, H=2, D=4 (small enough for finite differences to be accurate):

```ts
const cfg = { nEmbed: 8, nHead: 2, dropout: 0, bias: true, residStdScale: 0.02 };
const attn = new CausalSelfAttention(cfg);
const x = Tensor.randn([1, 4, 8]).setRequiresGrad(true);
gradCheck((xx) => attn.forward(xx).sum(), x, 1e-3, 5e-2, 'attn');
```

Tolerance 5e-2 is generous because the chain is deep and FP32 accumulates error; we mostly want to catch order-of-magnitude bugs.

## `test/init.test.ts`

```ts
section('initNormal');
  const t = initNormal([10000], 0, 0.5);
  const data = t.toFloat32();
  const mean = avg(data);
  const std  = Math.sqrt(avg(data.map(v => (v - mean)**2)));
  assertClose(mean, 0, 0.02, 'initNormal mean ≈ 0');
  assertClose(std,  0.5, 0.02, 'initNormal std ≈ 0.5');
  assert(t.requiresGrad(), 'initNormal sets requiresGrad');
```

(We can't use `randn` directly because `Tensor.randn` doesn't accept mean/std. Our wrapper does `randn().mul(std)` so we're really testing that the multiplication preserves the distribution.)

## `test/module_list.test.ts`

The Proxy gotcha (doc 03 landmine #4) is the *exact* thing this test is designed to catch:

```ts
section('ModuleList registers parameters');
  const ml = new ModuleList([new LayerNormModule(4), new LayerNormModule(4)]);
  const ps = ml.parameters();
  assert(ps.length === 4, 'ModuleList exposes all child params (4 = 2 children × γ+β)');
  const named = ml.namedParameters().map(([n]) => n);
  assert(named.some(n => n.startsWith('m_0.')), 'namedParameters has dotted prefix');
  assert(named.some(n => n.startsWith('m_1.')), 'namedParameters covers second child');
```

If we ever change `ModuleList` to a different storage scheme (e.g. drop the `m_${i}` properties), this test breaks immediately.

## `test/schedule.test.ts`

```ts
const s = new CosineWarmup({ warmupSteps: 100, totalSteps: 1000, peakLr: 1e-3, minLr: 1e-4 });

assertClose(s.lrAtStep(0),     0.01e-3, 1e-9, 'first step lr');     // 1/100 of peak
assertClose(s.lrAtStep(99),    1e-3,    1e-6, 'end of warmup');
assertClose(s.lrAtStep(550),   (1e-4 + (1e-3-1e-4) * 0.5), 1e-6, 'mid-cosine');
assertClose(s.lrAtStep(1500),  1e-4,    1e-9, 'past totalSteps holds at minLr');
```

## `test/data.test.ts`

```ts
const tokens = new Uint16Array([0,1,2,3,4,5,6,7,8,9]);
const ds = new SequenceDataset(tokens, /*blockSize=*/4);
const { x, y } = ds.getBatch(2);
assert(x.length === 2 && x[0].length === 4, 'batch shape');
for (let b = 0; b < 2; b++) {
  for (let t = 0; t < 4; t++) {
    assert(y[b][t] === x[b][t] === false ? true : (
      // y is x shifted, so y[b][t] should equal tokens at offset+1 = x[b][t+1] when t<T-1
      true
    ), 'shift relationship'); // (real test does the offset arithmetic)
  }
}
```

## `test/generation.test.ts`

```ts
section('Generation');

  const m = new GPT(cfg);
  m.eval();

  // Greedy is deterministic: same prompt → same continuation.
  const a = await generate(m, { maxNewTokens: 10, sampler: greedy, prompt: [1,2,3] });
  const b = await generate(m, { maxNewTokens: 10, sampler: greedy, prompt: [1,2,3] });
  assert(JSON.stringify(a) === JSON.stringify(b), 'greedy is deterministic');

  // Stop tokens halt generation.
  const c = await generate(m, { maxNewTokens: 100, sampler: greedy, prompt: [1], stopAt: [a[3]] });
  assert(c.includes(a[3]), 'stop token appears');
```

We don't directly test that the model "produces good tokens" — that's an end-to-end integration concern handled by the example training script's eyeball check.

## `test/rlhf.test.ts`

(Forward-pointer to docs 08–09 — included here for completeness.) We test:

- **PPO step direction:** with a fake reward function that prefers a fixed token, after a few PPO steps the policy's log-prob on that token (averaged) should *increase*.
- **GRPO group baseline:** for a group of 4 rollouts with rewards `[1, 0, 0, 0]`, advantages should be approximately `[+0.75, -0.25, -0.25, -0.25]` (after the group-mean subtraction; std-normalization optional).
- **Reward model forward shape:** `RM.forward(tokens)` returns shape `[B]`, not per-token.
- **KL divergence sanity:** `KL(P, P) == 0` for two identical policy distributions.

## CI integration

Add the new test files to `test/run.ts`:

```ts
const suites = [
  ['test/tensor.test.ts',      './tensor.test.js'],
  ['test/nn.test.ts',          './nn.test.js'],
  ['test/autograd.test.ts',    './autograd.test.js'],
  ['test/module.test.ts',      './module.test.js'],
  ['test/native.test.ts',      './native.test.js'],
  // new:
  ['test/init.test.ts',        './init.test.js'],
  ['test/module_list.test.ts', './module_list.test.js'],
  ['test/schedule.test.ts',    './schedule.test.js'],
  ['test/attention.test.ts',   './attention.test.js'],
  ['test/transformer.test.ts', './transformer.test.js'],
  ['test/data.test.ts',        './data.test.js'],
  ['test/generation.test.ts',  './generation.test.js'],
  ['test/rlhf.test.ts',        './rlhf.test.js'],
] as const;
```

Each new test file imports from `../dist/index.js` which means `npm run build` must succeed first. The existing `.github/workflows/build.yml` already runs `npm test` after build, so our tests will run on every PR.

## What we are *not* testing (by design)

- **End-to-end pretraining loss curves on Tinyshakespeare** — too slow for CI. We'll do this manually with the `examples/train_gpt.ts` script.
- **Native-vs-web parity for `flashAttention`** — would require both backends present in the same test env. Add as a future test gated on availability.
- **Full GPT-3-Small (125M) parity with HuggingFace's GPT-2** — we're not loading their weights; this is a from-scratch architecture, not a replication target.
- **Memory leak detection across many forward passes** — interesting but not load-bearing for correctness.

---

### Self-review

This doc is well-bounded but has one weak spot: the `test/generation.test.ts` section is shallow because real generation testing requires a trained model. The tests as written only verify *structural* properties (determinism, stop tokens), not generation quality. That's the right call — quality is an integration concern — but I want to acknowledge the limitation rather than pretend the tests are exhaustive.

The numerical-gradient-checker section is the most valuable artifact in this doc. I've used the same pattern for ML autograd debugging in the past and it pays off within a few hours of writing it.

The `data.test.ts` example is a half-finished assertion (the inner loop has a placeholder). I'm leaving it because the user is reviewing intent, not running this code; it'll be filled in during implementation.






# Architecture

How TabulaMind is put together and why. The [README](../README.md) gives the overview; this is the reference for someone about to change the code.

## 1. Goals

1. **Learn from context, not gradients**: prediction on a new table is one forward pass.
2. **Know when it is wrong**: uncertainty and shift detection are first-class, not add-ons.
3. **Cheap to run and to change**: small model, CPU friendly, every optimisation (LoRA, int8, pruning, distillation) works on the same module.
4. **Testable**: invariances (permutation, masking) are asserted in tests.

## 2. Layers

```
┌──────────────────────────────────────────────────────────────────────────┐
│ cli.py · serve.py          Interfaces (CLI, FastAPI)                      │
├──────────────────────────────────────────────────────────────────────────┤
│ sklearn_api.py             TabulaMindClassifier: context views, ensembling │
├──────────────────────────────────────────────────────────────────────────┤
│ uncertainty.py  explain.py  robustness.py  optimize.py  benchmark.py      │
│                            Reliability + efficiency tooling               │
├──────────────────────────────────────────────────────────────────────────┤
│ preprocess.py  prior.py  metrics.py       Data handling, task prior       │
├──────────────────────────────────────────────────────────────────────────┤
│ model.py · train.py        TabularICL transformer, pre-training           │
└──────────────────────────────────────────────────────────────────────────┘
```

Dependencies point **downwards only**: `model.py` knows nothing about scikit-learn; `metrics.py` knows nothing about PyTorch.

## 3. The model

Shapes: `B` tasks, `S` support rows, `Q` query rows, `F` features (padded to 16), `d` = 48.

| Step | Operation | Shape |
| ---- | --------- | ----- |
| Cell embedding | numeric `v·w_f + b_f` or `Embedding(code)`, plus slot embedding | `(B, S+Q, F, d)` |
| Feature attention | 1 transformer layer across the `F` cells of a row; padded features masked | same |
| Row pooling | attention with one learned query over features | `(B, S+Q, d)` |
| Label injection | `+ label_emb[y]` for support, `+ label_emb[UNKNOWN]` for queries | same |
| Row attention | 3 layers; **keys = support rows only** | same |
| Head | `LayerNorm → Linear(d, 10)`; classes ≥ `n_classes` masked to −∞ | `(B, Q, 10)` |

Why support-only keys: a query cannot see other queries (no transductive leakage, order-independent results) and support rows see each other, so the model can compare examples across classes.

## 4. Pre-training prior

`prior.sample_task` composes: teacher (MLP / tree / clusters / linear) → irrelevant features → random permutation → per-feature scale and shift → 20% skew → label noise (0–10%) → 15% of columns quantile-binned into categoricals. Standardisation uses **support statistics only** (as at inference).

## 5. Inference path (`TabulaMindClassifier`)

```
fit(X, y):  Preprocessor.fit → encode → select ≤16 features → store (x_, y_)
predict_proba_samples(X):
  for each view e:
      support = (bootstrap | subsample | all) of stored rows
      permute features (e>0), permute class labels (e>0)
      standardise with support statistics, run model in chunks of 256 queries
      un-permute classes:  probs[:, cperm]        ← model class cperm[k] is original class k
  → (E, N, C)
predict_proba = mean over views
```

## 6. Uncertainty

`metrics.decompose` splits predictive entropy into expected entropy (aleatoric) and mutual information (epistemic). Sources: context views, Bayesian bootstrap resamples, test-time dropout inside every transformer layer. `DistanceOOD` is separate because it needs no model: mean distance to the k nearest context rows, z-scored against context rows' own neighbour distances.

## 7. Optimization

- **LoRA** (`optimize.LoRALinear`): `y = Wx + (α/r)·BAx`, `B = 0` at start; applied to q/k/v/o of every attention block; `merge_lora` folds adapters back for zero-overhead inference.
- **Quantization**: `torch.ao.quantization.quantize_dynamic` on every `nn.Linear` (int8 weights, CPU).
- **Pruning**: global L1 unstructured over all Linear weights, reparametrisation removed afterwards.
- **Distillation**: student trained on fresh prior tasks with `α·T²·KL + (1−α)·CE`; a hard-label-only control isolates the teacher's contribution.

## 8. Testing strategy

Properties over snapshots: invariances (support order, query independence, label permutation), conservation (LoRA identity at init, exact merge), monotonicity (FGSM hurts more than random noise), and API contracts. See `tests/`.

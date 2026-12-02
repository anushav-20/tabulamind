# TabulaMind — Tabular Foundation Model for Few-Shot Prediction and Model Reliability

[![CI](https://github.com/anushav-20/tabulamind/actions/workflows/ci.yml/badge.svg)](https://github.com/anushav-20/tabulamind/actions/workflows/ci.yml)
![Tests](https://img.shields.io/badge/tests-36%20passing-brightgreen)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)

TabulaMind is a small, from-scratch **transformer that classifies tables it has never seen, without any gradient step**. You hand it a few labelled rows; it reads them as context and predicts new rows in one forward pass (in-context learning, in the style of TabPFN). Around the model sits a reliability toolkit: calibrated uncertainty, SHAP explanations, robustness stress tests, and compression (LoRA, int8, pruning, distillation).

It has three parts:

1. **Model (`tabulamind/model.py`, `prior.py`, `train.py`):** cell embeddings → feature attention → row pooling → support-only row attention. Meta-trained on synthetic tasks, so it never sees a real dataset.
2. **Reliability toolkit:** uncertainty (context ensembles, Bayesian bootstrap, MC dropout), OOD detection, SHAP / permutation importance / pairwise interactions, robustness (missing values, noise features, covariate shift, label noise, FGSM), and optimization (LoRA, quantization, pruning, distillation, benchmarking).
3. **Library + service:** a scikit-learn compatible `TabulaMindClassifier`, a CLI, and a FastAPI service that returns predictions, uncertainty and review flags.

> **Stack:** Python · PyTorch · NumPy · pandas · scikit-learn · SHAP · XGBoost / LightGBM / CatBoost (baselines) · FastAPI · pytest · ruff · GitHub Actions · Docker

> **Honest summary of the results (see [Results](#results)):** a 90k-parameter model meta-trained for ~20 CPU-minutes is **competitive with tuned tree ensembles on small tables (≤100 rows) and ranks 4th of 7 overall**; it does **not** beat RandomForest/CatBoost on average. It is the **most robust model to missing values, covariate shift and label noise** among those tested, and its ensemble uncertainty catches more errors than XGBoost's confidence. TabPFN and TabICL could not be run here (see [Limitations](#limitations)).

---

## Contents

- [Why I built this](#why-i-built-this)
- [Results](#results)
- [Screenshots](#screenshots)
- [Features](#features)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Scripts](#scripts)
- [Project structure](#project-structure)
- [Architecture](#architecture)
- [Testing](#testing)
- [Security](#security)
- [Deployment](#deployment)
- [Configuration](#configuration)
- [Limitations](#limitations)
- [Extending the project](#extending-the-project)
- [Future improvements](#future-improvements)
- [Further documentation](#further-documentation)

---

## Why I built this

Tabular foundation models (TabPFN, TabICL) change the workflow from "train a model per dataset" to "show the model your data". I wanted to understand that idea end to end, not just call a library: how the architecture handles rows and features, how a *prior* of synthetic tasks teaches it to learn, and — the part that matters in practice — **when to trust it**. So the project asks five questions and answers each with a script you can re-run:

| # | Question | Where answered |
| - | -------- | -------------- |
| 1 | Can a custom tabular transformer compete with conventional ML in few-shot settings? | [RQ1](docs/results/RESULTS.md) |
| 2 | Does a model trained only on synthetic tasks generalize to unseen real datasets? | RQ2 |
| 3 | Does uncertainty estimation improve identification of high-risk predictions? | RQ3 |
| 4 | How do missing values, noise and distribution shift affect it? | RQ4 |
| 5 | Can quantization / pruning / distillation reduce cost without hurting accuracy? | RQ5 |

Every number below is produced by `python scripts/run_research.py` and stored in [`docs/results/`](docs/results/RESULTS.md). Negative results are reported.

## Results

Setup: 9 datasets (iris, wine, breast cancer, digits, moons, circles, 3 synthetic), training sizes 10/20/50/100/all, 3 seeds, CPU only. Baselines use fixed reasonable hyper-parameters (no per-dataset tuning).

**RQ1 — few-shot accuracy** (mean over datasets and seeds)

| training rows | CatBoost | LightGBM | LogReg | RandomForest | **TabulaMind** | XGBoost | kNN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | 0.746 | 0.637 | 0.743 | 0.763 | **0.745** | 0.644 | 0.672 |
| 20 | 0.763 | 0.700 | 0.744 | 0.790 | **0.780** | 0.708 | 0.713 |
| 50 | 0.831 | 0.795 | 0.800 | 0.850 | **0.831** | 0.795 | 0.816 |
| 100 | 0.873 | 0.830 | 0.828 | 0.879 | **0.851** | 0.848 | 0.856 |
| all | 0.936 | 0.920 | 0.884 | 0.934 | **0.885** | 0.927 | 0.923 |

Average rank over all cells: RandomForest 2.76, CatBoost 3.32, LogReg 3.57, **TabulaMind 3.95**, kNN 4.34, XGBoost 4.90, LightGBM 5.16. → It **beats XGBoost and LightGBM** in this setting but **not RandomForest or CatBoost**, and it degrades relative to trees as training sets grow past the ~100 rows it was meta-trained on.

**RQ2 — generalization from synthetic pre-training** (50 training rows, never-seen real datasets): pretrained **0.829** vs. the same architecture with random weights **0.374**. The gap is the effect of meta-training.

**RQ3 — uncertainty.** Flagging the 20% most-uncertain rows catches **60%** of errors with the context-ensemble entropy vs. **39%** with XGBoost's `1 − max prob` (AURC 0.095 vs 0.121). For *shift detection* a plain k-NN distance in feature space (AUROC **0.95**) beats every model-based score (best: ensemble mutual information 0.78) — useful to know: model uncertainty alone is not a good shift alarm. Temperature scaling on a held-out context slice cut ECE on 3 of 5 datasets (e.g. digits 0.236 → 0.095).

**RQ4 — robustness** (mean over 4 datasets, 100 rows): at 50% missing cells TabulaMind keeps **0.783** (XGBoost 0.616, LightGBM 0.603); at a 2σ covariate shift **0.676** (XGBoost 0.408); with 40% label noise **0.821** (XGBoost 0.752). Against FGSM perturbations crafted on TabulaMind and transferred, it is *not* more robust (0.460 vs 0.492 for XGBoost at ε = 0.6) — attacks hurt the model they were built on.

**RQ5 — optimization.** Dynamic **int8** quantization cut the serialized model from 0.386 MB to 0.156 MB with accuracy 0.786 → 0.785 (but it was *slower* on this CPU: 8.5 ms vs 6.3 ms). **Pruning** is free up to 30% sparsity (0.785), costs 1 point at 50% and 6 at 70% (and saves nothing without sparse kernels). **Distillation** into a 19k-parameter student reaches 0.722 vs 0.626 for the same student trained on hard labels only. **LoRA** (7.7k trainable params vs 89.6k) did *not* beat full fine-tuning here; with 60 episodes on ≤60 rows neither reliably improved a model that already works in-context.

Figures: [`rq1_fewshot.png`](docs/results/rq1_fewshot.png), [`rq2_pretraining_loss.png`](docs/results/rq2_pretraining_loss.png), [`rq4_robustness.png`](docs/results/rq4_robustness.png). Full tables: [`docs/results/RESULTS.md`](docs/results/RESULTS.md).

## Screenshots

| | |
| --- | --- |
| ![Few-shot learning curves](docs/screenshots/fewshot-learning-curves.webp) **Few-shot learning curves:** accuracy vs. number of training rows, TabulaMind (thick line) against six baselines | ![Pre-training loss](docs/screenshots/pretraining-loss.webp) **Meta-training loss** on the synthetic task prior |

![Robustness](docs/screenshots/robustness.webp)
**Robustness:** missing values, covariate shift, noise features, label noise and transferred FGSM attacks, TabulaMind vs. four baselines.

---

## Features

| Area | What is implemented |
| ---- | ------------------- |
| Model | PyTorch transformer, numeric + categorical cell embeddings, feature attention, learned-query row pooling, support-only row attention, class masking, permutation-invariant by construction |
| Meta-learning | Episodic pre-training on 4 synthetic task families (MLP, decision-tree, cluster, linear teachers) with irrelevant features, label noise, skew and categorical columns |
| Library | `fit / predict / predict_proba` (scikit-learn API), DataFrames, string labels, NaNs, unseen categories, >16 features (mutual-information selection) |
| Benchmarking | XGBoost, LightGBM, CatBoost, RandomForest, LogReg, kNN; accuracy, log-loss, ECE, fit time, latency, memory; adapters for TabPFN / TabICL when installable |
| Uncertainty | context ensemble, Bayesian bootstrap, MC dropout, epistemic/aleatoric split, k-NN distance OOD, temperature scaling, risk-coverage and review triage |
| Explanations | KernelSHAP, permutation importance, pairwise interaction matrix, feature-attention maps |
| Robustness | missing values, noise features, covariate shift, label noise, FGSM (white-box on TabulaMind, transfer to others) |
| Optimization | own LoRA, int8 dynamic quantization, global magnitude pruning, knowledge distillation, latency/size/memory benchmark |
| Service | CLI (`tabulamind predict`), FastAPI `/predict` with review flags |

## How it works

### 1. One forward pass is the whole "training"

```
labelled rows (support)  ─┐
                          ├─▶ cell embed ─▶ feature attention ─▶ row vector ─┐
query rows               ─┘                                                  │
                                      + label embedding (support) / "unknown" (query)
                                                                              ▼
                                      row attention: every row attends to SUPPORT rows only
                                                                              ▼
                                                              class logits for each query row
```

Queries never attend to each other or to themselves-as-labelled, so one query's prediction cannot leak into another (tested). Row order does not matter (tested).

### 2. Where the training data comes from

No real data is used for pre-training. `prior.py` draws a fresh random classification task for every episode — random number of features/classes, random teacher function, random scales, skew, label noise, categorical columns — and the model is trained to predict held-out rows of that task from the rest. Learning *how to learn from a table* is the skill being meta-trained.

### 3. Inference views

`TabulaMindClassifier` averages `n_ensemble` randomised views of the same context (feature order, class order, optional bootstrap resample). The averaging improves accuracy and its **disagreement is the epistemic-uncertainty signal**.

### 4. Reliability loop

```
predict_proba_samples ─▶ decompose (aleatoric + epistemic) ─▶ rank by uncertainty ─▶ flag top-k for human review
        ▲                                                         │
   DistanceOOD (k-NN in feature space) ───────────────────────────┘ shift alarm
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[all]"
```

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from tabulamind import TabulaMindClassifier, metrics

X, y = load_wine(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, train_size=30, stratify=y, random_state=0)

clf = TabulaMindClassifier(n_ensemble=4).fit(Xtr, ytr)      # no training happens here
print((clf.predict(Xte) == yte).mean())

u = metrics.decompose(clf.predict_proba_samples(Xte))       # confidence, entropy, mutual_info ...
review = u["entropy"].argsort()[-10:]                        # the 10 rows a human should look at
```

```bash
tabulamind predict train.csv test.csv --target label          # CLI
uvicorn tabulamind.serve:app                                  # API → http://localhost:8000/docs
docker compose up --build                                     # API in Docker
```

## Scripts

| Command | What it does |
| ------- | ------------ |
| `make check` | ruff + pytest (same as CI) |
| `make test` / `make coverage` | tests / with coverage |
| `make pretrain` | re-train the model on the synthetic prior (~20 min on 4 CPU cores) → `tabulamind/weights/` |
| `make research` | all five experiments → `docs/results/` (~15 min) |
| `make serve` | API with auto-reload |

## Project structure

```
tabulamind/
├── tabulamind/
│   ├── model.py          TabularICL transformer, LoRA-friendly MHA
│   ├── prior.py          synthetic task generator (meta-training data)
│   ├── train.py          episodic pre-training, checkpoints
│   ├── preprocess.py     typing, imputation, categorical codes, feature selection
│   ├── sklearn_api.py    TabulaMindClassifier
│   ├── uncertainty.py    ensembles, Bayesian bootstrap, MC dropout, OOD, temperature
│   ├── explain.py        SHAP, permutation importance, interactions, attention
│   ├── robustness.py     missing / noise / shift / label noise / FGSM
│   ├── optimize.py       LoRA, int8, pruning, distillation, benchmarking
│   ├── benchmark.py      baselines, datasets, harness
│   ├── metrics.py        ECE, log-loss, AUROC, risk-coverage, triage
│   ├── cli.py, serve.py  command line and FastAPI
│   └── weights/          shipped pretrained checkpoint (0.4 MB)
├── scripts/              pretrain.py, run_research.py
├── tests/                36 tests
├── docs/                 ARCHITECTURE.md, DECISIONS.md, results/
└── .github/workflows/    ci.yml, publish.yml
```

## Architecture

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

More detail, including the reasoning behind the main choices, is in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Testing

36 tests (`pytest`). They check *properties*, not just shapes: queries cannot see each other; support order is irrelevant; class-label permutation invariance; **every individual randomised view is correct** (regression test for a bug found during development — see [CHANGELOG](CHANGELOG.md)); LoRA starts identical to the base model and merging is exact; quantization shrinks the model; pruning hits the requested sparsity; FGSM with ε = 0 is the identity and hurts more than random noise; the API rejects malformed input.

## Security

- The API validates every field (pydantic): row/column counts, ≤ 2000 rows, finite types; malformed requests return 422.
- Models are loaded with `torch.load(weights_only=False)` **only from the shipped checkpoint or a path you pass**. Never load checkpoints from untrusted sources.
- The container runs as a non-root user.

## Deployment

`docker compose up --build` serves the API. The `Publish image` workflow (manual) pushes the image to GitHub Container Registry. Inference is CPU-friendly (≈6 ms for 128 context + 128 query rows).

## Configuration

| Variable / argument | Meaning |
| ------------------- | ------- |
| `TabulaMindClassifier(n_ensemble=4)` | randomised context views averaged per prediction |
| `max_support=512` | rows of context used (the model was trained on ≤ 96; larger works but is out-of-distribution) |
| `weights=` | path or `TabularICL` instance (e.g. a LoRA-adapted or int8 model) |
| `OMP_NUM_THREADS` | CPU threads |

## Limitations

Stated plainly, because they bound what the results mean:

- **Scale.** ≤ 16 features (more are reduced by mutual information), ≤ 10 classes, classification only. The model is 90k parameters trained for ~20 CPU-minutes; it is a research prototype, not a TabPFN replacement.
- **TabPFN and TabICL were not benchmarked.** Their weights download from Hugging Face, which this environment cannot reach, so the adapters report "unavailable" instead of skipping silently. **Orion and TabTune** have no public implementation I could use, so they are not implemented. Run `pip install -e ".[foundation]"` with network access and `python scripts/run_research.py` to include them.
- **Datasets are the ones bundled with scikit-learn plus synthetic data** (no OpenML/UCI download was possible). Benchmarks are on 9 datasets × 3 seeds with fixed baseline hyper-parameters, so rankings are indicative, not definitive.
- **Memory numbers are weak:** on CPU the RSS growth of one forward pass rounds to ~0; the benchmark reports CUDA peak memory when a GPU exists. The "params" column for int8 counts only unpacked parameters.
- **Bayesian methods** are approximations (Bayesian bootstrap over the context; the PFN objective itself is an amortised posterior), not an exact Bayesian treatment.

## Extending the project

- **New teacher family:** add a function to `prior.py` and append it to `TEACHERS`; re-run `make pretrain`.
- **New baseline:** add a factory to `benchmark.MODELS`.
- **New robustness test:** add a function to `robustness.py` and a section in `scripts/run_research.py`.
- **Bigger model:** change `ModelConfig` (d_model, layers) and pretrain longer.

## Future improvements

- Regression head and more classes/features; longer context (trained with larger support sets).
- Pre-train on a much larger prior and for longer; compare against TabPFN/TabICL where weights are available.
- Real-world benchmark suites (OpenML-CC18, TabArena) and per-dataset tuned baselines.
- Conformal prediction for coverage guarantees; GPU memory benchmarks.

## Further documentation

- [Architecture](docs/ARCHITECTURE.md) — layers, tensor shapes, data flow
- [Decisions (ADRs)](docs/DECISIONS.md) — why things are the way they are
- [Results](docs/results/RESULTS.md) — every table and figure
- [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

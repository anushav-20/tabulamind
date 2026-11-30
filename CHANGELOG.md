# Changelog

## 0.1.0

### Added
- `TabularICL` transformer, synthetic task prior, episodic pre-training, shipped checkpoint.
- scikit-learn compatible `TabulaMindClassifier`, CLI and FastAPI service.
- Uncertainty (context ensemble, Bayesian bootstrap, MC dropout, k-NN OOD, temperature scaling), SHAP / permutation / interaction explanations.
- Robustness suite (missing, noise features, covariate shift, label noise, FGSM).
- LoRA, int8 quantization, pruning, distillation, benchmark harness.
- Benchmarks against XGBoost, LightGBM, CatBoost, RandomForest, LogReg, kNN; TabPFN / TabICL adapters.
- CI (lint + tests + coverage gate + Docker build), manual image publish.

### Fixed
- **Class-order bug in ensemble views.** Each randomised view permutes class labels before the forward pass; outputs were mapped back with the *inverse* permutation instead of the permutation. Views with a non-involutive permutation returned wrong classes, which mostly cancelled in the average and hid the bug. Found when per-view accuracies were far below chance; fixed and covered by `test_every_randomised_view_is_individually_correct`. All reported benchmark numbers were regenerated after the fix.
- Categorical detection for pandas 3 string dtype.

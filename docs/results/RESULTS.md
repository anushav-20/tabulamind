# TabulaMind research results

All numbers below were produced by `python scripts/run_research.py` in this repository's environment (CPU only, no network).

## RQ1 - Can a tabular transformer beat conventional ML in few-shot settings?

![fewshot](rq1_fewshot.png)

Mean accuracy by training-set size (all models, 9 datasets, 3 seeds):

| training_rows | CatBoost | LightGBM | LogReg | RandomForest | TabulaMind | XGBoost | kNN |
|---|---|---|---|---|---|---|---|
| 10 | 0.746 | 0.637 | 0.743 | 0.763 | 0.745 | 0.644 | 0.672 |
| 20 | 0.763 | 0.700 | 0.744 | 0.790 | 0.780 | 0.708 | 0.713 |
| 50 | 0.831 | 0.795 | 0.800 | 0.850 | 0.831 | 0.795 | 0.816 |
| 100 | 0.873 | 0.830 | 0.828 | 0.879 | 0.851 | 0.848 | 0.856 |
| all | 0.936 | 0.920 | 0.884 | 0.934 | 0.885 | 0.927 | 0.923 |

Average rank over all (dataset, n_train, seed) cells (1 = best):

| model | avg_rank |
|---|---|
| RandomForest | 2.763 |
| CatBoost | 3.322 |
| LogReg | 3.567 |
| TabulaMind | 3.948 |
| kNN | 4.344 |
| XGBoost | 4.900 |
| LightGBM | 5.156 |

Per-dataset accuracy with 20 training rows:

| dataset | CatBoost | LightGBM | LogReg | RandomForest | TabulaMind | XGBoost | kNN |
|---|---|---|---|---|---|---|---|
| breast_cancer | 0.904 | 0.850 | 0.934 | 0.908 | 0.926 | 0.867 | 0.889 |
| circles | 0.733 | 0.804 | 0.520 | 0.828 | 0.789 | 0.691 | 0.687 |
| digits | 0.630 | 0.348 | 0.644 | 0.669 | 0.596 | 0.528 | 0.456 |
| iris | 0.970 | 0.881 | 0.837 | 0.956 | 0.867 | 0.874 | 0.830 |
| moons | 0.809 | 0.800 | 0.839 | 0.809 | 0.835 | 0.783 | 0.857 |
| synthetic_easy | 0.886 | 0.817 | 0.868 | 0.900 | 0.906 | 0.889 | 0.810 |
| synthetic_hard | 0.481 | 0.478 | 0.469 | 0.476 | 0.482 | 0.482 | 0.460 |
| synthetic_multiclass | 0.547 | 0.431 | 0.596 | 0.579 | 0.638 | 0.402 | 0.493 |
| wine | 0.907 | 0.895 | 0.988 | 0.981 | 0.981 | 0.852 | 0.932 |

Accuracy / calibration / cost, averaged over every cell:

| model | accuracy | log_loss | ece | fit_s | predict_ms_per_row |
|---|---|---|---|---|---|
| RandomForest | 0.841 | 0.501 | 0.135 | 0.299 | 0.777 |
| CatBoost | 0.827 | 0.508 | 0.128 | 0.059 | 0.006 |
| TabulaMind | 0.817 | 0.520 | 0.117 | 0.059 | 0.730 |
| kNN | 0.794 | 1.128 | 0.076 | 0.003 | 0.073 |
| LogReg | 0.793 | 0.517 | 0.092 | 0.010 | 0.015 |
| XGBoost | 0.782 | 0.573 | 0.098 | 0.046 | 0.014 |
| LightGBM | 0.775 | 1.215 | 0.184 | 0.047 | 0.018 |

## RQ2 - Does a model pretrained on synthetic tasks generalize to unseen real datasets?

The model never saw any of these datasets: it was meta-trained only on generated tasks. 50 training rows per dataset.

![loss](rq2_pretraining_loss.png)

| dataset | pretrained | random init (no meta-training) |
|---|---|---|
| breast_cancer | 0.928 | 0.626 |
| circles | 0.867 | 0.500 |
| digits | 0.719 | 0.088 |
| iris | 0.933 | 0.459 |
| moons | 0.865 | 0.500 |
| synthetic_easy | 0.935 | 0.504 |
| synthetic_hard | 0.539 | 0.218 |
| synthetic_multiclass | 0.727 | 0.168 |
| wine | 0.951 | 0.302 |

Mean: pretrained **0.829** vs random-init **0.374**.

## RQ3 - Does uncertainty estimation help find high-risk predictions?

**Selective prediction** (flag the 20% most-uncertain test rows for human review; `aurc` lower is better), mean over 5 datasets with 100 training rows:

| source | score | accuracy | aurc | errors_caught@20% | ece |
|---|---|---|---|---|---|
| context_ensemble | entropy | 0.815 | 0.095 | 0.601 | 0.157 |
| bayesian_bootstrap | entropy | 0.807 | 0.101 | 0.605 | 0.152 |
| mc_dropout | entropy | 0.784 | 0.111 | 0.549 | 0.125 |
| xgboost | 1-max_prob | 0.784 | 0.121 | 0.389 | 0.106 |
| bayesian_bootstrap | mutual_info | 0.807 | 0.126 | 0.550 | 0.152 |
| context_ensemble | mutual_info | 0.815 | 0.132 | 0.505 | 0.157 |
| mc_dropout | mutual_info | 0.784 | 0.145 | 0.523 | 0.125 |

**Distribution-shift detection** (AUROC, clean test rows vs. covariate-shifted rows, shift = 1 std):

| score | auroc |
|---|---|
| knn_distance | 0.952 |
| context_ensemble:mutual_info | 0.783 |
| bayesian_bootstrap:mutual_info | 0.684 |
| bayesian_bootstrap:entropy | 0.664 |
| context_ensemble:entropy | 0.664 |
| mc_dropout:entropy | 0.595 |
| mc_dropout:mutual_info | 0.548 |

**Temperature scaling** fitted on a held-out slice of the context:

| dataset | temperature | ece_before | ece_after |
|---|---|---|---|
| breast_cancer | 0.900 | 0.043 | 0.041 |
| wine | 0.500 | 0.130 | 0.054 |
| synthetic_hard | 0.800 | 0.073 | 0.074 |
| synthetic_multiclass | 0.700 | 0.103 | 0.056 |
| digits | 0.700 | 0.236 | 0.095 |

## RQ4 - How do missing values, noise and distribution shift affect it?

![robustness](rq4_robustness.png)

Mean accuracy over 4 datasets (100 training rows). `fgsm_transfer` = perturbations crafted against TabulaMind, replayed on every model.

**covariate_shift**

| level | LightGBM | LogReg | RandomForest | TabulaMind | XGBoost |
|---|---|---|---|---|---|
| 0.000 | 0.837 | 0.876 | 0.865 | 0.866 | 0.849 |
| 0.500 | 0.729 | 0.844 | 0.828 | 0.815 | 0.798 |
| 1.000 | 0.555 | 0.754 | 0.703 | 0.754 | 0.605 |
| 2.000 | 0.398 | 0.648 | 0.534 | 0.676 | 0.408 |

**fgsm_transfer**

| level | LightGBM | LogReg | RandomForest | TabulaMind | XGBoost |
|---|---|---|---|---|---|
| 0.000 | 0.837 | 0.876 | 0.865 | 0.866 | 0.849 |
| 0.100 | 0.792 | 0.833 | 0.817 | 0.809 | 0.820 |
| 0.300 | 0.700 | 0.712 | 0.713 | 0.670 | 0.696 |
| 0.600 | 0.456 | 0.523 | 0.508 | 0.460 | 0.492 |

**label_noise**

| level | LightGBM | LogReg | RandomForest | TabulaMind | XGBoost |
|---|---|---|---|---|---|
| 0.000 | 0.837 | 0.876 | 0.865 | 0.866 | 0.849 |
| 0.200 | 0.741 | 0.841 | 0.834 | 0.837 | 0.810 |
| 0.400 | 0.670 | 0.796 | 0.810 | 0.821 | 0.752 |

**missing**

| level | LightGBM | LogReg | RandomForest | TabulaMind | XGBoost |
|---|---|---|---|---|---|
| 0.000 | 0.837 | 0.876 | 0.865 | 0.866 | 0.849 |
| 0.100 | 0.789 | 0.863 | 0.852 | 0.867 | 0.820 |
| 0.300 | 0.732 | 0.835 | 0.809 | 0.826 | 0.731 |
| 0.500 | 0.603 | 0.783 | 0.729 | 0.783 | 0.616 |

**noise_features**

| level | LightGBM | LogReg | RandomForest | TabulaMind | XGBoost |
|---|---|---|---|---|---|
| 0.000 | 0.837 | 0.876 | 0.865 | 0.866 | 0.849 |
| 5.000 | 0.827 | 0.871 | 0.867 | 0.859 | 0.851 |
| 15.000 | 0.806 | 0.837 | 0.849 | 0.828 | 0.830 |

## RQ5 - Can quantization, pruning and distillation cut inference cost without hurting accuracy?

| variant | accuracy | params | size_mb | latency_ms_p50 | memory_mb |
|---|---|---|---|---|---|
| fp32 baseline | 0.786 | 89626 | 0.386 | 6.301 | 0.000 |
| int8 dynamic quantization | 0.785 | 4656 | 0.156 | 8.476 | 0.000 |
| pruned 30% (sparsity 0.30) | 0.785 | 89626 | 0.386 | 8.430 | 0.000 |
| pruned 50% (sparsity 0.50) | 0.774 | 89626 | 0.386 | 6.400 | 0.000 |
| pruned 70% (sparsity 0.70) | 0.727 | 89626 | 0.386 | 7.690 | 0.000 |
| distilled student (d=24, 2 row layers) | 0.722 | 19210 | 0.098 | 4.187 | 0.000 |
| student, hard labels only (control) | 0.626 | 19210 | 0.098 | 4.032 | 0.000 |

Latency is one forward pass over 128 context rows and 128 query rows (CPU). Memory is RSS growth on CPU (peak CUDA allocation on GPU).

**LoRA vs. full fine-tuning** (60 episodes on each dataset's 60 training rows):

| dataset | method | trainable_params | accuracy_before | accuracy_after |
|---|---|---|---|---|
| wine | full fine-tune | 89626 | 0.981 | 0.981 |
| wine | LoRA r=4 | 7680 | 0.981 | 0.944 |
| synthetic_hard | full fine-tune | 89626 | 0.546 | 0.512 |
| synthetic_hard | LoRA r=4 | 7680 | 0.546 | 0.454 |
| breast_cancer | full fine-tune | 89626 | 0.924 | 0.936 |
| breast_cancer | LoRA r=4 | 7680 | 0.924 | 0.942 |

## Foundation-model baselines that could not run here

- **TabPFN**: unavailable: ModuleNotFoundError: No module named 'tabpfn'
- **TabICL**: unavailable: ModuleNotFoundError: No module named 'tabicl'
- **Orion**: not implemented: no public reference implementation available to this project
- **TabTune**: not implemented: no public reference implementation available to this project

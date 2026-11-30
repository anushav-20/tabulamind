"""Run every TabulaMind experiment and write docs/results/{results.json,RESULTS.md,*.png}.

    python scripts/run_research.py            # ~10 minutes on 4 CPU cores
"""

from __future__ import annotations

import copy
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from tabulamind import benchmark as B
from tabulamind import metrics, optimize, robustness, uncertainty
from tabulamind.model import ModelConfig, TabularICL, count_params
from tabulamind.sklearn_api import TabulaMindClassifier
from tabulamind.train import DEFAULT_WEIGHTS, load

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parents[1] / "docs" / "results"
OUT.mkdir(parents=True, exist_ok=True)
DS = ["iris", "wine", "breast_cancer", "digits", "moons", "circles", "synthetic_easy", "synthetic_hard", "synthetic_multiclass"]


def md(df: pd.DataFrame, fmt="{:.3f}") -> str:
    cols = list(df.columns)
    rows = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        rows.append("| " + " | ".join(fmt.format(v) if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(rows)


def rq1_fewshot(res):
    models = dict(B.MODELS)
    rows = B.run(DS, [10, 20, 50, 100, None], [0, 1, 2], models)
    res["rq1_rows"] = rows
    df = pd.DataFrame([r for r in rows if "error" not in r])
    err = [r for r in rows if "error" in r]
    curve = df.groupby(["model", "n_train"])["accuracy"].mean().unstack(0)
    curve = curve.groupby(curve.index.map(lambda n: n if n <= 100 else 9999)).mean()
    curve.index = ["all" if i > 100 else i for i in curve.index]
    ranks = B.average_rank(rows)
    fig, ax = plt.subplots(figsize=(6, 4))
    plot = df.copy(); plot["n"] = plot.n_train.where(plot.n_train <= 100, 200)
    for m, g in plot.groupby("model"):
        c = g.groupby("n")["accuracy"].mean()
        ax.plot(c.index, c.values, "o-", label=m, lw=2.5 if m == "TabulaMind" else 1.2)
    ax.set_xscale("log"); ax.set_xticks([10, 20, 50, 100, 200], ["10", "20", "50", "100", "all"]); ax.set_xlabel("training rows"); ax.set_ylabel("mean accuracy (9 datasets x 3 seeds)")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT / "rq1_fewshot.png", dpi=140); plt.close(fig)
    per_ds = df[df.n_train == 20].groupby(["dataset", "model"])["accuracy"].mean().unstack().reset_index()
    cost = pd.DataFrame(B.summarize(rows)).sort_values("accuracy", ascending=False)
    res["rq1"] = {"curve": curve.reset_index().to_dict("records"), "ranks": ranks, "errors": err, "summary": cost.to_dict("records")}
    return ("RQ1 - Can a tabular transformer beat conventional ML in few-shot settings?",
            "![fewshot](rq1_fewshot.png)\n\nMean accuracy by training-set size (all models, 9 datasets, 3 seeds):\n\n" + md(curve.rename_axis("training_rows").reset_index())
            + "\n\nAverage rank over all (dataset, n_train, seed) cells (1 = best):\n\n" + md(pd.DataFrame(list(ranks.items()), columns=["model", "avg_rank"]))
            + "\n\nPer-dataset accuracy with 20 training rows:\n\n" + md(per_ds)
            + "\n\nAccuracy / calibration / cost, averaged over every cell:\n\n" + md(cost)
            + (f"\n\n**Runs that errored:** {len(err)}" if err else ""))


def rq2_generalization(res):
    trained = load(DEFAULT_WEIGHTS)
    torch.manual_seed(0)
    random_init = TabularICL(trained.cfg).eval()
    rows = []
    for ds in DS:
        X, y = B.DATASETS[ds](0)
        for seed in range(3):
            Xtr, Xte, ytr, yte = B.make_split(X, y, 50, seed)
            for name, w in (("pretrained", trained), ("random init (no meta-training)", random_init)):
                p = TabulaMindClassifier(weights=w, n_ensemble=2).fit(Xtr, ytr).predict_proba(Xte)
                rows.append({"dataset": ds, "model": name, "accuracy": float((p.argmax(1) == np.searchsorted(np.unique(ytr), yte)).mean())})
    df = pd.DataFrame(rows).groupby(["dataset", "model"])["accuracy"].mean().unstack().reset_index()
    loss_file = DEFAULT_WEIGHTS.with_suffix(".loss.json")
    if loss_file.exists():
        h = np.array(json.loads(loss_file.read_text()))
        fig, ax = plt.subplots(figsize=(5, 3.2)); ax.plot(np.linspace(0, 1, len(h)), h); ax.set_xlabel("fraction of pre-training"); ax.set_ylabel("episode loss"); ax.set_title("Meta-training loss")
        fig.tight_layout(); fig.savefig(OUT / "rq2_pretraining_loss.png", dpi=140); plt.close(fig)
    res["rq2"] = df.to_dict("records")
    return ("RQ2 - Does a model pretrained on synthetic tasks generalize to unseen real datasets?",
            "The model never saw any of these datasets: it was meta-trained only on generated tasks. 50 training rows per dataset.\n\n![loss](rq2_pretraining_loss.png)\n\n" + md(df)
            + f"\n\nMean: pretrained **{df['pretrained'].mean():.3f}** vs random-init **{df['random init (no meta-training)'].mean():.3f}**.")


def rq3_uncertainty(res):
    out = []
    rows_ood, rows_sel = [], []
    for ds in ["breast_cancer", "wine", "synthetic_hard", "synthetic_multiclass", "digits"]:
        X, y = B.DATASETS[ds](0)
        Xtr, Xte, ytr, yte = B.make_split(X, y, 100, 0)
        clf = TabulaMindClassifier(n_ensemble=4).fit(Xtr, ytr)
        yi = np.searchsorted(clf.classes_, yte)
        Xsh = robustness.covariate_shift(Xte, 1.0)
        sources = {"context_ensemble": uncertainty.context_ensemble(clf, Xte, 8), "bayesian_bootstrap": uncertainty.bayesian_bootstrap(clf, Xte, 8),
                   "mc_dropout": uncertainty.mc_dropout(clf, Xte, 8)}
        shifted = {"context_ensemble": uncertainty.context_ensemble(clf, Xsh, 8), "bayesian_bootstrap": uncertainty.bayesian_bootstrap(clf, Xsh, 8),
                   "mc_dropout": uncertainty.mc_dropout(clf, Xsh, 8)}
        dist = uncertainty.DistanceOOD(clf)
        for src in sources:
            a, b = metrics.decompose(sources[src]), metrics.decompose(shifted[src])
            rows_ood += [{"dataset": ds, "score": f"{src}:mutual_info", "auroc": metrics.auroc(a["mutual_info"], b["mutual_info"])},
                         {"dataset": ds, "score": f"{src}:entropy", "auroc": metrics.auroc(a["entropy"], b["entropy"])}]
            correct = a["mean"].argmax(1) == yi
            for name, u in (("entropy", a["entropy"]), ("mutual_info", a["mutual_info"])):
                t = metrics.triage(u, correct, 0.2)
                rows_sel.append({"dataset": ds, "source": src, "score": name, "accuracy": correct.mean(), "aurc": metrics.risk_coverage(u, correct)["aurc"], "errors_caught@20%": t["errors_caught"],
                                 "ece": metrics.ece(a["mean"], yi)})
        rows_ood.append({"dataset": ds, "score": "knn_distance", "auroc": metrics.auroc(dist.score(Xte), dist.score(Xsh))})
        xgb = B.MODELS["XGBoost"]().fit(Xtr, np.searchsorted(clf.classes_, ytr)); px = xgb.predict_proba(Xte)
        cx = px.argmax(1) == yi
        rows_sel.append({"dataset": ds, "source": "xgboost", "score": "1-max_prob", "accuracy": cx.mean(), "aurc": metrics.risk_coverage(1 - px.max(1), cx)["aurc"],
                         "errors_caught@20%": metrics.triage(1 - px.max(1), cx, 0.2)["errors_caught"], "ece": metrics.ece(px, yi)})
        # calibration with a temperature fitted on a held-out slice of the context
        Xa, Xb, ya, yb = train_test_split(Xtr, np.searchsorted(clf.classes_, ytr), test_size=0.4, random_state=0, stratify=np.searchsorted(clf.classes_, ytr))
        c2 = TabulaMindClassifier(n_ensemble=4).fit(Xa, ya); t = uncertainty.fit_temperature(c2.predict_proba(Xb), yb)
        p = c2.predict_proba(Xte); pt = uncertainty.apply_temperature(p, t)
        out.append({"dataset": ds, "temperature": t, "ece_before": metrics.ece(p, yi), "ece_after": metrics.ece(pt, yi)})
    ood = pd.DataFrame(rows_ood).groupby("score")["auroc"].mean().sort_values(ascending=False).reset_index()
    sel = pd.DataFrame(rows_sel).groupby(["source", "score"])[["accuracy", "aurc", "errors_caught@20%", "ece"]].mean().reset_index().sort_values("aurc")
    cal = pd.DataFrame(out)
    res["rq3"] = {"ood": ood.to_dict("records"), "selective": sel.to_dict("records"), "calibration": out}
    return ("RQ3 - Does uncertainty estimation help find high-risk predictions?",
            "**Selective prediction** (flag the 20% most-uncertain test rows for human review; `aurc` lower is better), mean over 5 datasets with 100 training rows:\n\n" + md(sel)
            + "\n\n**Distribution-shift detection** (AUROC, clean test rows vs. covariate-shifted rows, shift = 1 std):\n\n" + md(ood)
            + "\n\n**Temperature scaling** fitted on a held-out slice of the context:\n\n" + md(cal))


def rq4_robustness(res):
    models = {k: B.MODELS[k] for k in ("TabulaMind", "XGBoost", "LightGBM", "LogReg", "RandomForest")}
    rows = []
    for ds in ["breast_cancer", "wine", "synthetic_hard", "synthetic_easy"]:
        X, y = B.DATASETS[ds](0)
        Xtr, Xte, ytr, yte = B.make_split(X, y, 100, 0)
        yi = np.searchsorted(np.unique(ytr), yte)
        fitted = {n: f().fit(Xtr, ytr) for n, f in models.items()}
        tm = fitted["TabulaMind"]

        def acc(m, A, yi=yi):
            return float((m.predict_proba(A).argmax(1) == yi).mean())

        for rate in (0.0, 0.1, 0.3, 0.5):
            A = robustness.missing_values(Xte, rate)
            rows += [{"test": "missing", "level": rate, "dataset": ds, "model": n, "accuracy": acc(m, A)} for n, m in fitted.items()]
        for sev in (0.0, 0.5, 1.0, 2.0):
            A = robustness.covariate_shift(Xte, sev)
            rows += [{"test": "covariate_shift", "level": sev, "dataset": ds, "model": n, "accuracy": acc(m, A)} for n, m in fitted.items()]
        for k in (0, 5, 15):  # noisy features: add k junk columns to BOTH train and test, refit
            Atr, Ate = robustness.add_noise_features(Xtr, k, 1), robustness.add_noise_features(Xte, k, 2)
            for n, f in models.items():
                rows.append({"test": "noise_features", "level": k, "dataset": ds, "model": n, "accuracy": float((f().fit(Atr, ytr).predict_proba(Ate).argmax(1) == yi).mean())})
        for eps in (0.0, 0.1, 0.3, 0.6):  # adversarial: crafted on TabulaMind, transferred to others
            A = robustness.fgsm(tm, Xte, yte, eps)
            rows += [{"test": "fgsm_transfer", "level": eps, "dataset": ds, "model": n, "accuracy": acc(m, A)} for n, m in fitted.items()]
        for rate in (0.0, 0.2, 0.4):
            yn = robustness.label_noise(ytr, rate)
            for n, f in models.items():
                rows.append({"test": "label_noise", "level": rate, "dataset": ds, "model": n, "accuracy": float((f().fit(Xtr, yn).predict_proba(Xte).argmax(1) == yi).mean())})
    df = pd.DataFrame(rows)
    tab = df.groupby(["test", "level", "model"])["accuracy"].mean().unstack().reset_index()
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.2))
    for ax, (test, g) in zip(axes, tab.groupby("test")):
        for m in models:
            ax.plot(g["level"], g[m], "o-", label=m, lw=2.5 if m == "TabulaMind" else 1.2)
        ax.set_title(test); ax.set_xlabel("severity")
    axes[0].set_ylabel("mean accuracy"); axes[0].legend(fontsize=6); fig.tight_layout(); fig.savefig(OUT / "rq4_robustness.png", dpi=140); plt.close(fig)
    res["rq4"] = tab.to_dict("records")
    parts = ["![robustness](rq4_robustness.png)\n\nMean accuracy over 4 datasets (100 training rows). `fgsm_transfer` = perturbations crafted against TabulaMind, replayed on every model."]
    for test, g in tab.groupby("test"):
        parts.append(f"**{test}**\n\n" + md(g.drop(columns="test")))
    return ("RQ4 - How do missing values, noise and distribution shift affect it?", "\n\n".join(parts))


def rq5_optimization(res):
    base = load(DEFAULT_WEIGHTS)
    variants = {"fp32 baseline": base, "int8 dynamic quantization": optimize.quantize_int8(base)}
    for amt in (0.3, 0.5, 0.7):
        m, sp = optimize.prune_global(base, amt)
        variants[f"pruned {int(amt * 100)}% (sparsity {sp:.2f})"] = m
    student_cfg = ModelConfig(d_model=24, n_heads=2, n_feature_layers=1, n_row_layers=2)
    steps = 1200
    variants["distilled student (d=24, 2 row layers)"] = optimize.distill(base, student_cfg, steps=steps)
    variants["student, hard labels only (control)"] = optimize.distill(base, student_cfg, steps=steps, use_teacher=False)
    eval_ds = ["wine", "breast_cancer", "synthetic_hard", "synthetic_multiclass", "moons"]
    rows = []
    for name, m in variants.items():
        accs = []
        for ds in eval_ds:
            X, y = B.DATASETS[ds](0)
            for seed in range(2):
                Xtr, Xte, ytr, yte = B.make_split(X, y, 50, seed)
                accs.append((TabulaMindClassifier(weights=m, n_ensemble=1).fit(Xtr, ytr).predict(Xte) == yte).mean())
        bench = optimize.benchmark_forward(m, repeats=15)
        rows.append({"variant": name, "accuracy": float(np.mean(accs)), "params": count_params(m), "size_mb": bench["size_mb"], "latency_ms_p50": bench["latency_ms_p50"],
                     "memory_mb": bench["memory_mb"]})
    df = pd.DataFrame(rows)
    # LoRA vs full fine-tuning on one dataset family
    ft_rows = []
    for ds in ["wine", "synthetic_hard", "breast_cancer"]:
        X, y = B.DATASETS[ds](0)
        Xtr, Xte, ytr, yte = B.make_split(X, y, 60, 0)
        ctx = TabulaMindClassifier(weights=base, n_ensemble=1).fit(Xtr, ytr)
        base_acc = (ctx.predict(Xte) == yte).mean()
        for label, lora in (("full fine-tune", False), ("LoRA r=4", True)):
            m = copy.deepcopy(base)
            if lora:
                optimize.apply_lora(m, r=4)
            n_train = count_params(m, trainable_only=True)
            optimize.finetune(m, ctx.x_, ctx.y_, ctx.cat_cols_, steps=60, lr=3e-4 if not lora else 2e-3)
            optimize.merge_lora(m)
            acc = (TabulaMindClassifier(weights=m, n_ensemble=1).fit(Xtr, ytr).predict(Xte) == yte).mean()
            ft_rows.append({"dataset": ds, "method": label, "trainable_params": n_train, "accuracy_before": float(base_acc), "accuracy_after": float(acc)})
    ft = pd.DataFrame(ft_rows)
    res["rq5"] = {"variants": rows, "finetune": ft_rows}
    return ("RQ5 - Can quantization, pruning and distillation cut inference cost without hurting accuracy?",
            md(df) + "\n\nLatency is one forward pass over 128 context rows and 128 query rows (CPU). Memory is RSS growth on CPU (peak CUDA allocation on GPU).\n\n"
            "**LoRA vs. full fine-tuning** (60 episodes on each dataset's 60 training rows):\n\n" + md(ft))


def main():
    res, sections = {}, []
    for fn in (rq1_fewshot, rq2_generalization, rq3_uncertainty, rq4_robustness, rq5_optimization):
        print("running", fn.__name__, flush=True)
        sections.append(fn(res))
    avail = B.available_optional()
    res["optional_baselines"] = avail
    sections.append(("Foundation-model baselines that could not run here", "\n".join(f"- **{k}**: {v}" for k, v in avail.items())))
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    body = ["# TabulaMind research results\n\nAll numbers below were produced by `python scripts/run_research.py` in this repository's environment (CPU only, no network).\n"]
    for h, t in sections:
        body.append(f"## {h}\n\n{t}\n")
    (OUT / "RESULTS.md").write_text("\n".join(body))
    print("wrote", OUT)


if __name__ == "__main__":
    main()

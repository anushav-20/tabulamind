"""Command line: ``tabulamind predict train.csv test.csv --target y``."""

from __future__ import annotations

import argparse

import pandas as pd

from tabulamind.sklearn_api import TabulaMindClassifier


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tabulamind", description="In-context tabular classification without training.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict", help="fit on a labelled CSV and predict another CSV")
    p.add_argument("train"); p.add_argument("test"); p.add_argument("--target", required=True)
    p.add_argument("--out", default="predictions.csv"); p.add_argument("--ensemble", type=int, default=4)
    sub.add_parser("info", help="print model information")
    a = ap.parse_args(argv)
    if a.cmd == "info":
        from tabulamind.model import count_params
        from tabulamind.train import DEFAULT_WEIGHTS, load

        m = load(DEFAULT_WEIGHTS)
        print(f"weights: {DEFAULT_WEIGHTS}\nparameters: {count_params(m):,}\nconfig: {m.config_dict()}")
        return 0
    tr, te = pd.read_csv(a.train), pd.read_csv(a.test)
    clf = TabulaMindClassifier(n_ensemble=a.ensemble).fit(tr.drop(columns=[a.target]), tr[a.target])
    feats = te.drop(columns=[a.target], errors="ignore")
    from tabulamind import metrics

    samples = clf.predict_proba_samples(feats)
    d = metrics.decompose(samples)
    out = pd.DataFrame({"prediction": clf.classes_[d["mean"].argmax(1)], "confidence": d["confidence"], "epistemic_uncertainty": d["mutual_info"]})
    out.to_csv(a.out, index=False)
    print(f"wrote {len(out)} predictions to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

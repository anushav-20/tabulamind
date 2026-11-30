"""Pretrain TabulaMind on the synthetic prior and write tabulamind/weights/tabulamind-small.pt.

    python scripts/pretrain.py --steps 5000        # ~10-15 min on 4 CPU cores
"""

import argparse
import json
from pathlib import Path

from tabulamind.model import ModelConfig
from tabulamind.train import DEFAULT_WEIGHTS, pretrain, save


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(DEFAULT_WEIGHTS))
    a = ap.parse_args()
    model, hist = pretrain(ModelConfig(), steps=a.steps, batch=a.batch, lr=a.lr, seed=a.seed)
    save(model, a.out, meta={"steps": a.steps, "batch": a.batch, "final_loss": sum(hist[-100:]) / 100})
    Path(a.out).with_suffix(".loss.json").write_text(json.dumps(hist[:: max(1, len(hist) // 500)]))
    print("saved", a.out)


if __name__ == "__main__":
    main()

"""Episodic pre-training (meta-learning) on the synthetic prior."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tabulamind.model import ModelConfig, TabularICL
from tabulamind.prior import sample_batch

DEFAULT_WEIGHTS = Path(__file__).parent / "weights" / "tabulamind-small.pt"


def pretrain(cfg: ModelConfig | None = None, steps: int = 1500, batch: int = 16, lr: float = 1e-3, seed: int = 0,
             support_range=(16, 96), n_query: int = 32, log_every: int = 100, model: TabularICL | None = None, log=print) -> tuple[TabularICL, list[float]]:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = model or TabularICL(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    hist, t0 = [], time.time()
    model.train()
    for step in range(1, steps + 1):
        n_s = int(rng.integers(support_range[0], support_range[1] + 1))
        inp, yq = sample_batch(rng, batch, n_s, n_query, model.cfg)
        logits = model(**inp)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yq.reshape(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        hist.append(loss.item())
        if log and step % log_every == 0:
            log(f"step {step:5d}/{steps}  loss {np.mean(hist[-log_every:]):.4f}  {time.time() - t0:.0f}s")
    model.eval()
    return model, hist


def save(model: TabularICL, path: str | Path = DEFAULT_WEIGHTS, meta: dict | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config_dict(), "state": model.state_dict(), "meta": meta or {}}, path)


def load(path: str | Path = DEFAULT_WEIGHTS) -> TabularICL:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = TabularICL(ModelConfig(**ck["config"]))
    m.load_state_dict(ck["state"])
    return m.eval()

"""Making the model cheaper and adapting it: LoRA, dynamic int8 quantization, pruning, distillation, benchmarking."""

from __future__ import annotations

import copy
import math
import resource
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tabulamind.model import MHA, ModelConfig, TabularICL, count_params
from tabulamind.prior import sample_batch, standardize


# ----------------------------------------------------------------- LoRA
class LoRALinear(nn.Module):
    """y = W x + (alpha / r) * B A x, with W frozen. B starts at zero so the adapted model equals the base model at step 0."""

    def __init__(self, base: nn.Linear, r: int = 4, alpha: float = 8.0):
        super().__init__()
        self.base, self.r, self.scale = base, r, alpha / r
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.merged = False

    def forward(self, x):
        out = self.base(x)
        return out if self.merged else out + F.linear(F.linear(x, self.A), self.B) * self.scale

    def merge(self):
        if not self.merged:
            self.base.weight.data += self.scale * (self.B @ self.A)
            self.merged = True


def apply_lora(model: TabularICL, r: int = 4, alpha: float = 8.0, targets=("q", "k", "v", "o")) -> TabularICL:
    """Freeze everything, then wrap the attention projections in LoRA adapters. Returns the same (modified) model."""
    for p in model.parameters():
        p.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, MHA):
            for name in targets:
                setattr(m, name, LoRALinear(getattr(m, name), r, alpha))
    return model


def merge_lora(model: nn.Module) -> nn.Module:
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.merge()
    return model


# ------------------------------------------------- episodic fine-tuning
def finetune(model: TabularICL, x: np.ndarray, y: np.ndarray, cat_cols: list[int] | None = None, steps: int = 60, lr: float = 3e-4,
             n_support: int = 48, n_query: int = 32, batch: int = 4, seed: int = 0) -> list[float]:
    """Adapt to ONE target dataset by sampling (support, query) episodes from its training rows. Only trainable params move."""
    rng = np.random.default_rng(seed)
    cfg = model.cfg
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    k = int(y.max()) + 1
    cat_cols = cat_cols or []
    losses = []
    model.train()
    for _ in range(steps):
        xs_b, ys_b, xq_b, yq_b = [], [], [], []
        for _ in range(batch):
            idx = rng.permutation(len(x))[: n_support + n_query]
            xs, xq = standardize(x[idx[:n_support]], x[idx[n_support:]], cat_cols)
            xs_b.append(xs); xq_b.append(xq); ys_b.append(y[idx[:n_support]]); yq_b.append(y[idx[n_support:]])
        f = x.shape[1]
        pad = lambda a, n, f=f: np.concatenate([a, np.zeros((n, cfg.max_features - f), np.float32)], 1)
        xs_t = torch.as_tensor(np.stack([pad(a, n_support) for a in xs_b])); xq_t = torch.as_tensor(np.stack([pad(a, len(a)) for a in xq_b]))
        fm = torch.zeros(batch, cfg.max_features, dtype=torch.bool); fm[:, :f] = True
        logits = model(xs_t, torch.as_tensor(np.stack(ys_b)), xq_t, fm, torch.full((batch,), k))
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), torch.as_tensor(np.stack(yq_b)).reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    model.eval()
    return losses


# --------------------------------------------------- quantize / prune
def quantize_int8(model: TabularICL) -> TabularICL:
    """Post-training dynamic int8 quantization of every ``nn.Linear`` (weights int8, activations quantized on the fly; CPU)."""
    return torch.ao.quantization.quantize_dynamic(copy.deepcopy(model).eval(), {nn.Linear}, dtype=torch.qint8)


def prune_global(model: TabularICL, amount: float = 0.5) -> tuple[TabularICL, float]:
    """Global unstructured L1 magnitude pruning over all Linear weights. Returns (model, achieved sparsity)."""
    import torch.nn.utils.prune as prune

    m = copy.deepcopy(model)
    linears = [(mod, "weight") for mod in m.modules() if isinstance(mod, nn.Linear)]
    prune.global_unstructured(linears, pruning_method=prune.L1Unstructured, amount=amount)
    for mod, name in linears:
        prune.remove(mod, name)
    zeros = sum(int((mod.weight == 0).sum()) for mod, _ in linears)
    total = sum(mod.weight.numel() for mod, _ in linears)
    return m.eval(), zeros / total


# -------------------------------------------------------- distillation
def distill(teacher: TabularICL, student_cfg: ModelConfig, steps: int = 1500, batch: int = 16, lr: float = 1e-3, temperature: float = 2.0,
            alpha: float = 0.7, seed: int = 0, support_range=(16, 96), n_query: int = 32, use_teacher: bool = True) -> TabularICL:
    """Train a smaller student on fresh prior tasks. ``loss = alpha * T^2 KL(teacher || student) + (1-alpha) * CE(labels)``.

    ``use_teacher=False`` trains the same student on hard labels only (the control for 'does distillation help?').
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    student = TabularICL(student_cfg)
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    teacher.eval()
    for _ in range(steps):
        inp, yq = sample_batch(rng, batch, int(rng.integers(*support_range)), n_query, teacher.cfg)
        logits = student(**inp)
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yq.reshape(-1))
        if use_teacher:
            with torch.no_grad():
                t_logits = teacher(**inp)
            kl = F.kl_div(F.log_softmax(logits / temperature, -1), F.softmax(t_logits / temperature, -1), reduction="batchmean") * temperature**2 / logits.shape[1]
            loss = alpha * kl + (1 - alpha) * ce
        else:
            loss = ce
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0); opt.step(); sched.step()
    return student.eval()


# ------------------------------------------------------- benchmarking
def model_size_mb(model: nn.Module) -> float:
    """Serialized size (so int8 weights count as 1 byte)."""
    import io

    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1e6


def benchmark_forward(model: TabularICL, n_support: int = 128, n_query: int = 128, n_features: int = 16, repeats: int = 20, seed: int = 0) -> dict:
    """Latency (median / p95), parameter count, serialized size, and memory (CUDA peak if available, else process RSS growth)."""
    rng = np.random.default_rng(seed)
    inp, _ = sample_batch(rng, 1, n_support, n_query, model.cfg)
    use_cuda = torch.cuda.is_available()
    dev = "cuda" if use_cuda else "cpu"
    if use_cuda and not any(p.dtype in (torch.qint8,) for p in model.parameters()):
        model = model.to(dev)
        inp = {k: v.to(dev) for k, v in inp.items()}
        torch.cuda.reset_peak_memory_stats()
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    times = []
    with torch.no_grad():
        model(**inp)  # warm-up
        for _ in range(repeats):
            if use_cuda:
                torch.cuda.synchronize()
            t = time.perf_counter()
            model(**inp)
            if use_cuda:
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t) * 1000)
    mem = torch.cuda.max_memory_allocated() / 1e6 if use_cuda else (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - rss0) / 1e3
    return {"device": dev, "latency_ms_p50": float(np.median(times)), "latency_ms_p95": float(np.percentile(times, 95)),
            "params": count_params(model), "size_mb": model_size_mb(model), "memory_mb": float(mem), "memory_kind": "cuda_peak" if use_cuda else "rss_growth"}

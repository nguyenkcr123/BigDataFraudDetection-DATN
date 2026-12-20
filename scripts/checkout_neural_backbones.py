"""Deep Tabular Neural Backbones (PLR-ResNet-GLU & Grouped FT-Transformer) for Checkout Fraud Detection.

Trains rapidly on Apple Silicon MPS / CUDA / CPU via subprocess-safe PyTorch, and exports
pure-NumPy float32 weights forPLR-ResNet-GLU so inference requires ZERO PyTorch runtime and
never conflicts with OpenMP threads in GBDT ensembles or Spark workers.
"""

from __future__ import annotations

import math
import numpy as np


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _layernorm_np(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * weight + bias


class TabularPLRResNetClassifier:
    """Periodic Numerical Embedding + SwiGLU Residual Network with pure-NumPy inference."""

    def __init__(
        self,
        n_continuous: int = 47,
        n_frequencies: int = 12,
        hidden_dim: int = 256,
        n_blocks: int = 3,
        dropout: float = 0.18,
        epochs: int = 22,
        batch_size: int = 2048,
        lr: float = 1.8e-3,
        weight_decay: float = 2e-4,
        pos_weight: float = 1.0,
        seed: int = 42,
    ):
        self.n_continuous = n_continuous
        self.n_frequencies = n_frequencies
        self.hidden_dim = hidden_dim
        self.n_blocks = n_blocks
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.pos_weight = pos_weight
        self.seed = seed
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.weights_: dict[str, np.ndarray] | None = None

    def _preprocess_fit(self, X: np.ndarray) -> np.ndarray:
        X64 = np.asarray(X, dtype=np.float64)
        X_proc = np.sign(X64) * np.log1p(np.minimum(np.abs(X64), 1e6))
        mean = X_proc.mean(axis=0)
        std = X_proc.std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        self.mean_ = mean.astype(np.float32)
        self.scale_ = std.astype(np.float32)
        return np.clip((X_proc - mean) / std, -10.0, 10.0).astype(np.float32)

    def _preprocess_transform(self, X: np.ndarray) -> np.ndarray:
        X32 = np.asarray(X, dtype=np.float32)
        X_proc = np.sign(X32) * np.log1p(np.minimum(np.abs(X32), 1e6))
        return np.clip((X_proc - self.mean_) / self.scale_, -10.0, 10.0).astype(np.float32)

    def fit_in_process(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        device = (
            torch.device("mps") if torch.backends.mps.is_available()
            else torch.device("cuda") if torch.cuda.is_available()
            else torch.device("cpu")
        )

        Xn = self._preprocess_fit(X)
        yn = np.asarray(y, dtype=np.float32)
        wn = np.ones_like(yn) if sample_weight is None else np.asarray(sample_weight, dtype=np.float32)
        in_dim = Xn.shape[1]
        n_cont = min(self.n_continuous, in_dim)

        class _Block(nn.Module):
            def __init__(self, dim: int, drop: float):
                super().__init__()
                self.norm = nn.LayerNorm(dim)
                self.fc_gate = nn.Linear(dim, dim * 2)
                self.drop = nn.Dropout(drop)
                self.fc_out = nn.Linear(dim, dim)

            def forward(self, z):
                h = self.norm(z)
                u, v = self.fc_gate(h).chunk(2, dim=-1)
                return z + self.fc_out(self.drop(F.silu(u) * v))

        class _Net(nn.Module):
            def __init__(self, d_in: int, nc: int, nf: int, dh: int, nb: int, drop: float):
                super().__init__()
                self.nc = nc
                self.freq = nn.Parameter(torch.randn(nc, nf) * 0.2)
                self.in_fc = nn.Linear(d_in + nc * 2 * nf, dh)
                self.blocks = nn.ModuleList([_Block(dh, drop) for _ in range(nb)])
                self.head_norm = nn.LayerNorm(dh)
                self.head_fc = nn.Linear(dh, 1)

            def forward(self, z):
                ang = 2.0 * math.pi * z[:, : self.nc].unsqueeze(-1) * self.freq.unsqueeze(0)
                emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).reshape(z.shape[0], -1)
                h = F.silu(self.in_fc(torch.cat([z, emb], dim=-1)))
                for blk in self.blocks:
                    h = blk(h)
                h = F.silu(self.head_norm(h))
                return self.head_fc(h).squeeze(-1)

        net = _Net(in_dim, n_cont, self.n_frequencies, self.hidden_dim, self.n_blocks, self.dropout).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=self.lr * 0.03)
        pw = torch.tensor([self.pos_weight], dtype=torch.float32, device=device)

        X_t = torch.from_numpy(Xn).to(device)
        y_t = torch.from_numpy(yn).to(device)
        w_t = torch.from_numpy(wn).to(device)

        n = len(Xn)
        rng = np.random.default_rng(self.seed)
        swa_start = max(1, int(self.epochs * 0.65))
        avg_sd = None
        swa_n = 0

        net.train()
        for ep in range(self.epochs):
            perm = torch.from_numpy(rng.permutation(n)).to(device)
            for s in range(0, n, self.batch_size):
                idx = perm[s : s + self.batch_size]
                opt.zero_grad(set_to_none=True)
                logits = net(X_t[idx])
                loss = (F.binary_cross_entropy_with_logits(logits, y_t[idx], pos_weight=pw, reduction="none") * w_t[idx]).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()
            if ep + 1 >= swa_start:
                sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()}
                if avg_sd is None:
                    avg_sd = sd
                else:
                    for k in avg_sd:
                        avg_sd[k] += sd[k]
                swa_n += 1

        if avg_sd is not None and swa_n > 0:
            for k in avg_sd:
                avg_sd[k] /= float(swa_n)
            self.weights_ = avg_sd
        else:
            self.weights_ = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()}
        self.n_cont_actual_ = n_cont
        return self

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None):
        """Train in an isolated subprocess to prevent OpenMP/Metal deadlocks with GBDTs."""
        import os
        import subprocess
        import sys
        from tempfile import TemporaryDirectory
        import joblib

        with TemporaryDirectory() as tmp:
            in_path = os.path.join(tmp, "in.joblib")
            out_path = os.path.join(tmp, "out.joblib")
            joblib.dump((self, np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32), sample_weight), in_path)
            env = {k: v for k, v in os.environ.items() if k != "OMP_WAIT_POLICY"}
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            code = (
                "import joblib; "
                f"m, X, y, w = joblib.load({in_path!r}); "
                "m.fit_in_process(X, y, w); "
                f"joblib.dump(m, {out_path!r})"
            )
            subprocess.run([sys.executable, "-c", code], check=True, env=env)
            fitted = joblib.load(out_path)
        self.__dict__.update(fitted.__dict__)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Pure-NumPy forward pass (zero PyTorch dependency at scoring time)."""
        Xn = self._preprocess_transform(X)
        w = self.weights_
        nc = self.n_cont_actual_
        out_logits = np.empty(len(Xn), dtype=np.float64)
        freq = w["freq"]  # (nc, nf)
        for s in range(0, len(Xn), 8192):
            zb = Xn[s : s + 8192]
            ang = (2.0 * np.pi) * zb[:, :nc, None] * freq[None, :, :]
            emb = np.concatenate([np.sin(ang), np.cos(ang)], axis=-1).reshape(len(zb), -1)
            inp = np.concatenate([zb, emb], axis=-1)
            h = _silu_np(inp @ w["in_fc.weight"].T + w["in_fc.bias"])
            for b in range(self.n_blocks):
                pfx = f"blocks.{b}."
                hn = _layernorm_np(h, w[pfx + "norm.weight"], w[pfx + "norm.bias"])
                gate = hn @ w[pfx + "fc_gate.weight"].T + w[pfx + "fc_gate.bias"]
                u, v = np.split(gate, 2, axis=-1)
                act = _silu_np(u) * v
                h = h + (act @ w[pfx + "fc_out.weight"].T + w[pfx + "fc_out.bias"])
            hn = _silu_np(_layernorm_np(h, w["head_norm.weight"], w["head_norm.bias"]))
            logit = (hn @ w["head_fc.weight"].T + w["head_fc.bias"]).squeeze(-1)
            out_logits[s : s + 8192] = logit
        return out_logits

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self.decision_function(X)
        p = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
        return np.column_stack([1.0 - p, p])

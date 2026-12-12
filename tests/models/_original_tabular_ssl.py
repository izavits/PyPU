"""Reference: the original tabular adaptations of ImPULSeS, PSPU and WConPU.

Copies of ``models/tabular_ssl.py`` and the models of the iFPNU experiments (the PyPU
author's research code, run through ``baseline_runner.py``), for the tests to compare PyPU's
ports against, live from the same seed. The code is unchanged apart from formatting,
docstrings, comments and the removal of progress printing and of ``seed_everything``,
``nnpu_loss`` and ``extra_scores``, which the tests do not use. It draws from PyTorch's
global generator: seed it with ``torch.manual_seed`` before ``fit``, as the experiments'
``seed_everything`` did.

The debiased contrastive loss and the imbalanced nnPU loss follow the ImPULSeS code
(github.com/JSchweisthal/ImPULSeS, Copyright (c) 2022, MIT), which takes them from DCL
(Copyright (c) 2020 Ching-Yao Chuang, MIT) and from Su et al.'s imbalanced PU code
(Copyright (c) 2021 214159537, MIT). The license texts are in THIRD_PARTY_NOTICES.md.
"""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.base import BaseEstimator  # noqa: E402


def to_tensor(X, device):
    return torch.as_tensor(np.asarray(X, dtype=np.float32), device=device)


class TabularEncoder(nn.Module):
    def __init__(self, in_dim, hidden=256):
        super().__init__()
        self.out_dim = hidden
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class ProjectionHead(nn.Module):
    def __init__(self, in_dim=256, hidden=256, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))

    def forward(self, h):
        return F.normalize(self.net(h), dim=1)


class SCARFCorruption:
    def __init__(self, X_train, rate):
        self.X = X_train
        self.n, self.d = X_train.shape
        self.q = max(1, int(round(rate * self.d)))  # noqa: RUF046

    def __call__(self, x):
        b, d = x.shape
        ranks = torch.rand(b, d, device=x.device).argsort(dim=1).argsort(dim=1)
        mask = ranks < self.q
        rows = torch.randint(0, self.n, (b, d), device=x.device)
        replacement = self.X[rows, torch.arange(d, device=x.device).expand(b, d)]
        return torch.where(mask, replacement, x)


def pu_batches(n_u, batch_size, generator=None):
    perm = torch.randperm(n_u, generator=generator)
    return [perm[i : i + batch_size] for i in range(0, n_u, batch_size)]


def sample_positives(n_p, batch_size):
    if n_p <= batch_size:
        return torch.arange(n_p)
    return torch.randperm(n_p)[:batch_size]


def imbalanced_nnpu_loss(g_p, g_u, prior_u, pi_prime=0.5, beta=0.0, gamma=1.0):
    r_pos = pi_prime * torch.sigmoid(-g_p).mean()
    r_neg = (
        (1 - pi_prime)
        / (1 - prior_u)
        * (torch.sigmoid(g_u).mean() - prior_u * torch.sigmoid(g_p).mean())
    )
    risk = r_pos + r_neg
    if r_neg.item() < -beta:
        return -gamma * r_neg, risk
    return risk, risk


def debiased_contrastive_loss(z1, z2, tau=0.5, tau_plus=0.1, debiased=True):
    n = z1.shape[0]
    z = torch.cat([z1, z2], dim=0)
    sim = torch.exp(z @ z.t() / tau)
    mask = torch.ones(2 * n, 2 * n, dtype=torch.bool, device=z.device)
    idx = torch.arange(n, device=z.device)
    mask[idx, idx] = False
    mask[idx + n, idx + n] = False
    mask[idx, idx + n] = False
    mask[idx + n, idx] = False
    neg = sim.masked_select(mask).view(2 * n, -1)
    pos = torch.exp((z1 * z2).sum(dim=-1) / tau)
    pos = torch.cat([pos, pos], dim=0)
    n_neg = 2 * n - 2
    if debiased:
        ng = (-tau_plus * n_neg * pos + neg.sum(dim=-1)) / (1 - tau_plus)
        ng = torch.clamp(ng, min=n_neg * math.exp(-1 / tau))
    else:
        ng = neg.sum(dim=-1)
    return (-torch.log(pos / (pos + ng))).mean()


class OriginalImPULSeS(BaseEstimator):
    """``ImPULSeS`` of models/ImPULSeS.py; ``prior_u`` is P(y=1 | s=0)."""

    def __init__(
        self,
        prior_u,
        device="cpu",
        pretrain_epochs=500,
        pretrain_batch_size=128,
        finetune_epochs=100,
        finetune_batch_size=256,
        lr=3e-4,
        tau=0.5,
        tau_plus=0.1,
        pi_prime=0.5,
        corruption=0.6,
    ):
        self.prior_u = prior_u
        self.device = device
        self.pretrain_epochs = pretrain_epochs
        self.pretrain_batch_size = pretrain_batch_size
        self.finetune_epochs = finetune_epochs
        self.finetune_batch_size = finetune_batch_size
        self.lr = lr
        self.tau = tau
        self.tau_plus = tau_plus
        self.pi_prime = pi_prime
        self.corruption = corruption

    def _pretrain(self, X):
        n = X.shape[0]
        corrupt = SCARFCorruption(X, self.corruption)
        params = list(self.encoder.parameters()) + list(self.projector.parameters())
        optimizer = torch.optim.Adam(params, lr=self.lr)
        batch_size = min(self.pretrain_batch_size, n)
        for _epoch in range(self.pretrain_epochs):
            self.encoder.train()
            self.projector.train()
            perm = torch.randperm(n)
            losses = []
            n_batches = max(1, n // batch_size)
            for b in range(n_batches):
                idx = perm[b * batch_size : (b + 1) * batch_size]
                x = X[idx]
                z1 = self.projector(self.encoder(corrupt(x)))
                z2 = self.projector(self.encoder(corrupt(x)))
                loss = debiased_contrastive_loss(z1, z2, tau=self.tau, tau_plus=self.tau_plus)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(loss.item())

    def _finetune(self, H_p, H_u):
        optimizer = torch.optim.Adam(self.classifier.parameters(), lr=self.lr)
        for _epoch in range(self.finetune_epochs):
            risks = []
            for u_idx in pu_batches(H_u.shape[0], self.finetune_batch_size):
                p_idx = sample_positives(H_p.shape[0], self.finetune_batch_size)
                g_p = self.classifier(H_p[p_idx]).squeeze(1)
                g_u = self.classifier(H_u[u_idx]).squeeze(1)
                objective, risk = imbalanced_nnpu_loss(
                    g_p, g_u, self.prior_u, pi_prime=self.pi_prime
                )
                optimizer.zero_grad()
                objective.backward()
                optimizer.step()
                risks.append(risk.item())

    def fit(self, X, s):
        s = np.asarray(s).ravel()
        X = to_tensor(X, self.device)
        self.encoder = TabularEncoder(X.shape[1]).to(self.device)
        self.projector = ProjectionHead(self.encoder.out_dim).to(self.device)
        self.classifier = nn.Linear(self.encoder.out_dim, 1).to(self.device)
        self._pretrain(X)
        self.encoder.eval()
        with torch.no_grad():
            H = self.encoder(X)
        pos = torch.as_tensor(s == 1, device=self.device)
        self._finetune(H[pos], H[~pos])
        return self

    def predict_proba(self, X):
        self.encoder.eval()
        with torch.no_grad():
            p = torch.sigmoid(self.classifier(self.encoder(to_tensor(X, self.device)))).squeeze(1)
        p = p.cpu().numpy()
        return np.column_stack([1 - p, p])

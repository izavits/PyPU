"""Reference: the original tabular adaptations of ImPULSeS, PSPU and WConPU.

Copies of ``models/tabular_ssl.py`` and the models of the iFPNU experiments (the PyPU
author's research code, run through ``baseline_runner.py``), for the tests to compare PyPU's
ports against, live from the same seed. The code is unchanged apart from formatting,
docstrings, comments and the removal of progress printing, of ``seed_everything`` and of
PSPU's ``extra_scores``, which the tests do not use. It draws from PyTorch's global
generator: seed it with ``torch.manual_seed`` before ``fit``, as the experiments'
``seed_everything`` did.

The debiased contrastive loss and the imbalanced nnPU loss follow the ImPULSeS code
(github.com/JSchweisthal/ImPULSeS, Copyright (c) 2022, MIT), which takes them from DCL
(Copyright (c) 2020 Ching-Yao Chuang, MIT) and from Su et al.'s imbalanced PU code
(Copyright (c) 2021 214159537, MIT). The license texts are in THIRD_PARTY_NOTICES.md.
"""

import copy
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


def nnpu_loss(g_p, g_u, prior, beta=0.0, gamma=1.0):
    r_p_plus = torch.sigmoid(-g_p).mean()
    r_p_minus = torch.sigmoid(g_p).mean()
    r_u_minus = torch.sigmoid(g_u).mean()
    neg_risk = r_u_minus - prior * r_p_minus
    risk = prior * r_p_plus + neg_risk
    if neg_risk.item() < -beta:
        return -gamma * neg_risk, risk
    return risk, risk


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


class PSPUNet(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.encoder = TabularEncoder(in_dim)
        self.head = nn.Linear(self.encoder.out_dim, 1)

    def forward(self, x):
        h = self.encoder(x)
        return h, self.head(h).squeeze(1)


class OriginalPSPU(BaseEstimator):
    """``PSPU`` of models/PSPU.py; ``prior`` is P(y=1)."""

    def __init__(
        self,
        prior,
        device="cpu",
        warmup_epochs=20,
        epochs=100,
        batch_size=128,
        lr=1e-3,
        weight_decay=5e-4,
        r=0.5,
        mix_alpha=0.75,
        pkt_lambda=0.9,
        lambda_u=1.0,
        conf_threshold=0.95,
        lambda_con=1.0,
        weak_corruption=0.2,
        strong_corruption=0.6,
    ):
        self.prior = prior
        self.device = device
        self.warmup_epochs = warmup_epochs
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.r = r
        self.mix_alpha = mix_alpha
        self.pkt_lambda = pkt_lambda
        self.lambda_u = lambda_u
        self.conf_threshold = conf_threshold
        self.lambda_con = lambda_con
        self.weak_corruption = weak_corruption
        self.strong_corruption = strong_corruption

    def _optimizer(self, model):
        return torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

    def _nnpu_epoch(self, model, optimizer, P, U):
        model.train()
        risks = []
        for u_idx in pu_batches(U.shape[0], self.batch_size):
            p_idx = sample_positives(P.shape[0], self.batch_size)
            n_p = len(p_idx)
            _, logits = model(torch.cat([P[p_idx], U[u_idx]], dim=0))
            objective, risk = nnpu_loss(logits[:n_p], logits[n_p:], self.prior)
            optimizer.zero_grad()
            objective.backward()
            optimizer.step()
            risks.append(risk.item())
        return np.mean(risks)

    def _select_and_mix(self, U):
        self.g_pu.eval()
        with torch.no_grad():
            scores = torch.sigmoid(self.g_pu(U)[1])
        order = torch.argsort(scores)
        neg_idx, pos_idx, rest_idx = (
            order[: self.n_s],
            order[-self.n_s :],
            order[self.n_s : -self.n_s],
        )
        partner = neg_idx[torch.randint(0, self.n_s, (self.n_s,), device=U.device)]
        beta = (
            torch.distributions.Beta(self.mix_alpha, self.mix_alpha)
            .sample((self.n_s,))
            .to(U.device)
        )
        x_mix = beta.unsqueeze(1) * U[pos_idx] + (1 - beta.unsqueeze(1)) * U[partner]
        return x_mix, beta, U[rest_idx]

    def _pseudo_supervised_epoch(self, P, X_mix, y_mix, U_rest):
        model, optimizer = self.g_ps, self.opt_ps
        model.train()
        losses = []
        for u_idx in pu_batches(U_rest.shape[0], self.batch_size):
            p_idx = sample_positives(P.shape[0], self.batch_size)
            m_idx = sample_positives(X_mix.shape[0], self.batch_size)
            x_p, x_m, x_u = P[p_idx], X_mix[m_idx], U_rest[u_idx]
            n_p, n_m = len(p_idx), len(m_idx)  # noqa: F841
            _, logits_sup = model(torch.cat([x_p, x_m], dim=0))
            targets = torch.cat([torch.ones(n_p, device=P.device), y_mix[m_idx]])
            loss_sup = F.binary_cross_entropy_with_logits(logits_sup, targets)
            x_pu = torch.cat([x_p, x_u], dim=0)
            h_w, logits_w = model(self.weak(x_pu))
            h_s, logits_s = model(self.strong(x_pu))
            with torch.no_grad():
                p_w = torch.sigmoid(logits_w[n_p:])
                pseudo = (p_w >= 0.5).float()
                mask = (torch.maximum(p_w, 1 - p_w) >= self.conf_threshold).float()
            loss_u = (
                mask * F.binary_cross_entropy_with_logits(logits_s[n_p:], pseudo, reduction="none")
            ).mean()
            loss_con = F.kl_div(
                F.log_softmax(h_s, dim=1), F.softmax(h_w.detach(), dim=1), reduction="batchmean"
            )
            loss = loss_sup + self.lambda_u * loss_u + self.lambda_con * loss_con
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        return np.mean(losses)

    def _knowledge_transfer(self):
        with torch.no_grad():
            state_pu, state_ps = self.g_pu.state_dict(), self.g_ps.state_dict()
            for name, value in state_pu.items():
                if value.dtype.is_floating_point:
                    value.mul_(self.pkt_lambda).add_((1 - self.pkt_lambda) * state_ps[name])

    def fit(self, X, s):
        s = np.asarray(s).ravel()
        X = to_tensor(X, self.device)
        pos = torch.as_tensor(s == 1, device=self.device)
        P, U = X[pos], X[~pos]
        self.weak = SCARFCorruption(X, self.weak_corruption)
        self.strong = SCARFCorruption(X, self.strong_corruption)
        self.n_s = max(1, int(round(self.r * self.prior * U.shape[0])))  # noqa: RUF046

        self.g_pu = PSPUNet(X.shape[1]).to(self.device)
        opt_pu = self._optimizer(self.g_pu)
        for _epoch in range(self.warmup_epochs):
            risk = self._nnpu_epoch(self.g_pu, opt_pu, P, U)
        self.g_ps = copy.deepcopy(self.g_pu)
        self.opt_ps = self._optimizer(self.g_ps)
        for _epoch in range(self.epochs):
            risk = self._nnpu_epoch(self.g_pu, opt_pu, P, U)  # noqa: F841
            X_mix, y_mix, U_rest = self._select_and_mix(U)
            loss_ps = self._pseudo_supervised_epoch(P, X_mix, y_mix, U_rest)  # noqa: F841
            self._knowledge_transfer()
        return self

    def _proba(self, model, X):
        model.eval()
        with torch.no_grad():
            p = torch.sigmoid(model(to_tensor(X, self.device))[1]).cpu().numpy()
        return np.column_stack([1 - p, p])

    def predict_proba(self, X):
        return self._proba(self.g_pu, X)

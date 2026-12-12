"""Reference: the original tabular adaptations of ImPULSeS, PSPU and WConPU.

Copies of ``models/tabular_ssl.py`` and the models of the iFPNU experiments (the PyPU
author's research code, run through ``baseline_runner.py``), for the tests to compare PyPU's
ports against, live from the same seed. The code is unchanged apart from formatting,
docstrings, comments, the removal of progress printing, of ``seed_everything`` and of
PSPU's ``extra_scores``, which the tests do not use, and one line added at the end of
WConPU's ``fit`` to keep the soft labels (``self.S``) for the tests. It draws from PyTorch's
global generator: seed it with ``torch.manual_seed`` before ``fit``, as the experiments'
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


class WConPUNet(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.encoder = TabularEncoder(in_dim)
        self.projector = ProjectionHead(self.encoder.out_dim)
        self.classifier = nn.Linear(self.encoder.out_dim, 2)

    def forward(self, x):
        h = self.encoder(x)
        return self.classifier(h), self.projector(h)


class KeyNet(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.encoder = copy.deepcopy(net.encoder)
        self.projector = copy.deepcopy(net.projector)
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, x):
        return self.projector(self.encoder(x))


class OriginalWConPU(BaseEstimator):
    """``WConPU`` of models/WConPU.py; ``prior`` is P(y=1), ``prior_u`` P(y=1 | s=0)."""

    def __init__(
        self,
        prior,
        prior_u,
        device="cpu",
        epochs=800,
        batch_size=256,
        lr=1e-2,
        sgd_momentum=0.9,
        weight_decay=1e-4,
        queue_size=8192,
        alpha=0.9,
        lam=0.999,
        rho=0.07,
        gamma0=0.1,
        gamma1=0.1,
        weak_corruption=0.2,
        strong_corruption=0.6,
        min_dissim=1e-3,
    ):
        self.prior = prior
        self.prior_u = prior_u
        self.device = device
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.sgd_momentum = sgd_momentum
        self.weight_decay = weight_decay
        self.queue_size = queue_size
        self.alpha = alpha
        self.lam = lam
        self.rho = rho
        self.gamma0 = gamma0
        self.gamma1 = gamma1
        self.weak_corruption = weak_corruption
        self.strong_corruption = strong_corruption
        self.min_dissim = min_dissim

    def _init_queue(self, m):
        self.queue_k = torch.zeros(m, 128, device=self.device)
        self.queue_pred = torch.zeros(m, dtype=torch.long, device=self.device)
        self.queue_conf = torch.zeros(m, device=self.device)
        self.queue_o = torch.zeros(m, dtype=torch.bool, device=self.device)
        self.queue_ptr, self.queue_filled, self.m = 0, 0, m

    def _enqueue(self, k, pred, conf, o):
        b = k.shape[0]
        positions = (self.queue_ptr + torch.arange(b, device=self.device)) % self.m
        self.queue_k[positions] = k
        self.queue_pred[positions] = pred
        self.queue_conf[positions] = conf
        self.queue_o[positions] = o
        self.queue_ptr = (self.queue_ptr + b) % self.m
        self.queue_filled = min(self.queue_filled + b, self.m)

    def _momentum_update(self):
        with torch.no_grad():
            for module in ("encoder", "projector"):
                for p_k, p_q in zip(  # noqa: B905
                    getattr(self.key_net, module).parameters(),
                    getattr(self.net, module).parameters(),
                ):
                    p_k.mul_(self.lam).add_((1 - self.lam) * p_q.detach())

    def _update_prototypes(self, q, pred):
        for c in (0, 1):
            feats = q[pred == c]
            n_c = feats.shape[0]
            if n_c == 0:
                continue
            powers = torch.arange(n_c - 1, -1, -1, device=self.device, dtype=q.dtype)
            weights = (1 - self.lam) * self.lam**powers
            self.prototypes[c] = self.lam**n_c * self.prototypes[c] + (
                weights.unsqueeze(1) * feats
            ).sum(dim=0)
        self.prototypes = F.normalize(self.prototypes, dim=1)

    def _contrastive_loss(self, q, k, pred, conf, o_b, tau_c):
        b = q.shape[0]
        f = self.queue_filled
        Qk, Qpred, Qconf, Qo = (
            self.queue_k[:f],
            self.queue_pred[:f],
            self.queue_conf[:f],
            self.queue_o[:f],
        )
        E = torch.cat([q, k, Qk], dim=0)
        pred_E = torch.cat([pred, pred, Qpred])
        conf_E = torch.cat([conf, conf, Qconf])
        o_E = torch.cat([o_b, o_b, Qo])
        M = E.shape[0]
        logits = q @ E.t() / self.rho
        rows = torch.arange(b, device=self.device)
        self_mask = torch.zeros(b, M, dtype=torch.bool, device=self.device)
        self_mask[rows, rows] = True
        own_key = torch.zeros(b, M, dtype=torch.bool, device=self.device)
        own_key[rows, b + rows] = True
        confident = conf_E >= tau_c[pred_E]
        labeled_queries = (torch.arange(M, device=self.device) < b) & o_E
        pos_labeled = ((pred_E == 1) & confident) | labeled_queries
        pos_labeled = pos_labeled.unsqueeze(0).expand(b, M)
        pos_unlabeled = (pred_E.unsqueeze(0) == pred.unsqueeze(1)) & confident.unsqueeze(0)
        pos_mask = torch.where(o_b.unsqueeze(1), pos_labeled, pos_unlabeled)
        pos_mask = (pos_mask | own_key) & ~self_mask
        log_w = torch.zeros(b, M, device=self.device)
        if f > 0:
            qd = q.detach()
            dissim = (1 - qd @ Qk.t()) / 2
            first_quartile = dissim.sort(dim=1).values[:, int(0.25 * (f - 1))].unsqueeze(1)
            proto_q = (qd @ self.prototypes.t()).argmax(dim=1)
            proto_k = (Qk @ self.prototypes.t()).argmax(dim=1)
            hard = (proto_q.unsqueeze(1) != proto_k.unsqueeze(0)) & (dissim <= first_quartile)
            weights = 1.0 / dissim.clamp(min=self.min_dissim)
            log_w[:, 2 * b :] = torch.where(hard, torch.log(weights), torch.zeros_like(weights))
            pos_mask[:, 2 * b :] &= ~hard
        weighted = (logits + log_w).masked_fill(self_mask, float("-inf"))
        log_prob = logits - torch.logsumexp(weighted, dim=1, keepdim=True)
        n_pos = pos_mask.sum(dim=1).clamp(min=1)
        loss = -(log_prob * pos_mask).sum(dim=1) / n_pos
        return loss.mean()

    def fit(self, X, s):
        s = np.asarray(s).ravel()
        X = to_tensor(X, self.device)
        n = X.shape[0]
        o = torch.as_tensor(s == 1, device=self.device)
        weak = SCARFCorruption(X, self.weak_corruption)
        strong = SCARFCorruption(X, self.strong_corruption)

        self.net = WConPUNet(X.shape[1]).to(self.device)
        self.key_net = KeyNet(self.net).to(self.device)
        optimizer = torch.optim.SGD(
            self.net.parameters(),
            lr=self.lr,
            momentum=self.sgd_momentum,
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)
        S = torch.zeros(n, 2, device=self.device)
        S[o] = torch.tensor([0.0, 1.0], device=self.device)
        S[~o] = torch.tensor(
            [1 - self.prior_u, self.prior_u], dtype=torch.float32, device=self.device
        )
        tau_t = torch.tensor(0.5, device=self.device)
        p_tilde = torch.full((2,), 0.5, device=self.device)
        self.net.eval()
        with torch.no_grad():
            _, q0 = self.net(X)
        self.prototypes = F.normalize(torch.stack([q0[~o].mean(dim=0), q0[o].mean(dim=0)]), dim=1)
        self._init_queue(min(self.queue_size, n))
        batch_size = min(self.batch_size, n)

        for _epoch in range(self.epochs):
            self.net.train()
            self.key_net.train()
            perm = torch.randperm(n, device=self.device)
            stats = []
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                if len(idx) < 2:
                    continue
                x, o_b = X[idx], o[idx]
                logits, q = self.net(weak(x))
                z = F.softmax(logits, dim=1)
                self._momentum_update()
                with torch.no_grad():
                    k = self.key_net(strong(x))
                    conf, pred = z.detach().max(dim=1)
                    tau_t = self.lam * tau_t + (1 - self.lam) * conf.mean()
                    p_tilde = self.lam * p_tilde + (1 - self.lam) * z.detach().mean(dim=0)
                    tau_c = p_tilde / p_tilde.max() * tau_t
                    self._update_prototypes(q.detach(), pred)
                    nearest = F.one_hot((q.detach() @ self.prototypes.t()).argmax(dim=1), 2).float()
                    u_rows = idx[~o_b]
                    S[u_rows] = self.alpha * S[u_rows] + (1 - self.alpha) * nearest[~o_b]
                loss_con = self._contrastive_loss(q, k, pred, conf, o_b, tau_c)
                loss_class = -(S[idx] * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
                loss_dis = torch.zeros((), device=self.device)
                if o_b.any():
                    loss_dis = loss_dis + 2 * self.prior * torch.abs(z[o_b, 1].mean() - 1)
                if (~o_b).any():
                    loss_dis = loss_dis + torch.abs(z[~o_b, 1].mean() - self.prior_u)
                loss = loss_class + self.gamma0 * loss_con + self.gamma1 * loss_dis
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    self._enqueue(k, pred, conf, o_b)
                stats.append((loss_class.item(), loss_con.item(), loss_dis.item()))
            scheduler.step()
        self.S = S  # kept for the tests: the soft labels after training
        return self

    def predict_proba(self, X):
        self.net.eval()
        with torch.no_grad():
            logits, _ = self.net(to_tensor(X, self.device))
            p = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
        return np.column_stack([1 - p, p])

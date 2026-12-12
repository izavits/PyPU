"""Building blocks of the tabular adaptations of ImPULSeS, PSPU and WConPU."""

# Ported from the PyPU author's tabular adaptations of these three methods (models/tabular_ssl.py
# of the iFPNU experiments). The debiased contrastive loss and the imbalanced nnPU loss follow
# the ImPULSeS code (MIT), which takes them from DCL (MIT) and from Su et al.'s imbalanced PU
# code (MIT). The order of every random draw and the arithmetic are kept, so that training gives
# the original's networks. See THIRD_PARTY_NOTICES.md.

from __future__ import annotations

import math

from pypu.models._torch import torch

nn = torch.nn
F = torch.nn.functional


class TabularEncoder(nn.Module):
    """The shared encoder: Linear(d, 256), BatchNorm, ReLU, Linear(256, 256), BatchNorm, ReLU."""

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
        """Return the representations of a batch."""
        return self.net(x)


class ProjectionHead(nn.Module):
    """The contrastive projection: Linear(256, 256), ReLU, Linear(256, 128), l2-normalized."""

    def __init__(self, in_dim=256, hidden=256, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))

    def forward(self, h):
        """Return the unit-norm projections of representations ``h``."""
        return F.normalize(self.net(h), dim=1)


class SCARFCorruption:
    """Random feature corruption (Bahri et al., SCARF, ICLR 2022), a tabular view.

    In each sample, ``round(rate * d)`` of the ``d`` features (at least one), chosen at random,
    are replaced by the values of the same features in random training samples: draws from
    the features' empirical marginals.
    """

    def __init__(self, X_train, rate):
        self.X = X_train
        self.n, self.d = X_train.shape
        self.q = max(1, round(rate * self.d))

    def __call__(self, x):
        """Return a corrupted copy of the batch ``x``."""
        b, d = x.shape
        # Exactly q corrupted features per row: the q smallest of d random keys
        ranks = torch.rand(b, d, device=x.device).argsort(dim=1).argsort(dim=1)
        mask = ranks < self.q
        rows = torch.randint(0, self.n, (b, d), device=x.device)
        replacement = self.X[rows, torch.arange(d, device=x.device).expand(b, d)]
        return torch.where(mask, replacement, x)


def pu_batches(n_u, batch_size):
    """Return shuffled batches of unlabeled indices for one epoch; the last may be smaller."""
    perm = torch.randperm(n_u)
    return [perm[i : i + batch_size] for i in range(0, n_u, batch_size)]


def sample_positives(n_p, batch_size):
    """Return the indices of a batch of labeled positives.

    All of them when they fit in a batch, else ``batch_size`` of them at random.
    """
    if n_p <= batch_size:
        return torch.arange(n_p)
    return torch.randperm(n_p)[:batch_size]


def nnpu_loss(g_p, g_u, prior, beta=0.0, gamma=1.0):
    """Return the nnPU objective and risk (Kiryo et al., 2017), with the sigmoid loss.

    ``g_p`` and ``g_u`` are the outputs on the labeled and the unlabeled samples, ``prior``
    the class prior. The objective is the risk, or ``-gamma`` times its negative part when
    that part is below ``-beta`` (the nnPU update).
    """
    r_p_plus = torch.sigmoid(-g_p).mean()
    r_p_minus = torch.sigmoid(g_p).mean()
    r_u_minus = torch.sigmoid(g_u).mean()
    neg_risk = r_u_minus - prior * r_p_minus
    risk = prior * r_p_plus + neg_risk
    if neg_risk.item() < -beta:
        return -gamma * neg_risk, risk
    return risk, risk


def imbalanced_nnpu_loss(g_p, g_u, prior_u, pi_prime=0.5, beta=0.0, gamma=1.0):
    """Return the imbalanced nnPU objective and risk (Su et al., 2021), with the sigmoid loss.

    As ImPULSeS's ``OversampledPULoss`` (``oversample=True``): ``prior_u`` is the share of
    positives among the unlabeled samples, ``pi_prime`` the prior the model is trained for.
    The objective is the risk, or ``-gamma`` times the negative part of the risk when that
    part is below ``-beta`` (the nnPU update).
    """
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
    """Return the debiased contrastive loss (Chuang et al., 2020) of two views.

    ``z1`` and ``z2`` are the unit-norm projections of the two views of a batch, of shape
    ``(N, k)``; each sample's other view is its positive and the other ``2N - 2`` views are
    its negatives. ``tau`` is the temperature and ``tau_plus`` the prior of the negatives
    being positives.
    """
    n = z1.shape[0]
    z = torch.cat([z1, z2], dim=0)
    sim = torch.exp(z @ z.t() / tau)
    # Mask out each anchor and its positive partner: 2N - 2 negatives per anchor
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

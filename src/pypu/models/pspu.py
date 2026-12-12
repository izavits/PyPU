"""PSPU: nnPU learning improved by pseudo-supervision and progressive knowledge transfer."""

# Ported from the PyPU author's tabular adaptation of PSPU (models/PSPU.py of the iFPNU
# experiments), a reimplementation from the paper, whose authors released no code. It keeps the
# order of every random draw and the arithmetic, so that training gives the original's networks.

from __future__ import annotations

import copy
import math

import numpy as np
from scipy.special import expit

from pypu.base import BasePUClassifier
from pypu.models._tabular_ssl import (
    SCARFCorruption,
    TabularEncoder,
    nnpu_loss,
    pu_batches,
    sample_positives,
)
from pypu.models._torch import (
    SingleThreadCopyMixin,
    as_float32_tensor,
    check_number_in,
    check_positive_float,
    check_positive_int,
    single_thread,
    torch,
    torch_seed,
)
from pypu.utils.validation import check_prior

F = torch.nn.functional


class PSPU(SingleThreadCopyMixin, BasePUClassifier):
    r"""PSPU: an nnPU network improved by pseudo-supervision and knowledge transfer.

    PSPU [1]_ trains a PU model :math:`g_\text{PU}` with the nnPU risk, uses its most
    confident predictions on the unlabeled samples as pseudo-labels for a second model
    :math:`g_\text{PS}`, trained with semi-supervised losses, and moves
    :math:`g_\text{PU}`'s weights towards :math:`g_\text{PS}`'s after every epoch. Its authors
    released no code: PyPU ports the PyPU author's tabular adaptation, written for the iFPNU
    experiments from the paper's Algorithm 1. A multilayer perceptron replaces the
    convolutional networks, random feature corruption (SCARF [2]_) replaces the image
    augmentations, and the pseudo-supervised loss takes FixMatch's form [3]_, one of those
    the paper allows. The defaults are the settings of the experiments, which fill in what
    the paper leaves open.

    Both models are the same network: an encoder, Linear(:math:`d`, 256), BatchNorm, ReLU,
    Linear(256, 256), BatchNorm, ReLU, and a linear output :math:`g` on it.

    - **Warm-up** (``n_warmup_epochs`` epochs): :math:`g_\text{PU}` minimizes the nnPU risk
      with the sigmoid loss,
      :math:`R = \pi \, \overline{\sigma(-g)}_\text{L} + \overline{\sigma(g)}_\text{U} -
      \pi \, \overline{\sigma(g)}_\text{L}`, where :math:`\overline{\,\cdot\,}_\text{L}`
      and :math:`\overline{\,\cdot\,}_\text{U}` are means over the labeled and the unlabeled
      samples of a batch. When the last two terms add up to a negative number, the step
      minimizes their opposite instead (the nnPU correction). :math:`g_\text{PS}` then starts
      as a copy of :math:`g_\text{PU}`.
    - **Each of the** ``n_epochs`` **epochs:**

      1. one epoch of :math:`g_\text{PU}` on the nnPU risk;
      2. :math:`g_\text{PU}` scores the unlabeled samples: the
         :math:`n_s = \max(1, \operatorname{round}(r \pi n_\text{U}))` highest become
         pseudo-positives, the :math:`n_s` lowest pseudo-negatives and the others stay
         unlabeled, where :math:`r` is ``selection_ratio``;
      3. each pseudo-positive :math:`x_+` is mixed with a pseudo-negative :math:`x_-` drawn
         at random, :math:`x' = \beta x_+ + (1 - \beta) x_-` with
         :math:`\beta \sim \mathrm{Beta}(\alpha, \alpha)` (``mixup_alpha``), and labeled
         :math:`\beta`;
      4. one epoch of :math:`g_\text{PS}` on the sum of three losses: the cross-entropy of the
         labeled samples (target 1) and the mixed ones (target :math:`\beta`); the FixMatch
         loss on the samples left unlabeled, the cross-entropy of a strongly corrupted view
         against the prediction on a weakly corrupted view where that prediction's confidence
         reaches ``confidence_threshold``, weighted by ``unsupervised_weight``; and the
         Kullback-Leibler divergence between the softmax of the encoder's outputs on the two
         views of the labeled samples and the samples left unlabeled, weighted by
         ``consistency_weight``;
      5. knowledge transfer: every weight and BatchNorm statistic :math:`\theta` of
         :math:`g_\text{PU}` becomes
         :math:`\lambda \theta_\text{PU} + (1 - \lambda) \theta_\text{PS}`, where
         :math:`\lambda` is ``transfer_decay``.

    A view replaces a fraction (``weak_corruption_rate`` or ``strong_corruption_rate``) of
    the :math:`d` features of each sample, at least one, by the values of random training
    samples. An epoch goes through the unlabeled samples (in step 4, those left unlabeled) in
    a new order, in batches of ``batch_size``; each batch is joined by as many labeled
    samples, and in step 4 by as many mixed ones (all of them if there are fewer). Both
    models use Adam. :math:`g_\text{PU}` makes the predictions.

    Parameters
    ----------
    prior : float
        Class prior :math:`\pi = P(y = 1)` of the training data, in ``(0, 1)``, used by the
        nnPU risk and for :math:`n_s`. Required; the default ``None`` raises an error in
        ``fit``.
    n_warmup_epochs : int, default=20
        Number of nnPU epochs of :math:`g_\text{PU}` before the first pseudo-labels.
    n_epochs : int, default=100
        Number of epochs of pseudo-supervision after the warm-up.
    batch_size : int, default=128
        Number of unlabeled samples in a step, and at most of labeled and of mixed ones.
    learning_rate : float, default=1e-3
        Learning rate of Adam.
    weight_decay : float, default=5e-4
        L2 penalty of Adam.
    selection_ratio : float, default=0.5
        The ratio :math:`r` setting the number of pseudo-positives and of pseudo-negatives,
        :math:`n_s`.
    mixup_alpha : float, default=0.75
        Parameter :math:`\alpha` of the Beta distribution of the mixing weights.
    transfer_decay : float, default=0.9
        Share :math:`\lambda` of :math:`g_\text{PU}`'s own weights kept at each knowledge
        transfer, in ``[0, 1]``.
    unsupervised_weight : float, default=1.0
        Weight of the FixMatch loss.
    confidence_threshold : float, default=0.95
        Confidence the prediction on a weak view needs to be the target of the strong view,
        in ``[0, 1]``.
    consistency_weight : float, default=1.0
        Weight of the consistency loss between the two views' encoder outputs.
    weak_corruption_rate : float, default=0.2
        Fraction of the features corrupted in a weak view, in ``[0, 1]``.
    strong_corruption_rate : float, default=0.6
        Fraction of the features corrupted in a strong view, in ``[0, 1]``.
    device : str or torch.device, default="cpu"
        Device to train on, such as ``"cuda"``.
    random_state : int, RandomState instance or None, default=None
        Seed of PyTorch's random numbers during ``fit`` (initial weights, corruptions,
        batches and mixing). An int ``i`` gives the same numbers as seeding the original
        experiments' run ``i``; PyTorch's global random state is restored afterwards.

    Attributes
    ----------
    network_ : torch.nn.Module
        The model :math:`g_\text{PU}`; called on a batch, it returns the encoder's outputs and
        :math:`g`.
    n_selected_ : int
        The number :math:`n_s` of pseudo-positives, and of pseudo-negatives, in each epoch.
    classes_ : ndarray of shape (2,)
        The class labels, always ``[0, 1]``.
    n_features_in_ : int
        Number of features seen during ``fit``.
    feature_names_in_ : ndarray of shape (`n_features_in_`,)
        Names of features seen during ``fit``, when ``X`` has string feature names.
    threshold_ : float
        Positive-class probability threshold used by ``predict``, ``0.5``.

    See Also
    --------
    NNPUBoost : Gradient boosting on the nnPU objective.

    Notes
    -----
    Needs PyTorch: ``pip install 'pypu-learn[torch]'``. Training uses float32 on one thread
    and gives the networks of the original code. Predictions are computed from them in
    float64, so that how the samples are batched only affects their last bits.
    ``decision_function`` returns :math:`g_\text{PU}`'s output :math:`g`, whose sigmoid is
    ``predict_proba(X)[:, 1]``. Standardize the features: the corruption mixes values of
    different samples, and the encoder's first layer is linear.

    The nnPU risk takes the labeled samples as a sample of the positives and the unlabeled
    samples as a sample of the population, with the class prior :math:`\pi`, as in the
    experiments. When the labeled positives were taken out of the unlabeled data (the
    single-training-set scenario), the share of positives among the unlabeled samples is
    below :math:`\pi`.

    References
    ----------
    .. [1] C. Wang, C. Xu, Z. Gan, J. Hu, W. Zhu and L. Ma. "PSPU: enhanced positive and
       unlabeled learning by leveraging pseudo supervision." ICME 2024. arXiv:2407.06698.
    .. [2] D. Bahri, H. Jiang, Y. Tay and D. Metzler. "SCARF: self-supervised contrastive
       learning using random feature corruption." ICLR 2022.
    .. [3] K. Sohn, D. Berthelot, C.-L. Li, Z. Zhang, N. Carlini, E. D. Cubuk, A. Kurakin,
       H. Zhang and C. Raffel. "FixMatch: simplifying semi-supervised learning with
       consistency and confidence." NeurIPS 2020.

    Examples
    --------
    >>> from sklearn.datasets import make_classification
    >>> from sklearn.metrics import roc_auc_score
    >>> from pypu.datasets import make_pu_split
    >>> from pypu.models import PSPU
    >>> X, y = make_classification(n_samples=1000, weights=[0.7], random_state=0)
    >>> X_train, X_test, s_train, y_train, y_test = make_pu_split(X, y, random_state=0)
    >>> clf = PSPU(prior=y_train.mean(), n_epochs=20, random_state=0).fit(X_train, s_train)
    >>> float(roc_auc_score(y_test, clf.predict_proba(X_test)[:, 1])) > 0.9
    True
    """

    def __init__(
        self,
        prior=None,
        n_warmup_epochs=20,
        n_epochs=100,
        batch_size=128,
        learning_rate=1e-3,
        weight_decay=5e-4,
        selection_ratio=0.5,
        mixup_alpha=0.75,
        transfer_decay=0.9,
        unsupervised_weight=1.0,
        confidence_threshold=0.95,
        consistency_weight=1.0,
        weak_corruption_rate=0.2,
        strong_corruption_rate=0.6,
        device="cpu",
        random_state=None,
    ):
        self.prior = prior
        self.n_warmup_epochs = n_warmup_epochs
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.selection_ratio = selection_ratio
        self.mixup_alpha = mixup_alpha
        self.transfer_decay = transfer_decay
        self.unsupervised_weight = unsupervised_weight
        self.confidence_threshold = confidence_threshold
        self.consistency_weight = consistency_weight
        self.weak_corruption_rate = weak_corruption_rate
        self.strong_corruption_rate = strong_corruption_rate
        self.device = device
        self.random_state = random_state

    def _settings(self) -> dict:
        def non_negative(name):
            return check_number_in(name, getattr(self, name), 0, math.inf, closed_low=True)

        def unit_interval(name):
            value = getattr(self, name)
            return check_number_in(name, value, 0, 1, closed_low=True, closed_high=True)

        return {
            "n_warmup_epochs": check_positive_int("n_warmup_epochs", self.n_warmup_epochs),
            "n_epochs": check_positive_int("n_epochs", self.n_epochs),
            "batch_size": check_positive_int("batch_size", self.batch_size),
            "learning_rate": check_positive_float("learning_rate", self.learning_rate),
            "weight_decay": non_negative("weight_decay"),
            "selection_ratio": check_positive_float("selection_ratio", self.selection_ratio),
            "mixup_alpha": check_positive_float("mixup_alpha", self.mixup_alpha),
            "transfer_decay": unit_interval("transfer_decay"),
            "unsupervised_weight": non_negative("unsupervised_weight"),
            "confidence_threshold": unit_interval("confidence_threshold"),
            "consistency_weight": non_negative("consistency_weight"),
            "weak_corruption_rate": unit_interval("weak_corruption_rate"),
            "strong_corruption_rate": unit_interval("strong_corruption_rate"),
            "device": torch.device(self.device),
        }

    def _fit(self, X, s):
        settings = self._settings()
        if self.prior is None:
            raise ValueError(
                f"{type(self).__name__} needs the class prior: pass prior=P(y=1), the fraction "
                "of positives in the training data."
            )
        prior = check_prior(self.prior, s)
        n_unlabeled = int(np.count_nonzero(s == 0))
        n_selected = max(1, round(settings["selection_ratio"] * prior * n_unlabeled))
        if n_selected > n_unlabeled:
            raise ValueError(
                f"selection_ratio={self.selection_ratio} asks for {n_selected} pseudo-positives "
                f"among {n_unlabeled} unlabeled samples: selection_ratio * prior must be at "
                "most 1."
            )
        device = settings["device"]

        # The original seeded PyTorch's global generator and drew everything from it: do the
        # same, and restore the caller's random state afterwards.
        devices = [device] if device.type == "cuda" else []
        with single_thread(), torch.random.fork_rng(devices=devices):
            torch.manual_seed(torch_seed(self.random_state))
            X = as_float32_tensor(X, device)
            labeled = torch.as_tensor(s == 1, device=device)
            P, U = X[labeled], X[~labeled]
            weak = SCARFCorruption(X, settings["weak_corruption_rate"])
            strong = SCARFCorruption(X, settings["strong_corruption_rate"])

            g_pu = _Network(X.shape[1]).to(device)
            optimizer_pu = _adam(g_pu, settings)
            for _ in range(settings["n_warmup_epochs"]):
                _nnpu_epoch(g_pu, optimizer_pu, P, U, prior, settings)
            # g_ps starts from g_pu once, then trains on.
            g_ps = copy.deepcopy(g_pu)
            optimizer_ps = _adam(g_ps, settings)
            for _ in range(settings["n_epochs"]):
                _nnpu_epoch(g_pu, optimizer_pu, P, U, prior, settings)
                X_mix, y_mix, U_rest = _select_and_mix(g_pu, U, n_selected, settings)
                _pseudo_supervised_epoch(
                    g_ps, optimizer_ps, P, X_mix, y_mix, U_rest, weak, strong, settings
                )
                _transfer(g_pu, g_ps, settings["transfer_decay"])
            self.network_ = g_pu.cpu().eval()
        self.n_selected_ = n_selected

    def _decision_function(self, X):
        # Copying the 256 x 256 layers runs on several threads unless told otherwise, which
        # crashes on macOS (see pypu.models._torch).
        with single_thread(), torch.no_grad():
            network = copy.deepcopy(self.network_).double().eval()
            _, g = network(torch.from_numpy(np.asarray(X, dtype=np.float64)))
        return g.numpy()

    def _predict_proba(self, X):
        return expit(self._decision_function(X))


class _Network(torch.nn.Module):
    """The encoder and a linear output; returns the encoder's outputs and the output."""

    def __init__(self, in_dim):
        super().__init__()
        self.encoder = TabularEncoder(in_dim)
        self.head = torch.nn.Linear(self.encoder.out_dim, 1)

    def forward(self, x):
        h = self.encoder(x)
        return h, self.head(h).squeeze(1)


def _adam(model, settings):
    return torch.optim.Adam(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )


def _nnpu_epoch(model, optimizer, P, U, prior, settings):
    """Train ``model`` for one epoch on the nnPU risk."""
    batch_size = settings["batch_size"]
    model.train()
    for u_idx in pu_batches(U.shape[0], batch_size):
        p_idx = sample_positives(P.shape[0], batch_size)
        n_p = len(p_idx)
        # One forward pass over both groups, so that BatchNorm sees them together.
        _, logits = model(torch.cat([P[p_idx], U[u_idx]], dim=0))
        objective, _ = nnpu_loss(logits[:n_p], logits[n_p:], prior)
        optimizer.zero_grad()
        objective.backward()
        optimizer.step()


def _select_and_mix(g_pu, U, n_selected, settings):
    """Pseudo-label the unlabeled samples with ``g_pu`` and mix the pseudo-labeled ones.

    Returns the mixed samples, their labels and the samples left unlabeled.
    """
    g_pu.eval()
    with torch.no_grad():
        scores = torch.sigmoid(g_pu(U)[1])
    order = torch.argsort(scores)
    neg_idx, pos_idx = order[:n_selected], order[-n_selected:]
    rest_idx = order[n_selected:-n_selected]
    # Each pseudo-positive gets a pseudo-negative drawn at random, anew in each epoch.
    partner = neg_idx[torch.randint(0, n_selected, (n_selected,), device=U.device)]
    alpha = settings["mixup_alpha"]
    beta = torch.distributions.Beta(alpha, alpha).sample((n_selected,)).to(U.device)
    x_mix = beta.unsqueeze(1) * U[pos_idx] + (1 - beta.unsqueeze(1)) * U[partner]
    return x_mix, beta, U[rest_idx]


def _pseudo_supervised_epoch(model, optimizer, P, X_mix, y_mix, U_rest, weak, strong, settings):
    """Train ``model`` for one epoch on the pseudo-supervised and consistency losses."""
    batch_size = settings["batch_size"]
    model.train()
    for u_idx in pu_batches(U_rest.shape[0], batch_size):
        p_idx = sample_positives(P.shape[0], batch_size)
        m_idx = sample_positives(X_mix.shape[0], batch_size)
        x_p, x_m, x_u = P[p_idx], X_mix[m_idx], U_rest[u_idx]
        n_p = len(p_idx)
        # Labeled samples (target 1) and mixed ones (target beta).
        _, logits_sup = model(torch.cat([x_p, x_m], dim=0))
        targets = torch.cat([torch.ones(n_p, device=P.device), y_mix[m_idx]])
        loss_sup = F.binary_cross_entropy_with_logits(logits_sup, targets)
        # Weak and strong views of the labeled samples and of those left unlabeled.
        x_pu = torch.cat([x_p, x_u], dim=0)
        h_w, logits_w = model(weak(x_pu))
        h_s, logits_s = model(strong(x_pu))
        # FixMatch on the samples left unlabeled.
        with torch.no_grad():
            p_w = torch.sigmoid(logits_w[n_p:])
            pseudo = (p_w >= 0.5).float()
            mask = (torch.maximum(p_w, 1 - p_w) >= settings["confidence_threshold"]).float()
        loss_u = (
            mask * F.binary_cross_entropy_with_logits(logits_s[n_p:], pseudo, reduction="none")
        ).mean()
        # Consistency of the encoder's outputs on the two views.
        loss_con = F.kl_div(
            F.log_softmax(h_s, dim=1), F.softmax(h_w.detach(), dim=1), reduction="batchmean"
        )
        loss = (
            loss_sup
            + settings["unsupervised_weight"] * loss_u
            + settings["consistency_weight"] * loss_con
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def _transfer(g_pu, g_ps, decay):
    """Move ``g_pu``'s weights and BatchNorm statistics towards ``g_ps``'s."""
    with torch.no_grad():
        state_pu, state_ps = g_pu.state_dict(), g_ps.state_dict()
        for name, value in state_pu.items():
            if value.dtype.is_floating_point:
                value.mul_(decay).add_((1 - decay) * state_ps[name])

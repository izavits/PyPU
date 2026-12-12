"""WConPU: weighted contrastive learning with hard negative mining for PU learning."""

# Ported from the PyPU author's tabular adaptation of WConPU (models/WConPU.py of the iFPNU
# experiments), a reimplementation from the paper, whose authors released no code. It keeps the
# order of every random draw and the arithmetic, so that training gives the original's networks.

from __future__ import annotations

import copy
import math

import numpy as np
from scipy.special import expit

from pypu.base import BasePUClassifier
from pypu.models._scenario import unlabeled_prior
from pypu.models._tabular_ssl import ProjectionHead, SCARFCorruption, TabularEncoder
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

F = torch.nn.functional

# Dimension of the embeddings of the projection head.
_EMBEDDING_DIM = 128


class WConPU(SingleThreadCopyMixin, BasePUClassifier):
    r"""WConPU: a classifier trained with soft pseudo-labels and weighted contrastive learning.

    WConPU [1]_ trains a classifier on soft pseudo-labels that prototypes of the two classes
    refine, together with a contrastive loss whose positives are the samples confidently
    predicted in the same class and whose hard negatives, near but on the other prototype's
    side, get larger weights. Its authors released no code: PyPU ports the PyPU author's
    tabular adaptation, written for the iFPNU experiments from the paper's equations and
    Algorithm 1. A multilayer perceptron replaces the convolutional networks, random feature
    corruption (SCARF [2]_) replaces the weak and strong image augmentations, the queue and
    the batches are capped by the number of training samples, and the weights of the losses
    are fixed (the paper tunes them on labeled validation data). The defaults are the settings
    of the experiments.

    The query network has an encoder, Linear(:math:`d`, 256), BatchNorm, ReLU,
    Linear(256, 256), BatchNorm, ReLU, a projection head, Linear(256, 256), ReLU,
    Linear(256, 128), whose output :math:`q` is scaled to unit norm, and a two-way linear
    classifier, whose softmax :math:`z` gives the class probabilities. It sees a weakly
    corrupted view of each batch. A key network, a copy of the encoder and the projection
    head, follows it by a moving average of the weights,
    :math:`\theta_k \leftarrow \lambda \theta_k + (1 - \lambda) \theta_q`, and embeds a
    strongly corrupted view as :math:`k`. A queue keeps the last key embeddings, at most
    ``queue_size`` and at most the number of training samples, with their predicted class,
    its probability and whether the sample is labeled. :math:`\lambda` is ``ema_decay``.

    Each step, on a batch of ``batch_size`` samples (in a new order each epoch; a last batch
    of one sample is skipped):

    1. **Self-adaptive thresholds**: the mean confidence :math:`\tau` and the mean prediction
       :math:`\tilde p` are moving averages over the batches (decay :math:`\lambda`, starting
       at 1/2); class :math:`c`'s threshold is
       :math:`\tau_c = \tilde p_c \, \tau / \max_{c'} \tilde p_{c'}`.
    2. **Prototypes**: each class's prototype moves towards the embeddings of the samples
       predicted in it, one sample at a time, :math:`\mu_c \leftarrow \lambda \mu_c + (1 -
       \lambda) q`, and is then scaled to unit norm. The prototypes start as the mean
       embeddings of the unlabeled samples (class 0) and of the labeled ones (class 1) under
       the initial network.
    3. **Pseudo-labels**: a labeled sample's soft label is :math:`(0, 1)`; an unlabeled
       sample's starts at :math:`(1 - \pi_\text{U}, \pi_\text{U})` and moves towards the
       class of its nearest prototype, :math:`s \leftarrow \alpha s + (1 - \alpha) h`, where
       :math:`\alpha` is ``pseudo_label_decay``.
    4. **Loss** :math:`L = L_\text{class} + \gamma_0 L_\text{con} + \gamma_1 L_\text{dis}`:

       - :math:`L_\text{class}`, the cross-entropy of the classifier against the soft labels;
       - :math:`L_\text{con}`, a supervised contrastive loss with temperature :math:`\rho`
         of each query embedding against the batch's query and key embeddings and the
         queue. Its positives are its own key and the embeddings predicted in its class
         with a probability above that class's threshold; a labeled sample's are its own
         key, the embeddings confidently predicted positive and the batch's other labeled
         samples. Its hard negatives are the queued keys nearest to the other prototype
         whose dissimilarity :math:`\lVert q - k \rVert^2 / 4` is within the first quartile
         of the queue's; in the denominator they weigh the inverse of their dissimilarity,
         floored at ``min_dissimilarity``, the other embeddings 1;
       - :math:`L_\text{dis} = 2 \pi \, |\overline{z_1}_\text{L} - 1| +
         |\overline{z_1}_\text{U} - \pi_\text{U}|`, which aligns the mean predicted
         probability of the positive class with 1 on the labeled samples and with
         :math:`\pi_\text{U}` on the unlabeled samples of the batch.

    The query network is trained by SGD with momentum and weight decay, its learning rate
    annealed along a cosine over ``n_epochs`` epochs; it predicts on the uncorrupted samples.

    Parameters
    ----------
    prior : float
        Class prior :math:`\pi = P(y = 1)` of the population, in ``(0, 1)``: of all the
        training samples in the single-training-set scenario, where it must be above the
        fraction of labeled samples, and of the unlabeled samples in the case-control
        scenario. Required; the default ``None`` raises an error in ``fit``.
    scenario : {"single", "case_control"}, default="single"
        How the PU data were sampled. ``"single"``: one sample of the population, with some
        of its positives labeled; the pseudo-labels and :math:`L_\text{dis}` then use the
        share of positives among the unlabeled samples,
        :math:`\pi_\text{U} = (\pi n - n_\text{L}) / (n - n_\text{L})` for :math:`n`
        training samples, :math:`n_\text{L}` of them labeled, as in the iFPNU experiments.
        ``"case_control"``: the labeled positives and the unlabeled samples drawn
        separately, the unlabeled ones from the population, as made by
        :func:`~pypu.datasets.make_case_control`; then :math:`\pi_\text{U} = \pi`.
    n_epochs : int, default=800
        Number of epochs.
    batch_size : int, default=256
        Number of samples in a batch (all of them if there are fewer).
    learning_rate : float, default=0.01
        Initial learning rate of SGD.
    momentum : float, default=0.9
        Momentum of SGD, in ``[0, 1)``.
    weight_decay : float, default=1e-4
        L2 penalty of SGD.
    queue_size : int, default=8192
        Largest number of key embeddings in the queue.
    ema_decay : float, default=0.999
        Decay :math:`\lambda` of the moving averages: the key network, the prototypes and
        the self-adaptive thresholds, in ``[0, 1]``.
    pseudo_label_decay : float, default=0.9
        Share :math:`\alpha` of an unlabeled sample's soft label kept at each update, in
        ``[0, 1]``.
    temperature : float, default=0.07
        Temperature :math:`\rho` of the contrastive loss.
    contrastive_weight : float, default=0.1
        Weight :math:`\gamma_0` of the contrastive loss.
    alignment_weight : float, default=0.1
        Weight :math:`\gamma_1` of the label distribution alignment.
    weak_corruption_rate : float, default=0.2
        Fraction of the features corrupted in the query network's view, in ``[0, 1]``.
    strong_corruption_rate : float, default=0.6
        Fraction of the features corrupted in the key network's view, in ``[0, 1]``.
    min_dissimilarity : float, default=1e-3
        Floor of the dissimilarity in the weights of the hard negatives.
    device : str or torch.device, default="cpu"
        Device to train on, such as ``"cuda"``.
    random_state : int, RandomState instance or None, default=None
        Seed of PyTorch's random numbers during ``fit`` (initial weights, corruptions and
        batches). An int ``i`` gives the same numbers as seeding the original experiments'
        run ``i``; PyTorch's global random state is restored afterwards.

    Attributes
    ----------
    network_ : torch.nn.Module
        The query network, with modules ``encoder``, ``projector`` and ``classifier``; called
        on a batch, it returns the classifier's two outputs and the embeddings.
    prototypes_ : ndarray of shape (2, 128)
        The prototypes of the negative and the positive class after training.
    pseudo_labels_ : ndarray of shape (n_unlabeled,)
        Weight of the positive class in the soft labels of the unlabeled training samples
        after training, in their order in ``X``.
    unlabeled_prior_ : float
        Share of positives among the unlabeled training samples, :math:`\pi_\text{U}`:
        derived from ``prior`` according to ``scenario``.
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
    ImPULSeS : Contrastive pretraining, then a linear classifier on the imbalanced nnPU risk.
    PSPU : An nnPU network improved by pseudo-supervision.

    Notes
    -----
    Needs PyTorch: ``pip install 'pypu-learn[torch]'``. Training uses float32 on one thread
    and gives the networks of the original code. Predictions are computed from them in
    float64, so that how the samples are batched only affects their last bits.
    ``decision_function`` returns the difference of the classifier's two outputs, whose
    sigmoid is ``predict_proba(X)[:, 1]``. Standardize the features: the corruption mixes
    values of different samples, and the encoder's first layer is linear.

    Of the three self-supervised models, WConPU costs the most: 800 epochs by default, each
    step comparing the batch with up to ``queue_size`` queued embeddings.

    With the default ``alignment_weight`` of 0.1, the setting of the experiments, the share of
    samples that ``predict`` labels positive can end far from the true one, in either
    direction. On synthetic data, WConPU labeled none of the samples positive where 40% were
    and 30% of the positives were labeled. Where half were positive and half of the positives
    labeled, it labeled nearly all positive after 300 epochs, and after 800 its ranking was
    barely better than chance (an AUC of 0.56, against 0.99 with a weight of 1). Where 7% were
    positive, it labeled 26% after 800 epochs (an AUC of 0.86, against 0.96). In the iFPNU
    experiments, with 6% positives on average, it labeled about twice that share positive. A
    weight of 1 kept the share near the true one on all these synthetic data: raise
    ``alignment_weight`` when the labels of ``predict`` matter, or threshold the scores at the
    prior.

    References
    ----------
    .. [1] B. Yuan, C. Gong, D. Tao and J. Yang. "Weighted contrastive learning with hard
       negative mining for positive and unlabeled learning." IEEE Transactions on Neural
       Networks and Learning Systems, 36, 10515-10529 (2025).
    .. [2] D. Bahri, H. Jiang, Y. Tay and D. Metzler. "SCARF: self-supervised contrastive
       learning using random feature corruption." ICLR 2022.

    Examples
    --------
    >>> from sklearn.datasets import make_classification
    >>> from sklearn.metrics import roc_auc_score
    >>> from pypu.datasets import make_pu_split
    >>> from pypu.models import WConPU
    >>> X, y = make_classification(n_samples=1000, weights=[0.7], random_state=0)
    >>> X_train, X_test, s_train, y_train, y_test = make_pu_split(X, y, random_state=0)
    >>> clf = WConPU(prior=y_train.mean(), n_epochs=50, random_state=0).fit(X_train, s_train)
    >>> float(roc_auc_score(y_test, clf.predict_proba(X_test)[:, 1])) > 0.9
    True
    """

    def __init__(
        self,
        prior=None,
        scenario="single",
        n_epochs=800,
        batch_size=256,
        learning_rate=0.01,
        momentum=0.9,
        weight_decay=1e-4,
        queue_size=8192,
        ema_decay=0.999,
        pseudo_label_decay=0.9,
        temperature=0.07,
        contrastive_weight=0.1,
        alignment_weight=0.1,
        weak_corruption_rate=0.2,
        strong_corruption_rate=0.6,
        min_dissimilarity=1e-3,
        device="cpu",
        random_state=None,
    ):
        self.prior = prior
        self.scenario = scenario
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.queue_size = queue_size
        self.ema_decay = ema_decay
        self.pseudo_label_decay = pseudo_label_decay
        self.temperature = temperature
        self.contrastive_weight = contrastive_weight
        self.alignment_weight = alignment_weight
        self.weak_corruption_rate = weak_corruption_rate
        self.strong_corruption_rate = strong_corruption_rate
        self.min_dissimilarity = min_dissimilarity
        self.device = device
        self.random_state = random_state

    def _settings(self) -> dict:
        def non_negative(name):
            return check_number_in(name, getattr(self, name), 0, math.inf, closed_low=True)

        def unit_interval(name):
            value = getattr(self, name)
            return check_number_in(name, value, 0, 1, closed_low=True, closed_high=True)

        return {
            "n_epochs": check_positive_int("n_epochs", self.n_epochs),
            "batch_size": check_positive_int("batch_size", self.batch_size),
            "learning_rate": check_positive_float("learning_rate", self.learning_rate),
            "momentum": check_number_in("momentum", self.momentum, 0, 1, closed_low=True),
            "weight_decay": non_negative("weight_decay"),
            "queue_size": check_positive_int("queue_size", self.queue_size),
            "ema_decay": unit_interval("ema_decay"),
            "pseudo_label_decay": unit_interval("pseudo_label_decay"),
            "temperature": check_positive_float("temperature", self.temperature),
            "contrastive_weight": non_negative("contrastive_weight"),
            "alignment_weight": non_negative("alignment_weight"),
            "weak_corruption_rate": unit_interval("weak_corruption_rate"),
            "strong_corruption_rate": unit_interval("strong_corruption_rate"),
            "min_dissimilarity": check_positive_float("min_dissimilarity", self.min_dissimilarity),
            "device": torch.device(self.device),
        }

    def _fit(self, X, s):
        settings = self._settings()
        prior_u = unlabeled_prior(self, s)  # also validates the prior
        prior = float(self.prior)
        device = settings["device"]

        # The original seeded PyTorch's global generator and drew everything from it: do the
        # same, and restore the caller's random state afterwards.
        devices = [device] if device.type == "cuda" else []
        with single_thread(), torch.random.fork_rng(devices=devices):
            torch.manual_seed(torch_seed(self.random_state))
            trainer = _Trainer(as_float32_tensor(X, device), s, prior, prior_u, settings)
            trainer.train()
            self.network_ = trainer.net.cpu().eval()
            self.prototypes_ = trainer.prototypes.cpu().numpy()
            labeled = torch.as_tensor(s == 1, device=device)
            self.pseudo_labels_ = trainer.S[~labeled, 1].cpu().numpy().astype(np.float64)
        self.unlabeled_prior_ = prior_u

    def _decision_function(self, X):
        # Copying the 256 x 256 layers runs on several threads unless told otherwise, which
        # crashes on macOS (see pypu.models._torch).
        with single_thread(), torch.no_grad():
            network = copy.deepcopy(self.network_).double().eval()
            logits = network.classifier(
                network.encoder(torch.from_numpy(np.asarray(X, dtype=np.float64)))
            )
        return (logits[:, 1] - logits[:, 0]).numpy()

    def _predict_proba(self, X):
        return expit(self._decision_function(X))


class _QueryNetwork(torch.nn.Module):
    """The encoder, the projection head and a two-way classifier."""

    def __init__(self, in_dim):
        super().__init__()
        self.encoder = TabularEncoder(in_dim)
        self.projector = ProjectionHead(self.encoder.out_dim)
        self.classifier = torch.nn.Linear(self.encoder.out_dim, 2)

    def forward(self, x):
        h = self.encoder(x)
        return self.classifier(h), self.projector(h)


class _KeyNetwork(torch.nn.Module):
    """A copy of the query network's encoder and projection head, trained by moving average."""

    def __init__(self, net):
        super().__init__()
        self.encoder = copy.deepcopy(net.encoder)
        self.projector = copy.deepcopy(net.projector)
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, x):
        return self.projector(self.encoder(x))


class _Trainer:
    """The training loop of the original's ``fit``, with its queue and prototypes."""

    def __init__(self, X, s, prior, prior_u, settings):
        self.X, self.prior, self.prior_u, self.settings = X, prior, prior_u, settings
        self.device = settings["device"]
        self.lam = settings["ema_decay"]
        self.o = torch.as_tensor(s == 1, device=self.device)
        self.net = _QueryNetwork(X.shape[1]).to(self.device)
        self.key_net = _KeyNetwork(self.net).to(self.device)

    # ----- the momentum queue -----
    def _init_queue(self, m):
        self.queue_k = torch.zeros(m, _EMBEDDING_DIM, device=self.device)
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
        """Move the key network's weights towards the query network's."""
        with torch.no_grad():
            for module in ("encoder", "projector"):
                for p_k, p_q in zip(
                    getattr(self.key_net, module).parameters(),
                    getattr(self.net, module).parameters(),
                    strict=True,
                ):
                    p_k.mul_(self.lam).add_((1 - self.lam) * p_q.detach())

    def _update_prototypes(self, q, pred):
        """Move the prototypes towards the batch, sample by sample, then scale to unit norm."""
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
        """Return the weighted contrastive loss, with confident peers and hard negatives."""
        b = q.shape[0]
        f = self.queue_filled
        Qk, Qpred, Qconf, Qo = (
            self.queue_k[:f],
            self.queue_pred[:f],
            self.queue_conf[:f],
            self.queue_o[:f],
        )
        # The pool of embeddings: the batch's queries and keys, and the queue.
        E = torch.cat([q, k, Qk], dim=0)
        pred_E = torch.cat([pred, pred, Qpred])
        conf_E = torch.cat([conf, conf, Qconf])
        o_E = torch.cat([o_b, o_b, Qo])
        M = E.shape[0]
        logits = q @ E.t() / self.settings["temperature"]
        rows = torch.arange(b, device=self.device)
        self_mask = torch.zeros(b, M, dtype=torch.bool, device=self.device)
        self_mask[rows, rows] = True
        own_key = torch.zeros(b, M, dtype=torch.bool, device=self.device)
        own_key[rows, b + rows] = True
        # Positives: embeddings confidently predicted in the anchor's class (positive for a
        # labeled anchor, which also takes the batch's labeled queries).
        confident = conf_E >= tau_c[pred_E]
        labeled_queries = (torch.arange(M, device=self.device) < b) & o_E
        pos_labeled = ((pred_E == 1) & confident) | labeled_queries
        pos_labeled = pos_labeled.unsqueeze(0).expand(b, M)
        pos_unlabeled = (pred_E.unsqueeze(0) == pred.unsqueeze(1)) & confident.unsqueeze(0)
        pos_mask = torch.where(o_b.unsqueeze(1), pos_labeled, pos_unlabeled)
        # The anchor's own key is always a positive, the anchor itself never.
        pos_mask = (pos_mask | own_key) & ~self_mask
        # Hard negatives among the queued keys, weighted by the inverse dissimilarity.
        log_w = torch.zeros(b, M, device=self.device)
        if f > 0:
            qd = q.detach()
            dissim = (1 - qd @ Qk.t()) / 2  # = ||q - k||^2 / 4 for unit vectors
            first_quartile = dissim.sort(dim=1).values[:, int(0.25 * (f - 1))].unsqueeze(1)
            proto_q = (qd @ self.prototypes.t()).argmax(dim=1)
            proto_k = (Qk @ self.prototypes.t()).argmax(dim=1)
            hard = (proto_q.unsqueeze(1) != proto_k.unsqueeze(0)) & (dissim <= first_quartile)
            weights = 1.0 / dissim.clamp(min=self.settings["min_dissimilarity"])
            log_w[:, 2 * b :] = torch.where(hard, torch.log(weights), torch.zeros_like(weights))
            # A hard negative is never a positive.
            pos_mask[:, 2 * b :] &= ~hard
        # The denominator runs over every embedding but the anchor's.
        weighted = (logits + log_w).masked_fill(self_mask, float("-inf"))
        log_prob = logits - torch.logsumexp(weighted, dim=1, keepdim=True)
        n_pos = pos_mask.sum(dim=1).clamp(min=1)
        loss = -(log_prob * pos_mask).sum(dim=1) / n_pos
        return loss.mean()

    def train(self):
        settings, X, o, device = self.settings, self.X, self.o, self.device
        n = X.shape[0]
        weak = SCARFCorruption(X, settings["weak_corruption_rate"])
        strong = SCARFCorruption(X, settings["strong_corruption_rate"])
        optimizer = torch.optim.SGD(
            self.net.parameters(),
            lr=settings["learning_rate"],
            momentum=settings["momentum"],
            weight_decay=settings["weight_decay"],
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=settings["n_epochs"]
        )
        # Soft labels: (0, 1) for the labeled samples, (1 - pi_U, pi_U) for the others.
        S = torch.zeros(n, 2, device=device)
        S[o] = torch.tensor([0.0, 1.0], device=device)
        S[~o] = torch.tensor([1 - self.prior_u, self.prior_u], dtype=torch.float32, device=device)
        self.S = S
        # Self-adaptive thresholds, starting at 1/2.
        tau_t = torch.tensor(0.5, device=device)
        p_tilde = torch.full((2,), 0.5, device=device)
        # Prototypes: the mean embeddings of the unlabeled samples (class 0) and the labeled
        # ones (class 1) under the initial network.
        self.net.eval()
        with torch.no_grad():
            _, q0 = self.net(X)
        self.prototypes = F.normalize(torch.stack([q0[~o].mean(dim=0), q0[o].mean(dim=0)]), dim=1)
        self._init_queue(min(settings["queue_size"], n))
        batch_size = min(settings["batch_size"], n)
        lam, alpha = self.lam, settings["pseudo_label_decay"]

        for _ in range(settings["n_epochs"]):
            self.net.train()
            self.key_net.train()
            perm = torch.randperm(n, device=device)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                if len(idx) < 2:  # BatchNorm needs two samples
                    continue
                x, o_b = X[idx], o[idx]
                logits, q = self.net(weak(x))
                z = F.softmax(logits, dim=1)
                self._momentum_update()
                with torch.no_grad():
                    k = self.key_net(strong(x))
                    conf, pred = z.detach().max(dim=1)
                    tau_t = lam * tau_t + (1 - lam) * conf.mean()
                    p_tilde = lam * p_tilde + (1 - lam) * z.detach().mean(dim=0)
                    tau_c = p_tilde / p_tilde.max() * tau_t
                    self._update_prototypes(q.detach(), pred)
                    nearest = F.one_hot((q.detach() @ self.prototypes.t()).argmax(dim=1), 2)
                    nearest = nearest.float()
                    u_rows = idx[~o_b]
                    S[u_rows] = alpha * S[u_rows] + (1 - alpha) * nearest[~o_b]
                loss_con = self._contrastive_loss(q, k, pred, conf, o_b, tau_c)
                loss_class = -(S[idx] * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
                loss_dis = torch.zeros((), device=device)
                if o_b.any():
                    loss_dis = loss_dis + 2 * self.prior * torch.abs(z[o_b, 1].mean() - 1)
                if (~o_b).any():
                    loss_dis = loss_dis + torch.abs(z[~o_b, 1].mean() - self.prior_u)
                loss = (
                    loss_class
                    + settings["contrastive_weight"] * loss_con
                    + settings["alignment_weight"] * loss_dis
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    self._enqueue(k, pred, conf, o_b)
            scheduler.step()

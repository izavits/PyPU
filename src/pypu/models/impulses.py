"""ImPULSeS: self-supervised pretraining, then a linear classifier on the imbalanced nnPU risk."""

# Ported from the PyPU author's tabular adaptation of ImPULSeS (models/ImPULSeS.py of the iFPNU
# experiments), whose losses follow the ImPULSeS code (github.com/JSchweisthal/ImPULSeS, MIT).
# It keeps the order of every random draw and the arithmetic, so that training gives the
# original's networks. See THIRD_PARTY_NOTICES.md.

from __future__ import annotations

import copy

import numpy as np
from scipy.special import expit

from pypu.base import BasePUClassifier
from pypu.models._scenario import unlabeled_prior
from pypu.models._tabular_ssl import (
    ProjectionHead,
    SCARFCorruption,
    TabularEncoder,
    debiased_contrastive_loss,
    imbalanced_nnpu_loss,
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


class ImPULSeS(SingleThreadCopyMixin, BasePUClassifier):
    r"""ImPULSeS: contrastive pretraining, then a linear classifier on the imbalanced nnPU risk.

    ImPULSeS [1]_ learns a representation of the data without labels, then trains a PU
    classifier on it with a risk adjusted for a rare positive class. PyPU ports the PyPU
    author's tabular adaptation of the method, written for the iFPNU experiments: a
    multilayer perceptron replaces the ResNet-50 encoder, and random feature corruption
    (SCARF [3]_) replaces SimCLR's image augmentations. The losses are those of the authors'
    code [2]_, and the defaults are the settings of the experiments.

    - **Pretraining** (``n_pretrain_epochs`` epochs): the encoder, Linear(:math:`d`, 256),
      BatchNorm, ReLU, Linear(256, 256), BatchNorm, ReLU, and a projection head,
      Linear(256, 256), ReLU, Linear(256, 128), are trained on all the training samples,
      labels unused, with the debiased contrastive loss [4]_ of two corrupted views of each
      batch. A view replaces ``round(corruption_rate * d)`` of the :math:`d` features (at
      least one) of each sample by the values of random training samples. Batches hold
      ``pretrain_batch_size`` samples, and an epoch drops the last incomplete batch unless it
      is the only one.
    - **Classifier** (``n_finetune_epochs`` epochs): the projection head is dropped and the
      encoder frozen. A linear classifier :math:`g` on its 256 outputs minimizes the
      imbalanced nnPU risk [5]_ with the sigmoid loss,

      .. math::

          R = \pi' \, \overline{\sigma(-g)}_\text{L} + \frac{1 - \pi'}{1 - \pi_\text{U}}
          \left(\overline{\sigma(g)}_\text{U} - \pi_\text{U} \,
          \overline{\sigma(g)}_\text{L}\right),

      where :math:`\overline{\,\cdot\,}_\text{L}` and :math:`\overline{\,\cdot\,}_\text{U}`
      are means over the labeled and the unlabeled samples of a batch, :math:`\pi'` is
      ``oversampled_prior`` and :math:`\pi_\text{U}` the share of positives among the
      unlabeled samples. When the second term is negative, the step minimizes its opposite
      instead (the nnPU correction). Each step takes a batch of ``finetune_batch_size``
      unlabeled samples, in a new order each epoch, and as many labeled ones (all of them if
      there are fewer).

    Both stages use Adam with learning rate ``learning_rate``.

    Parameters
    ----------
    prior : float
        Class prior :math:`\pi = P(y = 1)` of the population, in ``(0, 1)``: of all the
        training samples in the single-training-set scenario, where it must be above the
        fraction of labeled samples, and of the unlabeled samples in the case-control
        scenario. Required; the default ``None`` raises an error in ``fit``.
    scenario : {"single", "case_control"}, default="single"
        How the PU data were sampled. ``"single"``: one sample of the population, with some
        of its positives labeled; the risk then uses the share of positives among the
        unlabeled samples, :math:`\pi_\text{U} = (\pi n - n_\text{L}) / (n - n_\text{L})`
        for :math:`n` training samples, :math:`n_\text{L}` of them labeled, as in the iFPNU
        experiments. ``"case_control"``: the labeled positives and the unlabeled samples
        drawn separately, the unlabeled ones from the population, as made by
        :func:`~pypu.datasets.make_case_control`; then :math:`\pi_\text{U} = \pi`.
    n_pretrain_epochs : int, default=500
        Number of epochs of contrastive pretraining.
    pretrain_batch_size : int, default=128
        Number of samples in a pretraining batch (all of them if there are fewer).
    n_finetune_epochs : int, default=100
        Number of epochs of the classifier's training.
    finetune_batch_size : int, default=256
        Number of unlabeled samples, and at most of labeled ones, in a step of the
        classifier's training.
    learning_rate : float, default=3e-4
        Learning rate of Adam in both stages.
    temperature : float, default=0.5
        Temperature :math:`\tau` of the contrastive loss.
    tau_plus : float, default=0.1
        Prior :math:`\tau^+` of the debiased contrastive loss: the assumed probability that
        another sample is of the same class as the anchor, in ``[0, 1)``.
    oversampled_prior : float, default=0.5
        The class prior :math:`\pi'` the classifier is trained for, in ``(0, 1)``.
    corruption_rate : float, default=0.6
        Fraction of the features corrupted in each view, in ``[0, 1]``.
    device : str or torch.device, default="cpu"
        Device to train on, such as ``"cuda"``.
    random_state : int, RandomState instance or None, default=None
        Seed of PyTorch's random numbers during ``fit`` (initial weights, corruptions and
        batches). An int ``i`` gives the same numbers as seeding the original experiments'
        run ``i``; PyTorch's global random state is restored afterwards.

    Attributes
    ----------
    encoder_ : torch.nn.Module
        The pretrained encoder.
    classifier_ : torch.nn.Linear
        The linear classifier :math:`g` on the encoder's outputs.
    unlabeled_prior_ : float
        Share of positives among the unlabeled training samples, :math:`\pi_\text{U}`, used
        by the risk: derived from ``prior`` according to ``scenario``.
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
    ImbalancedNNPUBoost : Gradient boosting on the imbalanced nnPU objective.

    Notes
    -----
    Needs PyTorch: ``pip install 'pypu-learn[torch]'``. Training uses float32 on one thread
    and gives the networks of the original code. Predictions are computed from them in
    float64, so that how the samples are batched only affects their last bits.
    ``decision_function`` returns the classifier's output :math:`g`, whose sigmoid is
    ``predict_proba(X)[:, 1]``; the probabilities are calibrated for the prior :math:`\pi'`,
    not :math:`\pi`. Standardize the features: the corruption mixes values of different
    samples, and the encoder's first layer is linear.

    References
    ----------
    .. [1] E. Dorigatti, J. Schweisthal, B. Bischl and M. Rezaei. "Robust and efficient
       imbalanced positive-unlabeled learning with self-supervision." arXiv:2209.02459
       (2022). The method of J. Schweisthal's MSc thesis, "Self-supervised learning framework
       for imbalanced positive-unlabeled data", LMU Munich (2022).
    .. [2] https://github.com/JSchweisthal/ImPULSeS (MIT license).
    .. [3] D. Bahri, H. Jiang, Y. Tay and D. Metzler. "SCARF: self-supervised contrastive
       learning using random feature corruption." ICLR 2022.
    .. [4] C.-Y. Chuang, J. Robinson, L. Yen-Chen, A. Torralba and S. Jegelka. "Debiased
       contrastive learning." NeurIPS 2020.
    .. [5] G. Su, W. Chen and M. Xu. "Positive-unlabeled learning from imbalanced data."
       IJCAI 2021.

    Examples
    --------
    >>> from sklearn.datasets import make_classification
    >>> from sklearn.metrics import roc_auc_score
    >>> from pypu.datasets import make_pu_split
    >>> from pypu.models import ImPULSeS
    >>> X, y = make_classification(n_samples=1000, weights=[0.7], random_state=0)
    >>> X_train, X_test, s_train, y_train, y_test = make_pu_split(X, y, random_state=0)
    >>> clf = ImPULSeS(prior=y_train.mean(), n_pretrain_epochs=50, random_state=0)
    >>> clf = clf.fit(X_train, s_train)
    >>> float(roc_auc_score(y_test, clf.predict_proba(X_test)[:, 1])) > 0.9
    True
    """

    def __init__(
        self,
        prior=None,
        scenario="single",
        n_pretrain_epochs=500,
        pretrain_batch_size=128,
        n_finetune_epochs=100,
        finetune_batch_size=256,
        learning_rate=3e-4,
        temperature=0.5,
        tau_plus=0.1,
        oversampled_prior=0.5,
        corruption_rate=0.6,
        device="cpu",
        random_state=None,
    ):
        self.prior = prior
        self.scenario = scenario
        self.n_pretrain_epochs = n_pretrain_epochs
        self.pretrain_batch_size = pretrain_batch_size
        self.n_finetune_epochs = n_finetune_epochs
        self.finetune_batch_size = finetune_batch_size
        self.learning_rate = learning_rate
        self.temperature = temperature
        self.tau_plus = tau_plus
        self.oversampled_prior = oversampled_prior
        self.corruption_rate = corruption_rate
        self.device = device
        self.random_state = random_state

    def _settings(self) -> dict:
        return {
            "n_pretrain_epochs": check_positive_int("n_pretrain_epochs", self.n_pretrain_epochs),
            "pretrain_batch_size": check_positive_int(
                "pretrain_batch_size", self.pretrain_batch_size
            ),
            "n_finetune_epochs": check_positive_int("n_finetune_epochs", self.n_finetune_epochs),
            "finetune_batch_size": check_positive_int(
                "finetune_batch_size", self.finetune_batch_size
            ),
            "learning_rate": check_positive_float("learning_rate", self.learning_rate),
            "temperature": check_positive_float("temperature", self.temperature),
            "tau_plus": check_number_in("tau_plus", self.tau_plus, 0, 1, closed_low=True),
            "oversampled_prior": check_number_in("oversampled_prior", self.oversampled_prior, 0, 1),
            "corruption_rate": check_number_in(
                "corruption_rate", self.corruption_rate, 0, 1, closed_low=True, closed_high=True
            ),
            "device": torch.device(self.device),
        }

    def _fit(self, X, s):
        settings = self._settings()
        prior_u = unlabeled_prior(self, s)
        device = settings["device"]

        # The original seeded PyTorch's global generator and drew everything from it: do the
        # same, and restore the caller's random state afterwards.
        devices = [device] if device.type == "cuda" else []
        with single_thread(), torch.random.fork_rng(devices=devices):
            torch.manual_seed(torch_seed(self.random_state))
            X = as_float32_tensor(X, device)
            encoder = TabularEncoder(X.shape[1]).to(device)
            projector = ProjectionHead(encoder.out_dim).to(device)
            classifier = torch.nn.Linear(encoder.out_dim, 1).to(device)
            _pretrain(encoder, projector, X, settings)
            # The projection head is dropped and the encoder frozen.
            encoder.eval()
            with torch.no_grad():
                H = encoder(X)
            labeled = torch.as_tensor(s == 1, device=device)
            _finetune(classifier, H[labeled], H[~labeled], prior_u, settings)
            self.encoder_ = encoder.cpu().eval()
            self.classifier_ = classifier.cpu().eval()
        self.unlabeled_prior_ = prior_u

    def _decision_function(self, X):
        # Copying the 256 x 256 layers runs on several threads unless told otherwise, which
        # crashes on macOS (see pypu.models._torch).
        with single_thread(), torch.no_grad():
            encoder = copy.deepcopy(self.encoder_).double().eval()
            classifier = copy.deepcopy(self.classifier_).double().eval()
            g = classifier(encoder(torch.from_numpy(np.asarray(X, dtype=np.float64))))
        return g[:, 0].numpy()

    def _predict_proba(self, X):
        return expit(self._decision_function(X))


def _pretrain(encoder, projector, X, settings):
    """Train the encoder and the projection head with the debiased contrastive loss."""
    n = X.shape[0]
    corrupt = SCARFCorruption(X, settings["corruption_rate"])
    params = list(encoder.parameters()) + list(projector.parameters())
    optimizer = torch.optim.Adam(params, lr=settings["learning_rate"])
    batch_size = min(settings["pretrain_batch_size"], n)
    for _ in range(settings["n_pretrain_epochs"]):
        encoder.train()
        projector.train()
        perm = torch.randperm(n)
        # Drop the last incomplete batch, as the authors' code, but never the only one.
        n_batches = max(1, n // batch_size)
        for b in range(n_batches):
            x = X[perm[b * batch_size : (b + 1) * batch_size]]
            z1 = projector(encoder(corrupt(x)))
            z2 = projector(encoder(corrupt(x)))
            loss = debiased_contrastive_loss(
                z1, z2, tau=settings["temperature"], tau_plus=settings["tau_plus"]
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def _finetune(classifier, H_p, H_u, prior_u, settings):
    """Train the linear classifier on fixed representations with the imbalanced nnPU risk."""
    optimizer = torch.optim.Adam(classifier.parameters(), lr=settings["learning_rate"])
    batch_size = settings["finetune_batch_size"]
    for _ in range(settings["n_finetune_epochs"]):
        for u_idx in pu_batches(H_u.shape[0], batch_size):
            p_idx = sample_positives(H_p.shape[0], batch_size)
            g_p = classifier(H_p[p_idx]).squeeze(1)
            g_u = classifier(H_u[u_idx]).squeeze(1)
            objective, _ = imbalanced_nnpu_loss(
                g_p, g_u, prior_u, pi_prime=settings["oversampled_prior"]
            )
            optimizer.zero_grad()
            objective.backward()
            optimizer.step()

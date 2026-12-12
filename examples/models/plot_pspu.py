"""
PSPU: an nnPU network improved by pseudo-supervision
====================================================

:class:`~pypu.models.PSPU` (Wang et al.) trains a small neural network,
:math:`g_\\text{PU}`, on the non-negative PU risk (nnPU). After 20 epochs of warm-up, each
epoch it also:

1. Scores the unlabeled samples with :math:`g_\\text{PU}`: the most confident ones become
   pseudo-positives and pseudo-negatives, mixed in pairs (mixup).
2. Trains a second network, :math:`g_\\text{PS}`, a copy of :math:`g_\\text{PU}` at the
   start, on the labeled positives, the mixed pseudo-labeled samples, and the other
   unlabeled samples, whose randomly corrupted copies should get the same predictions.
3. Moves :math:`g_\\text{PU}`'s weights a step towards :math:`g_\\text{PS}`'s.

It predicts with :math:`g_\\text{PU}`, and needs the class prior. PyPU ports the PyPU
author's adaptation of the method to tabular data, with the settings of its experiments;
it needs PyTorch: ``pip install "pypu-learn[torch]"``.
"""

# %%
# Data
# ----
# scikit-learn's breast cancer data (569 tumours, 30 features), with the malignant tumours
# as positives (37%). 30% of the training positives are labeled, chosen completely at
# random. The features are standardized, as the model needs.

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from pypu.datasets import make_pu_split
from pypu.metrics import f1_at_prior
from pypu.models import PSPU, NaivePU

data = load_breast_cancer()
X, y = data.data, 1 - data.target  # target 0 is malignant: make it the positive class
X_train, X_test, s_train, y_train, y_test = make_pu_split(X, y, label_frequency=0.3, random_state=0)
scaler = StandardScaler().fit(X_train)
X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
prior = y_train.mean()

# %%
# Fit
# ---
# Two baselines: scikit-learn's MLP with the same hidden layers, trained with the unlabeled
# samples as negatives, and the nnPU network alone. ``transfer_decay=1`` keeps
# :math:`g_\text{PU}`'s weights from moving towards :math:`g_\text{PS}`'s, so that it is
# trained on the nnPU risk only, for as many epochs as PSPU.

models = {
    "naive MLP": NaivePU(
        MLPClassifier(hidden_layer_sizes=(256, 256), max_iter=500, random_state=0)
    ),
    "nnPU network": PSPU(prior=prior, transfer_decay=1.0, random_state=0),
    "PSPU": PSPU(prior=prior, random_state=0),
}
for model in models.values():
    model.fit(X_train, s_train)

# %%
# Evaluate
# --------
# Besides the usual scores, the share of test samples that ``predict`` labels positive.

for name, model in models.items():
    scores = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    print(
        f"{name:<12}  ROC AUC {roc_auc_score(y_test, scores):.3f}"
        f"  F1 {f1_score(y_test, y_pred):.3f}"
        f"  F1 at prior {f1_at_prior(y_test, scores, prior):.3f}"
        f"  labeled positive {y_pred.mean():.2f} (truly {y_test.mean():.2f})"
    )

# %%
# The naive MLP labels too few samples positive. Here PSPU improves on the nnPU network
# alone, in its ranking and its labels; the gain varies with the data and the split, so
# compare the two on yours.
#
# Each epoch, PSPU pseudo-labels ``n_selected_`` unlabeled samples positive and as many
# negative: half of the positives the prior expects among them (``selection_ratio=0.5``).

clf = models["PSPU"]
n_unlabeled = np.count_nonzero(s_train == 0)
print(f"{clf.n_selected_} pseudo-positives and pseudo-negatives of {n_unlabeled} unlabeled")

# %%
# Plot
# ----
# The probabilities of the test samples by true class, for the nnPU network alone and for
# PSPU, with the threshold of ``predict``.

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True, sharey=True, layout="constrained")
bins = np.linspace(0, 1, 31)
for ax, name in zip(axes, ["nnPU network", "PSPU"], strict=True):
    scores = models[name].predict_proba(X_test)[:, 1]
    ax.hist(scores[y_test == 0], bins=bins, alpha=0.6, color="tab:blue", label="negative")
    ax.hist(scores[y_test == 1], bins=bins, alpha=0.6, color="tab:orange", label="positive")
    ax.axvline(0.5, color="k", linestyle="--", label="threshold of predict")
    ax.set_xlabel("Probability of the positive class")
    ax.set_title(name)
axes[0].set_ylabel("Test samples")
axes[0].legend(loc="upper center")
plt.show()

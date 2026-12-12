"""
WConPU: soft pseudo-labels and weighted contrastive learning
============================================================

:class:`~pypu.models.WConPU` (Yuan et al.) trains a small neural network with three
losses:

- a classification loss against soft pseudo-labels: a labeled sample's label is positive,
  and an unlabeled sample's starts at the share of positives expected among the unlabeled
  samples and moves, epoch after epoch, towards the class of the nearest of two prototypes,
  the mean embeddings of each class;
- a contrastive loss that pulls together the embeddings of samples confidently predicted in
  the same class, and pushes apart, with larger weights, the hard negatives: samples close
  to each other but on the side of different prototypes;
- an alignment loss that holds the mean predicted probability of the positive class to 1 on
  the labeled samples and to the expected share on the unlabeled ones.

It needs the class prior. PyPU ports the PyPU author's adaptation of the method to tabular
data, with the settings of its experiments; it needs PyTorch:
``pip install "pypu-learn[torch]"``.
"""

# %%
# Data
# ----
# Twenty features, since the corruption replaces a share of a sample's features with those
# of other samples; 20% positives, and 30% of the training positives labeled, chosen
# completely at random. The features are standardized, as the model needs.

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from pypu.datasets import make_pu_split
from pypu.metrics import f1_at_prior
from pypu.models import NaivePU, WConPU

X, y = make_classification(
    n_samples=800,
    n_features=20,
    n_informative=6,
    n_redundant=4,
    n_clusters_per_class=3,
    weights=[0.8],
    random_state=0,
)
X_train, X_test, s_train, y_train, y_test = make_pu_split(X, y, label_frequency=0.3, random_state=0)
scaler = StandardScaler().fit(X_train)
X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
prior = y_train.mean()

# %%
# Fit
# ---
# The baseline is scikit-learn's MLP with the same hidden layers, trained with the unlabeled
# samples as negatives. WConPU is trained for 300 epochs instead of the experiments' 800,
# to keep the example quick, once with the default weight of the alignment loss, 0.1, and
# once with a weight of 1.

models = {
    "naive MLP": NaivePU(
        MLPClassifier(hidden_layer_sizes=(256, 256), max_iter=500, random_state=0)
    ),
    "WConPU": WConPU(prior=prior, n_epochs=300, random_state=0),
    "WConPU (alignment 1)": WConPU(prior=prior, n_epochs=300, alignment_weight=1.0, random_state=0),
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
        f"{name:<20}  ROC AUC {roc_auc_score(y_test, scores):.3f}"
        f"  F1 {f1_score(y_test, y_pred):.3f}"
        f"  F1 at prior {f1_at_prior(y_test, scores, prior):.3f}"
        f"  labeled positive {y_pred.mean():.2f} (truly {y_test.mean():.2f})"
    )

# %%
# With the default weight, the alignment holds the predictions only loosely: here
# ``predict`` labels far more samples positive than there are, and on other data it can
# label far too few. A weight of 1 keeps the share close to the true one, and ranks better
# here too. When the prior is known, the top :math:`\pi` fraction of the scores (the F1 at
# the prior) avoids the question.
#
# Plot
# ----
# Left: the soft pseudo-labels of the unlabeled training samples after training
# (``pseudo_labels_``, the weight of the positive class), by true class. They start at the
# share of positives among the unlabeled samples, ``unlabeled_prior_``. Right: the
# probabilities of the test samples by true class. Both for the weight of 1.

clf = models["WConPU (alignment 1)"]
pseudo_labels = clf.pseudo_labels_
hidden = y_train[s_train == 0] == 1  # the unlabeled positives
scores = clf.predict_proba(X_test)[:, 1]
fig, (ax_labels, ax_scores) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
bins = np.linspace(0, 1, 31)
ax_labels.hist(pseudo_labels[~hidden], bins=bins, alpha=0.6, color="tab:blue", label="negative")
ax_labels.hist(pseudo_labels[hidden], bins=bins, alpha=0.6, color="tab:orange", label="positive")
ax_labels.axvline(clf.unlabeled_prior_, color="k", linestyle=":", label="initial pseudo-label")
ax_labels.set_xlabel("Pseudo-label (weight of the positive class)")
ax_labels.set_ylabel("Unlabeled training samples")
ax_labels.set_title("Pseudo-labels by true class")
ax_labels.legend(loc="upper center")

ax_scores.hist(scores[y_test == 0], bins=bins, alpha=0.6, color="tab:blue", label="negative")
ax_scores.hist(scores[y_test == 1], bins=bins, alpha=0.6, color="tab:orange", label="positive")
ax_scores.axvline(0.5, color="k", linestyle="--", label="threshold of predict")
ax_scores.set_xlabel("WConPU probability")
ax_scores.set_ylabel("Test samples")
ax_scores.set_title("Probabilities by true class")
ax_scores.legend(loc="upper center")
plt.show()

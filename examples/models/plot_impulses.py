"""
ImPULSeS: contrastive pretraining, then a PU classifier
=======================================================

:class:`~pypu.models.ImPULSeS` (Dorigatti et al.) learns in two steps:

1. A small neural network, the encoder, is pretrained without labels by contrastive
   learning: two randomly corrupted copies of a sample should get similar embeddings, and
   different samples different ones.
2. The encoder is frozen, and a linear classifier is trained on its embeddings with the
   imbalanced nnPU risk, which weighs the positives as if they were half of the data.

It needs the class prior. PyPU ports the PyPU author's adaptation of the method to tabular
data, with the settings of its experiments: 500 epochs of pretraining, then 100 of the
classifier. It needs PyTorch: ``pip install "pypu-learn[torch]"``.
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
from pypu.models import ImPULSeS, NaivePU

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
# The baseline is scikit-learn's MLP with the encoder's two hidden layers of 256 units,
# trained with the unlabeled samples as negatives.

models = {
    "naive MLP": NaivePU(
        MLPClassifier(hidden_layer_sizes=(256, 256), max_iter=500, random_state=0)
    ),
    "ImPULSeS": ImPULSeS(prior=prior, random_state=0),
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
        f"{name:<9}  ROC AUC {roc_auc_score(y_test, scores):.3f}"
        f"  F1 {f1_score(y_test, y_pred):.3f}"
        f"  F1 at prior {f1_at_prior(y_test, scores, prior):.3f}"
        f"  labeled positive {y_pred.mean():.2f} (truly {y_test.mean():.2f})"
    )

# %%
# The naive MLP labels almost nothing positive. ImPULSeS ranks the samples better, but its
# classifier was trained as if half of the samples were positive (``oversampled_prior``),
# so its probabilities overstate the positives and ``predict`` labels too many. When the
# prior is known, take the top :math:`\pi` fraction of the scores instead: the F1 at the
# prior.
#
# The risk needs the share of positives among the unlabeled samples, which the model
# derives from the prior and keeps as ``unlabeled_prior_``:

clf = models["ImPULSeS"]
print(f"Prior {prior:.3f}, among the unlabeled samples {clf.unlabeled_prior_:.3f}")

# %%
# How much does the pretraining matter? The same model, pretrained for fewer epochs. Here
# longer pretraining ranks better, though not at every step:

pretraining = [1, 10, 50, 100, 500]
auc = []
for n_epochs in pretraining:
    model = ImPULSeS(prior=prior, n_pretrain_epochs=n_epochs, random_state=0)
    model.fit(X_train, s_train)
    auc.append(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
    print(f"{n_epochs:>3} epochs of pretraining: ROC AUC {auc[-1]:.3f}")

# %%
# Plot
# ----
# Left: ImPULSeS's probabilities for the test samples, by true class, with the threshold of
# ``predict`` and the one that labels the top :math:`\pi` fraction positive. Right: the test
# ROC AUC against the length of the pretraining.

scores = clf.predict_proba(X_test)[:, 1]
fig, (ax_scores, ax_pretraining) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
bins = np.linspace(0, 1, 31)
ax_scores.hist(scores[y_test == 0], bins=bins, alpha=0.6, color="tab:blue", label="negative")
ax_scores.hist(scores[y_test == 1], bins=bins, alpha=0.6, color="tab:orange", label="positive")
ax_scores.axvline(clf.threshold_, color="k", linestyle="--", label="threshold of predict")
ax_scores.axvline(np.quantile(scores, 1 - prior), color="k", label="top prior fraction")
ax_scores.set_xlabel("ImPULSeS probability")
ax_scores.set_ylabel("Test samples")
ax_scores.set_title("Probabilities by true class")
ax_scores.legend(loc="upper center")

ax_pretraining.plot(pretraining, auc, "o-")
ax_pretraining.set_xscale("log")
ax_pretraining.set_xlabel("Epochs of pretraining")
ax_pretraining.set_ylabel("Test ROC AUC")
ax_pretraining.set_title("Ranking against the length of the pretraining")
plt.show()

# Implementation notes

PyPU's models come from two sources:

- **Ported from the code of published experiments.** The defaults are the settings of
  those experiments, and the test suite checks the port against outputs saved from the
  original code; for most models it reproduces them exactly. Where that code differs from
  the paper it implements, PyPU follows the code, so that the experiments' results can be
  reproduced, and documents the difference.
- **Implemented from the papers**, where there was no code to port, or none with a
  compatible license.

This page lists, model by model, what this means in practice. The docstrings give the
details.

## Ported models

### IFPU

- The defaults are those of the iFPU experiments: 10 trees, learning rate 0.1, focal
  `gamma=3`. (The experiments' scripts asked for 100 trees, but also passed a parameter
  that LightGBM read as 10 boosting rounds, so their results come from 10 trees.)
- Unlabeled samples count as positives with probability `prior` and as negatives
  otherwise. A clipping step left commented out in the original code is not ported: it
  would have removed the negative-class term of every unlabeled sample.
- With the experiments' labels and splits, it reproduces their saved test scores exactly.
- The scores rank well but are not calibrated probabilities.

### IFPNU

- Both steps are ported as run, with the experiments' defaults: 100 trees, `gamma=3`,
  `eta=0.5`.
- The original objective applies a non-negative correction that never triggers, so the
  second step is a weighted focal loss over the labeled positives, the reliable negatives
  and the remaining unlabeled samples.
- The experiments used three anomaly detectors, without seeding them: PyOD's deep
  isolation forest (DIF), the extended isolation forest (EIF) and OptIForest.
  `detector="DIF"`, `"EIF"` and `"OIF"` give them with the experiments' settings (see
  [Anomaly detectors](#anomaly-detectors)), but their saved scores cannot be regenerated.
  The default is scikit-learn's {class}`~sklearn.ensemble.IsolationForest`, and any PyOD
  detector or scikit-learn outlier detector can be given instead. With the same seeded
  detector, it gives the same labels and scores as the original code.
- Every detector, named or given, keeps the $\lfloor \pi n \rfloor$ most anomalous samples
  as candidate positives, as the experiments did with DIF, EIF and OptIForest. The
  experiments' script also had LOF and isolation forest options that kept the samples
  scoring above the mean, or above the mean plus three standard deviations, with no saved
  results; those cut-offs are not ported, and `"LOF"` and `"IF"` use the same rule as the
  others.
- It assumes the positives look anomalous. When they do not, the detector misses them and
  hidden positives become reliable negatives. `eta` sets how much the reliable negatives
  weigh against the remaining unlabeled samples.

### PUBagging

- It builds the same bags as the earlier `BaggingPuClassifier`, from the same seeds.
- The defaults are 100 bags, each as large as the labeled set, as in the experiments that
  used it, with decision trees as the base classifier, as in the original class.
- `oob_proba_` uses the bags the model was trained on; the original redrew them.

### PUHellingerTree and PUHellingerForest

- A NumPy rewrite of the original Cython code, which builds only on old versions of
  Python and scikit-learn. On the reference data the trees are identical, node for node.
- `predict_proba` is the fraction of labeled samples in each leaf, as the experiments
  used: it ranks samples but estimates $P(s = 1 \mid x)$, so its values stay low.
  `predict_pu_proba` gives the original code's corrected probability.
- A tree grown to full depth overfits; limit `max_depth`. The forest's `max_samples`
  defaults to the number of unlabeled samples, the experiments' setting.

### UPUBoost, NNPUBoost and ImbalancedNNPUBoost

- They port the XGBoost objectives of the experiments, with their settings: 100 rounds,
  learning rate 0.3, depth 6, no L2 regularization.
- The unbiased PU risk of `UPUBoost` is unbounded below: flexible models push the scores
  of labeled samples to large values and overfit.
- The nnPU and imbalanced nnPU objectives of the experiments apply the non-negative
  correction sample by sample. Since the corrected term is always negative for labeled
  samples, it is always removed, and the objectives become weighted cross-entropies. They
  are not the published nnPU (Kiryo et al.) or imbalanced nnPU (Su et al.), which clip the
  total negative risk.
- In the original environment the trees are identical to the original's. Other XGBoost
  versions and processors change the scores slightly; the ranking barely moves.

### SAREM

- It ports SAR-PU's EM and matches the original to about $10^{-8}$.
- With `refit=True`, the default as in the original, the classifier is retrained with
  propensity weights after EM. That objective is not convex, and in the examples the
  refitted classifier still ranks well, but its probabilities are too flat and `predict`
  labels too few positives. Try `refit=False`, or threshold at the prior, when the labels
  matter.
- `propensity_features` and `predict_propensity` are new. Restrict the propensity to the
  features that drive labeling: with all features, the propensity is much harder to
  recover.
- EM's estimate of a constant propensity is too high when the classes overlap; to estimate
  the label frequency, prefer {mod}`pypu.prior`.

### LBE

- The defaults are what the original code ran, whatever its wrapper asked for: logistic
  models, 1000 pre-training steps, then 100 EM iterations of 100 Adam steps.
- As in that code, the model of the labeling bias is fitted as a classifier of labeled
  versus unlabeled samples, $P(s = 1 \mid x)$, rather than as the propensity, and the
  E-step overestimates the chance that an unlabeled sample is positive.
- Under the same PyTorch it gives the original's weights to the last bit. Standardize the
  features: the models are linear and trained with a fixed learning rate.

### PUe

- The defaults are the experiments' settings, including only 20 Adam steps per model at
  learning rate 0.001. They barely train it: its scores stay close to those of its random
  initial weights, and its ROC AUC varies widely with `random_state`. For a trained model,
  use `n_steps=2000, learning_rate=0.01`.
- As in the original, the loss sums over the unlabeled samples while the labeled weights
  sum to one, so the unlabeled samples weigh far more than in a risk estimate. A trained
  model may then predict hardly any positives: threshold at the prior.
- Without `prior`, it estimates the prior with KM1 ({class}`~pypu.prior.KMPrior`), which
  needs cvxopt.
- With the experiments' labels, splits and seeds, it regenerates their saved test scores.

### ALMPU

- It ports the code of the tabular benchmark, with its settings: a small MLP, 20 epochs of
  the constrained phase, then 30 towards the pseudo-labels.
- Under the same PyTorch it trains the same network to the last bit. Training with SGD
  amplifies rounding differences, so other PyTorch versions and platforms can give
  noticeably different networks.
- The pseudo-labels can go wrong. In 159 of the benchmark's 840 runs, mostly on its
  smallest datasets, most unlabeled samples were pseudo-labeled positive and the test
  ROC AUC fell below 0.5. Check `pollution_`, the share of unlabeled samples
  pseudo-labeled positive, against the share you expect.

### RankPruning

- It is the rankpruning package's PU learning mode, with the package's defaults (three
  folds), and gives the original's results to the last bit. A given `prior` sets the share
  of positives left unlabeled, which the package otherwise estimates.

### PUExtraTrees

- It ports the authors' tree code as PU-Bench runs it: the labeled samples are the positive
  set, the unlabeled samples the unlabeled set, and the risk uses the share of positives
  among the unlabeled samples (`unlabeled_prior_`), derived from `prior`, or `prior`
  itself with `scenario="case_control"`. The defaults are those of the authors' code: 100
  trees, the nnPU risk, the quadratic loss, unlimited depth.
- From the same seed, every tree is the original's, node for node. Each tree has its own
  seed, so the results do not depend on `n_jobs`; the original drew every tree from
  NumPy's global generator. The port is several times faster.
- `predict_proba` is the mean of the leaves' estimates of the share of positives, clipped
  to $[0, 1]$, as PU-Bench computes it, except in leaves without unlabeled samples, which
  count as 1 (PU-Bench: 0.5). `predict` thresholds it at 0.5, where the original took a
  majority vote of the trees; the two can differ near the decision boundary.
- Prefer the default nnPU risk. The uPU risk can go below zero, so its trees split until
  each leaf holds only labeled or only unlabeled samples: they learn the labeled samples,
  not the positives.
- As in the original, `min_samples_leaf` stops splitting nodes with that many samples or
  fewer, but a split can leave fewer in a child, and `max_features="sqrt"` rounds up.
  `feature_importances_` is the original's risk reduction, not normalized; with the uPU
  risk it can be infinite. The original's supervised (PN) mode is not ported.

### ImPULSeS, PSPU and WConPU

- They port the PyPU author's adaptations of the three methods to tabular data, written for
  the iFPNU experiments. The authors of PSPU and WConPU released no code, so those two were
  implemented from the papers; ImPULSeS's losses come from its authors' code. From the same
  seed, training gives the networks of the experiments' code, to the last bit. The
  defaults are the experiments' settings, and every model needs the class prior.
- The three share what changed for tabular data:

  | In the papers | In PyPU |
  | --- | --- |
  | Convolutional networks (ImPULSeS: a ResNet-50) | One MLP encoder: Linear($d$, 256), BatchNorm, ReLU, Linear(256, 256), BatchNorm, ReLU; ImPULSeS and WConPU add a projection head to 128 dimensions |
  | Augmented images | SCARF corruption: a share of each sample's features is replaced by those of random training samples, 0.2 of them in a weak view and 0.6 in a strong one |
  | Batches and queues sized for image datasets | At most the number of training samples |

  Standardize the features: the corruption mixes values of different samples, and the
  encoder's first layer is linear.
- **ImPULSeS** pretrains for 500 epochs, as in the paper (its authors' code: 100), since
  tabular datasets give far fewer steps per epoch, and shuffles the classifier's batches
  (that code: a fixed order). Its classifier's risk takes the share of positives among the
  unlabeled samples (`unlabeled_prior_`), derived from `prior` as in
  {class}`~pypu.models.PUExtraTrees`. Its probabilities are those of a classifier trained
  as if half of the samples were positive (`oversampled_prior`), so `predict` labels too
  many samples positive: threshold at the prior.
- **PSPU** fills in what the paper leaves open: 20 epochs of nnPU before the first
  pseudo-labels, then 100 epochs; Adam (learning rate 0.001, weight decay 0.0005, batches of
  128); pseudo-labels for half of the positives the prior expects among the unlabeled
  samples; mixup with Beta(0.75, 0.75), each pseudo-positive paired with a random
  pseudo-negative; the pseudo-supervised loss in FixMatch's form, with a confidence
  threshold of 0.95; a consistency loss between the softmax of the encoder's outputs on two
  views; and the knowledge transfer after each epoch with a decay of 0.9, which also blends
  the BatchNorm statistics. Each batch holds unlabeled samples and the labeled positives, or
  a random subset of them when there are more than a batch: with few labeled positives, a
  uniform batch would usually hold none. Its nnPU risk takes the prior of the population,
  as the experiments did, although the share of positives among the unlabeled samples is
  lower when the labeled positives were taken out of them. It predicts with
  $g_\text{PU}$, as the experiments reported; $g_\text{PS}$ is not kept.
- **WConPU** keeps the paper's settings (800 epochs; SGD with momentum 0.9 and learning
  rate 0.01, annealed along a cosine; a queue of 8192; $\alpha = 0.9$, $\lambda = 0.999$,
  $\rho = 0.07$), but fixes the weights of its contrastive and alignment losses at 0.1,
  where the paper tunes them on labeled validation data, which PU data lack. Where the
  paper is silent: the prototypes start as the mean embeddings of the unlabeled and the
  labeled samples under the initial network; a sample's own key is always among its
  positives, and a hard negative never; the hard negatives weigh
  $1 / \max(\text{dissimilarity}, 0.001)$; the first quartile is the order statistic at
  $\lfloor 0.25 (m - 1) \rfloor$; the self-adaptive thresholds use $\lambda$ too; and SGD
  has a weight decay of 0.0001. The soft labels of the unlabeled samples and the alignment
  of their predictions use the share of positives among them (`unlabeled_prior_`).
- With WConPU's default alignment weight, the share of samples that `predict` labels
  positive can end far from the true one, in either direction; a weight of 1 kept it close
  on the data tried (see its docstring and example).

## Models implemented from the papers

- **ElkanNoto** estimates the label frequency on out-of-fold scores. Its weighted form
  trains a classifier on weighted copies of the unlabeled samples, as in the paper; an
  earlier implementation named after it scaled the scores instead.
- **RebalancedPU** uses the weights of Bekker and Davis's survey.
- **PropensityWeightedPU** gives labeled samples a negative weight as negatives, which
  makes the objective non-convex: results depend on the solver and its tolerance, and the
  probabilities can come out flat. A regularized linear model is the safe choice; rank, or
  threshold at the prior.
- **BiasedSVM** chooses the positive class weight from `(0.7, 0.75, ..., 0.95)` by Lee and
  Liu's criterion.
- **SpyPU**'s optional EM refinement (`n_em_iter`) follows S-EM; S-EM's model selection is
  not included.
- **PEBL** takes its reliable negatives from spies by default (Spy-SVM). The original 1-DNF
  (`negatives="1dnf"`) suits binary or count features, such as word counts; on ordinary
  continuous features it finds no reliable negatives.

## Data, metrics and class-prior estimation

- {func}`~pypu.datasets.label_sar_knn`: the original experiments averaged the distance to
  the first negatives in row order rather than the nearest ones. PyPU uses the nearest;
  `legacy=True` reproduces the original labels, and `label_scar(..., legacy=True)` the
  original SCAR labels.
- {func}`~pypu.datasets.label_sar_lbe` and {func}`~pypu.datasets.label_sar_pusb` follow
  PU-Bench's code: a logistic regression fitted and evaluated on all the samples, PU-Bench's
  draw probabilities for LBE-A and LBE-B, and the accept-reject rule of the nnPUSB code for
  PUSB. PU-Bench labels `floor(c * n_positive)` positives and draws from NumPy's newer
  `Generator`; PyPU labels `round(c * n_positive)`, as its other mechanisms do, and draws
  from a `RandomState`, so the labels differ from PU-Bench's for the same seed. PUSB's draws
  are those of the nnPUSB code, which used NumPy's global `RandomState`.
- {func}`~pypu.metrics.pu_accuracy_score` follows the definition and proof of the proxy
  accuracy in Wang et al.'s paper, not their code. For single-training-set data, the code
  released with the paper, and PU-Bench, add to $2 \pi r$ the share of samples whose prediction agrees with
  their PU label instead of the share predicted negative. That version is not the accuracy
  plus a constant: it also rewards recall, and it can rank two classifiers against their
  accuracy. For case-control data the two agree.
- {class}`~pypu.prior.BBEPrior` and {class}`~pypu.prior.ElkanNotoPrior` are implemented
  from the papers. {class}`~pypu.prior.KMPrior` is the authors' code, unchanged; its solver,
  CVXOPT, is licensed under the GPL-3.0 and is an optional extra. Its estimates are
  multiples of its bisection's resolution, so nearby datasets often get exactly the same
  estimate.

## Anomaly detectors

The detectors that {class}`~pypu.models.IFPNU`'s experiments used, and that no maintained
package provides, are ported in {mod}`pypu.anomaly`. Their defaults are the experiments'
settings.

- {class}`~pypu.anomaly.ExtendedIsolationForest` ports the C++ algorithm of the authors'
  `eif` package (version 2.0.2), which no longer installs on current Python versions. It
  draws its random numbers as the package's pure-Python version does, and gives that
  version's scores exactly from the same NumPy seed. The C++ version, which the
  experiments ran, draws them differently: its scores and PyPU's agree as closely as those
  of two runs of the C++ version.
- {class}`~pypu.anomaly.OptIForest` ports the authors' code, as the experiments used it,
  and gives its scores exactly from the same NumPy seed. Without a seed, both draw from
  NumPy's global generator. It scores many samples at once, several times faster than the
  original.
- `detector="DIF"` is PyOD's deep isolation forest, which needs PyOD 3.5.1 or newer:
  earlier versions stored training scores that differ from those of its
  `decision_function`, which the experiments used.

## Reproducibility

- Models that take a `random_state` give the same results for the same value, on the same
  versions of their dependencies.
- The PyTorch models run on one thread, so their results do not depend on the number of
  cores, and compute their predictions in float64. {class}`~pypu.models.IFPNU` fits a
  PyTorch detector, such as DIF, on one thread too.
- [Installation](../install.md#platform-notes) explains how PyPU keeps PyTorch and
  LightGBM working together on macOS.

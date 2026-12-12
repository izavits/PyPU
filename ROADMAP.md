# Roadmap

PyPU gathers PU learning methods that currently live in separate research repositories and
exposes them through one scikit-learn style interface (`pypu.base.BasePUClassifier`). This
file tracks what is planned, where the code comes from, and what to watch for when porting.

## Milestones

| Version | Contents |
| --- | --- |
| 0.0.x | Scaffold: packaging, base class, `NaivePU`, CI, release workflow, project documents. Trial release to TestPyPI. |
| 0.1.0 (released 2026-11-06) | `pypu.datasets` (PU data from labeled datasets), `pypu.metrics`, class-prior estimation (Elkan–Noto, BBE), `IFPU`, `IFPNU`, `SAREM`, `ElkanNoto`, `PUBagging`. |
| 0.2.0 (released 2026-11-07) | `PUHellingerTree` and `PUHellingerForest`, rewritten in NumPy. |
| 0.3.0 (released 2026-11-07) | Optional XGBoost extra: `UPUBoost`, `NNPUBoost`, `ImbalancedNNPUBoost`, the boosting PU risks of the Hellinger trees experiments. |
| 0.4.0 (released 2026-11-07) | Optional PyTorch extra: `LBE`, `PUe`, `ALMPU`; the KM prior estimator (`KMPrior`, optional cvxopt extra). uPU and nnPU are covered by the boosting models of 0.3.0, so no network versions are planned. |
| 0.5.0 (released 2026-11-08) | Classic methods of Bekker and Davis's survey, after the notebooks of github.com/hkiyomaru/pu-learning (MIT): `RebalancedPU` (Elkan's rebalancing), `PropensityWeightedPU` (risk minimization with a known propensity), `BiasedSVM`, `SpyPU` (spy two-step, optional S-EM refinement), `PEBL` (iterative SVM after spy or 1-DNF negatives). |
| 0.6.0 (released 2026-11-08) | `RankPruning`, from the PU Hellinger trees code (the rankpruning package, MIT). |
| 0.6.1 (released 2026-11-08) | `examples/`: getting-started examples, one example per model, and a comparison of all the models on one dataset. |
| 0.6.2 (released 2026-11-09) | The documentation site, [pypu.readthedocs.io](https://pypu.readthedocs.io): a user guide, the examples gallery and the API reference, built by Read the Docs. |
| 0.7.0 (released 2026-11-20) | `IFPNU`'s first-step detector by name (`"IF"`, `"EIF"`, `"OIF"`, `"LOF"`, `"DIF"`); `pypu.anomaly` with `ExtendedIsolationForest` (eif) and `OptIForest`, ported from the detectors of the iFPNU experiments; optional PyOD extra (porting note 14). |
| 0.8.0 (released 2026-11-24) | The SAR labeling mechanisms of PU-Bench: `label_sar_lbe` (LBE-A, LBE-B) and `label_sar_pusb` (PUSB), also in `make_pu_split`; `pu_accuracy_score`, the proxy accuracy of Wang et al. minus the prior, for single-training-set and case-control data (porting note 15). |
| 0.9.0 (released 2026-11-27) | `PUExtraTrees`, PU Extra Trees (Wilton et al., NeurIPS 2022), from the authors' code as PU-Bench runs it (porting note 16). |
| 0.10.0 (released 2026-12-12) | `ImPULSeS`, `PSPU` and `WConPU`, self-supervised PU models (optional PyTorch extra), from the author's adaptations to tabular data for the iFPNU experiments (porting note 17). |
| Later | Loaders for the benchmark datasets, a benchmark table comparing all methods on many datasets. |

## Methods and their sources

Paths are relative to `~/workspace`. The SAREM, LBE, PUe and `pu_data` files in `pu_learning/`
are identical to the copies in `pu_monorepo/iFPNU/`, so the monorepo is the single source.

| Model | Source | Dependencies |
| --- | --- | --- |
| `IFPU` | `pu_monorepo/iFPNU/pu/fpu_xgb.py` (`PUFLLossNonNegative`), configured in `main.py` | lightgbm |
| `IFPNU` | `pu_monorepo/iFPNU/main_2step_ad.py` (reliable negatives) and `pu/fpu_xgb.py` (`pnu_focal_loss`) | lightgbm, an anomaly detector (scikit-learn's by default; `pypu.anomaly`; PyOD optional, extra `pyod`) |
| `ExtendedIsolationForest` | eif 2.0.2 (github.com/sahandha/eif; its `eif` C++ module and `eif_old.py` are in `pu_monorepo/iFPNU/venv`) | numpy |
| `OptIForest` | `pu_monorepo/iFPNU/models/optiforest/` (github.com/xiagll/OptIForest, `detectors/`) | numpy, scipy |
| `ALMPU` | `pu_monorepo/ALM-PU/tabular.py` | torch, jenkspy |
| `PUHellingerTree`, `PUHellingerForest` | `pu_monorepo/PU_Hellinger_Trees/pu_tree_simplified/` | none after the rewrite |
| `UPUBoost`, `NNPUBoost`, `ImbalancedNNPUBoost` | `pu_monorepo/PU_Hellinger_Trees/ecsmodels/methodologies/cs_boost.py` (`CSBoost`, objectives `puwce`, `nnpu`, `imbnnpu`), configured in `uPU_clean.py`, `nnPU_clean.py`, `imbalancedNNPU_clean.py` | xgboost (optional extra) |
| `SAREM` | `pu_monorepo/iFPNU/models/SAREM.py`, `models/helper_files/sarpu/` | scikit-learn |
| `LBE` | `pu_monorepo/iFPNU/models/LBE.py`, `models/helper_files/lbe/` | torch |
| `PUe` | `pu_monorepo/iFPNU/models/PUe.py`, `models/helper_files/km.py` | torch, cvxopt |
| `ElkanNoto`, `PUBagging`, `RankPruning` | `pu_monorepo/PU_Hellinger_Trees/pos_noisyneg/` | scikit-learn |
| `PUExtraTrees` | PU-Bench's `train/puet/` (github.com/XiXiphus/PU-Bench, MIT), the authors' github.com/jonathanwilton/PUExtraTrees (MIT, commit 5cb15d7) with leaf probabilities added | numpy, scikit-learn |
| `ImPULSeS`, `PSPU`, `WConPU` | `pu_learning/models/tabular_ssl.py`, `models/ImPULSeS.py`, `models/PSPU.py`, `models/WConPU.py`, run by `baseline_runner.py` and `main_ImPULSeS.py`, `main_PSPU.py`, `main_WConPU.py`, specified in `revision/method_specs.md`; ImPULSeS's losses from github.com/JSchweisthal/ImPULSeS (MIT, commit 6ff036e) | torch |
| `RebalancedPU`, `PropensityWeightedPU`, `BiasedSVM`, `SpyPU`, `PEBL` | The papers, checked against the notebooks of github.com/hkiyomaru/pu-learning (MIT); `SpyPU` replaces the planned `SpyEM` of `pos_noisyneg/spyEM.py` (which needed pomegranate and imbalanced-learn) | scikit-learn |
| Focal nnPU losses (not planned: network nnPU dropped) | `pu_monorepo/iFPNU/pu/losses.py` | torch |

## Data utilities (`pypu.datasets`, 0.1.0): done

Ported:

- Uniform (SCAR) selection of the labeled positives: `label_scar`.
- KNN-biased (SAR) selection with real nearest neighbours and a `bias="near" | "far"`
  option: `label_sar_knn`. `bias="near"` is the mechanism of the old code (positives drawn
  for hiding with probability proportional to their distance from the negatives).
- `legacy=True` on both reproduces `create_pu_data` exactly, KNN shortcut included (see
  porting note 1); the tests compare against a copy of the old function. The old `ratio` was
  the fraction of positives *hidden*, so `ratio=r` corresponds to `label_frequency=1 - r`.
- Parameterisation by pollution (share of positives among the unlabeled), from
  `make_noisy_negatives`: `label_frequency_from_pollution`.

New:

- `label_sar_propensity`: labeling probability is a logistic function of selected features,
  so the true propensity is known (returned with `return_propensity=True`).
- `label_sar_cluster`: labeled positives come only from some k-means clusters of the
  positives.
- `label_sar_confidence`: easy (or hard) positives, by out-of-fold classifier confidence, are
  more likely to be labeled.
- `make_case_control`: every positive kept, negatives subsampled so the unlabeled set has the
  class prior of the data.
- `label_sar_lbe` and `label_sar_pusb` (0.8.0): the SAR mechanisms of PU-Bench, LBE-A,
  LBE-B and PUSB, from an in-sample classifier posterior (porting note 15).
- `make_pu_split`: stratified train/test split with PU labels on the training part only.
- `pu_summary`: true prior, label frequency and pollution of the unlabeled set.

## Metrics (`pypu.metrics`, 0.1.0): done

Ported from `pu/evaluation.py` and `train_and_validation.py`, and checked against copies of
the old functions: R-precision and precision/recall at k (ties at the cut-off now count in
proportion; the old code broke them by `argsort` order), F1 at the prior threshold
(`average="binary"`, `"macro"` or `None` give `f1_pos`, `f1_macro` and `[f1_neg, f1_pos]`),
and the best F1 over thresholds.

New: Lee and Liu's criterion, and estimates of recall, precision, F1 and ROC AUC from PU
labels and the class prior (Jain, White and Radivojac, AAAI 2017), usable as scikit-learn
scorers for model selection without true labels. In 0.8.0: `pu_accuracy_score`, the
proxy accuracy of Wang et al. (ICLR 2026) minus the prior, for single-training-set and
case-control data (porting note 15).

## Class-prior estimation (`pypu.prior`, 0.1.0): done

Implemented from the papers (no code to port): `ElkanNotoPrior` (Elkan and Noto, KDD 2008;
`e1`, `e2`, `e3`) and `BBEPrior` (Best Bin Estimation; Garg et al., NeurIPS 2021). Both use
out-of-fold scores of a classifier separating labeled from unlabeled samples. On synthetic
data BBE stays close to the true prior as the classes overlap, while Elkan-Noto's `e1`/`e2`
overestimate it, as expected. `KMPrior` (KM1 and KM2; Ramaswamy, Scott and Tewari, ICML
2016) came with `PUe` in 0.4.0, using the authors' code (porting note 10). Possibly later:
TIcE.

## Classic baselines (`ElkanNoto`, `PUBagging`, 0.1.0): done

Neither was used by the current experiment scripts; the older `expsetup.py` of the Hellinger
trees ran both with linear SVMs.

- `ElkanNoto` is implemented from the paper, not ported. The copy in `pos_noisyneg/` (from
  pulearn) estimated `c` on a single hold-out split drawn from the global NumPy RNG; PyPU uses
  out-of-fold scores, as `ElkanNotoPrior` does, or `c = P(s=1) / prior` when `prior` is
  given. Its `WeightedElkanotoPuClassifier` was not the paper's weighted method: it scaled
  `g(x)` by an estimate of `P(y=1)` computed on the samples being predicted, so a sample's
  score depended on the rest of the batch, and the ranking was that of `g(x)`. PyPU's
  `weighted=True` trains a classifier on weighted copies of the unlabeled samples.
- `PUBagging` reproduces the bags of `BaggingPuClassifier` (same seeds, the same order of
  random draws, sample weights when the classifier accepts them). Against outputs of the
  original under scikit-learn 1.0 (`tests/models/data/bagging_reference.npz`), the
  experiments' setting (linear SVMs, balanced bags), shallow trees and k-NN match exactly.
  Fully grown trees and logistic regression differ slightly because scikit-learn changed
  those models since, not the bags. The original's out-of-bag estimates redrew the bags
  without first setting the classifier's `random_state`, so for classifiers that have one
  they came from other bags than the training ones; PyPU's `oob_proba_` uses the actual bags.
- Defaults: `n_estimators=100` and bags as large as the labeled set (the experiments'
  setting) instead of the original 10 bags of all unlabeled samples; decision trees as the
  base classifier, as in the original.

## Porting notes

1. **SAR-KNN selection (resolved).** `pu_data.py` (lines 44-45) averages the distance to the
   first `n_neighbors` columns of an unsorted distance matrix, i.e. to the first k negatives
   in row order rather than the k nearest. It also builds the full n×n distance matrix. The
   copy in `pos_noisyneg/utils.py` sorts the distances first and is correct. PyPU uses real
   nearest neighbours; `legacy=True` reproduces the old labels.
2. **iFPU (resolved).** `IFPU` ports `PUFLLossNonNegative` as run in the experiments.
   - The commented-out clip (`fpu_xgb.py` lines 48-49) acts on `(1 - pi) * grad_n`, which is
     never positive, so enabling it would zero the negative-class term of every unlabeled
     sample. It is not an nnPU correction and is not ported. Unlabeled samples get
     `pi * l+ + (1 - pi) * l-`: soft positives with probability `pi`.
   - `main.py` passes `num_boost_round=10` next to `n_estimators=100`; LightGBM treats it as
     an alias and builds 10 trees. The saved results therefore use 10 trees, and so does
     `IFPU` by default.
   - PyPU (`label_scar`/`label_sar_knn` with `legacy=True` and `random_state=123`, the split
     of `CSVDataset.get_splits`, then `IFPU`) reproduces every saved `scores_*.npz` in
     `iFPNU/output/*_iFPU_lgb` exactly. `tests/models/data/ifpu_reference.npz` holds outputs
     of the original code on synthetic data for the test suite.
   - The iFPU paper (Zavitsanos and Paliouras, Data Mining and Knowledge Discovery 40:101,
     2026, https://doi.org/10.1007/s10618-026-01264-1) is cited in `IFPU`'s docstring and
     the README.
   - TODO: add the iFPNU paper's reference to the docstrings and the README once available.
3. **Hellinger trees (resolved).** The Cython code is a fork of scikit-learn 1.0.2's tree
   internals: it imports `numpy.math` (removed in NumPy 2) and private scikit-learn modules,
   and only builds under Python 3.8. `PUHellingerTree` and `PUHellingerForest` rewrite it in
   NumPy.
   - The criterion estimates the positives of a child as `min(n, L / c)`, with `L` its
     (weighted) labeled count and `c = P(s = 1) / prior` computed once on all training
     samples, and scores a split by the squared Hellinger distance between those estimated
     positives and negatives over the two children. Nodes without labeled samples become
     leaves; nodes of labeled samples only keep splitting (every split scores 1).
   - Many splits tie under this criterion, and the first one found wins, so the rewrite
     replicates scikit-learn's best splitter exactly: the `our_rand_r` xorshift draws of
     features, the bookkeeping of constant features across nodes, the float32
     `FEATURE_THRESHOLD`, float64 midpoint thresholds, and the depth-first order of nodes.
     Against outputs of the original under Python 3.8 (`tests/models/data/hellinger_reference.npz`:
     six trees and two forests, including constant, duplicated and discrete features) the
     trees are identical, node for node, and so are the predictions.
   - `predict_proba` is the fraction of labeled samples in the leaf, as the experiments used;
     `predict_pu_proba` is the original's corrected probability. The forest's `max_samples`
     defaults to the number of unlabeled samples, the experiments' setting (the original
     class defaulted to the number of samples).
   - A forest of 100 trees on 5000 samples fits in about 2 s, so no compiled version is
     needed for now.
   - The saved results (`output/results_*.csv`) cannot be regenerated: `expsetup_clean.py`
     shuffles each dataset with an unseeded `np.random.shuffle`, and saves metrics only. Its
     threshold-tuning tree is fitted with `p_y = mean(noisy_y)`, which makes `1 / c = 1`, so
     that tree has no PU correction; the final tree and the forest get the true prior.
4. **Licensing.** Upstream code under MIT/BSD (PU_Hellinger_Trees, SAR-PU, pulearn,
   rankpruning) can be ported with attribution in `THIRD_PARTY_NOTICES.md`. `IFPNU` defaults
   to scikit-learn's `IsolationForest` and first accepted any PyOD detector instead of
   vendoring OptIForest; OptIForest was ported later (note 14). For 0.4.0 the author decided (2026-11-07) to port the implementations in the
   local repositories rather than reimplement the papers. Checked the same day, two of them
   contain other people's code without a license:
   - `iFPNU/models/helper_files/km.py` (used by `PUe`) is the kernel mixture proportion
     estimation code of Ramaswamy, Scott and Tewari, downloaded from C. Scott's website and
     lightly modified. The author decided to port it unchanged, credited in
     `THIRD_PARTY_NOTICES.md`, with its solver CVXOPT (GPL-3.0) as the optional extra
     `pypu-learn[cvxopt]`, not distributed with PyPU (2026-11-07).
   - `ALM-PU/` is a modified clone of the authors' repository (github.com/JiazheWei/ALM-PU),
     which has no license; its EMA model and cosine schedule come from FixMatch-pytorch
     (MIT). The author decided to port its tabular code as run, crediting both in
     `THIRD_PARTY_NOTICES.md`, with FixMatch-pytorch's license text (2026-11-07).
5. **Label conventions.** PyPU uses `s = 1` for labeled positives and `s = 0` for unlabeled.
   ALM-PU uses positive = 0 internally, and iFPNU's PNU step uses -1 for unlabeled; convert
   at the boundary.
6. **iFPNU (resolved).** `IFPNU` ports the two-step method as run for the saved results in
   `iFPNU/output_2step/*_iFPNU_lgb` (DIF, EIF and OptIForest as detectors).
   - First step: the unlabeled samples among the `int(pi * n)` most anomalous training
     samples (labeled positives count towards that number) stay unlabeled; the other
     unlabeled samples become reliable negatives.
   - Second step: `pnu_focal_loss` with LightGBM, 100 rounds. Its non-negative correction
     applies the unlabeled term only while the mean negative-class focal loss over the
     unlabeled samples is positive, which it always is, so the objective is a weighted focal
     loss: positives `pi * l+`, reliable negatives `eta * (1 - pi) * l-`, unlabeled samples
     `(1 - eta) * l-`. With `eta = 0.5` the first step changes little: across the 840 saved
     runs common to the three detectors, the median ROC AUC difference between OptIForest and
     DIF is 0.004.
   - `nnpnu_focal_loss`, a non-negative PNU risk, was only tried (commented out) and is not
     ported; decided with the author on 2026-11-06.
   - The saved runs' detectors were not seeded (DIF uses PyTorch, EIF and OptIForest the
     global NumPy RNG), so their scores cannot be regenerated. With PyOD's `IForest` seeded
     as the detector, the original two steps and `IFPNU` give identical PNU labels and test
     scores (`tests/models/data/ifpnu_reference.npz`), also with the default
     `IsolationForest`. The three detectors themselves are available by name (note 14).
7. **SAREM (resolved).** `SAREM` ports SAR-PU's `pu_learn_sar_em` (MIT, KU Leuven DTAI), the
   function the experiments' `SAREM` wrapper called with all features as propensity
   features. The same sequence of liblinear logistic regressions, clipping, log-likelihood
   and convergence test is kept.
   - Against outputs of the original (`tests/models/data/sarem_reference.npz`), PyPU runs
     the same number of iterations and matches to about 1e-8. The gap comes from the
     original's first sample weights, computed in float32 because NumPy 1 kept float32 PU
     labels times a float64 scalar in float32; with those weights the results agree to
     1e-15. PyPU keeps float64.
   - Rebuilding the 840 saved runs (`iFPNU/output_SAREM`, 84 configurations × 10 splits)
     with PyPU only (legacy labels with `random_state=123`, the experiments' splits): in 75
     configurations the rebuilt scores give exactly the saved ROC AUC; in all of them the
     largest ROC AUC difference is 9e-4 and the largest score difference 2e-3. The original code
     regenerates the saved scores exactly, and a single liblinear fit agrees across
     scikit-learn 1.2 and 1.9 to the last bits (6e-15 in the intercept). On datasets where EM
     converges slowly (Satellite, Piechart, Pizzacutter, Segment), hundreds of iterations
     amplify such differences, and EM can stop at a different iteration.
   - SAR-PU's model without propensity features (`NoFeaturesModel`) divided by the number of
     samples instead of the sum of the weights, so it estimated `P(s = 1)` instead of the
     label frequency. The experiments did not use it; PyPU uses the weighted M-step
     estimate. Even so, EM's estimate of a constant propensity is too high when the classes
     overlap (on synthetic data, 0.89 for a true 0.4), so the docstring points to
     `pypu.prior`.
   - `predict_propensity` and `propensity_features` are new. On synthetic SAR data whose
     propensity depends on one feature, restricting the propensity to it recovers the true
     propensity (correlation 0.99); with all features it does not (0.67).
8. **Boosting PU risks (resolved).** `UPUBoost`, `NNPUBoost` and `ImbalancedNNPUBoost` port
   the `puwce`, `nnpu` and `imbnnpu` objectives of `CSBoost`, with the experiments' XGBoost
   settings (100 rounds, `eta` 0.3, `max_depth` 6, `reg_lambda` 0, `tree_method="exact"`,
   `c = mean(s) / prior`, `oversampling=0.5`).
   - `puwce` is the unbiased PU risk. `nnpu` and `imbnnpu` take the non-negative max per
     sample, of a coefficient that is always negative for labeled samples, so the correction
     always removes their negative term: `nnpu` is labeled `l+ / c` and unlabeled `l-`;
     `imbnnpu` is labeled `rho l+` and unlabeled `(1 - rho) / (1 - prior) l-`. Neither is the
     published nnPU (Kiryo et al.) or imbalanced nnPU (Su et al.), which clip the total
     negative risk. Ported as run, documented in the docstrings; decided with the author on
     2026-11-07.
   - The original ran under NumPy 1, where float32 arrays times float64 scalars stay
     float32, so most of its gradient arithmetic was float32; the port reproduces those
     dtypes. In the original environment (XGBoost 2.1.3, x86), PyPU's objectives give the
     same trees bit for bit. On arm64 the float32 sigmoid differs in the last bit (scores
     within 2e-6); XGBoost 3.4 changes them by up to 3e-3. uPU's risk is unbounded below,
     so its scores reach about 100 and amplify those differences to about 2, with the same
     test ranking (ROC AUC equal to 4 decimals). The tests compare the gradients at fixed
     scores (`tests/models/data/risk_boost_reference.npz`) and the scores within 1e-2.
   - The saved results (`output_nnpu`, `output_upu`, `output_imbnnpu`) cannot be
     regenerated: the scripts shuffle each dataset with an unseeded `np.random.shuffle` and
     save metrics only. They also compute `prior` and `mean(s)` on the whole dataset, test
     part included; PyPU uses the training data.

9. **LBE (resolved).** `LBE` ports the experiments' wrapper (`iFPNU/models/LBE.py`) and
   `lbe_train` (`models/helper_files/lbe/LBE.py`).
   - The wrapper passes `kind='LR'` and `epochs=250`, which `lbe_train` ignores: it always
     uses logistic models, 1000 pre-training steps, and 100 EM iterations of 100 Adam steps,
     all with learning rate 0.01 on the full batch. Those are PyPU's defaults. The helper's
     MLP option is not ported (its zero-initialized propensity network could only learn its
     bias), nor are the gradients `loss` computes by hand and never uses.
   - The expected log-likelihood gives unlabeled samples a `log(1 - eta)` term for `y = 0`
     too, so the "propensity" `eta` is fitted as `P(s = 1 | x)`, a logistic regression of `s`
     on `x` (the logits agree with scikit-learn's to a correlation of 0.9999999), and the
     E-step overestimates `P(y = 1 | x, s = 0)`. Ported as run and documented.
   - Under the same PyTorch, PyPU fits the original's weights to the last bit. Predictions
     are computed from them in float64 with NumPy: in float32, as the original did, the
     rounding of the matrix product depends on how many rows are multiplied at once on some
     platforms, which failed scikit-learn's subset-invariance check on Linux. The
     reference (`tests/models/data/lbe_reference.npz`) comes from PyTorch 2.8, the
     experiments' version; under 2.15 the original itself moves by up to 1.5e-4, so the tests
     compare whole fits within 2e-3, and one E-step and the M-step gradients at fixed weights
     within 1e-5.
   - `main_LBE.py` did not seed PyTorch, so each saved run's initial weights depend on the
     runs before it in the same process; the saved scores are not regenerated here.
   - On macOS, PyTorch's bundled OpenMP runtime and Homebrew's (used by LightGBM and
     XGBoost) crash each other in one process: LightGBM fails if PyTorch was loaded first,
     and PyTorch fails when it runs on several threads. `pypu.models._torch` imports
     LightGBM before PyTorch, and the PyTorch models run on one thread, which also makes
     their results independent of the number of cores.

10. **PUe and KM (resolved).** `PUe` ports the experiments' wrapper (`iFPNU/models/PUe.py`),
    and `KMPrior` the KM code it calls (`models/helper_files/km.py`, by Ramaswamy, Scott and
    Tewari; see note 4).
    - As run: the prior is the KM1 estimate combined with the labeled fraction of `s`
      (computed in float32, as the float32 labels made it); the propensity model and the
      classifier are logistic regressions trained for 20 full-batch Adam steps each, with
      learning rate 0.001, from `nn.Linear`'s initial weights after `seed(i)`. Those are the
      defaults, and `random_state=i` reproduces `seed(i)`.
    - 20 steps at that learning rate barely move the models: the scores stay close to those
      of the random initial weights (on synthetic data the ROC AUC ranges from 0.24 to 0.83
      over seeds; across the saved settings the mean is 0.54). Decided with the author to keep
      these defaults and document them (2026-11-07); `n_steps=2000, learning_rate=0.01` gives
      a trained model.
    - The classifier's loss sums its unlabeled term while the labeled weights sum to one, so
      unlabeled samples weigh `n_u` times more than in a risk estimate, and the negative term
      is not clipped. Ported as run, documented.
    - Against the reference (`tests/models/data/pue_reference.npz`, PyTorch 2.8 and cvxopt
      1.3.3), the KM estimates, the prior and both models' weights agree to the last bit,
      under PyTorch 2.15 too; the test probabilities, computed in float64 as for `LBE`, agree
      to float32 precision.
    - `main_PUe.py` seeded each run, so the saved scores (`iFPNU/output_PUe`, 84 settings ×
      10 runs) can be regenerated with PyPU alone (legacy labels with `random_state=123`, the
      experiments' splits, `PUe(random_state=i)`). Checked on 2026-11-07 for all 84
      settings: every run of the Cardio, Climate and Letter settings (180 runs, predictions
      computed in float32 as the original did) and the first run of each of the other 66
      settings (with PyPU's float64 predictions). Every regenerated score agrees with the saved
      one within float32 rounding (at most 1.7e-7), and every ROC AUC is the same (to 6e-17).
      All 840 runs would take hours: KM on the 5000-sample datasets is the slow part.
    - KM builds the full kernel matrix and solves about 20 dense quadratic programs of the
      sample size: about a minute per fit on 3500 training samples, on one core.

11. **ALM-PU (resolved).** `ALMPU` ports `ALM-PU/tabular.py` as the benchmark ran it
    (`pu_benchmark.py`: `set_seed(i)`, one thread per worker), with its settings as defaults.
    - Everything random (initial weights, the batches of the two data loaders, dropout) came
      from PyTorch's global generator, so `fit` seeds it with `random_state` inside
      `torch.random.fork_rng` and builds the same data loaders, in the same order: under the
      same PyTorch the trends, pseudo-labels and network are the same to the last bit
      (`tests/models/data/almpu_reference.npz`, from PyTorch 2.14).
    - SGD amplifies rounding differences: under PyTorch 2.15 the original's own test scores in
      the benchmark setting differ from 2.14's by up to 0.99 (phase 1's trends by 0.01, with the
      same pseudo-labels; on CI's Linux runners 4 of 367 pseudo-labels flip), so the tests
      compare short trainings closely and the full one's pseudo-labels loosely.
    - Not ported: the `three_sigma` option (tuned for images, off in the tabular runs) and the
      per-epoch test metrics (logging only). Predictions are computed in float64 from the
      trained network, as for `LBE` and `PUe`. When the trends take fewer than two distinct
      values, jenkspy fails; PyPU raises a clear error.
    - In 159 of the benchmark's 840 runs (52 Piechart, 40 Climate, 24 Pizzacutter, ...; most
      with 75% of the positives hidden) the test ROC AUC is below 0.5. In those runs about 59%
      of the unlabeled samples were pseudo-labeled positive, with precision 0.025, where about
      3% were positive: the true positives' trends fell mostly below the Jenks break, and phase
      2 learned the inverted labels. Documented; `pollution_` shows it.
    - All 840 saved runs (`ALM-PU/output_ALMPU`, 84 settings × 10) regenerated with PyPU alone
      under PyTorch 2.14 (legacy labels with `random_state=123`, the benchmark's splits,
      `ALMPU(random_state=i)`), 2026-11-07: the estimated share of positives among the
      unlabeled samples (`est_prior`, PyPU's `pollution_`) is the same in every run, and so is
      the test ROC AUC when the scores are computed in float32, as the original did. With
      PyPU's float64 predictions the ROC AUC is the same in 769 runs and differs by at most
      2.6e-3 in the other 71, where float32 had rounded several test scores to the same
      value (11 per run in the median) and float64 tells them apart.

12. **Classic methods (0.5.0).** Implemented from the papers and Bekker and Davis's survey,
    and checked against the notebooks of github.com/hkiyomaru/pu-learning (MIT) on their data
    (two Gaussian classes in two dimensions), 2026-11-08:
    - `SpyPU` with the notebook's step-1 classifier (logistic regression) and seed: the same
      spies, threshold and reliable negatives, and the same probabilities. The notebook also
      counted labeled samples below the threshold as negatives (none were, there); PyPU only
      takes unlabeled ones. S-EM's EM refinement (`n_em_iter`) is new; its ΔE model selection
      is not ported.
    - `BiasedSVM` with the notebook's train/validation split as `cv`: the same Lee and Liu
      criterion for every weight and the same chosen weight. The notebook's grid
      `np.arange(0.7, 1.0, 0.05)` also yields 0.9999999999999998, on which SVC fails; PyPU's
      default grid stops at 0.95.
    - `PropensityWeightedPU` on the notebook's SAR data: the same probabilities when the
      weights are computed in float64 (the notebook's were float32) and its one zero-weight
      copy (e(x) = 1) is dropped, as PyPU does. The negative weights make the objective
      non-convex: solved to a tight tolerance, float32 and float64 weights end 5e-3 apart, so
      results depend on the solver; documented.
    - `RebalancedPU` uses the survey's weights, w+ = 1 - c tau and w- = (1 - tau) c. The
      notebook's, w+ = tau / (c tau) and w- = 1 - (1 - tau) / (1 - c tau), differ from them by
      a factor 1 - c and are not used.
    - `PEBL`: the notebook's 1-DNF for continuous features (a threshold per feature near the
      1st percentile of the labeled samples, reliable negatives below every threshold)
      reproduced its thresholds, reliable negatives, 17 iterations and selected SVM, but finds
      no reliable negatives on ordinary tabular data (make_classification with 2 to 20
      features), where some features do not separate the classes. Decided with the author:
      reliable negatives come from spies by default (Spy-SVM; Liu et al., 2003) or from the
      original 1-DNF for binary or count features (`negatives="1dnf"`); the iterative SVM and
      its selection by Lee and Liu's criterion match the notebook's.

13. **RankPruning (resolved).** `RankPruning` ports `pos_noisyneg/rankpruning.py`, which is
    C. G. Northcutt's rankpruning package (MIT) without one unused helper. The experiment
    scripts imported it but never ran it, so the defaults are the package's, in its PU
    learning mode (`fit(..., pulearning=True)`: labeled samples are clean, rho0 = 0); by
    default the package also estimates a noise rate for the labeled samples. `prior` replaces
    `frac_pos2neg` (rho1 = 1 - P(s = 1) / prior). The original shuffled its 3 folds with
    NumPy's global random state; `random_state=i` gives the folds of `np.random.seed(i)`.
    Against the original under the same scikit-learn (`tests/models/data/rank_pruning_reference.npz`,
    with rho1 estimated or given), the noise rate, the estimated prior, the pollution, the
    refitted coefficients and the test probabilities agree to the last bit.
14. **IFPNU's detectors (resolved).** `main_2step_ad.py` (identical in `pu_learning/` and
    `pu_monorepo/iFPNU/` apart from a comment) offers six first-step detectors: `dif`,
    `eif`, `optiforest`, `abif`, `lof` and `iforest`. Only the first three have saved
    results, and all three keep the `int(pi * n)` most anomalous samples. Decided with the
    author on 2026-11-20:
    - Names go in the existing `detector` parameter (no separate parameter), in any case:
      `"IF"` (default, scikit-learn's `IsolationForest`), `"EIF"`, `"OIF"`, `"LOF"`,
      `"DIF"`. Every detector uses the top-`int(pi * n)` rule; the script's `lof` (score
      above the mean) and `iforest` (above mean + 3 std) cut-offs are not ported. `"LOF"` is
      scikit-learn's `LocalOutlierFactor` (20 neighbours), whose training scores are those of
      the experiments' PyOD `LOF`.
    - `abif` (Attention-Based Isolation Forest) is left out: it trains on the PU labels,
      returns yes/no predictions instead of scores, needs cvxpy, and its upstream
      (AndreyAgeev/Attention-based-isolation-forest) states no license.
    - `"DIF"` is PyOD's `DIF(contamination=0.01)`, the experiments' settings, through the
      `pyod` extra (PyOD and PyTorch). PyOD before 3.5.1 computed DIF's `decision_scores_`
      from doubly scaled data (PyOD issue #546), so they differ from `decision_function(X)`,
      which the experiments used; the extra requires 3.5.1. `IFPNU` fits a detector on one
      PyTorch thread when PyTorch is loaded, since on macOS PyTorch on several threads next to
      LightGBM's OpenMP deadlocks.
    - `pypu.anomaly.ExtendedIsolationForest` ports eif 2.0.2, which is sdist-only (C++ and
      Cython) and does not build on current Python versions; its license is the NCSA license
      (text in `THIRD_PARTY_NOTICES.md`). The C++ `iForest` and the pure-Python `eif_old.py`
      are the same algorithm with different random draws; PyPU draws in `eif_old.py`'s order
      and reproduces its scores to the last bit from the same NumPy seed
      (`tests/anomaly/data/eif_reference.npz`, with `eif_old`'s `random.sample` drawn from
      NumPy). The C++ version seeds tree `i` with `seed + i`, so nearby seeds share trees;
      against ten C++ runs with seeds 1000 apart, PyPU's scores correlate with them as closely
      as the C++ runs do with one another (Spearman 0.95 to 0.98). Defaults: 100 trees,
      `max_samples="auto"` (256), `extension_level=1`, as in the experiments.
    - `pypu.anomaly.OptIForest` ports the local copy, which is upstream xiagll/OptIForest
      reformatted, with no license stated (credited in `THIRD_PARTY_NOTICES.md`, as km.py and
      ALM-PU). It scores samples in batches instead of one by one, and draws its random
      numbers from one generator in the original's order (all trees' samples, then all hash
      functions, then the trees). From the same NumPy seed it reproduces the original's
      `decision_function` to the last bit (`tests/anomaly/data/optiforest_reference.npz`: the
      experiments' `OptIForest('L2OPT', 100, 403, 20, 1)`, and L1OPT, ALOPT, pair, triple and
      random merges, with `opt_tree`'s `random.random` drawn from NumPy for `branch=0`).
      Defaults are the experiments' settings, including `branch=20` (upstream's default
      is 0).
15. **PU-Bench's labeling mechanisms and proxy accuracy (resolved).** Sources:
    `create_pu_training_set` and `_select_sar_pusb_positives` in PU-Bench's
    `data/data_utils.py` (github.com/XiXiphus/PU-Bench, MIT), `main_nnPUSB_mnist.py` in
    `BiasedPUlearning/nnPUSB/` of github.com/MasaKat0/PUlearning (MIT), and the proxy
    accuracy of Wang et al. (Definition 1 and Appendix B.1 of "Accessible, realistic, and
    fair evaluation of positive-unlabeled learning algorithms", ICLR 2026), with its code in
    PU-Bench's `train/utils/metrics.py` and the authors' github.com/wu-dd/PUBench
    (`lib/misc.py`, no license stated).
    - `label_sar_lbe` and `label_sar_pusb` follow PU-Bench as run: a logistic regression
      (default settings, `max_iter=100`) fitted on all the samples and their true labels,
      and its in-sample posterior `p` of the positives. LBE-A draws without replacement with
      probability `0.9 p^10 / sum(p^10) + 0.1 / n_positive`, LBE-B with probability
      proportional to `(1.5 + 1.0 - p)^10` (PU-Bench attributes the power 10 to the LBE
      paper and the 1.0 to the `ShrinkCoef` of the LBE code; the paper itself could not be
      checked, its PDF being too large to fetch). PUSB accepts each positive with
      probability `p / mean(p) / max(p / mean(p))`, then keeps the first ones of a random
      permutation of the accepted. The tests compare these probabilities with copies of
      PU-Bench's and the nnPUSB code to the last bit.
    - Differences: PyPU labels `round(c * n_positive)` positives, as its other mechanisms,
      where PU-Bench takes `int(c * n_positive)`; and it draws from a `RandomState`, where
      PU-Bench uses a `Generator`, so the labels differ from PU-Bench's for the same seed.
      PUSB's draws are those of the nnPUSB code, which used NumPy's global `RandomState`:
      the tests reproduce them from the same seed. PUSB may accept fewer positives than
      requested; PyPU then labels them all and warns, where the original did so silently. Only
      the single-training-set scenario is covered; PU-Bench also applies the mechanisms to
      case-control data.
    - `pu_accuracy_score` follows the paper, not the released code. For single-training-set
      data (OS), the paper's PA is `2 pi r + P(y_pred = 0)` over all the samples, with
      `E[PA] = accuracy + pi` (Appendix B.1). The authors' code, which PU-Bench copied,
      adds `(correct_p + correct_u) / (n_p + n_u)` instead, counting the labeled samples
      predicted positive; its expectation is `accuracy + pi (1 - c) + 2 pi c r`, which
      rewards recall: on a simulated pair of classifiers it ranks them against their
      accuracy, which a test records. For case-control data (TS) the code matches the
      paper. PyPU returns PA minus the prior, an estimate of the accuracy, clipped to
      `[0, 1]` like the other estimates.
16. **PU Extra Trees (resolved).** Sources: `tree.py` and `trees.py` of
    github.com/jonathanwilton/PUExtraTrees (MIT, commit 5cb15d7, December 2024), the code of
    Wilton, Koay, Ko, Xu and Ye, "Positive-unlabeled learning using random forests via
    recursive greedy risk minimization" (NeurIPS 2022), and PU-Bench's copy in
    `train/puet/` with its trainer. PU-Bench's copy adds the leaf estimate `vstar` and a
    `predict_proba` (the mean over the trees of `vstar` clipped to `[0, 1]`, 0.5 where it is
    infinite), and accepts more `max_features` values. Decided with the author on
    2026-11-27:
    - Data as PU-Bench feeds them: the labeled samples are `P`, the unlabeled samples `U`,
      and `pi` is the share of positives among the unlabeled samples. With
      `scenario="single"` (default) PyPU derives it from the class prior as
      `(prior * n - n_labeled) / (n - n_labeled)`, the value PU-Bench computes from the true
      labels, and refuses a prior at or below the labeled fraction; with
      `scenario="case_control"` it is `prior`. The authors' scripts fed `U` = all the
      training samples instead; on two datasets both gave the same accuracy, F1 and AUC
      within 0.005.
      `scenario` was added because scikit-learn's estimator checks fit on data with up to
      75% labeled samples; the model contract test runs `PUExtraTrees` case-control.
    - `predict_proba` follows PU-Bench, except that leaves without unlabeled samples count
      as 1 instead of 0.5, as the leaf's vote in the authors' code. With the uPU risk every
      leaf holds only labeled or only unlabeled samples, so PU-Bench's 0.5 would keep every
      probability at or below 0.5 and `predict` would label nothing positive (on the
      example's data, F1 0 against 0.36 with 1, the F1 of the authors' majority vote). With
      the nnPU risk the two rules differ by at most 0.001 in AUC, accuracy and F1 on the
      datasets tried. `predict` thresholds the probability at 0.5 instead of the authors'
      majority vote of the trees.
    - Only the forest is public (`PUExtraTrees`); `n_estimators=1` gives the authors' single
      tree, whose defaults are the same. The supervised (PN) mode is not ported.
      `feature_importances_` is the authors' risk reduction, not normalized (infinite
      with uPU when a split creates a leaf of risk `-inf`).
    - The port is vectorized and grows trees iteratively, in the authors' recursion order,
      drawing from one `RandomState` per tree in the authors' order (features, then split
      points, and a coin flip in leaves with `vstar == 0.5`, which breaks the tie of the
      leaf's vote). Seeding the authors' tree with `np.random.seed(seed)` gives the same
      tree, node for node: `tests/models/test_extra_trees.py` compares them live against a
      copy of PU-Bench's tree class, for both risks and losses, depth and leaf limits, several
      split points per feature and tied leaves, and the forest's probabilities and
      importances. Each tree's seed is drawn from `random_state`, as in scikit-learn's
      forests, where the authors' forest drew all its trees from the global generator. The
      authors' `min_samples_leaf` (a node with at most that many samples is not split) and
      `max_features="sqrt"` (rounded up) are kept. A split point can round to the highest
      value of a feature when its two highest values are adjacent floats, leaving an empty
      child, where the authors' code fails; PyPU makes it a leaf. The port is 3 to 7 times
      faster than the original on 2,000 to 10,000 samples.
17. **ImPULSeS, PSPU and WConPU (resolved).** Sources: the author's adaptations of the three
    methods to tabular data, written for the iFPNU experiments in `pu_learning/` (see the
    table above). `revision/method_specs.md` records the adaptations, the choices where the papers
    are silent and the decisions D1 to D6. PSPU (Wang et al., ICME 2024) and WConPU (Yuan,
    Gong, Tao and Yang, IEEE TNNLS 36, 2025) have no official code and were reimplemented
    from the papers. ImPULSeS's loss code follows the authors' repository, which credits the
    debiased contrastive loss of github.com/chingyaoc/DCL and the imbalanced nnPU loss of Su
    et al., all MIT; `THIRD_PARTY_NOTICES.md` has the three. Decided with the author on
    2026-12-12:
    - `prior` is P(y = 1) in all three, and required. PSPU uses it as the experiments did,
      in its nnPU risk and to size the pseudo-labels. ImPULSeS and WConPU take the share of
      positives among the unlabeled samples, derived as in `baseline_runner.unlabeled_prior`
      with `scenario="single"` (default), or equal to `prior` with `"case_control"`, as in
      `PUExtraTrees` (the shared `pypu/models/_scenario.py`); WConPU's alignment weighs its
      labeled term by `prior`.
    - The defaults are the experiments' settings (PSPU 20 + 100 epochs, ImPULSeS 500 + 100,
      WConPU 800), plus `device="cpu"` and `random_state`; `random_state=i` seeds PyTorch as
      the experiments' `seed_everything(i)` did, and the caller's random state is restored.
    - PSPU predicts with `g_pu`, as reported; `g_ps` is not kept.
    - The names are the methods'; the docstrings say that the models are the author's
      tabular adaptations.
    - WConPU keeps the default alignment weight of 0.1, although with it the share of
      samples that `predict` labels positive can end far from the true one, in either
      direction (all of them on the data of scikit-learn's `check_classifiers_train`). The
      model contract test runs it with a weight of 1, and the docstring documents the drift.

    `tests/models/_original_tabular_ssl.py` holds copies of the original code, checked
    against it by comparing their syntax trees: progress printing, `seed_everything` and
    PSPU's `extra_scores` are removed, and WConPU's `fit` keeps its soft labels for the
    tests. The tests train each port and its original from the same seed, in three cases
    (the experiments' settings, every setting changed, tiny data), and require the same
    weights and BatchNorm statistics to the last bit, and for WConPU the same prototypes
    and soft labels; the probabilities agree within 1e-6 (float64 against float32). The
    experiments trained on the CPU, except part of WConPU's runs, on Apple's MPS, whose
    rounding differs. On macOS, PyTorch copies, compares and multiplies the 256-unit layers
    on several threads, which crashes next to LightGBM's OpenMP runtime: training,
    prediction and `copy.deepcopy` (`SingleThreadCopyMixin`) run on one thread, as do the
    tests' own PyTorch calls.

## Validating ports

The old virtual environments still exist. For each ported method, save predictions of the
original implementation on a fixed dataset and seed as test fixtures, and assert that the
PyPU version reproduces them (within a tolerance, documented when they differ on purpose).

## Decisions

- Distribution name `pypu-learn`, import name `pypu`. A PEP 541 request for the abandoned
  `pypu` name can be filed separately; switching later is a one-line change in
  `pyproject.toml`.
- License: BSD-3-Clause.
- Python 3.11 and newer.
- Core dependencies stay small: numpy, scipy, scikit-learn and lightgbm (since `IFPU`).
  LightGBM's macOS wheels need Homebrew's `libomp`; models are imported lazily, so this only
  affects the LightGBM-based models.
  PyTorch (`[torch]`), XGBoost (`[xgboost]`) and PyOD (`[pyod]`) are optional.

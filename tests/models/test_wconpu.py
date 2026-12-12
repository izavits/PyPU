import copy

import numpy as np
import pytest
from scipy.special import expit
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler

torch = pytest.importorskip("torch")

from _original_tabular_ssl import OriginalWConPU  # noqa: E402

from pypu.models import WConPU  # noqa: E402
from pypu.models._torch import single_thread  # noqa: E402

# Case -> (number of training samples, seed, scenario, PyPU parameters). "experiments" uses the
# defaults, the settings of the iFPNU experiments; "short" changes every setting, with a queue
# that fills and wraps around within an epoch; "tiny" ends each epoch with a batch of one
# sample, which is skipped.
CASES = {
    "experiments": (300, 0, "single", {}),
    "short": (
        300,
        1,
        "case_control",
        {
            "n_epochs": 6,
            "batch_size": 64,
            "learning_rate": 0.05,
            "momentum": 0.5,
            "weight_decay": 0.0,
            "queue_size": 100,
            "ema_decay": 0.9,
            "pseudo_label_decay": 0.5,
            "temperature": 0.2,
            "contrastive_weight": 1.0,
            "alignment_weight": 0.5,
            "weak_corruption_rate": 0.3,
            "strong_corruption_rate": 0.7,
            "min_dissimilarity": 0.01,
        },
    ),
    "tiny": (41, 2, "single", {"n_epochs": 5, "batch_size": 20}),
}
# PyPU parameter -> the original's.
ORIGINAL_NAMES = {
    "n_epochs": "epochs",
    "batch_size": "batch_size",
    "learning_rate": "lr",
    "momentum": "sgd_momentum",
    "weight_decay": "weight_decay",
    "queue_size": "queue_size",
    "ema_decay": "lam",
    "pseudo_label_decay": "alpha",
    "temperature": "rho",
    "contrastive_weight": "gamma0",
    "alignment_weight": "gamma1",
    "weak_corruption_rate": "weak_corruption",
    "strong_corruption_rate": "strong_corruption",
    "min_dissimilarity": "min_dissim",
}
FAST = {"n_epochs": 2}


@pytest.fixture(scope="module")
def data():
    """Standardized data, half of the positives labeled at random, and a test set."""
    X, y = make_classification(
        n_samples=500, n_features=8, n_informative=5, weights=[0.75], random_state=0
    )
    X = StandardScaler().fit_transform(X)
    rng = np.random.RandomState(0)
    s = ((y == 1) & (rng.rand(y.size) < 0.5)).astype(int)
    return X[:300], y[:300], s[:300], X[300:]


def fit_both(data, case):
    n, seed, scenario, params = CASES[case]
    X, y, s, X_test = data
    X, y, s = X[:n], y[:n], s[:n]
    # As the experiments: the prior of the training split, and from it the share of positives
    # among the unlabeled samples (baseline_runner.unlabeled_prior).
    prior = np.mean(y)
    if scenario == "single":
        n_labeled = float(np.sum(s))
        prior_u = (prior * n - n_labeled) / (n - n_labeled)
    else:
        prior_u = prior
    model = WConPU(prior=prior, scenario=scenario, random_state=seed, **params).fit(X, s)
    original_params = {ORIGINAL_NAMES[name]: value for name, value in params.items()}
    with single_thread():
        torch.manual_seed(seed)
        original = OriginalWConPU(prior=prior, prior_u=prior_u, **original_params).fit(X, s)
    return model, original, s, prior_u, X_test


# PyTorch runs operations on large tensors on several threads, which crashes on macOS next to
# LightGBM's OpenMP runtime (see pypu.models._torch): the tests' own PyTorch calls run on one
# thread, as PyPU's do.
@pytest.mark.parametrize("case", list(CASES))
def test_reproduces_the_original(data, case):
    model, original, s, prior_u, X_test = fit_both(data, case)
    assert model.unlabeled_prior_ == prior_u
    with single_thread():
        # Training gives the original's network, prototypes and soft labels to the last bit.
        state, original_state = model.network_.state_dict(), original.net.state_dict()
        assert state.keys() == original_state.keys()
        for name, value in state.items():
            assert torch.equal(value, original_state[name]), name
        np.testing.assert_array_equal(model.prototypes_, original.prototypes.numpy())
        np.testing.assert_array_equal(model.pseudo_labels_, original.S[s == 0, 1].numpy())
        expected = original.predict_proba(X_test)
    # PyPU predicts in float64, the original in float32.
    np.testing.assert_allclose(model.predict_proba(X_test), expected, rtol=0, atol=1e-6)


def test_unlabeled_prior(data):
    X, _, s, _ = data
    n, n_labeled = s.size, s.sum()
    single = WConPU(prior=0.4, random_state=0, **FAST).fit(X, s)
    assert single.unlabeled_prior_ == pytest.approx((0.4 * n - n_labeled) / (n - n_labeled))
    case_control = WConPU(prior=0.4, scenario="case_control", random_state=0, **FAST)
    assert case_control.fit(X, s).unlabeled_prior_ == 0.4


def test_single_scenario_needs_a_prior_above_the_labeled_fraction(data):
    X, _, s, _ = data
    with pytest.raises(ValueError, match="above the fraction of labeled samples"):
        WConPU(prior=s.mean() / 2, **FAST).fit(X, s)


def test_prior_is_required(data):
    X, _, s, _ = data
    with pytest.raises(ValueError, match="needs the class prior"):
        WConPU(**FAST).fit(X, s)


@pytest.mark.parametrize(
    "params, match",
    [
        ({"scenario": "both"}, "scenario must be one of"),
        ({"n_epochs": 0}, "n_epochs must be a positive int"),
        ({"batch_size": 1.0}, "batch_size must be a positive int"),
        ({"learning_rate": 0}, "learning_rate must be a positive number"),
        ({"momentum": 1}, r"momentum must be a number in \[0, 1\)"),
        ({"weight_decay": -1}, r"weight_decay must be a number in \[0, inf\)"),
        ({"queue_size": 0}, "queue_size must be a positive int"),
        ({"ema_decay": 1.5}, r"ema_decay must be a number in \[0, 1\]"),
        ({"pseudo_label_decay": -0.5}, r"pseudo_label_decay must be a number in \[0, 1\]"),
        ({"temperature": 0}, "temperature must be a positive number"),
        ({"contrastive_weight": -1}, r"contrastive_weight must be a number in \[0, inf\)"),
        ({"alignment_weight": None}, r"alignment_weight must be a number in \[0, inf\)"),
        ({"weak_corruption_rate": 2}, r"weak_corruption_rate must be a number in \[0, 1\]"),
        ({"strong_corruption_rate": -1}, r"strong_corruption_rate must be a number in \[0, 1\]"),
        ({"min_dissimilarity": 0}, "min_dissimilarity must be a positive number"),
    ],
)
def test_invalid_parameters_raise(data, params, match):
    X, _, s, _ = data
    with pytest.raises(ValueError, match=match):
        WConPU(**{"prior": 0.3, **FAST, **params}).fit(X, s)


def test_decision_function_is_the_difference_of_the_outputs(data):
    X, _, s, X_test = data
    model = WConPU(prior=0.3, random_state=0, **FAST).fit(X, s)
    scores = model.decision_function(X_test)
    with single_thread(), torch.no_grad():
        logits, _ = model.network_(torch.from_numpy(X_test).float())
    np.testing.assert_allclose(scores, (logits[:, 1] - logits[:, 0]).numpy(), rtol=0, atol=1e-5)
    np.testing.assert_allclose(model.predict_proba(X_test)[:, 1], expit(scores))


def test_fitted_attributes(data):
    X, _, s, _ = data
    model = WConPU(prior=0.3, random_state=0, **FAST).fit(X, s)
    assert model.prototypes_.shape == (2, 128)
    np.testing.assert_allclose(np.linalg.norm(model.prototypes_, axis=1), 1, rtol=1e-6)
    assert model.pseudo_labels_.shape == (np.count_nonzero(s == 0),)
    assert np.all((model.pseudo_labels_ >= 0) & (model.pseudo_labels_ <= 1))


def test_fit_leaves_the_global_torch_state_alone(data):
    X, _, s, _ = data
    state = torch.random.get_rng_state()
    WConPU(prior=0.3, random_state=0, **FAST).fit(X, s)
    assert torch.equal(torch.random.get_rng_state(), state)


def test_deepcopy_of_a_fitted_model(data):
    # Copying the 256 x 256 layers on several PyTorch threads crashes on macOS, next to
    # LightGBM's OpenMP runtime: the copy must run on one thread.
    X, _, s, X_test = data
    model = WConPU(prior=0.3, random_state=0, **FAST).fit(X, s)
    copied = copy.deepcopy(model)
    assert copied.network_ is not model.network_
    np.testing.assert_array_equal(copied.predict_proba(X_test), model.predict_proba(X_test))

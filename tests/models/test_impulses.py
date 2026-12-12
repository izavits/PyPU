import copy

import numpy as np
import pytest
from scipy.special import expit
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler

torch = pytest.importorskip("torch")

from _original_tabular_ssl import OriginalImPULSeS  # noqa: E402

from pypu.models import ImPULSeS  # noqa: E402
from pypu.models._torch import single_thread  # noqa: E402

# Case -> (number of training samples, seed, scenario, PyPU parameters). "experiments" uses the
# defaults, the settings of the iFPNU experiments; "short" changes every setting and takes
# fewer labeled samples than a batch at random; "tiny" has fewer samples than a pretraining
# batch.
CASES = {
    "experiments": (300, 0, "single", {}),
    "short": (
        300,
        1,
        "case_control",
        {
            "n_pretrain_epochs": 10,
            "pretrain_batch_size": 64,
            "n_finetune_epochs": 10,
            "finetune_batch_size": 16,
            "learning_rate": 1e-3,
            "temperature": 0.2,
            "tau_plus": 0.05,
            "oversampled_prior": 0.3,
            "corruption_rate": 0.3,
        },
    ),
    "tiny": (40, 2, "single", {"n_pretrain_epochs": 5, "n_finetune_epochs": 5}),
}
# PyPU parameter -> the original's.
ORIGINAL_NAMES = {
    "n_pretrain_epochs": "pretrain_epochs",
    "pretrain_batch_size": "pretrain_batch_size",
    "n_finetune_epochs": "finetune_epochs",
    "finetune_batch_size": "finetune_batch_size",
    "learning_rate": "lr",
    "temperature": "tau",
    "tau_plus": "tau_plus",
    "oversampled_prior": "pi_prime",
    "corruption_rate": "corruption",
}
FAST = {"n_pretrain_epochs": 3, "n_finetune_epochs": 3}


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
    model = ImPULSeS(prior=prior, scenario=scenario, random_state=seed, **params).fit(X, s)
    original_params = {ORIGINAL_NAMES[name]: value for name, value in params.items()}
    with single_thread():
        torch.manual_seed(seed)
        original = OriginalImPULSeS(prior_u=prior_u, **original_params).fit(X, s)
    return model, original, prior_u, X_test


def assert_same_weights(module, original_module):
    state, original_state = module.state_dict(), original_module.state_dict()
    assert state.keys() == original_state.keys()
    for name, value in state.items():
        assert torch.equal(value, original_state[name]), name


# PyTorch runs operations on large tensors on several threads, which crashes on macOS next to
# LightGBM's OpenMP runtime (see pypu.models._torch): the tests' own PyTorch calls run on one
# thread, as PyPU's do.


@pytest.mark.parametrize("case", list(CASES))
def test_reproduces_the_original(data, case):
    model, original, prior_u, X_test = fit_both(data, case)
    assert model.unlabeled_prior_ == prior_u
    with single_thread():
        # Training gives the original's networks to the last bit.
        assert_same_weights(model.encoder_, original.encoder)
        assert_same_weights(model.classifier_, original.classifier)
        expected = original.predict_proba(X_test)
    # PyPU predicts in float64, the original in float32.
    np.testing.assert_allclose(model.predict_proba(X_test), expected, rtol=0, atol=1e-6)


def test_unlabeled_prior(data):
    X, _, s, _ = data
    n, n_labeled = s.size, s.sum()
    single = ImPULSeS(prior=0.4, random_state=0, **FAST).fit(X, s)
    assert single.unlabeled_prior_ == pytest.approx((0.4 * n - n_labeled) / (n - n_labeled))
    case_control = ImPULSeS(prior=0.4, scenario="case_control", random_state=0, **FAST)
    assert case_control.fit(X, s).unlabeled_prior_ == 0.4


def test_single_scenario_needs_a_prior_above_the_labeled_fraction(data):
    X, _, s, _ = data
    with pytest.raises(ValueError, match="above the fraction of labeled samples"):
        ImPULSeS(prior=s.mean() / 2, **FAST).fit(X, s)


def test_prior_is_required(data):
    X, _, s, _ = data
    with pytest.raises(ValueError, match="needs the class prior"):
        ImPULSeS(**FAST).fit(X, s)


@pytest.mark.parametrize(
    "params, match",
    [
        ({"scenario": "two_samples"}, "scenario must be one of"),
        ({"n_pretrain_epochs": 0}, "n_pretrain_epochs must be a positive int"),
        ({"pretrain_batch_size": 1.5}, "pretrain_batch_size must be a positive int"),
        ({"n_finetune_epochs": -1}, "n_finetune_epochs must be a positive int"),
        ({"finetune_batch_size": True}, "finetune_batch_size must be a positive int"),
        ({"learning_rate": 0}, "learning_rate must be a positive number"),
        ({"temperature": float("inf")}, "temperature must be a positive number"),
        ({"tau_plus": 1}, r"tau_plus must be a number in \[0, 1\)"),
        ({"oversampled_prior": 0}, r"oversampled_prior must be a number in \(0, 1\)"),
        ({"corruption_rate": 1.5}, r"corruption_rate must be a number in \[0, 1\]"),
    ],
)
def test_invalid_parameters_raise(data, params, match):
    X, _, s, _ = data
    with pytest.raises(ValueError, match=match):
        ImPULSeS(prior=0.3, **{**FAST, **params}).fit(X, s)


def test_decision_function_is_the_classifier_output(data):
    X, _, s, X_test = data
    model = ImPULSeS(prior=0.3, random_state=0, **FAST).fit(X, s)
    scores = model.decision_function(X_test)
    with single_thread(), torch.no_grad():
        expected = model.classifier_(model.encoder_(torch.from_numpy(X_test).float()))[:, 0]
    np.testing.assert_allclose(scores, expected.numpy(), rtol=0, atol=1e-5)
    np.testing.assert_allclose(model.predict_proba(X_test)[:, 1], expit(scores))


def test_fit_leaves_the_global_torch_state_alone(data):
    X, _, s, _ = data
    state = torch.random.get_rng_state()
    ImPULSeS(prior=0.3, random_state=0, **FAST).fit(X, s)
    assert torch.equal(torch.random.get_rng_state(), state)


def test_deepcopy_of_a_fitted_model(data):
    # Copying the 256 x 256 layers on several PyTorch threads crashes on macOS, next to
    # LightGBM's OpenMP runtime: the copy must run on one thread.
    X, _, s, X_test = data
    model = ImPULSeS(prior=0.3, random_state=0, **FAST).fit(X, s)
    copied = copy.deepcopy(model)
    assert copied.encoder_ is not model.encoder_
    np.testing.assert_array_equal(copied.predict_proba(X_test), model.predict_proba(X_test))

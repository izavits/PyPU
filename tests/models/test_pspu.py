import copy
import warnings

import numpy as np
import pytest
from scipy.special import expit
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler

torch = pytest.importorskip("torch")

from _original_tabular_ssl import OriginalPSPU  # noqa: E402

from pypu.models import PSPU  # noqa: E402
from pypu.models._torch import single_thread  # noqa: E402

# Case -> (number of training samples, seed, PyPU parameters). "experiments" uses the
# defaults, the settings of the iFPNU experiments; "short" changes every setting, takes fewer
# labeled and mixed samples than a batch at random, and lets FixMatch's confidence mask pass
# some samples; "tiny" has fewer samples than a batch.
CASES = {
    "experiments": (300, 0, {}),
    "short": (
        300,
        1,
        {
            "n_warmup_epochs": 3,
            "n_epochs": 5,
            "batch_size": 16,
            "learning_rate": 1e-2,
            "weight_decay": 0.0,
            "selection_ratio": 1.0,
            "mixup_alpha": 0.4,
            "transfer_decay": 0.5,
            "unsupervised_weight": 0.5,
            "confidence_threshold": 0.7,
            "consistency_weight": 2.0,
            "weak_corruption_rate": 0.1,
            "strong_corruption_rate": 0.8,
        },
    ),
    "tiny": (40, 2, {"n_warmup_epochs": 2, "n_epochs": 3}),
}
# PyPU parameter -> the original's.
ORIGINAL_NAMES = {
    "n_warmup_epochs": "warmup_epochs",
    "n_epochs": "epochs",
    "batch_size": "batch_size",
    "learning_rate": "lr",
    "weight_decay": "weight_decay",
    "selection_ratio": "r",
    "mixup_alpha": "mix_alpha",
    "transfer_decay": "pkt_lambda",
    "unsupervised_weight": "lambda_u",
    "confidence_threshold": "conf_threshold",
    "consistency_weight": "lambda_con",
    "weak_corruption_rate": "weak_corruption",
    "strong_corruption_rate": "strong_corruption",
}
FAST = {"n_warmup_epochs": 2, "n_epochs": 2}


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


def fit_both(X, s, prior, seed, params):
    model = PSPU(prior=prior, random_state=seed, **params).fit(X, s)
    original_params = {ORIGINAL_NAMES[name]: value for name, value in params.items()}
    with single_thread():
        torch.manual_seed(seed)
        original = OriginalPSPU(prior=prior, **original_params).fit(X, s)
    return model, original


# PyTorch runs operations on large tensors on several threads, which crashes on macOS next to
# LightGBM's OpenMP runtime (see pypu.models._torch): the tests' own PyTorch calls run on one
# thread, as PyPU's do.
def assert_same_network(model, original):
    with single_thread():
        state, original_state = model.network_.state_dict(), original.g_pu.state_dict()
        assert state.keys() == original_state.keys()
        for name, value in state.items():
            assert torch.equal(value, original_state[name]), name


@pytest.mark.parametrize("case", list(CASES))
def test_reproduces_the_original(data, case):
    n, seed, params = CASES[case]
    X, y, s, X_test = data
    X, y, s = X[:n], y[:n], s[:n]
    # As the experiments: the prior of the training split.
    model, original = fit_both(X, s, np.mean(y), seed, params)
    assert model.n_selected_ == original.n_s
    # Training gives the original's network to the last bit.
    assert_same_network(model, original)
    with single_thread():
        expected = original.predict_proba(X_test)
    # PyPU predicts in float64, the original in float32.
    np.testing.assert_allclose(model.predict_proba(X_test), expected, rtol=0, atol=1e-6)


def test_no_sample_left_unlabeled(data):
    # With 2 unlabeled samples, one is pseudo-positive and one pseudo-negative: no sample is
    # left for the FixMatch loss, so g_ps never trains. The original then warns about the
    # mean of no losses; PyPU does not.
    X, _, _, _ = data
    X = X[:10]
    s = np.array([1] * 8 + [0] * 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = PSPU(prior=0.9, random_state=0, **FAST).fit(X, s)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with single_thread():
            torch.manual_seed(0)
            original = OriginalPSPU(prior=0.9, warmup_epochs=2, epochs=2).fit(X, s)
    assert model.n_selected_ == 1
    assert_same_network(model, original)


def test_prior_is_required(data):
    X, _, s, _ = data
    with pytest.raises(ValueError, match="needs the class prior"):
        PSPU(**FAST).fit(X, s)


def test_too_many_pseudo_labels_raise(data):
    X, _, s, _ = data
    with pytest.raises(ValueError, match="selection_ratio \\* prior must be at most 1"):
        PSPU(prior=0.5, selection_ratio=3.0, **FAST).fit(X, s)


@pytest.mark.parametrize(
    "params, match",
    [
        ({"prior": 1.5}, "prior must be in the open interval"),
        ({"n_warmup_epochs": 0}, "n_warmup_epochs must be a positive int"),
        ({"n_epochs": 2.5}, "n_epochs must be a positive int"),
        ({"batch_size": False}, "batch_size must be a positive int"),
        ({"learning_rate": -1}, "learning_rate must be a positive number"),
        ({"weight_decay": -1e-4}, r"weight_decay must be a number in \[0, inf\)"),
        ({"selection_ratio": 0}, "selection_ratio must be a positive number"),
        ({"mixup_alpha": float("nan")}, "mixup_alpha must be a positive number"),
        ({"transfer_decay": 1.1}, r"transfer_decay must be a number in \[0, 1\]"),
        ({"unsupervised_weight": -1}, r"unsupervised_weight must be a number in \[0, inf\)"),
        ({"confidence_threshold": 2}, r"confidence_threshold must be a number in \[0, 1\]"),
        ({"consistency_weight": "1"}, r"consistency_weight must be a number in \[0, inf\)"),
        ({"weak_corruption_rate": -0.1}, r"weak_corruption_rate must be a number in \[0, 1\]"),
        ({"strong_corruption_rate": 2}, r"strong_corruption_rate must be a number in \[0, 1\]"),
    ],
)
def test_invalid_parameters_raise(data, params, match):
    X, _, s, _ = data
    with pytest.raises(ValueError, match=match):
        PSPU(**{"prior": 0.3, **FAST, **params}).fit(X, s)


def test_decision_function_is_the_network_output(data):
    X, _, s, X_test = data
    model = PSPU(prior=0.3, random_state=0, **FAST).fit(X, s)
    scores = model.decision_function(X_test)
    with single_thread(), torch.no_grad():
        _, expected = model.network_(torch.from_numpy(X_test).float())
    np.testing.assert_allclose(scores, expected.numpy(), rtol=0, atol=1e-5)
    np.testing.assert_allclose(model.predict_proba(X_test)[:, 1], expit(scores))


def test_fit_leaves_the_global_torch_state_alone(data):
    X, _, s, _ = data
    state = torch.random.get_rng_state()
    PSPU(prior=0.3, random_state=0, **FAST).fit(X, s)
    assert torch.equal(torch.random.get_rng_state(), state)


def test_deepcopy_of_a_fitted_model(data):
    # Copying the 256 x 256 layers on several PyTorch threads crashes on macOS, next to
    # LightGBM's OpenMP runtime: the copy must run on one thread.
    X, _, s, X_test = data
    model = PSPU(prior=0.3, random_state=0, **FAST).fit(X, s)
    copied = copy.deepcopy(model)
    assert copied.network_ is not model.network_
    np.testing.assert_array_equal(copied.predict_proba(X_test), model.predict_proba(X_test))

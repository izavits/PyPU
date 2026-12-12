"""The share of positives among the unlabeled samples, for models whose risk needs it."""

from __future__ import annotations

import numpy as np

from pypu.utils.validation import check_prior

SCENARIOS = ("single", "case_control")


def unlabeled_prior(model, s) -> float:
    r"""Return the share of positives among the unlabeled samples implied by the prior.

    ``model.prior`` is the class prior :math:`\pi = P(y = 1)`, and ``model.scenario`` says
    how the PU data were sampled. In the single-training-set scenario (``"single"``) the
    share is :math:`\pi_\text{U} = (\pi n - n_\text{L}) / (n - n_\text{L})` for :math:`n`
    samples, :math:`n_\text{L}` of them labeled; in the case-control scenario
    (``"case_control"``) the unlabeled samples are drawn from the population, so
    :math:`\pi_\text{U} = \pi`.

    Parameters
    ----------
    model : estimator
        A model with ``prior`` and ``scenario`` parameters.
    s : ndarray of shape (n_samples,)
        Validated PU labels.

    Returns
    -------
    unlabeled_prior : float
        :math:`\pi_\text{U}`, in ``(0, 1)``.

    Raises
    ------
    ValueError
        If ``scenario`` is unknown, ``prior`` is missing or invalid, or, in the
        single-training-set scenario, ``prior`` is not above the fraction of labeled samples.
    """
    if model.scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {list(SCENARIOS)}, got {model.scenario!r}.")
    if model.prior is None:
        raise ValueError(
            f"{type(model).__name__} needs the class prior: pass prior=P(y=1), the fraction "
            "of positives in the population."
        )
    prior = check_prior(model.prior)
    if model.scenario == "case_control":
        return prior
    n_samples, n_labeled = s.size, int(np.count_nonzero(s))
    share = (prior * n_samples - n_labeled) / (n_samples - n_labeled)
    if share <= 0:
        raise ValueError(
            f"prior={prior} must be above the fraction of labeled samples "
            f"({n_labeled / n_samples:.4f}): {type(model).__name__} needs positives among the "
            "unlabeled samples. Check that you passed the class prior P(y=1) and not the "
            "label frequency P(s=1 | y=1), or pass scenario='case_control' if the labeled "
            "positives were drawn apart from the unlabeled samples."
        )
    return share

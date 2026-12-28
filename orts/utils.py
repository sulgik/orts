"""Numerical core: the per-batch Laplace fit of the reference-coded logistic model.

The state passed around here is the pair ``(mu, sigma_inv)`` over the
coordinates ``(beta_1, ..., beta_{K-1}, alpha)``: the contrasts of every
non-reference arm against the reference, followed by the reference arm's own
log odds, which is the batch level.  ``estimate`` fits one batch: it maximises
the log posterior under a Gaussian prior on the carried coordinates (scaled by
``1 - discount``) and a flat prior on the new intercept, then returns the mode
and the negative Hessian at the mode.  Supplement A of the paper derives both.
The fit is a damped Newton iteration on the exact objective: no rate or log
odds is clipped, and a fit that reaches no mode raises instead of returning.
"""

from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.special import expit

Prior = Tuple[Optional[np.ndarray], Optional[np.ndarray]]

_MAX_NEWTON_STEPS = 200
_MAX_NEWTON_MOVE = 4.0     # largest change of a coordinate in one step, in log odds
_NEWTON_TOL = 1e-9          # largest step, relative to the largest coordinate
_ROUNDING = 1e-10           # relative decrease below which objective values are not compared
_NEWTON_STALL_TOL = 1e-6    # the same, once rounding stops the objective from decreasing


def logistic(x: float, trunc: float = 9.0) -> float:
    """Numerically safe inverse logit of a scalar."""
    x = float(np.clip(x, -trunc, trunc))
    if x > 0:
        return 1.0 / (1.0 + np.exp(-x))
    return np.exp(x) / (1.0 + np.exp(x))


def logit(p: float, eps: float = 1e-3) -> float:
    """Log odds of a probability, clipped away from 0 and 1."""
    p = float(np.clip(p, eps, 1.0 - eps))
    return float(np.log(p / (1.0 - p)))


def is_pos_semidef(x: np.ndarray, tol: float = 0.0) -> bool:
    """True when every eigenvalue of the symmetric matrix ``x`` is >= -tol."""
    return bool(np.all(np.linalg.eigvalsh(np.asarray(x, dtype=float)) >= -tol))


def estimate(prior: Prior, obs: Sequence[Sequence[float]], indexes: Sequence[int],
             discount: float = 0.0, prior_covers_all: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Fit one batch and return the Laplace state ``(mu_hat, sigma_inv)``.

    Parameters
    ----------
    prior
        ``(mu, sigma_inv)`` of the carried coordinates, or ``(None, None)``
        for the first batch.  Its last coordinate is the level; OR-TS passes
        it with zero precision (flat), Full-TS with the carried precision.
    obs
        ``[[exposures, events], ...]`` for the observed arms, new arms first,
        the reference arm last.
    indexes
        ``[n_new, n_new + n_unobserved, K]``: the layout of the parameter
        vector as new arms, carried-but-unobserved arms, observed arms.
    discount
        The decay ``lambda``; the prior precision enters scaled by ``1 - lambda``.
    prior_covers_all
        If True, ``prior`` spans the whole fit vector (new arms included,
        with zero precision where they are flat) rather than only the
        carried coordinates ``indexes[0]:``.

    Raises
    ------
    RuntimeError
        If the fit does not reach a mode.  The objective is convex, so this
        means it has no finite mode (a separated arm under a flat prior) or
        the counts are not finite.
    """
    n_new, n_unobs_end, K = indexes
    covers_all = prior_covers_all and prior[0] is not None
    offset = 0 if covers_all else n_new          # where the prior's footprint starts
    index_obs = list(range(n_new)) + list(range(n_unobs_end, K))
    total_cnt = np.array([float(i[0]) for i in obs])
    success_cnt = np.array([float(i[1]) for i in obs])

    # the design: each observed arm's own contrast plus the level; the
    # reference arm, last, has the level alone
    X = np.zeros((len(index_obs), K))
    X[np.arange(len(index_obs)), index_obs] = 1.0
    X[:, -1] = 1.0
    prior_mean = np.zeros(K)
    prior_precision = np.zeros((K, K))
    if prior[0] is not None and K > offset:
        prior_mean[offset:] = np.asarray(prior[0], dtype=float)
        prior_precision[offset:, offset:] = np.asarray(prior[1], dtype=float)
    prior_precision *= 1.0 - discount

    def negative_log_posterior(w: np.ndarray) -> float:
        eta = X @ w
        d = w - prior_mean
        # -log p and -log(1 - p) without overflow and without clipping the
        # rates; summing them per outcome keeps every term nonnegative, where
        # n log(1 + exp(eta)) - s eta cancels at rates near 1
        return float(np.sum(success_cnt * np.logaddexp(0.0, -eta)
                            + (total_cnt - success_cnt) * np.logaddexp(0.0, eta))
                     + 0.5 * d @ prior_precision @ d)

    def derivatives(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        p = expit(X @ w)
        gradient = X.T @ (total_cnt * p - success_cnt) + prior_precision @ (w - prior_mean)
        hessian = (X * (total_cnt * p * (1.0 - p))[:, None]).T @ X + prior_precision
        return gradient, hessian

    w = _compute_initial(prior, obs, indexes)
    value = negative_log_posterior(w)
    converged = False
    for _ in range(_MAX_NEWTON_STEPS):
        gradient, hessian = derivatives(w)
        step = _newton_step(hessian, gradient)
        if not np.all(np.isfinite(step)):
            break
        # The test is on the step, not on the gradient or the decrease: toward
        # a separated arm both of those vanish while the step stays near one.
        size = float(np.max(np.abs(step))) / (1.0 + float(np.max(np.abs(w))))
        if size <= _NEWTON_TOL:
            converged = True
            break
        # A long step can land where every rate has saturated: the objective
        # is lower there but its curvature is gone.  Keep each move bounded.
        step = step * min(1.0, _MAX_NEWTON_MOVE / float(np.max(np.abs(step))))
        decrement = float(gradient @ step)       # twice the decrease Newton predicts
        if decrement <= _ROUNDING * (1.0 + abs(value)):
            # the predicted decrease is below what the objective resolves, so
            # comparing values says nothing: take the step and test the next one
            w = w - step
            value = negative_log_posterior(w)
            continue
        scale = 1.0
        while True:  # backtrack: a full step can overshoot where the rates saturate
            candidate = w - scale * step
            candidate_value = negative_log_posterior(candidate)
            if candidate_value <= value - 1e-4 * scale * decrement or scale < 1e-12:
                break
            scale *= 0.5
        if not candidate_value < value:
            # no decrease left at working precision: a mode only if the step is small
            converged = size <= _NEWTON_STALL_TOL
            break
        w, value = candidate, candidate_value
    if converged:
        # a rate that has saturated to exactly 0 or 1 leaves a zero gradient
        # and a singular Hessian, which is a runaway fit and not a mode
        eigenvalues = np.linalg.eigvalsh(derivatives(w)[1])
        converged = bool(np.all(np.isfinite(w)) and eigenvalues[0] > 1e-14 * eigenvalues[-1])
    if not converged:
        raise RuntimeError(
            "the batch fit did not reach a mode (negative log posterior {:.6g} "
            "after at most {} Newton steps). The objective is convex, so it has "
            "no finite mode for these counts and this prior.".format(value, _MAX_NEWTON_STEPS))
    # the negative Hessian at the mode: discounted prior precision plus the
    # binomial information X^T W X of Supplement A
    _, sigma_inv = derivatives(w)
    return w, sigma_inv


def _newton_step(hessian: np.ndarray, gradient: np.ndarray) -> np.ndarray:
    """``hessian^-1 gradient``, with a ridge when a saturated rate leaves the
    Hessian numerically singular away from the mode."""
    ridge = 0.0
    scale = max(float(np.max(np.abs(np.diag(hessian)))), 1.0)
    for _ in range(40):
        try:
            step = np.linalg.solve(hessian + ridge * np.eye(len(gradient)), gradient)
            if np.all(np.isfinite(step)) and gradient @ step >= 0.0:
                return step
        except np.linalg.LinAlgError:
            pass
        ridge = 1e-10 * scale if ridge == 0.0 else 10.0 * ridge
    return np.full(len(gradient), np.nan)


def _compute_initial(prior: Prior, obs, indexes) -> np.ndarray:
    """Start at the prior mean of the carried coordinates and, where the level
    is flat, at the batch's pooled log odds, with the new arms at their
    empirical contrasts against it.  The reference arm's own rate is not used
    for the level: it can be 0 or 1 while the batch as a whole is not.  The
    clipping only places the start; the fit does not clip."""
    def log_odds(events: float, exposures: float) -> float:
        rate = np.clip(events / exposures, 1e-3, 1 - 1e-3)
        return float(np.log(rate / (1.0 - rate)))

    index_obs = list(range(indexes[0])) + list(range(indexes[1], indexes[2]))
    initial = np.zeros(indexes[2])
    n_carried = indexes[2] - indexes[0]
    if prior[0] is not None and n_carried > 0:
        initial[indexes[0]:] = np.asarray(prior[0])[-n_carried:]
    if prior[0] is None or prior[1] is None or np.asarray(prior[1])[-1, -1] == 0.0:
        initial[-1] = log_odds(sum(float(o[1]) for o in obs), sum(float(o[0]) for o in obs))
    for i, j in enumerate(index_obs[:-1]):
        if j < indexes[0]:
            initial[j] = log_odds(float(obs[i][1]), float(obs[i][0])) - initial[-1]
    return initial

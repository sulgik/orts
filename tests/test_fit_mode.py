"""The batch fit returns the mode of the documented objective.  Each test
rebuilds Algorithm 1's recursion here, with its own objective and a
quasi-Newton optimizer from scipy, and compares the package's state with it."""

import numpy as np
import pytest
from scipy.optimize import minimize

from orts import LogisticBandit
from orts.utils import estimate

TAU = np.sqrt(2.0)


def _reference_recursion(batches):
    """OR-TS over arms ``0..K-1`` with arm 0 the reference: per batch, the mode
    over (contrasts, level) under the carried contrast Gaussian and a flat
    level, then the contrasts' marginal precision.  Returns the contrast mean,
    the contrast precision, the last level and the last objective."""
    K = len(batches[0])
    mean = np.zeros(K - 1)
    precision = (np.eye(K - 1) - np.ones((K - 1, K - 1)) / K) / TAU ** 2
    for batch in batches:
        n = np.array([b[0] for b in batch], dtype=float)
        s = np.array([b[1] for b in batch], dtype=float)

        def objective(w, n=n, s=s, mean=mean, precision=precision):
            eta = np.concatenate([[w[-1]], w[:-1] + w[-1]])
            d = w[:-1] - mean
            return (np.sum(s * np.logaddexp(0.0, -eta) + (n - s) * np.logaddexp(0.0, eta))
                    + 0.5 * d @ precision @ d)

        best = None
        for start_level in (-4.0, 0.0, 4.0):
            start = np.concatenate([mean, [start_level]])
            fit = minimize(objective, start, method="BFGS", options={"gtol": 1e-9, "maxiter": 5000})
            fit = minimize(objective, fit.x, method="Nelder-Mead",
                           options={"xatol": 1e-10, "fatol": 1e-13, "maxiter": 20000, "maxfev": 20000})
            if best is None or fit.fun < best.fun:
                best = fit
        w = best.x
        eta = np.concatenate([[w[-1]], w[:-1] + w[-1]])
        weight = n / (1.0 + np.exp(-eta)) / (1.0 + np.exp(eta))
        # information of the contrasts with the level profiled out (Schur complement)
        information = np.diag(weight[1:]) - np.outer(weight[1:], weight[1:]) / weight.sum()
        mean, precision = w[:-1], precision + information
    return mean, precision, w[-1], objective


def _package_state(batches):
    K = len(batches[0])
    bandit = LogisticBandit(reference="0")
    for batch in batches:
        assert bandit.update({str(i): list(v) for i, v in enumerate(batch)}) is True
    mu, sigma_inv = bandit.get_par([str(i) for i in range(1, K)] + ["0"])
    return bandit, mu, np.linalg.inv(sigma_inv)[:-1, :-1]


LOW_THEN_HIGH = [[[163, 3], [251, 8], [82, 4], [372, 10]],
                 [[296, 246], [34, 14], [37, 27], [184, 125]]]
COMPLETE_REFERENCE = [[[344, 81], [262, 122]], [[353, 59], [375, 60]],
                      [[301, 13], [389, 9]], [[245, 245], [245, 205]]]


@pytest.mark.parametrize("batches, contrasts", [
    (LOW_THEN_HIGH, [-1.282, -0.428, -0.768]),
    (COMPLETE_REFERENCE, [0.111]),
])
def test_mode_after_a_batch_with_rates_near_zero_or_one(batches, contrasts):
    """Event rates of a few percent followed by rates above one half, and a
    reference arm with events only: the returned mode is the objective's."""
    mean, precision, level, objective = _reference_recursion(batches)
    np.testing.assert_allclose(mean, contrasts, atol=2e-3)
    _, mu, covariance = _package_state(batches)
    np.testing.assert_allclose(mu[:-1], mean, atol=1e-4)
    np.testing.assert_allclose(mu[-1], level, atol=1e-4)
    np.testing.assert_allclose(covariance, np.linalg.inv(precision), rtol=1e-3)
    assert objective(mu) <= objective(np.append(mean, level)) + 1e-8


def test_state_moves_again_after_the_extreme_batch():
    """A batch after the extreme one is fitted from the right state."""
    batches = LOW_THEN_HIGH + [[[200, 20], [200, 25], [200, 30], [200, 22]]]
    mean, _, level, _ = _reference_recursion(batches)
    _, mu, _ = _package_state(batches)
    np.testing.assert_allclose(mu, np.append(mean, level), atol=1e-4)


def test_random_runs_with_extreme_rates_match_the_reference():
    rng = np.random.default_rng(20261228)
    for _ in range(40):
        K = int(rng.integers(2, 5))
        batches = []
        for _ in range(int(rng.integers(2, 5))):
            level = rng.choice([-5.0, -3.0, 0.0, 3.0, 5.0])
            rates = 1.0 / (1.0 + np.exp(-(level + rng.normal(0.0, 0.5, K))))
            n = rng.integers(30, 400, K)
            s = rng.binomial(n, rates)
            if 0 < s.sum() < n.sum():        # Algorithm 1 skips the others
                batches.append([[int(a), int(b)] for a, b in zip(n, s)])
        if not batches:
            continue
        mean, _, level, _ = _reference_recursion(batches)
        _, mu, _ = _package_state(batches)
        np.testing.assert_allclose(mu, np.append(mean, level), atol=2e-4)


def _reference_fit(mean, precision, obs):
    """Mode of one batch whose arms are all observed, the reference last."""
    n = np.array([o[0] for o in obs], dtype=float)
    s = np.array([o[1] for o in obs], dtype=float)
    mean, precision = np.asarray(mean, dtype=float), np.asarray(precision, dtype=float)

    def objective(w):
        eta = np.append(w[:-1] + w[-1], w[-1])
        d = w - mean
        return (np.sum(s * np.logaddexp(0.0, -eta) + (n - s) * np.logaddexp(0.0, eta))
                + 0.5 * d @ precision @ d)

    pooled = np.log(s.sum() / (n.sum() - s.sum()))
    fit = minimize(objective, np.append(mean[:-1], pooled), method="BFGS",
                   options={"gtol": 1e-10, "maxiter": 5000})
    fit = minimize(objective, fit.x, method="Nelder-Mead",
                   options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 40000, "maxfev": 40000})
    return fit.x, objective


def test_reference_arm_with_one_exposure_and_one_event():
    """The level cannot start from the reference arm's own rate: here that
    rate is 1 while the batch's is 3%, and the carried contrasts place it."""
    mean = [1.4699, 0.7080, 1.3556, -4.3719]
    precision = np.zeros((4, 4))
    precision[:3, :3] = [[67.6679, -4.6419, -61.8624],
                         [-4.6419, 10.5520, -5.1313],
                         [-61.8624, -5.1313, 68.2080]]
    obs = [[197, 6], [3, 0], [41, 0], [1, 1]]
    expected, objective = _reference_fit(mean, precision, obs)
    mu, _ = estimate((np.array(mean), precision), obs, [0, 0, 4], prior_covers_all=True)
    np.testing.assert_allclose(mu, expected, atol=1e-4)
    assert objective(mu) <= objective(expected) + 1e-9


def test_rates_near_one_with_large_counts():
    """At rates near 1 the objective must be summed without cancellation, or
    its last digits stop the fit short of the mode."""
    K = 6
    obs = [[43062, 43045], [21304, 21304], [13062, 13062],
           [49186, 49172], [47645, 47636], [15089, 15088]]
    precision = np.zeros((K, K))
    precision[:-1, :-1] = (np.eye(K - 1) - np.ones((K - 1, K - 1)) / K) / TAU ** 2
    expected, objective = _reference_fit(np.zeros(K), 0.5 * precision, obs)
    mu, _ = estimate((np.zeros(K), precision), obs, [K, K, K], discount=0.5, prior_covers_all=True)
    np.testing.assert_allclose(mu, expected, atol=1e-4)
    assert objective(mu) <= objective(expected) + 1e-9


def test_precision_is_not_clipped_at_a_large_level():
    """A rate of 2 in 100000 has log odds near -10.8; the information is the
    binomial one there, not the one at a clipped rate."""
    mu, sigma_inv = estimate((None, None), [[100000, 4], [100000, 2]], [1, 1, 2])
    np.testing.assert_allclose(mu, [np.log(4 / 99996) - np.log(2 / 99998), np.log(2 / 99998)], atol=1e-8)
    np.testing.assert_allclose(sigma_inv, [[4 * 99996 / 1e5, 4 * 99996 / 1e5],
                                           [4 * 99996 / 1e5, 4 * 99996 / 1e5 + 2 * 99998 / 1e5]], rtol=1e-8)


def test_a_fit_without_a_finite_mode_raises_and_is_not_stored():
    """A separated arm under a flat prior has no mode: ``estimate`` says so,
    and ``update`` leaves the state as it was."""
    with pytest.raises(RuntimeError, match="did not reach a mode"):
        estimate((None, None), [[100, 0], [100, 50]], [1, 1, 2])

    bandit = LogisticBandit()
    bandit.update({"A": [1000, 30], "B": [1000, 40], "C": [1000, 35]})
    mu, sigma_inv, arms = bandit.mu.copy(), bandit.sigma_inv.copy(), list(bandit.action_list)
    import orts.logisticbandit as module

    def no_mode(*args, **kwargs):
        raise RuntimeError("the batch fit did not reach a mode")

    original, module.estimate = module.estimate, no_mode
    try:
        with pytest.raises(RuntimeError, match="did not reach a mode"):
            bandit.update({"A": [1000, 30], "B": [1000, 40]}, remove_not_observed=True)
    finally:
        module.estimate = original
    assert list(bandit.action_list) == arms
    np.testing.assert_array_equal(bandit.mu, mu)
    np.testing.assert_array_equal(bandit.sigma_inv, sigma_inv)

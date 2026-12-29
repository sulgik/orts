# Changelog

## Unreleased

- `ContextualLogisticBandit` takes cells that are crosses of attributes
  (dicts, or tuples with `attributes=[...]`) and gives each attribute its own
  variance component, `attribute_sd`, before the cell residual
  (`interaction_sd`). The prior covariance is a sum of Kronecker terms, and
  every `"auto"` component is estimated by coordinate search over the
  marginal likelihood. Without attributes the results are unchanged.
- `allocate_cells_from_rows` and `batches_from_rows` take `cell` as a list of
  columns; each cell is then the tuple of their values.
- **Fix: under OR-TS, a first batch of one arm left its level in the prior of
  the next batch.** `LogisticBandit.update` makes the carried level flat
  before each fit, but skipped that step when the state held a single arm, so
  the level of that arm entered the next fit with its full precision, as it
  does under Full-TS. Example: `{"A": [200, 80]}` then
  `{"A": [500, 50], "B": [500, 60], "C": [500, 90]}` gave contrasts
  `B -0.58, C -0.11` against A and `P(C best) = 0.23`, where a fresh state
  gives `B 0.20, C 0.68` and `0.995`. The level now goes flat in that case
  too, and the arms that join a one-arm state get the symmetric prior
  itself rather than the fallback for a singular state, so the fit equals
  that of a fresh state. `odds_ratios_only=False` is unchanged: it still
  carries the level. A single-arm batch on a state that already holds
  contrasts was and is harmless.

## 2.5.1 (2026-12)

Fixes only, released from `release/2.5.1` on top of 2.5.0; the entries under
Unreleased above are not in it.

- **Fix: `LogisticBandit.update` could store a point far from the posterior
  mode.** The batch fit clipped rates to `[0.001, 0.999]` in the objective and
  log odds to ±9 in the gradient, so the two disagreed and were flat outside
  the clip, and the optimizer's result was stored without checking that it
  had converged. A batch whose fitted rates came near the clip could then
  leave a wrong state: rates of a few percent followed by rates above one
  half, or a reference arm with events only once contrasts were carried.
  Example: arms `[163,3] [251,8] [82,4] [372,10]` then
  `[296,246] [34,14] [37,27] [184,125]` gave contrasts
  `[1.31, 2.48, 7.92]` where the mode is `[-1.28, -0.43, -0.77]`, and later
  batches did not move it. The fit is now a damped Newton iteration on the
  unclipped objective (`np.logaddexp`), the precision is the binomial
  information at the unclipped rates, and a fit that reaches no mode raises
  `RuntimeError` and leaves the state as it was. Fits that were right before
  agree with the new ones to the old optimizer's tolerance, so allocations
  drawn from a seed can differ in late digits. `ContextualLogisticBandit` has
  its own fit and is not affected.
- **Fix: `diagnostics.batch_contrasts` clipped rates to `[0.001, 0.999]`.** A
  cell with a rate below 0.1% or above 99.9% got the log odds of the clip, so
  its level was wrong and a contrast between two such cells came out as
  zero. The log odds is now `log(events) - log(non_events)` exactly. Rates
  inside the clip are unchanged. `orts.logit` keeps its `eps` argument.

## 2.5.0 (2026-10)

- `allocate_from_rows`, `allocate_cells_from_rows`, `batches_from_rows` and
  `replay`: from a table of per-period counts (a list of dicts, a
  `sqlite3.Row` cursor, a pandas or polars DataFrame) to the next allocation,
  with no state kept between runs. The periods are folded in sorted order and
  arms and cells in name order, so the result depends only on the table, and
  `seed` makes a scheduled run reproducible.
- `examples/sql/period_counts.sql`, the query that builds that table from an
  exposure log and a conversion log, and `examples/from_warehouse.py`, which
  runs it end to end on SQLite. Only the SQLite version is tested.

## 2.4.0 (2026-10)

- `ContextualLogisticBandit` (experimental, not in the paper): OR-TS over
  discrete context cells. One logistic fit per batch with a fresh flat
  intercept per cell, the joint posterior of the arm-by-cell contrasts as
  the carried state, and a hierarchical prior tying the cells together.
  Its `interaction_sd` is re-estimated after each batch by marginal
  likelihood unless a number is given. With one cell it reproduces
  `LogisticBandit`.
- `benchmarks/growthbook/ctxbench.py` runs it against GrowthBook's own
  contextual bandit engine (`packages/stats-ts`).

## 2.3.1 (2026-09)

Package metadata only; the code is 2.3.0's.

- The 2026 paper is cited by its arXiv id,
  [2609.19709](https://arxiv.org/abs/2609.19709), in the README, the package
  docstring and the notebook, with an arXiv BibTeX entry and a `Paper (2026)`
  project URL. 2.3.0's PyPI page still called it a manuscript.
- Python classifiers for 3.9 to 3.14 and an `Issues` project URL.

## 2.3.0 (2026-09)

Caught up with the 2026 manuscript's symmetric-default revision, which makes
the proper contrast prior the paper's basic specification and states it as
what this reference implementation does.

**The default contrast prior changed.** `LogisticBandit()` now starts from
the symmetric proper prior of Supplement A — latent arm effects
`N(0, tau^2)` with Algorithm 1's `tau = sqrt(2)`, so every pairwise log-odds
contrast has prior sd 2, every arm prior winner probability `1/K`, and
neither depends on which arm is the reference. To reproduce 2.2 exactly,
pass `contrast_prior="flat"`.

The prior enters at R1, so it changes nothing until a batch has been seen.
The first batch still goes out on Algorithm 1's uniform start-up allocation,
whatever the prior is set to. What differs from 2.2 is every allocation
computed after a batch has been absorbed. Where events are plentiful the
data swamps the prior: at 30,000 exposures and about 300 events an arm, the
carried contrasts differ from the flat prior's by under 0.0002 in log odds.
The difference is large where a batch is sparse or an arm is separated,
because the default fits a batch the flat prior has no finite fit for and
has to skip.

- `contrast_prior` selects `"symmetric"` (default), `"flat"` (the historical
  zero-precision option) or `"independent"`; `arm_effect_prior_sd` is `tau`
  and `new_contrast_prior_sd` the independent option's scale. `init_scale`
  and `new_arm_scale` still work and map onto these, with a
  `DeprecationWarning`.
- An arm that joins after the first fit now enters through Supplement B's
  symmetric augmentation: it is drawn from the same `N(0, tau^2)` population
  as the incumbents and carries the retained latent centre at `tau^2 / K`,
  leaving the incumbents' pairwise posteriors and the state's reference
  invariance untouched. The paper no longer treats an informative new-arm
  prior as a separate option. `orts.priors` holds the construction.
- Under `contrast_prior="flat"` (or `decay=1`, which discards the carried
  evidence and re-enters the same condition) an arm with no carried evidence
  and only events, or only non-events, now raises `RuntimeError`: that fit
  has no finite mode, and 2.2 skipped the batch silently. The batch-level
  skip — no events or no non-events at all — still returns `False`.
- `query` is renamed `allocate`: A2 is "Allocate the next batch" and an
  `Allocation` is what comes back, whereas only A1 is the Thompson draw and
  `aggressive != 1` is not Thompson sampling at all. `contrast_draws` still
  exposes A1 on its own. `query` keeps working as a deprecated alias.
- Dropping arms from a state marginalizes them instead of conditioning on
  them. `_reexpress` mapped the precision directly, which is exact for a
  re-referencing or reordering but not when arms are dropped, so every subset
  call, `drop()` and `remove_not_observed` reported less uncertainty than the
  state holds (paper, Supplement A). The subset path now carries the
  covariance and keeps the flat directions flat.
- Paper cross-references throughout the package, examples, notebook and
  README updated to the current manuscript: decay is Section 5.1, the
  diagnostics Section 4.2, changing arm sets Section 6.1, the warm start
  Supplement D, and the stopping quantities, floors and `implied_decay`
  Supplement G.
- `docs/RESEARCH_PLAN.md` re-synced with the research repository: the
  pre-registration record now runs H1-H27, including the symmetric-default
  registrations (H13-H19c) that the paper's supplements cite.
- Separate experiment groups in one bandit (Supplement B). A batch that
  shares no arm with the state used to fail with a shape error; it now starts
  a group of its own -- a second state, with no covariance to the first,
  because no comparison links them. `groups()` lists them and `known_arms()`
  reports every arm held.
- The paper's bridge case is unaffected and needs nothing new: a batch that
  shares an arm with the state stays inside that group, and the newcomer
  joins by augmentation, which is how the joint posterior comes to carry a
  comparison never run directly.
- A batch serving arms of two separate groups raises `ValueError`. Joining
  states that were initialized independently, each with a contrast prior
  centred on its own arm set, is not a construction the paper gives, so the
  batch is refused rather than fitted on an invented one.
- An `allocate` may span groups: Supplement B's new-arm rule, read for a group
  rather than a single arm, gives each group traffic in proportion to its
  size and lets it allocate inside itself by its own winner probabilities.
  An arm with no posterior is a group of one, which is the rule exactly as
  the paper states it, so a call over one group and some brand-new arms
  behaves as before. Because "best" is defined only among arms a batch has
  compared, `p_best` and `expected_loss` are `nan` throughout a call that
  spans groups, so a stopping rule cannot read a ranking across them.
  `allocate()` with no arms covers every arm held. The single-state
  attributes (`mu`, `sigma_inv`, `action_list`, `contrasts()`, ...) report
  the primary group, which is the whole state in the usual one-group case.

## 2.2.0 (2026-09)

The zero-count rules of the paper's Algorithm 1 and Supplements A and C.

- First-fit check: under the flat contrast prior a first fit requires every
  arm to have both events and non-events; a separated first batch forms no
  state and `update` returns `False`. Until a fit has completed, `query`
  returns the uniform start-up allocation (`p_best` and `expected_loss` are
  `nan`) and `bandit.fitted` is `False`.
- `LogisticBandit(init_scale=tau)`: the symmetric proper initialization,
  `S_0 = tau^-2 (I - 11'/K)` on the contrasts, which fits a first batch
  with zero or complete cells.
- `LogisticBandit(new_arm_scale=s)`: a proper `N(0, s^2)` contrast prior for
  an arm that joins after the first fit.
- The batch-level skip (no events or no non-events) is unchanged.

## 2.1.0 (2026-09)

- `LogisticBandit.query(arms, ...)` is the action: name the arms that will
  be live in the next batch, in any order and independently of the state's
  arm set, and receive an `Allocation` with `shares`, `p_best`,
  `expected_loss` and `leader`, all from one set of draws. `win_prop()`
  returns `query(...).shares`; `expected_loss()` returns
  `query(...).expected_loss`.

## 2.0.0 (2026-09)

The repository is now the reference implementation of *Odds-Ratio Thompson
Sampling: A Specification and Design Guide for Contrast-Based Multi-Armed
Bandits* (Kim, 2026), which supersedes the 2020 preprint's code.

**Package.** Everything lives in the `orts` package (`from orts import
LogisticBandit, TSPar, DiscountedTSPar, diagnostics`). The root modules
`logisticbandit`, `ts` and `utils` remain as deprecated shims.

**LogisticBandit.**
- The state is kept in one canonical arm order (first seen, reference
  last; `reference=` picks the reference), so batches may name arms in any
  order or subset without re-expressing the state; a batch that does not
  expose the reference is fitted against an observed arm and mapped back.
  `contrasts()`, `level`, `set_reference()` and `drop()` read or re-base it.
- `update` returns `True`/`False` and skips a batch with no events or no
  non-events, whose posterior is improper under the flat intercept prior.
- `win_prop` gains `floor` (allocation floors after the power map) and an
  optional `rng` for reproducible draws; `contrast_draws` exposes step A1.
- `expected_loss` (expected loss of committing to an arm, in log-odds) and
  `contrast_sd` support stopping and dropping rules.
- `implied_decay` maps a measured excess contrast sd to the decay it implies.
- `LogisticBandit.from_beta_posteriors` warm-starts from an incumbent
  Beta-Bernoulli service.
- `remove_not_observed` now folds absent arms away through the reference
  transformation instead of dropping them from the fit silently.

**Baselines.** `DiscountedTSPar`: Beta-Bernoulli with geometric count
discounting, the forgetting baseline whose memory matches OR-TS's decay.

**Diagnostics.** `orts.diagnostics`: per-batch level and contrasts with
delta-method sampling variances, excess variance, the level-versus-contrast
ratio `R`, lag-one autocorrelation, sampling bands, implied decay.

**Removed.** `LinearBandit` (per-arm Gaussian Thompson sampling, unrelated to
the contrast state), the benchmark, coverage and type-check reports, and the
long-form tutorial. The 2020 synthetic runner and its archived outputs moved
to `archive/2020/`.

## 0.1.0 (2020)

Code accompanying Kim and Kim (2020), arXiv:2003.01905.

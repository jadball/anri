.. _theory_likelihood:

Fitting occupancies
===================

This chapter fits the occupancies :math:`f` of the linear model (:eq:`idx-linear`) to the histogram, first globally (one
occupancy per orientation, to choose the orientations), then per voxel.

Poisson likelihood
------------------

Each histogram bin is taken as Poisson with mean :math:`\mu_b = (A f)_b`. Maximising the likelihood is minimising the
deviance

.. math::
    :label: lik-deviance

    D(f) = 2 \sum_b \left[ d_b \log\frac{d_b}{\mu_b} - d_b + \mu_b \right],

which is zero for a perfect fit. In each bin its gradient is :math:`2(1 - d_b/\mu_b)`, zero at :math:`\mu_b = d_b`, and
its curvature :math:`2 d_b/\mu_b^2 > 0`.

**Definition:** twice the Poisson log-likelihood ratio to a perfect fit. **Proof** of its gradient:
``tests/theory/test_likelihood.py::test_deviance_gradient``, ``tests/theory/test_likelihood.py::test_deviance_code``.

**Code:** :func:`anri.index.occupancy.deviance`.

**Anri's choice:** the bins hold sums of pixel intensities, normalised to the monitor, not raw photon counts, so the
Poisson model is an approximation: it weights each bin by roughly the inverse of its intensity, which is what makes
weak spots count. Occupancies are non-negative, and Poisson-likelihood fitting keeps them so without constraints.

MLEM
----

The expectation-maximisation algorithm for this model [Dempster1977]_ is the MLEM update of emission tomography
[SheppVardi1982]_ [LangeCarson1984]_:

.. math::
    :label: lik-mlem

    f_{vq} \leftarrow f_{vq}\, \frac{\left[A^T (d / A f)\right]_{vq}}{\left[A^T \mathbf{1}\right]_{vq}}.

The update moves :math:`f_{vq}` by :math:`f_{vq}\, \partial\ell/\partial f_{vq} / [A^T\mathbf{1}]_{vq}`, with :math:`\ell`
the Poisson log-likelihood: its fixed points are the Karush-Kuhn-Tucker points of the maximum likelihood under
:math:`f \ge 0` (:math:`f_{vq}\,\partial\ell/\partial f_{vq} = 0`). After every update the model's total equals the
data's, :math:`\sum_b (Af)_b = \sum_b d_b`. Each update keeps :math:`f \ge 0`, never decreases the likelihood, and needs
one forward projection :math:`A f` and one back projection per iteration, which is all Anri can afford on billions of
peaks.

**Proof:** ``tests/theory/test_likelihood.py::test_mlem_fixed_point_is_kkt``,
``tests/theory/test_likelihood.py::test_mlem_keeps_total``. **Cited:** that it never decreases the likelihood
[Dempster1977]_ [LangeCarson1984]_.

**Code:** :func:`anri.index.occupancy.mlem`, :func:`anri.index.occupancy.forward`,
:func:`anri.index.occupancy.backward`.

Accelerating MLEM: SQUAREM
--------------------------

MLEM is slow where it matters: thin features (twins a voxel or two thick) and decoys that borrow intensity from real
grains converge long after the deviance flattens. Anri accelerates it with SQUAREM [VaradhanRoland2008]_: from :math:`f`, two
MLEM updates :math:`f_1` and :math:`f_2`, then the extrapolated point

.. math::
    :label: lik-squarem

    f' = f - 2a\,\vec{r} + a^2\,\vec{v}, \qquad
    \vec{r} = f_1 - f, \quad \vec{v} = f_2 - 2f_1 + f, \quad a = -\frac{\lVert \vec{r} \rVert}{\lVert \vec{v} \rVert},

and one more MLEM update from :math:`f'`.

**Cited:** [VaradhanRoland2008]_.

**Anri's choice** of safeguards: :math:`a \le -1`, so a step is never shorter than plain MLEM (at :math:`a = -1`,
:math:`f' = f_2`); :math:`f'` is kept above :math:`10^{-3} f_2`, since MLEM multiplies and an occupancy at zero could
never come back; and if :math:`f'` fits worse than :math:`f_1`, :math:`f_2` is kept instead of the update from
:math:`f'`. Either way the next iterate's deviance is at most :math:`D(f_1) \le D(f)`, since an MLEM update never raises
it. Uncapped, near convergence :math:`-a` grew to 50-60 and every step was refused, so after a step of length
:math:`L` is refused, :math:`-a` is capped at :math:`c = L/4` and :math:`u = L` is remembered. A step taken at the cap
raises it to :math:`\min(4c, \sqrt{c\,u})` and doubles :math:`u`, so an old refusal fades. Where the longest step the
deviance accepts stays between :math:`L/4` and :math:`L`, the caps run :math:`L/4, L/2, L`: at most one refusal in three
iterations. The rule before, the cap raised straight to :math:`4c`, went back to the length just refused, every second
iteration. A refused iteration keeps its two plain updates, so a refusal costs one update of three, not the iteration.
One iteration costs three MLEM updates and goes about as far as ten or more.

**Measured:** on 32 voxels with 4 candidates each (Poisson counts, ``test_squarem``'s problem, 60 iterations), the
rule before refused 16 steps, this rule 4. The deviance's excess over the best reached was 0.73 after 20 iterations
against 2.01 before, and an excess of 0.06 took about 40 iterations against 50. Halving on a refusal and doubling at
the cap refused 11; a memory fading by 1.25 instead of 2 refused 1, about as fast.

**Proof** of what Anri adds: ``tests/theory/test_likelihood.py::test_squarem_unit_step_is_two_updates``,
``tests/theory/test_likelihood.py::test_squarem_code``.

**Code:** :func:`anri.index.occupancy.squarem`.

Censored and saturated bins
---------------------------

The data are thresholded when they are segmented: only pixels above a cut are kept. A bin with no data is therefore
not a zero: every pixel in it was below the cut. Treating it as zero pulls the model down wherever faint parts of
peaks (the ends of an arc, tails) were cut. Anri takes an empty bin as the observation that its count was at most a
censoring level :math:`c` (counts per bin), and a bin holding a saturated pixel as the observation that its count was
at least its data :math:`d_b`. Their likelihoods are those of a Poisson count so censored, and MLEM's ratio becomes
the count's conditional expectation over the model (the EM step for censored data [Dempster1977]_):

.. math::
    :label: lik-censored

    \frac{d_b}{\mu_b} \;\to\;
    \begin{cases}
    d_b / \mu_b & \text{recorded,} \\
    \operatorname{E}[n \mid n \le c] / \mu_b = 1 - \dfrac{P(n = c)}{P(n \le c)} & \text{empty,} \\[2ex]
    \operatorname{E}[n \mid n \ge d_b] / \mu_b = 1 + \dfrac{P(n = d_b - 1)}{P(n \ge d_b)} & \text{saturated,}
    \end{cases}
    \qquad
    D_b = \begin{cases} -2 \log P(n \le c) & \text{empty,} \\ -2 \log P(n \ge d_b) & \text{saturated,} \end{cases}

with :math:`n \sim \text{Poisson}(\mu_b)`. Each ratio is :math:`1 - \tfrac{1}{2}\, \partial D_b / \partial \mu_b`, the
same relation as a recorded bin's, so the update and the deviance are one objective's: SQUAREM's safeguard compares
the function MLEM climbs. :math:`c = 0` gives a recorded zero (ratio 0, :math:`D_b = 2\mu_b`): plain Poisson MLEM, the
default.

**Proof:** ``tests/theory/test_likelihood.py::test_censored_em``, ``tests/theory/test_likelihood.py::test_censored_ratio_code``

**Code:** :func:`anri.index.occupancy.censored_ratio`, :func:`anri.index.occupancy.deviance`.

The censoring level is a count per bin measured from the data (:func:`anri.index.occupancy.censor_level`), not an
integer, so the probabilities are continued to real levels by the regularised incomplete gamma functions:

.. math::
    :label: lik-censored-gamma

    P(n \le c) = Q(c + 1, \mu), \qquad P(n \ge d) = P(d, \mu), \qquad
    \frac{\partial Q(a, x)}{\partial x} = -\frac{x^{a-1} e^{-x}}{\Gamma(a)},

exact for integer levels, so the hazard :math:`P(n = c)/P(n \le c)` keeps its form with
:math:`P(n = c) = \mu^c e^{-\mu}/\Gamma(c + 1)`.

**Proof:** ``tests/theory/test_likelihood.py::test_censored_gamma``

**Code:** :func:`anri.index.occupancy.censored_below`, :func:`anri.index.occupancy.saturated_above`.

Deep in a tail the regularised gammas underflow (below 1.2e-38 in float32, a model of a few hundred counts in an empty
bin). There, substituting :math:`u = x + t` in :math:`\Gamma(a, x) = \int_x^\infty u^{a-1}e^{-u}\,du` and expanding
:math:`(1 + t/x)^{a-1}` by Taylor's theorem,

.. math::
    :label: lik-censored-tail

    Q(c + 1, \mu) = P(n = c)\, S, \qquad S = \sum_{k \ge 0} \frac{c (c - 1) \cdots (c - k + 1)}{\mu^k},

where :math:`S` is a finite sum (exact) for an integer :math:`c`. For a real :math:`c` it is asymptotic: after
:math:`n \ge c` terms, Taylor's remainder :math:`\binom{c}{n}(1+\xi)^{c-n} (t/x)^n` has :math:`(1 + \xi)^{c - n} \in
(0, 1]`, so the error is the next term times a factor in :math:`(0, 1]`, and the code sums until the terms are below
float precision. For an integer :math:`c` the code uses the exact :math:`\log \sum_{j \le c} \mu^j / j!` (as
:math:`\log P(n \le c) + \mu`, which keeps the large :math:`-\mu` out of every difference between two models: the
likelihood ratio below).

**Proof:** ``tests/theory/test_likelihood.py::test_censored_tail_series``

For a saturated bin below :math:`\mu = d + 10\sqrt{d}`, the regularised lower gamma is computed from its convergent
series

.. math::
    :label: lik-saturated-series

    P(d, \mu) = P(n = d) \sum_{k \ge 0} \frac{\mu^k}{(d + 1) \cdots (d + k)},
    \qquad
    \frac{P(n = d - 1)}{P(n \ge d)} = \frac{d}{\mu\, T},

with :math:`T` the sum (each partial sum's derivative telescopes to the integrand :math:`x^{a-1}e^{-x}/\Gamma(a)` less
its last term). Its terms are positive and, past :math:`k = \mu - d`, fall by ratios :math:`r_k = \mu/(d + k + 1) < 1`
that keep falling, so what is left after a term :math:`t_k` is at most :math:`t_k\, r_k/(1 - r_k)`: the code sums
(compensated) until that is below float precision. The ratio then has no cancellation at all, and :math:`\log P`
only that of :math:`\log P(n = d)` (:eq:`lik-loader`) and of the terms' product recurrence (about one rounding per
term). Above :math:`d + 10\sqrt{d}`, :math:`P` is within :math:`10^{-23}` of 1 and is taken from the regularised gamma.

**Proof:** ``tests/theory/test_likelihood.py::test_saturated_series``, ``tests/theory/test_likelihood.py::test_geometric_remainder``

A saturated bin's :math:`d_b` can be :math:`10^5` counts, where :math:`\log P(n = d - 1) = (d-1)\log\mu - \mu -
\log\Gamma(d)` subtracts numbers of size :math:`10^6` to leave one of order 1: in float32 that ratio was 4.5 % wrong.
Anri computes it in a form without that cancellation,

.. math::
    :label: lik-loader

    \log P(n = k) = -\operatorname{bd0}(k, \mu) - \tfrac{1}{2}\log(2\pi k) - \operatorname{stirlerr}(k),
    \qquad
    \operatorname{bd0} = k \log\frac{k}{\mu} + \mu - k = (k - \mu)\,v + 2k \sum_{j \ge 1} \frac{v^{2j+1}}{2j + 1},

with :math:`v = (k - \mu)/(k + \mu)` (the series when :math:`|v| < 0.1`), and :math:`\operatorname{stirlerr}(k) =
\log\Gamma(k+1) - (k + \tfrac{1}{2})\log k + k - \tfrac{1}{2}\log 2\pi` from Stirling's series [DLMF2026]_ (5.11.1),
whose remainder for a real positive argument is bounded by the first omitted term [DLMF2026]_ (5.11(ii)): below
2.3e-16 for :math:`k \ge 15` with five terms.

**Proof:** ``tests/theory/test_likelihood.py::test_log_pmf_pieces``, ``tests/theory/test_likelihood.py::test_censored_code``

**Anri's choice:** the censoring level per bin stands in for the threshold, which acts per pixel: a bin's hidden counts
are at most :math:`c` only if no spot below the group rule's size hid more (:doc:`recording` has the per-pixel model).
The ratio and the deviance are exact for that observation; the level itself is the approximation.

A known background
------------------

A histogram of raw frames (:doc:`raw`) holds the background as well as the diffraction, and its background
:math:`b_B` is measured, not fitted: the model is :math:`\mu_B = (Af)_B + b_B`. Every formula above holds with this
:math:`\mu`; what changes is MLEM's step and what it keeps.

Split each count into its sources, :math:`d_b = \sum_j n_{bj} + n_{b0}`, with :math:`n_{bj} \sim
\operatorname{Poisson}(a_{bj} f_j)` from occupancy :math:`j` and :math:`n_{b0} \sim \operatorname{Poisson}(b_b)`
from the background, all independent. Given :math:`d_b`, the split is multinomial with shares
:math:`a_{bj}f_j/\mu_b` and :math:`b_b/\mu_b`, so :math:`\operatorname{E}[n_{bj} \mid d_b] = d_b\, a_{bj}
f_j/\mu_b`; the complete-data likelihood of :math:`f` is :math:`\sum_{b,j} n_{bj}\log(a_{bj}f_j) - a_{bj}f_j`, which
the expected counts maximise at

.. math::
    :label: lik-background

    f_j \leftarrow f_j\, \frac{\left[A^T\left(d / (Af + b)\right)\right]_j}{\left[A^T \mathbf{1}\right]_j},
    \qquad
    \sum_b \left(A f'\right)_b = \sum_b d_b\, \frac{(Af)_b}{(Af)_b + b_b}.

It is the EM step of this model [Dempster1977]_, so it never decreases the likelihood; its fixed points are the KKT
points, :math:`f_j [A^T(d/\mu - 1)]_j = 0`, as for :eq:`lik-mlem`. The model's signal no longer takes the data's total
after an update, only the share of each count its signal is expected to hold: with the background measured, the
data's total is not the occupancies' to explain. A bin with :math:`b_b > 0` has :math:`\mu_b > 0` whatever :math:`f`:
the likelihood ratio :eq:`lik-lr` is finite without its floor, and pricing finds no bin the model cannot reach.

**Proof:** ``tests/theory/test_likelihood.py::test_background_em`` (the conditional expectation, the M-step's
maximum; the update is :math:`f + f\,\nabla\ell/A^T\mathbf{1}` with :math:`\mu = Af + b`; the signal's total).

**Code:** :func:`anri.index.occupancy.mlem`, :func:`anri.index.orientations.fit` (their ``bg``). Both are fits, with no
level-2 check beyond the update's proof: ``tests/unit/index/test_raw.py`` checks that the deviance never rises, that
``bg = 0`` is the fit without one, and that the occupancies come out right on a known background.

Pricing's bound on the distance from the optimum (:eq:`ls-gap`) is derived for :math:`\mu = Af`: its dual bound has
no term for :math:`\sum_b \tilde\rho_b b_b`. With a background it is not reported (as for censored bins); the
certificate itself, no column scoring above :math:`1 + \epsilon`, holds as before.

The voxel fit's candidates are the first update from a uniform start (:eq:`lik-candidates`). Without background its
scale does not matter: from :math:`f = c\mathbf{1}`, :math:`c\,[A^T(d/(cA\mathbf{1}))]_j = [A^T(d/A\mathbf{1})]_j`,
the same for every :math:`c`. With one it does: the share of each count left to the signal,
:math:`cA\mathbf{1}/(cA\mathbf{1} + b)`, changes with :math:`c`, and so does the ranking. The start is therefore the
uniform occupancy whose signal holds the data's net total,

.. math::
    :label: lik-candidates-background

    f^{(1)}_j = c\,\frac{\left[A^T\left(d / (cA\mathbf{1} + b)\right)\right]_j}{\left[A^T\mathbf{1}\right]_j},
    \qquad
    c = \frac{\sum_b (d_b - b_b)}{\sum_b (A\mathbf{1})_b},

the update from where a fit that knew nothing else would start: total signal equal to total counts less the
background.

**Definition:** the start's scale. **Proof** that it matters only with a background:
``tests/theory/test_likelihood.py::test_candidates_scale``, ``tests/theory/test_likelihood.py::test_candidates_background_code``.

**Code:** :func:`anri.index.occupancy.candidates` (its ``bg``).

**Anri's rule:** no censoring with a background. Raw counts are recorded whatever their value, so every bin is a
Poisson count (:eq:`raw-sum`) and ``censor`` is 0.

.. _theory_global_fit:

The global orientation fit and the likelihood ratio
---------------------------------------------------

Before any voxel is fitted, the dty rows are summed and every orientation above chance completeness (:doc:`search`)
gets one global occupancy :math:`g_q`, by the same MLEM with SQUAREM (until converged, at most 1000 iterations by
default: below). Like the voxel fit it is intensity-aware and explains overlapping spots jointly. An orientation's
occupancy grows with its grain's volume, so orientations are kept not by how much there is of them but by how much the
fit needs them: the increase in deviance if that orientation alone were removed, the others fixed,

.. math::
    :label: lik-lr

    \Lambda_q = 2\sum_b \left[ d_b \log\frac{\mu_b}{\mu_b - g_q a_{qb}} - g_q a_{qb} \right],

over observed bins, with :math:`a_{qb}` the orientation's system entries (empty bins add their change in
:math:`D_b` of :eq:`lik-censored`). For an orientation that is not there, :math:`\Lambda_q` is about :math:`\chi^2` with one
degree of freedom [Wilks1938]_, so ``min_lr = 25`` is about 5σ. A small grain with clean spots scores well; a decoy that
only borrows intensity from real grains does not.

**Proof:** ``tests/theory/test_likelihood.py::test_likelihood_ratio_is_deviance_change`` (:math:`\Lambda_q =
D(\mu - g_q a_q) - D(\mu)`), ``tests/theory/test_likelihood.py::test_likelihood_ratio_code``. The code sums each
orientation's system entries (:eq:`idx-bilinear`'s corners of each prediction) per bin first, so entries that share a
bin give one term with :math:`a_{qb}` their sum (the check uses bins coarse enough that they do), and keeps
:math:`\mu_b - g_q a_{qb}` above :math:`10^{-6}\mu_b`, the drop in each term being the clipped model's.

**Anri's choice:** where :math:`q` alone explains a bin holding data (:math:`\mu_b = g_q a_{qb}`, :math:`d_b > 0`), :math:`\Lambda_q`
is infinite: no other orientation can explain those counts. The floor keeps it finite, for ranking and plots, at
:math:`2(d_b \log 10^6 - \mu_b)` for that bin, and :math:`2(\log 10^6 - 1) = 25.6`: one count that only :math:`q`
explains (:math:`\mu_b = d_b = 1`) keeps it at the default ``min_lr = 25``, as an infinite ratio would; more counts keep
it by more. **Proof:** ``tests/theory/test_likelihood.py::test_likelihood_ratio_floor``.

**Code:** :func:`anri.index.orientations.fit`, :func:`anri.index.orientations.select_by_likelihood`.

Two caveats on reading 25 as 5σ. An occupancy cannot be negative, so the null sits on the boundary and its
distribution is half :math:`\chi^2_1`, half zero [Chernoff1954]_: the tail is smaller than assumed. Holding the other
orientations fixed overstates :math:`\Lambda_q` where orientations share spots (refitted, the neighbours would take over some
of the intensity). Treat the threshold as a ranking with a sensible scale, not an exact significance.

**Anri's choice:** the ratio is computed with :math:`\log(1 + x)` rather than :math:`\log` of a ratio near 1: in single precision
the ratio for a weak orientation rounds to :math:`1 +` a few ulps, and times counts of :math:`10^6` that was noise of order 1 that
changed from run to run.

The voxel fit
-------------

The voxel fit has too many unknowns (voxels × kept orientations) to hold. Each voxel keeps :math:`K` candidates (128 by
default): those with the largest first MLEM update from unit occupancy,

.. math::
    :label: lik-candidates

    f^{(1)}_{vq} = \frac{\left[A^T\left(d / A\mathbf{1}\right)\right]_{vq}}{\left[A^T\mathbf{1}\right]_{vq}},

the MLEM update :eq:`lik-mlem` from :math:`f = \mathbf{1}`. It scores each orientation by how well its predicted spots
are lit, each bin down-weighted by how many (voxel, orientation) pairs could explain it.

**Proof:** ``tests/theory/test_likelihood.py::test_candidates_are_first_update``. Then MLEM with SQUAREM runs on the candidates of every voxel jointly.

**Code:** :func:`anri.index.occupancy.candidates`, :func:`anri.index.occupancy.fit_occupancy`.

**Coarse to fine**: the fit stage runs this fit level by level, the first on voxels sized to the orientations' error
and with every orientation as a candidate, the later ones on finer voxels and orientations, each voxel over what its
coarser neighbourhood held (:doc:`localsearch`).

A coarse row is the sum of :math:`g` rows: its dty their mean, its voxels :math:`g` times wider, the beam's flat top
:math:`(g - 1)` steps wider, its exposure the group's mean and its offset the group's exposure-weighted mean real dty
less its own (``tests/theory/test_likelihood.py::test_coarsen_rows_code``,
``tests/theory/test_likelihood.py::test_coarsen_scan_code``).

**Code:** :func:`anri.index.occupancy.inherit_candidates`, :func:`anri.index.data.coarsen_rows`,
:func:`anri.index.data.coarsen_scan`.

When to stop
------------

MLEM's update is the log-likelihood's gradient in a metric. With :math:`\ell = -D/2` (recorded, empty and saturated
bins alike, since every ratio of :eq:`lik-censored` is :math:`1 - \tfrac{1}{2}\partial D_b/\partial\mu_b`),
:math:`\partial\ell/\partial f_j = [A^T(\rho - 1)]_j` and the update moves :math:`f` by :math:`\Delta f =
\matr{M}^{-1}\nabla\ell`, :math:`\matr{M} = \operatorname{diag}([A^T\mathbf{1}]_j / f_j)`. So the deviance's
first-order decrease along one update is

.. math::
    :label: lik-converged

    \delta = -\nabla D \cdot \Delta f = 2\sum_j [A^T\mathbf{1}]_j\, \frac{\Delta f_j^2}{f_j} \ge 0,
    \qquad
    D - D^* = \frac{\delta}{2(1 - \rho)}, \quad \frac{\delta'}{\delta} = \rho^2
    \quad\text{(one mode)},
    \qquad
    D - D^* \le \frac{\sum_m \delta_m}{2(1 - \rho_{\max})}.

Near the optimum the deviance is quadratic, :math:`D - D^* = \vec{e}^T\matr{H}\vec{e}`, and MLEM contracts each mode
(an eigenvector of :math:`\matr{M}^{-1}\matr{H}`) by :math:`\rho`. Then :math:`\delta` is the deviance a mode has
left times :math:`2(1 - \rho)`, and two consecutive updates give :math:`\rho` from the ratio of their
:math:`\delta`. :math:`\delta` is a sum of non-negative terms: unlike the difference of two deviances (sums of
:math:`10^6` bins in float32), it has no cancellation.

**Proof:** ``tests/theory/test_likelihood.py::test_mlem_is_metric_gradient`` (the update is :math:`\matr{M}^{-1}\nabla\ell`
for the censored deviance; :math:`\delta` is the directional derivative), ``tests/theory/test_likelihood.py::test_remaining_deviance``
(one mode exactly; several modes bounded by the slowest), ``tests/theory/test_likelihood.py::test_remaining_deviance_code``.

**Code:** :func:`anri.index.occupancy.step_decrease`, :func:`anri.index.occupancy.remaining_deviance`,
:func:`anri.index.occupancy.squarem`.

Each SQUAREM iteration makes two plain updates, :math:`f \to f_1 \to f_2`, so each gives :math:`\rho^2 =
\delta_1/\delta_0` and the remaining deviance :math:`\hat{G} = \delta_1 / (2(1 - \rho))` at :math:`f_1`, which the
iteration's result improves on. The fit stops once :math:`\hat{G} \le r D` and the deviance itself fell by at most
:math:`r D` (or eight float32 ulps of :math:`D`, where that is larger) over the iteration, on two iterations running,
with :math:`D` the deviance after the iteration and :math:`r` the relative tolerance ``rtol``, by default
:math:`10^{-6}` (below: what a tolerance means, and why relative). The cost is one more reduction per update, brought
to the host with the deviance in one transfer.

**Anri's choice:** :math:`\hat{G}` is an estimate, not a bound. With several modes the measured :math:`\rho^2` is
the modes' mean weighted by their :math:`\delta`, below the slowest's, so the slowest mode's remainder is
underestimated, by up to the factor :math:`(1 - \rho)/(1 - \rho_{\max})`. It is worst just after a start, when the
fast modes dominate :math:`\delta`, and along near-null directions (near-duplicate orientations, :eq:`ls-start`),
where :math:`\rho_{\max} \to 1`. On a half-sample phantom it swung from 6 to 251 between successive iterations while
the deviance fell by tens to hundreds per iteration. Hence the deviance's own fall as a second condition, two
iterations running, and, after pricing, the rigorous bound :eq:`ls-gap` beside it. The two plain updates that measure
it are plain MLEM, but each SQUAREM iteration starts them afresh from an extrapolated point, the case just named: on
the global orientation fit of AP1_1 (L-PBF 316L), after 300 iterations, :math:`\hat{G}` read 100 to 600 between
iterations where 300 plain updates from the same point read a steady 1200 to 2200. The deviance
counts in the histogram's units (monitor-normalised sums of counts: the Poisson approximation above).

**Boundary modes.** The quadratic model above holds where the optimum is interior, :math:`f^*_j > 0`. A column whose
optimum is :math:`f^*_j = 0` (an orientation the data do not need: :eq:`ls-kkt` holds there with a score
:math:`S_j(f^*) = [A^T\rho]_j / n_j = 1 - \epsilon_j`, :math:`n_j = [A^T\mathbf{1}]_j`, :math:`\epsilon_j \ge 0`) is
not: the deviance's gradient does not vanish along it, and MLEM, :math:`f_j \leftarrow f_j S_j`, contracts it by
:math:`S_j`. At :math:`f_j = 0` the update's Jacobian has :math:`\partial f'_j / \partial f_k = S_j \delta_{jk}`, so
its eigenvalues are the interior modes' :math:`\rho` and the boundary columns' :math:`1 - \epsilon_j`. For one such
column, to first order in :math:`f_j`,

.. math::
    :label: lik-boundary

    D - D^* = 2 n_j \epsilon_j f_j, \qquad \delta_j = 2 n_j \epsilon_j^2 f_j, \qquad
    \frac{\delta'_j}{\delta_j} = 1 - \epsilon_j, \qquad
    \hat{G} = \frac{1 + \sqrt{1 - \epsilon_j}}{2}\,(D - D^*).

So :math:`\hat{G}` reads a boundary mode to within a factor between 1/2 and 1, exactly as :math:`\epsilon_j \to 0`,
but it falls only by :math:`1 - \epsilon_j` per update: about :math:`\ln(\hat{G} / r D) / \epsilon_j`
updates to converge. An orientation nearly as good as those it borrows its light from (:math:`\epsilon_j \ll 1`)
keeps the fit going long after everything else has converged. Wherever the optimum is sparse (the global fit's
hundreds of thousands of orientations, a voxel's candidates) such columns are to be expected.

**Proof:** ``tests/theory/test_likelihood.py::test_boundary_mode`` (the Jacobian at :math:`f_j = 0`; the gap's
first-order term from the gradient :math:`2 n_j (1 - S_j)`; :math:`\delta_j`, its ratio and :math:`\hat{G}`'s factor).

**Code:** :func:`anri.index.occupancy.remaining_deviance`, :func:`anri.index.occupancy.squarem`.

On AP1_1's global orientation fit after 300 SQUAREM iterations, 92.6 % of :math:`\delta` was in the 10669 columns
falling on two updates running, holding 0.017 % of the occupancy, with :math:`\epsilon` (weighted by :math:`\delta`)
:math:`7.2 \times 10^{-4}`: about 1400 updates per e-fold, matching the steady :math:`\rho^2 = 0.9992` of plain MLEM
from the same point. :math:`\delta` summed in float64 agreed with float32 to :math:`3 \times 10^{-7}`: the tail was
these columns, not rounding.

Setting a boundary column to 0 would end its tail at once, but no rule from two updates can tell it apart: an interior
column approaching its optimum from above also falls at a steady rate, :math:`1 - S` shrinking by its :math:`\rho`
per update, so where :math:`\rho \to 1` the two look the same. A rule that zeroed such columns, tried on a small
phantom, zeroed columns holding real occupancy; it is not used.

**What a tolerance means.** An absolute tolerance on :math:`\hat{G}` (``tol``, the rule before ``rtol``) is in the
deviance's units, and those are the data's. Scale every datum
and occupancy by :math:`\alpha > 0` (another monitor normalisation, another gain), :math:`A` fixed:

.. math::
    :label: lik-scale

    D_b(\alpha d_b;\, \alpha\mu_b) = \alpha\, D_b(d_b;\, \mu_b) \ \ \text{(recorded, and empty with } c = 0\text{)},
    \qquad
    f' \to \alpha f', \quad \delta \to \alpha\,\delta, \quad \rho \to \rho, \quad \hat{G} \to \alpha\,\hat{G}.

MLEM's update is homogeneous of degree 1 in :math:`(d, f)` together, so every iterate, SQUAREM's point (a combination
of updates with coefficients of degree 0) and :math:`\delta` scale with :math:`\alpha`. A fixed ``tol`` is therefore
a different stopping point on every dataset, while :math:`\hat{G}/D` and :math:`F/D` (:math:`F` the deviance's fall
over an iteration) do not depend on :math:`\alpha`. Censored and saturated bins break the scaling: their levels are
counts, and :math:`-2\log P(n \le c)` is not homogeneous (:math:`c = 1, \mu = 1` against :math:`c = 2, \mu = 2`
differ from a factor 2 by :math:`2\log\tfrac45`). A tolerance relative to :math:`D` is independent of the data's units
only as far as their terms are a small part of :math:`D`; in general it depends on :math:`\alpha` through them.

If the bins hold :math:`\kappa` times Poisson counts (:math:`\kappa` the unknown gain and normalisation), :math:`D =
\kappa D_{\text{counts}}`, and for a model right up to the noise :math:`D^*_{\text{counts}}` is about the number
:math:`N` of bins that carry information (each adds about 1 where it holds many counts, less where it holds few), so
:math:`\hat\kappa = D^*/N` (the quasi-Poisson dispersion). Then
:math:`\hat{G} \le r\,D` reads :math:`\hat{G}_{\text{counts}} \lesssim rN`: :math:`r` is the deviance still to fall
per bin, in units of the data's own dispersion. Systematic misfit (background, a missing phase) inflates
:math:`\hat\kappa`, and so loosens the rule where the model's own error is larger than what is left to fit. Data that
are exactly the model (a noise-free phantom) have :math:`D^* = 0`: as :math:`D \to 0`, :math:`\hat{G}/D` stays of
order 1 (all of :math:`D` is still to fall), so a relative rule is never met and such a fit runs to its cap. Test the
rule on counts.

**Proof:** ``tests/theory/test_likelihood.py::test_deviance_scales`` (the recorded and plain empty terms, the update,
:math:`\delta` and :math:`\hat{G}` symbolically; the censored counterexample exactly).

:math:`\hat{G}` is a ratio near :math:`0/0` where the modes are slow. With :math:`s = \sqrt{\delta_1/\delta_0}`,

.. math::
    :label: lik-ghat-cond

    \frac{\partial \ln\hat{G}}{\partial\ln\delta_1} = 1 + \frac{s}{2(1 - s)}, \qquad
    \frac{\partial \ln\hat{G}}{\partial\ln\delta_0} = -\frac{s}{2(1 - s)}, \qquad
    \left|\frac{\Delta\hat{G}}{\hat{G}}\right| \le \frac{\varepsilon_\delta}{1 - s},

to first order, with :math:`\varepsilon_\delta` the relative error of each :math:`\delta`. :math:`\delta` is a sum of
non-negative terms, so :math:`\varepsilon_\delta` is a few float32 roundings (measured :math:`3 \times 10^{-7}` on
AP1_1, above); at AP1_1's :math:`s^2 = 0.9992` the bound is :math:`8 \times 10^{-4}`, and it reaches 1 only where
:math:`1 - s` is down to :math:`\varepsilon_\delta`, where the code already returns :math:`\infty` for
:math:`\delta_1 \ge \delta_0`.

**Proof:** ``tests/theory/test_likelihood.py::test_remaining_deviance_condition``.

The deviance's fall over one SQUAREM iteration, :math:`F`, is at least the fall of its two plain updates (the
iteration ends no worse than :math:`f_2`). For one mode with gap :math:`G` at :math:`f`,

.. math::
    :label: lik-fall

    \hat{G} = \rho^2 G, \qquad F \ge G\,(1 - \rho^4) = (1 - \rho)(1 + \rho)(1 + \rho^2)\, G, \qquad
    \hat{G} \le \tau \ \Rightarrow\ \sum_m (1 - \rho_m)\,\rho_m^2\, G_m \le \tau\,(1 - \bar\rho),

where :math:`(1 + \rho)(1 + \rho^2)` rises from 1 to 4 on :math:`[0, 1]` and :math:`\bar\rho^2` is the
:math:`\delta`-weighted mean of the modes' :math:`\rho_m^2`. Both conditions bound :math:`(1 - \rho_m)G_m`, the rate at
which a mode's gap falls, and neither bounds :math:`G_m` itself as :math:`\rho_m \to 1`: no rule from two updates can.
They are not redundant: :math:`\hat{G}` is measured from plain updates at the extrapolated point, while :math:`F`
includes what the extrapolation gained, which is what goes on when SQUAREM is still moving along slow modes and
:math:`\hat{G}` under-reads them (AP1_1, above). The fall is a difference of two float32 deviances, resolved to a few
ulps of :math:`D`; 8 ulps are at most :math:`8 \cdot 2^{-23} D = 2^{-20} D \approx 9.5 \times 10^{-7} D`, so a floor
of 8 ulps on the fall binds only for a relative tolerance below :math:`2^{-20}`.

**Proof:** ``tests/theory/test_likelihood.py::test_fall_against_remaining`` (one mode's :math:`\hat{G}`, plain fall
and :math:`\delta_1`; the factor's range).

**Anri's choice:** the relative rule above, :math:`r = 10^{-6}` (``--rtol``, shared by the filter and the fit),
for every MLEM: the global orientation fit, the refinement's rounds, each level of the voxel fit and each refit after
pricing. :math:`10^{-6}` is just above the fall's float32 floor (:eq:`lik-fall`), so the rule is as tight as the fall
can be read. Read through the quasi-Poisson dispersion it leaves a deviance of about :math:`10^{-6} N` in counts to
fall, :math:`N` the informative bins: below :eq:`lik-lr`'s threshold of 25 for one orientation up to
:math:`N = 2.5 \times 10^7`, though spread over the whole map rather than on one orientation. It is
provisional: what the kept orientations and the populations still gain from :math:`10^{-4}` to :math:`10^{-6}` is to
be measured on experimental data. Every MLEM also has an iteration cap, 1000 SQUAREM iterations by default
(``--max-iter``, shared like ``--rtol``: the filter's fit, the refinement's rounds, each level and each refit), a
guard on cost only. ``n_iter`` None runs until converged, which a boundary tail can make thousands of iterations: on AP1_1 the
global fit's choice of orientations changed by 4 % from 20 to 300 iterations and 0.4 % from 100 to 300, while
:math:`\hat{G}` reached about 150 by 300; each level of the voxel fit costs about as much per iteration as the global
fit does in total.

**Filter:** a fit that reaches its iteration cap before the rule holds has stopped early. Early stopping keeps the
well-determined part of the occupancies and leaves the rest near its start: an implicit spectral filter, as in
emission tomography, where noise grows with iterations. Each fit logs whether it converged, in how many iterations,
:math:`\hat{G}` and :math:`\hat{G}/D`; the log is in the stage's provenance. A cap is a guard on cost, not a choice of
regularisation: raise it, never lower it, until every level converges.

What is left out
----------------

- **Regularisation**: none by design (:doc:`indexing`); an iteration cap, if given and reached before convergence, is
  a filter (above).
- **Uncertainties** of the occupancies: not computed.
- **Voxels outside the mask** (:doc:`populations`) are not fitted; their intensity has to go somewhere, and a mask that
  is too small piles it onto its edge.
- **Saturated bins' precision.** The ratio is exact to a few roundings at any count; :math:`\log P(n \ge d)` to about
  one rounding per series term (in float32 at most 1e-5 relative, at :math:`d = 300`, :math:`\mu = 1.3 d`), which
  only the deviance SQUAREM compares sees.

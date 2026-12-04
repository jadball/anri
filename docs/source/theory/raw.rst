.. _theory_raw:

The histogram from raw frames
=============================

The histogram of :doc:`indexing` (:eq:`idx-histogram`) is binned from the sparse pixels by default. Segmentation keeps
only pixels above a cut, so a bin of the sparse histogram is not a Poisson count: faint and smeared parts of peaks are
cut pixel by pixel, more at high angles (:doc:`recording`, the cut and the group rule), and a bin-level censoring
level cannot undo a per-pixel cut. This chapter bins the raw detector frames instead. Then every bin is an exact
Poisson count, nothing is censored, and the background, which the cut removed, is in the data and has to be in the
model: as a known offset, measured from the frames themselves.

Exact counts
------------

A raw frame holds the count :math:`n_{pj}` of every pixel :math:`p` in frame :math:`j`, Poisson with mean
:math:`\lambda_{pj}` and independent over pixels and frames (:eq:`rec-poisson`). A bin :math:`B = (r, e, o, k)` of
the histogram sums the measured pixels of the cell :math:`(r, e)` (those within ring :math:`r`'s tolerance, nearest
ring first, in :math:`\eta` bin :math:`e`, each pixel by its distortion-corrected centre, as :func:`anri.index.data.histogram`)
over the frames of the cell :math:`(o, k)` (omega bin by the frame's centre, row by the frame's dty), and

.. math::
    :label: raw-sum

    H_B = \sum_{p \in (r, e)} \sum_{j \in (o, k)} n_{pj} \sim \operatorname{Poisson}\Big(\sum_{p, j} \lambda_{pj}\Big),

since the generating function of a sum of independent counts is the product of theirs,
:math:`\prod_i e^{\lambda_i(s - 1)} = e^{(\sum_i \lambda_i)(s - 1)}`.

**Proof:** ``tests/theory/test_raw.py::test_sum_is_poisson``, ``tests/theory/test_raw.py::test_ring_cells_code``
(the cells), ``tests/theory/test_raw.py::test_bin_frames_code`` (the frames into bins).

**Code:** :func:`anri.index.raw.ring_cells`, :func:`anri.io.imaged11.reduce_raw_frames`, :func:`anri.index.raw.bin_frames`.

This holds as long as :eq:`rec-poisson` does: each photon counted once and no counting losses (pile-up), both open
questions of :doc:`recording`. Pixels masked by the detector mask (module gaps, dead pixels) are not measured: they
are in no cell, here and in the coverage of :eq:`idx-weight` alike. A pixel at the largest value of its integer type
in every frame of the sampled frames (below) is dead, and is added to the mask. A pixel at that value in some frames
is saturated there: with ``saturation`` given, its bins are recorded and taken as lower bounds, as for sparse data
(:eq:`lik-censored`).

The monitor in the model
------------------------

Frame :math:`j` is taken at the flux :math:`x_j = M_j / M_{\text{ref}}` (:eq:`rec-cell`, :math:`M_{\text{ref}}` the
monitor's mean over the frames). Sparse data are normalised by dividing each value by :math:`x_j`
(:eq:`rec-monitor`), and a count so divided is no longer Poisson: :math:`n/x` has mean :math:`\lambda/x` and variance
:math:`\lambda/x^2`, their ratio :math:`1/x`. Raw counts stay counts, and the flux goes into the model. With
:math:`\lambda_{pj} = x_j \lambda^\circ_{pj}`, :math:`\lambda^\circ` the light at the reference flux,

.. math::
    :label: raw-exposure

    \mu_B = \sum_{j \in (o, k)} x_j \Lambda^\circ_j
    = \bar{x} \sum_j \Lambda^\circ_j + \sum_j (x_j - \bar{x})(\Lambda^\circ_j - \bar\Lambda^\circ),
    \qquad
    X_{ok} = \frac{1}{n_{\text{med}}} \sum_{j \in (o, k)} x_j,

with :math:`\Lambda^\circ_j = \sum_{p \in (r, e)} \lambda^\circ_{pj}` the bin's light in frame :math:`j`, bars the
means over the bin's frames, and :math:`n_{\text{med}}` the median number of frames per (row, omega bin) with frames.
The model's unit of exposure is a bin of :math:`n_{\text{med}}` frames at the reference flux, as the exposure of fly
and helical scans (:func:`anri.index.data.dty_offsets`): the model's :math:`\mu_B` is :math:`X_{ok}` times the light
of such a bin. That is exact when the flux or the light is the same in every frame of the bin, and wrong by the
covariance term otherwise: at most :math:`\max_j|x_j - \bar{x}|\, \sum_j |\Lambda^\circ_j - \bar\Lambda^\circ|`. A
bin is one or two frames, and the flux changes over minutes, not frames.

**Proof:** ``tests/theory/test_raw.py::test_monitor_exposure`` (the divided count's mean and variance; the
decomposition, exactly), ``tests/theory/test_raw.py::test_exposure_code``.

**Code:** :func:`anri.index.data.dty_offsets` (its ``frame_weight``).

Without a monitor, :math:`x_j = 1` and :math:`X_{ok}` is the frames over the median, as before.

The background
--------------

Air scatter, Compton scattering in the sample, thermal diffuse scattering and fluorescence above the detector's
threshold add counts to every pixel; between the rings of z45 of Ni_ST_B (65.35 keV) about 0.03-0.07 counts per pixel
and frame. The segmentation cut removed them from sparse data. In a raw bin they are a known offset :math:`b_B` in
the model, :math:`\mu_B = (A f)_B + b_B`, measured from the frames, not fitted with the occupancies, which would let it
absorb the model's errors. It is

.. math::
    :label: raw-background

    b_B = \sum_{j \in (o, k)} \sum_t \ell_j(t)\, g_e(t)\, N_{re,t},
    \qquad
    \sum_e N_{e,t}\, g_e(t) = N_t,

with :math:`t` bins of :math:`2\theta` of width :math:`h`, :math:`N_{re,t}` the measured pixels of cell :math:`(r, e)`
in bin :math:`t`, :math:`N_{e,t}` those of the whole :math:`\eta` bin and :math:`N_t` those of the whole ring of
:math:`2\theta` bin :math:`t`; :math:`\ell_j(t)` frame :math:`j`'s background per pixel at :math:`2\theta = t`,
averaged over :math:`\eta`, and :math:`g_e(t)` its relative size in :math:`\eta` bin :math:`e`.

**Definition:** the background's model. **Proof** of the normalisation's consequence (the model's sum over
:math:`\eta` is :math:`\ell_j(t) N_t`, what the frame's profile measures): ``tests/theory/test_raw.py::test_eta_shape_sums``,
``tests/theory/test_raw.py::test_cell_background_code``.

**Code:** :func:`anri.index.raw.cell_kernel`, :func:`anri.index.raw.cell_background`.

**Anri's choice:** the background is separable: its shape in :math:`\eta` does not change with omega or the row,
:math:`\lambda^{\text{bg}}_{pj} = \ell_j(2\theta_p)\, G(2\theta_p, \eta_p)`. Each frame has its own profile in
:math:`2\theta` (the sample's own scattering grows with the path lit in it, which changes with omega and the row);
the :math:`\eta` shape (polarisation, absorption of the scattered beam in the sample, shadowing) is measured once, from
many frames. Within a bin of :math:`2\theta` the background is taken at the bin's centre; with :math:`h = 0.02°` and a
background smooth over a degree, the midpoint rule's error, :math:`h^2 \ell''/24` per pixel, is negligible. The
flank estimate (below) checks the separable model per (ring, :math:`\eta` bin).

Measuring the profile: lines are narrow, the background is wide
---------------------------------------------------------------

Each frame's counts are summed over :math:`\eta` in bins of :math:`2\theta`, the profile :math:`P_{jt}` over
:math:`N_t` pixels. The background is the smooth part of it: a cubic B-spline in :math:`2\theta` with knots ``bg_knot``
apart (1° by default), :math:`\ell_j = \mathbf{B} c_j`, fitted by weighted least squares on the bins not excluded,

.. math::
    :label: raw-profile-fit

    \hat{c}_j = \arg\min_c \sum_{t \notin X_j} w_t \big(P_{jt} - N_t (\mathbf{B}c)_t\big)^2
    = (\matr{M}^T \matr{W} \matr{M})^{-1} \matr{M}^T \matr{W} \vec{P}_j, \qquad
    \matr{M} = \operatorname{diag}(N_t)\, \mathbf{B},

with :math:`\matr{W}` the weights on the kept bins (0 on the excluded set :math:`X_j`). If the kept bins hold
background only, :math:`\operatorname{E}[P_{jt}] = N_t(\mathbf{B}c)_t` there, and :math:`X_j` and :math:`\matr{W}`
do not depend on :math:`\vec{P}_j`, the estimate is unbiased, :math:`\operatorname{E}[\hat{c}_j] = c`, whatever the
weights. The weights are the inverse Poisson variances of a typical frame, :math:`w_t = 1/(N_t \bar\ell(t))`, from
the sampled frames' profile (below, itself fitted with weights :math:`1/N_t`): fixed, not refitted from the frame
itself.

**Proof:** ``tests/theory/test_raw.py::test_profile_fit_unbiased`` (the normal equations' solution, its expectation,
symbolically). :func:`anri.index.raw.fit_profiles` is an estimator, with no level-2 check: it is tested on profiles
with a known background and lines (``tests/unit/test_raw.py``).

**Code:** :func:`anri.index.raw.spline_basis`, :func:`anri.index.raw.fit_profiles`.

Lines are excluded by width, not by position, so that no list of phases is needed. Diffraction lines are narrow (the
rings' widths, :math:`\lesssim 0.5°` in :math:`2\theta`); the background varies over degrees. :math:`X_j` holds:

- every ring of the indexed phase in the profile's range: within its tolerance plus a bin for the rings used, within
  the largest tolerance for the others;
- every bin whose count stands above the fit by :math:`z = 3` standard deviations plus 2 % of the fit,
  :math:`P_{jt} - N_t\ell_j(t) > 3\sqrt{N_t \ell_j(t)} + 0.02\, N_t \ell_j(t)`, and the bins within the largest ring
  tolerance of it, refitted until :math:`X_j` no longer grows (at most ten times; a bin once excluded stays excluded,
  so the set only grows and settles; frames still growing at the last refit are logged). This removes another
  phase's lines and spots, and the tails of bright spots, wherever they are.

**Anri's choice:** the 2 % floor. A count test alone cannot tell a line from the spline's own misfit once the counts
are high: the profile summed over the 4320 sampled frames of z45 holds about :math:`5 \times 10^5` counts per bin,
where :math:`3\sigma` is 0.4 % of the background. Without the floor, every bin the spline missed by more than that was
excluded with its neighbours, the exclusion spread until no bin was left, and the background came out 0. In one
frame (about 200 counts a bin) the :math:`3\sigma` term is 21 % and the floor adds 2 %. The price: lines fainter
than 2 % of the background, besides those under :math:`3\sigma`, stay in it. The log gives the sampled profile's
relative misfit on the kept bins beside its Poisson part. Where the exclusion leaves a spline without data in a frame,
that frame's background is the sampled frames' mean profile scaled by one amplitude, fitted on its kept bins (the
number of such frames is logged); in the mean profile itself the stage refuses.

The second rule depends on the data, and takes the upward fluctuations of the background with the lines. For a
Gaussian count of standard deviation :math:`\sigma`, a cut at :math:`z` keeps the mean

.. math::
    :label: raw-clip-bias

    \operatorname{E}[Z \mid Z \le z] = -\frac{\varphi(z)}{\Phi(z)}, \qquad -0.00444\,\sigma \text{ at } z = 3,

with :math:`\varphi` and :math:`\Phi` the standard normal density and distribution. Averaged over the bins of a knot
interval, the background is low by :math:`0.0044\,\sigma`, with :math:`\sigma = \sqrt{N_t \ell}`: :math:`0.0044/\sqrt{N_t
\ell}` of itself: :math:`3 \times 10^{-4}` at 200 counts per bin. A bin of the neighbourhood excluded with it carries no bias: its
count is independent of the one that excluded it.

**Proof:** ``tests/theory/test_raw.py::test_clip_bias`` (the truncated mean, exactly; its value at 3).

What the width rule cannot remove: lines fainter than :math:`3\sigma` of a profile bin (they raise :math:`\ell` by
their counts spread over a knot interval), and a continuum of overlapping lines, which at high :math:`2\theta` looks
like background. A knot interval with no bin left after the known rings' exclusion would make the fit singular: the
histogram stage refuses such a set of rings (fewer rings, or a smaller ``bg_knot``).

The :math:`\eta` shape :math:`g_e` comes from the sampled frames (the same frames the ring tolerances are measured
on, :func:`anri.index.data.sample_groups`). Their profile summed over :math:`\eta` is fitted as above, giving the mean
rate per pixel :math:`\bar\ell(t)`; then each :math:`\eta` bin's profile, with the same exclusions, as that rate
times a quadratic in :math:`2\theta`, :math:`R_e(t) = \bar\ell(t)(a_e + b_e u + c_e u^2)`, :math:`u` running from -1
to 1 over the profile's range, and

.. math::
    :label: raw-eta-shape

    g_e(t) = \frac{R_e(t)\, N_t}{\sum_{e'} N_{e',t} R_{e'}(t)},

which meets the normalisation of :eq:`raw-background`.

**Anri's choice:** three numbers per :math:`\eta` bin, not a spline each. What changes the background with
:math:`\eta` (polarisation, absorption of the scattered beam in the sample) changes slowly with :math:`2\theta`, and an
:math:`\eta` bin cut by module gaps or the detector's edge has too few pixels off the rings to fix a spline of its own:
on a synthetic detector half off the edge, free splines made :math:`g` reach :math:`4 \times 10^6`. An :math:`\eta`
bin with no measured pixel off the rings gets :math:`g_e = 1` (logged). Sharp shadows (a beamstop's arm, a sample
holder) are not modelled.

**Definition:** the :math:`\eta` shape. **Proof** of the normalisation: ``tests/theory/test_raw.py::test_eta_shape_sums``,
``tests/theory/test_raw.py::test_eta_shape_code``.

**Code:** :func:`anri.index.raw.eta_shape`.

**The flank estimate**, a check: per (ring, :math:`\eta` bin) and frame, the counts of the bands between one and two
tolerances on each side of the ring, per pixel, times the ring cell's pixels. It needs clean flanks and no other
phase's lines in them, which is why it is not the estimator; where those hold, it and :eq:`raw-background` should
agree to their noise.

**Code:** :func:`anri.index.raw.flank_cells`; the histogram stage writes the estimate as ``H_flank``, binned as ``H``.

The lit map with a background
-----------------------------

With a background, every bin of the raw lit histogram holds counts, and "lit" can no longer be "above a fraction of
the median" (:doc:`search`). A bin is lit when its count is unlikely under the background alone:

.. math::
    :label: raw-lit

    \text{lit} \iff P(n \ge H_B \mid n \sim \operatorname{Poisson}(b_B)) = P(H_B, b_B) < \alpha \quad (H_B \ge 1),

:math:`P` the regularised lower incomplete gamma function (:eq:`lik-censored-gamma`). :math:`\alpha` is the share of
background-only bins taken as lit, the search's ``lit_alpha`` (:math:`10^{-3}` by default); the chance completeness of
the search counts them with the rest (:doc:`search`).

**Definition:** the lit test (``tests/theory/test_raw.py::test_lit_code``). **Code:** :func:`anri.index.search.lit_map`.

What is left out
----------------

- **The fit with the background**: the later stages take :math:`b_B` as a known offset, :math:`\mu_B = (Af)_B + b_B`,
  and no censoring (to be written in :doc:`likelihood`; not built yet).
- **Pile-up, double counting**: as :doc:`recording`.
- **The background's statistical error**: :math:`\ell_j` is fitted from about :math:`10^5` counts per frame, so its
  relative error is of order :math:`10^{-2}` per knot interval, below the bins' own Poisson error.
- **A background that is not separable** in :math:`\eta` and frame (above): checked, not modelled.

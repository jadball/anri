.. _theory_lattice:

Each phase's lattice from the powder pattern
============================================

A literature CIF's lattice is only approximate for a given sample: alloying, temperature and processing move it by
parts per thousand to a percent, as much as a ring's width or more. Before indexing, each phase's lattice is fitted to
the whole scan's powder pattern (:mod:`anri.index.lattice`, the ``powder`` stage's file), and a new CIF is written with
only the cell changed (:ref:`theory_phases_defined`, :func:`anri.io.phases.write_cif`). The later stages read that CIF.

Where a line falls
------------------

A reflection :math:`\vec{h}` of a phase with reciprocal metric :math:`\matr{G}^* = \matr{B}^T\matr{B}` (:eq:`frm-B`)
has :math:`d^{*2} = |\matr{B}\vec{h}|^2 = \vec{h}^T\matr{G}^*\vec{h}`, and by :eq:`dif-bragg`

.. math::
    :label: lat-tth

    2\theta_{\vec{h}} = 2 \arcsin\left(\frac{\lambda}{2} \sqrt{\vec{h}^T\matr{G}^*\vec{h}}\right).

**Proof:** ``tests/theory/test_frames.py::test_B_matrix`` (:math:`\matr{B}^T\matr{B} = \matr{G}^*`),
``tests/theory/test_lattice.py::test_two_theta_code``.

**Code:** :func:`anri.index.lattice.two_theta`.

The lattices a space group allows
---------------------------------

Equivalent reflections have the same :math:`d`: a rotation part :math:`\matr{R}` of the space group takes
:math:`\vec{h}` to :math:`\matr{R}^T\vec{h}` (:eq:`cry-laue`), and :math:`(\matr{R}^T\vec{h})^T\matr{G}^*(\matr{R}^T\vec{h})
= \vec{h}^T\matr{R}\matr{G}^*\matr{R}^T\vec{h}`. So the reciprocal metrics the space group allows are the symmetric
matrices :math:`\matr{X}` with :math:`\matr{R}\matr{X}\matr{R}^T = \matr{X}` for every :math:`\matr{R}`, a linear
space :math:`V`. Averaging over the group's :math:`n` distinct rotation parts,

.. math::
    :label: lat-project

    \Pi(\matr{X}) = \frac{1}{n} \sum_{\matr{R}} \matr{R}\matr{X}\matr{R}^T,

maps every symmetric matrix into :math:`V` (:math:`\matr{R}'\Pi(\matr{X})\matr{R}'^T` is the same average, over
:math:`\matr{R}'\matr{R}`, which runs over the group again) and keeps every matrix of :math:`V`, so :math:`V` is its
range. Its dimension is the number of free lattice parameters: 1 for the cubic classes, 2 for the hexagonal, trigonal
(hexagonal axes) and tetragonal, 3 for mmm, 4 for 2/m and 6 for -1.

**Proof:** ``tests/theory/test_lattice.py::test_project`` (for a space group of each Laue class: :math:`\Pi(\matr{X})`
kept by every operation, :math:`\Pi` idempotent, and the dimension of its range).

Anri takes as a basis the projections
:math:`\matr{X}_k = \Pi(\matr{S}_{ij})` of the elementary symmetric matrices, in the order :math:`(ij) = (00), (11),
(22), (12), (02), (01)`, keeping each one independent of those before it, and writes

.. math::
    :label: lat-metric

    \matr{G}^*(\vec{p}) = \sum_k p_k\, \matr{X}_k, \qquad 2\theta_{\vec{h}} = 2\arcsin\left(\frac{\lambda}{2}
    \sqrt{\vec{q}_{\vec{h}} \cdot \vec{p}}\right), \quad q_{\vec{h}k} = \vec{h}^T\matr{X}_k\vec{h}.

For the hexagonal classes the basis is the :math:`a^*` part and the :math:`c^*` part, so :math:`\vec{p}` is
:math:`(a^{*2}, c^{*2})` up to fixed factors: a fit within :math:`V` cannot give :math:`a \ne b`.

**Proof:** ``tests/theory/test_lattice.py::test_metric_basis_code`` (the basis is :eq:`lat-project` of the first
independent :math:`\matr{S}_{ij}`, as many as the dimension of :math:`V`), ``tests/theory/test_lattice.py::test_two_theta_code``.

**Code:** :func:`anri.crystal.lattice.metric_basis`.

**Lines.** Two reflections with the same :math:`\vec{q}_{\vec{h}}` fall at the same :math:`2\theta` for every lattice
the space group allows: equivalent reflections, and coincidences such as 333 and 511 of a cubic phase. They are one
line, with one intensity, since no lattice separates them. Reflections that coincide only at one lattice (a
hexagonal phase's at one :math:`c/a`) are separate lines. The entries of :math:`\matr{X}_k` are integers over
:math:`n`, so lines are grouped exactly, on the integers :math:`n\,\vec{q}_{\vec{h}}`.

**Definition:** a line (``tests/theory/test_lattice.py::test_lines_code``: the 101 form of a hexagonal phase is one
line of 12 reflections, 333 and 511 of a cubic phase one line).

**Code:** :func:`anri.index.lattice.lines`.

The pattern
-----------

The powder pattern :math:`y_b`, intensity per steradian per frame in 2θ bins :math:`[t_b, t_b + \Delta)`, with its esd
:math:`\sigma_b` (the spread over :math:`\eta`, :func:`anri.index.data.powder_pattern`), is modelled as

.. math::
    :label: lat-model

    \mu_b = \sum_{P} \sum_{\ell \in P} \frac{I_\ell}{\Delta} \int_{t_b}^{t_b + \Delta}
    \phi\big(t - 2\theta_\ell(\vec{p}_P) - \delta_\ell;\ \sigma_P(\theta_\ell)\big)\,\mathrm{d}t
    + \sum_{j=0}^{J} c_j\, T_j(x_b),

with :math:`\phi` the unit Gaussian of standard deviation :math:`\sigma_P^2(\theta) = s_{0P}^2 + w_P\tan^2\theta`,
:math:`T_j` the Chebyshev polynomials on the fitted range mapped to :math:`x \in [-1, 1]`, a free area
:math:`I_\ell \ge 0` per line and :math:`\delta_\ell = 0` (but see below). The bin integral is a difference of error functions. Only bins whose
ring is measured over at least a share ``min_coverage`` of its solid angle are fitted.

**Definition:** the model fitted (``tests/theory/test_lattice.py::test_model_code``: the bin integral of a Gaussian,
and the model against it).

**Code:** :func:`anri.index.lattice.model`.

:math:`\vec{p}_P`, the widths, the areas and the background minimise

.. math::
    :label: lat-chi2

    \chi^2 = \sum_b \left(\frac{y_b - \mu_b}{\sigma_b}\right)^2,

by Levenberg-Marquardt with the areas kept non-negative (below), until the Gauss-Newton decrease still to come,
:math:`\vec{g}^T(\matr{J}^T\matr{J})^{-1}\vec{g}` with :math:`\vec{g} = \matr{J}^T\vec{r}` (:math:`\vec{r}` the
residuals of :eq:`lat-chi2`, :math:`\matr{J}` their Jacobian, both over the parameters not held at zero), is at most
:math:`10^{-4}\,\chi^2/(N - m)`.
The esds are those of :math:`(\matr{J}^T\matr{J})^{-1}\chi^2/(N - m)` over the parameters not held at zero,
:math:`N` bins and :math:`m` free parameters, carried to the lattice parameters through
:math:`\matr{G} = (\matr{G}^*)^{-1}` (:func:`anri.crystal.lattice.mt_to_lpars`).

**Definition:** weighted least squares, the bins' esds as weights.

**Code:** :func:`anri.index.lattice.fit`. A least-squares fit, so it has no check at the level of the maths: its unit
tests (``tests/unit/index/test_lattice_fit.py``) recover known lattices from patterns made by ``model``.

**Anri's choice:** free areas. A scan's few hundred to a few thousand grains are not a powder, and a CIF's atoms are
approximate, so the areas are not computed from structure factors: only the positions carry the lattice. Lines of
two phases that overlap share their light freely, and are placed by each phase's other lines.

**Anri's choice:** non-negative areas, by an active set. An area at zero whose gradient :math:`g_\ell` is positive
(:math:`\chi^2` would fall only by making it negative) is held at zero for the step: its row and column of
:math:`\matr{J}^T\matr{J}` and its :math:`g_\ell` are dropped, the step is solved for the rest, and areas the step
takes below zero are set to zero. At convergence every area is positive with :math:`g_\ell = 0`, or zero with
:math:`g_\ell \ge 0`: the Karush-Kuhn-Tucker conditions of the bounded problem. A negative area is light taken away,
which no line gives; free in sign, a line where the data have none (a phase's line in another's gap, a line of a
phase at a wrong scale) goes negative to cancel its neighbours' tails, and the start's grid (below) then cannot tell a
right scale from a wrong one. Not a square (:math:`I_\ell = u_\ell^2`): its derivative vanishes at zero, so a line
whose area has gone to zero never comes back. The esds of the other parameters are conditional on the areas held at
zero, which get no esd (0 in the output).

**Anri's choice:** the stopping rule. In the quadratic model the minimum is :math:`\vec{g}^T(\matr{J}^T\matr{J})^{-1}\vec{g}`
below the current :math:`\chi^2`, and a distance :math:`\Delta\chi^2` from the minimum puts the parameters within
:math:`\sqrt{\Delta\chi^2\,(N - m)/\chi^2}` of their esds (which are scaled by :math:`\chi^2/(N - m)`): the fit stops
within a percent of an esd. At the start's coarse widths, where the model is wrong on purpose, that is a percent of
an esd as large as the misfit makes it. A rule on the decrease of an accepted step instead stops wherever a damped step
is small. Only the areas are bounded, and the rule is taken over the parameters not held: :math:`w_P` may be negative
(lines narrowing with angle), and a step giving a negative :math:`\sigma^2` is refused.

**Anri's choice:** a Gaussian of a width per phase that changes with :math:`\tan\theta` (a spread of strain widens a
line by :math:`2\varepsilon\tan\theta`). The positions are what the fit is for, and a symmetric profile puts a
symmetric line's position at its centre whatever its shape; an asymmetric line's position is biased (below).

**Starting point.** A line moves by :math:`2\theta\,\Delta d / d` for a relative error :math:`\Delta d/d` of the
lattice: a CIF 0.5 % out moves a line at 16° by 0.08°, many times its width, and a least-squares fit from there finds
nothing. So the fit starts coarse, on blurred data. At a level :math:`k` (8, 4, 2, 1) the pattern is convolved with
a Gaussian of standard deviation :math:`\texttt{width}\sqrt{k^2 - 1}` (none at :math:`k = 1`), over the bins
measured, and the model's widths are fixed at :math:`k` times ``width``: Gaussian variances add, so lines as wide as
``width`` are, blurred, as wide as the model's. Each phase in turn is scaled by :math:`s`
(:math:`\vec{p}_P \to \vec{p}_P / s^2`) on a grid over ``scale_range`` at level 8, with the areas (non-negative) and
background fitted at each :math:`s`; the best is kept. Then Levenberg-Marquardt is run at levels 8, 4, 2 and 1, each
from the last, and then on the data as measured with the widths free. Only the last fit is reported: the levels make
the start, not the result, and a level that reaches the iteration cap is logged and used as it is.

**Filter:** the blur, at the start only. It removes the detail finer than the level's width, so that a line is found
within that width of its place, and it correlates neighbouring bins, which the start's :math:`\chi^2` ignores (its
values are not :math:`\chi^2`-distributed, and are only compared with each other). The reported fit is on the data
unblurred, so the blur biases nothing but which minimum the fit falls into. Without it the coarse model is fitted to
sharp lines, and its misfit, the same wherever a line sits within the coarse width, hides the scale: on the Ti
:math:`\alpha + \beta` test pattern the grid's :math:`\chi^2` then changed by 10 % over the whole grid and put
:math:`\alpha` at its edge, and the fit from a :math:`\beta` 1.6 % out failed; blurred, it recovers both phases from
:math:`\beta` up to 2 % out (``tests/unit/index/test_lattice_fit.py::TestFit::test_start``).

**Anri's choice:** the grid's step moves the outermost line by half the coarse width, so a phase is found if its
scale is within ``scale_range``. A shape error that no scale removes (a hexagonal phase's :math:`c/a` far from the
CIF's) must be within the coarse width at the outermost line, about 0.5 % at 16° for ``width`` 0.01°.

**What the pattern determines.** The positions depend on :math:`\vec{p}_P` only through :math:`\vec{q}_\ell \cdot
\vec{p}_P`, so a phase's lattice is determined only if its fitted lines' :math:`\vec{q}_\ell` have the rank of
:math:`V` (a hexagonal phase needs a line with :math:`l \ne 0` and one with :math:`hk \ne 0`); Anri refuses a phase
whose lines in range do not. And :eq:`lat-tth` depends on :math:`\lambda` and :math:`\matr{G}^*` only through
:math:`\lambda^2\matr{G}^*`: the lattice is only as well known as the wavelength, which the calibration gives
(:doc:`calibration`, "What the scan separates"). At small angles a ring's radius fixes only :math:`L\lambda`
(:doc:`calibration`), so an error in the distance is one in every phase's scale alike. Ratios (:math:`c/a`, one phase
to another) are free of both.

What the lattice is
-------------------

**Anri's choice:** the fitted lattice is each phase's mean lattice in this sample, within the space group. A line's
position is the intensity-weighted mean of its grains' :math:`d`, so it holds the phase's mean elastic strain (in a
two-phase alloy the phases' mean stresses balance, and their strains do not vanish): it is not the stress-free lattice,
which diffraction alone cannot give. Strains measured later from the refined CIF are from this mean. A departure from
the space group's metric (a slight :math:`a \ne b` in a hexagonal phase) is averaged by :eq:`lat-metric`.

**Line strains.** What one lattice per phase cannot absorb shows in its lines. After the fit, every line farther than
``isolation`` times its width from every other line (of any phase), with an area above three esds, gets its own offset :math:`\delta_\ell` and the
fit is repeated; its strain from the lattice is

.. math::
    :label: lat-line-strain

    \varepsilon_\ell = \frac{d'_\ell}{d_\ell} - 1 = \frac{\sin\theta_\ell}{\sin(\theta_\ell + \delta_\ell/2)} - 1,

by :eq:`dif-bragg`, :math:`d'_\ell` the line's own spacing. A reflection-dependent mean strain (elastic anisotropy,
intergranular stresses), a departure from the metric or another phase's unmodelled line under it shows here. The
lattice reported is the constrained fit's.

**Definition:** a line's own spacing against the lattice's (``tests/theory/test_lattice.py::test_line_strain``).

**Code:** :func:`anri.index.lattice.fit`.

What is left out
----------------

- **The wavelength and the distance.** The lattice scale is the calibration's (above).
- **The sensor's depth.** A photon stopping at depth :math:`z` in the sensor lands :math:`z\tan 2\theta` farther out
  on a detector normal to the beam: every ring's radius grows by the same fraction :math:`\bar{z}/L`, e.g.
  :math:`7 \times 10^{-4}` for :math:`\bar{z} \approx 111` µm (CdTe at 43.6 keV) at 150 mm. That is a scale, exactly
  like a distance error at small angles. A calibration that fitted spot centres at the same energy put it into its
  distance, and it cancels; one that modelled the depth (``python -m anri.calib detector``) did not, and the lattices
  come out too large by about :math:`\bar{z}/L`. The depth also makes lines asymmetric, outward.
- **Where the grains are.** A grain a distance :math:`x` from the rotation axis along the beam moves its spots by
  about :math:`x/L` of their radius. Over a full turn a reflection's Friedel mate diffracts half a turn later, from
  :math:`-x`, and the two cancel to first order (:doc:`phases`, half a turn); over 180°, they average over the grains,
  to about :math:`(R/L)/\sqrt{N}` for a sample of radius :math:`R` and :math:`N` spots on a ring, zero for a centred
  sample with many grains.
- **The beam centre.** An error moves a ring's two sides opposite ways, which cancel on a fully measured ring;
  module gaps leave part of it.
- **The cut.** The sparse data keep only pixels above the segmentation threshold, so a line's tails and the valleys
  between lines are low, not zero (:func:`anri.index.data.powder_pattern`'s ``lit_fraction``). It narrows a symmetric
  line without moving it.
- **The line shape.** The esds hold the counting noise, not a profile that is not Gaussian. On the indexing guide's
  316L phantom (cells of a deformed metal: heavier tails than a Gaussian), a width that could not narrow with angle
  moved the lattice by 7 ppm, 2.6 esds: read the esd as a floor, at the level of parts per million.
- **Unknown phases.** A line of a phase not in the table, under a fitted line, pulls it: its line strain shows it.

.. _theory_refiner:

A refiner that needs no spot shape
==================================

The refiner's task is each population's orientation and strain, from the recorded cells (:doc:`recording`), with
no model of any spot's shape. This chapter derives one. Its observables are exactly linear in each voxel's
distribution of deformation, and linear in a few shape-free moments of that distribution where a population's omega
extent is small against the time its voxel spends in the beam (:eq:`rf-beam-taylor`). Where it is not, no finite set
of moments describes a row's light (:eq:`rf-beam-closure`), and the chapter says how far its estimates then stray. What
noise, the cut, the group rule, the pixels and the instrument do to it is proved, term by term, as an identity
or a bound computed from the geometry and the data. Where no bound can exist, the chapter proves that too.

*Cell* means, as in :doc:`recording`, one pixel in one frame of one dty row.

It builds on :doc:`robustness`, whose lemmas it uses: a wrong weight never biases a fit (:eq:`ref-bias`), symmetry
protects a separated location (:eq:`ref-symmetric`), a spread moves a mean at second order (:eq:`ref-spread-mean`),
light beyond a region is bounded by its variance (:eq:`ref-tail`), and splitting merged light by shape is
bias-dominated (:eq:`ref-split`), which is why this refiner never does it.

Assumptions
-----------

Nothing is assumed about the shape of any spot, about a population's orientation or strain distribution, or about
the shape of the detector's point spread beyond (A5). The assumptions are:

- **(A1) Counting.** Counts are Poisson and independent over cells given the light (:eq:`rec-poisson`); they are
  recorded by the cut and the group rule (:eq:`rec-recorded`).
- **(A2) Kinematic scattering.** Every photon of a sub-volume in reflection :math:`h` has the scattering vector
  :math:`\vec{g} = \matr{F}\vec{g}_0` of that sub-volume. Here :math:`\vec{g}_0 = \matr{U}_k\matr{B}\vec{h}` is
  fixed per population :math:`k` (the indexer's orientation), and :math:`\matr{F}` is the sub-volume's
  reciprocal-lattice deformation: any 3 × 3 matrix, its rotation and its strain together. For a real-space
  distortion :math:`\matr{\beta}`, :math:`\matr{F} = (\matr{I} + \matr{\beta})^{-T} \approx \matr{I} - \matr{\beta}^T`
  (:eq:`lim-reciprocal`): statements about dislocations or compatibility are about :math:`\matr{\beta}`, not
  :math:`\matr{F}`.
- **(A3) Integrated intensity.** Over a complete rotation through the reflection, a sub-volume of volume
  :math:`dV` gives :math:`|F_h|^2 A_{kh}\, L(\vec{g}) P(\vec{g})\, dV` photons, each weighted by
  :math:`w_{bk}(\omega)`: the beam's weight of the population's voxel in dty row :math:`b` at the omega :math:`\omega`
  at which that photon diffracts, along the scan's path (:eq:`int-beam-weight`, :eq:`int-dty-motion`). :math:`|F_h|^2`
  is the structure factor and :math:`A_{kh}` the transmission (:doc:`intensity`). :math:`L` and :math:`P` are the
  Lorentz and polarisation factors at the sub-volume's own diffraction (:eq:`int-lorentz`, :eq:`int-pol`). The weight
  at the population's mean omega in the reflection, :math:`\bar\omega_{kh}`, is :math:`a_{bk} =
  w_{bk}(\bar\omega_{kh})`. A voxel off the axis crosses the beam as omega turns, so the photons' weights differ from
  :math:`a_{bk}`, by :eq:`rf-beam-taylor`.
- **(A4) The instrument.** The incoming wavevector's direction and the wavelength vary from photon to photon,
  independently of the sample. The detector moves each photon by a displacement independent of the sample (the
  point spread; the sensor's depth, up to its mean, which the geometry holds).
- **(A5) The point spread is a factor.** Every spot is the point spread convolved with something non-negative and
  otherwise arbitrary: the sample, the beam and the sensor add spread, never remove it. Only its characteristic
  function at :math:`2\pi k` per pixel is used (:eq:`rf-alias-bound`). In words: no spot is ever sharper than the
  detector's own blur, so a spot's centre is pinned well within a pixel.
- **(A6) The instrument's omega kernel is a factor.** Every peak's omega profile is the instrument's omega kernel
  convolved with something non-negative and otherwise arbitrary. The floor used is a Gaussian whose variance is
  :eq:`rf-omega-kernel` with three widths (horizontal and vertical convergence, bandwidth), measured on a single
  rotation of an undeformed Si crystal, by a fit that includes the peaks' tails (:eq:`rf-si-tails`), and taken at the
  low end of their uncertainty. It must be a factor of the kernel, so its variance is that of the kernel's Gaussian
  parts only (:eq:`rf-omega-factor`). It is an operating condition of
  the refinement: such a Si scan, with reflections on at least two rings, is measured with every experiment
  (:eq:`rf-omega-identify`). The kernel is never fitted to the sample.

- **(A7) A focused beam is Gaussian across dty.** Its profile is :eq:`int-profile` with no flat top, of sd
  :math:`\sigma_b` measured per experiment, so its weight and every derivative of it are known in closed form.

The geometry (detector, beam profile across dty, wavelength) is known from calibration (:doc:`calibration`).

The method
----------

In the order it runs. The rest of the chapter derives each step and what it costs.

1. Each population gets, in each reflection, one soft box: a Gaussian weight centred on its predicted spot, which
   fades to zero before every unmeasured cell (:eq:`rf-fade`). Soft boxes overlap freely. Nothing is merged, and no
   spot is dropped for touching a gap.
2. A soft box's width is computed, not chosen: the narrowest that keeps the error of every photon's weight below the
   counting noise of every population whose light reaches it (:eq:`rf-window-width`), from the indexer's error,
   spread and photon count.
3. Each soft box gives, per dty row, the counts, first moments and :math:`|\vec{g}|^2` of its cells, each cell divided
   by its Lorentz and polarisation factors and its frame's monitor (:eq:`rf-statistic`).
4. Their expectation is linear in every population's volume, first moment and metric, with coefficients from the
   geometry and the beam, to first order in each population's extent about its prediction (:eq:`rf-window`). One
   linear least-squares solve gives them all (:eq:`rf-linear`). Error bars come from the residuals, in blocks of one
   row and frame (:eq:`rf-harris`).
5. The beam's weights are moved to each population's own mean omega, from its fitted first moment, and the solve is
   repeated until the means stop moving (:eq:`rf-mean-omega`): the indexer's error then leaves the model.
6. The solve is repeated with every width doubled. Where the two disagree beyond their noise, the expansion has
   failed, and the population is reported as not determined (:eq:`rf-width-check`). Its beam parameter
   :math:`\kappa_w`, which doubling cannot test, is reported with it (:eq:`rf-window-norms`).

The estimand
------------

A population :math:`k` is a distribution :math:`\mu_k` of volume over :math:`\matr{F}` (total :math:`V_k`). Its
**deformation moments** are

.. math::
    :label: rf-moments

    Y_k^{(0)} = V_k, \qquad
    \matr{Y}_k^{(1)} = \int \matr{F}\, d\mu_k, \qquad
    \matr{Y}_k^{C} = \int \matr{F}^T\matr{F}\, d\mu_k, \qquad
    \matr{Y}_k^{(2)} = \int \matr{F} \otimes \matr{F}\, d\mu_k,

**Definition:** the deformation moments.

By (A2), for every reflection and whatever :math:`\mu_k`,

.. math::

    \int \vec{g}\, d\mu_k = \matr{Y}_k^{(1)}\vec{g}_0, \qquad
    \int |\vec{g}|^2\, d\mu_k = \vec{g}_0^T\matr{Y}_k^{C}\vec{g}_0, \qquad
    \int \vec{g}\vec{g}^T d\mu_k = \matr{Y}_k^{(2)}[\vec{g}_0, \vec{g}_0].

**Proof:** ``tests/theory/test_refiner.py::test_photon_moments_linear`` (linearity of the integral; any number of
sub-volumes, symbolic).

These are the quantities a shape-free refiner determines: 1 + 9 + 6 numbers per population (45 more with the second
moments). They are defined by the sample alone. The mean deformation is :math:`\matr{Y}^{(1)}/V`. The mean of
:math:`\matr{F}^T\matr{F}`, :math:`\matr{Y}^C/V`, is the population's mean metric: its strain, exactly, whatever its
rotations (:eq:`rf-invariant`). The spread is :math:`\matr{Y}^{(2)}/V - (\matr{Y}^{(1)}/V)^{\otimes 2}`. Turning
these into a mean rotation and a mean strain is a separate, exact step with its own second-order terms
(:eq:`ref-spread-mean`); it is not part of the fit.

The statistics
--------------

For a region :math:`R` of cells (below) and a feature :math:`f`, the statistic is the recorded values summed with each
cell's own Lorentz and polarisation factor divided out, and each frame's monitor ratio :math:`M_j / M_{\text{ref}}`
(after the recording, which acts on raw counts; :eq:`rec-monitor`):

.. math::
    :label: rf-statistic

    T_R[f] = \sum_{p \in R} \frac{M_{\text{ref}}}{M_j}\, \frac{r_p\, f(\hat{\vec{g}}_p)}{L(\hat{\vec{g}}_p)\, P(\hat{\vec{g}}_p)},
    \qquad f \in \{1,\ \vec{g},\ |\vec{g}|^2,\ \vec{g}\vec{g}^T\}.

Here :math:`\hat{\vec{g}}_p` is the scattering vector, in the sample frame, of the cell's centre at its frame's
centre :math:`\omega_j`, computed from the lab origin with the nominal wavelength and beam.

**Definition:** the refiner's statistics.

Why the factors are divided out per cell. A population's photons in a reflection are weighted by the Lorentz factor
of each sub-volume (A3). That factor varies across the population with the sub-volume's rotation :math:`\vec{d}`,
:math:`L \propto 1 + \vec{l}^T\vec{d}`, so the light's mean is not the volume's:

.. math::
    :label: rf-weight

    \operatorname{E}\left[(1 + \vec{l}^T\vec{d})\exp([\vec{d}]_\times)\right]
    = \matr{I} + \tfrac{1}{2}(\matr{S} - \operatorname{tr}\matr{S}\,\matr{I}) + [\matr{S}\vec{l}]_\times + O(d^3),
    \qquad \matr{S} = \operatorname{Cov}(\vec{d}),

the unweighted mean (:eq:`ref-spread-mean`) plus a turn, with :math:`|\vec{l}| \approx |\cot\eta|`. That is a turn of :math:`|\matr{S}\vec{l}| \sim \sigma^2|\cot\eta|`:
:math:`1.49 \times 10^{-3}` rad for a 1° spread at :math:`|\sin\eta| = 0.2`, against orientation contrasts
of :math:`10^{-4}` rad. Each photon's factor depends only on where it diffracts, so dividing every cell by its own
:math:`L P` makes every reflection weight a population's sub-volumes by their volume alone. The cell's position
stands in for the photon's. Where the instrument displaces the photon (the point spread, the pixels, the convergence),
the factor divided out is the read place's, not the photon's own: :eq:`rf-kernel-lp` gives the terms that leaves.

**Proof:** ``tests/theory/test_refiner.py::test_weighted_mean``

A weight that depends on the sub-volume but cannot be divided out per cell (the transmission's variation with the
diffracted direction, which depends on the voxel) enters the same way: as a known coefficient times
:math:`\matr{Y}^{(2)}`. So the model stays linear.

Rotation invariance
-------------------

For every rotation :math:`\matr{R}` and every :math:`\matr{F} = \matr{R}\matr{U}`,

.. math::
    :label: rf-invariant

    |\matr{R}\matr{U}\vec{g}_0|^2 = \vec{g}_0^T\matr{U}^T\matr{U}\vec{g}_0, \qquad
    \hat{\vec{g}}_p = \matr{R}_z(\omega_j - \omega)\,\vec{g}\ \Rightarrow\ |\hat{\vec{g}}_p| = |\vec{g}|.

Each photon's :math:`|\vec{g}|^2` therefore sees its sub-volume's strain and nothing of its orientation. The frames'
binning in omega changes only a rotation about the axis, so it changes :math:`|\vec{g}|` not at all: per photon, the
strain observable is exact through any orientation spread and any frame width. A row's sum is not: its photons are
weighted by the beam at the omega where each diffracts, and that omega depends on the sub-volume's orientation and
strain together (:eq:`rf-beam-taylor`).

**Proof:** ``tests/theory/test_refiner.py::test_rotation_invariant``

The beam's weight within a peak
-------------------------------

The renderer folds the beam's weight into every peak (:eq:`int-fold`); a moment refiner cannot, since it has no shape
to fold it into. This section derives what that costs. Take a voxel at radius :math:`r` from the axis, with lab
coordinates :math:`(\zeta, \upsilon)` along and across the beam at omega :math:`\bar\omega`. Over a further turn
:math:`\delta` its dty (:eq:`dif-dty`, beam along :math:`x`) moves by

.. math::
    :label: rf-beam-motion

    \text{dty}_v(\bar\omega + \delta) - \text{dty}_v(\bar\omega) = -\zeta\sin\delta - \upsilon(\cos\delta - 1),
    \qquad |\cdot| \le 2r\,|\sin(\delta/2)| \le r|\delta|,
    \qquad \frac{d\,\text{dty}_v}{d\omega} = -\zeta,\quad \frac{d^2\text{dty}_v}{d\omega^2} = \upsilon .

The move is one component of the voxel's chord. Its rate is the voxel's position along the ray: exactly the
coordinate a single projection does not see.

**Proof:** ``tests/theory/test_refiner.py::test_beam_motion``

A photon of population :math:`k` in reflection :math:`h` diffracts at :math:`\bar\omega_{kh} + \delta`. Its offset
:math:`\delta` is its sub-volume's (a function of :math:`\matr{F}\vec{g}_0`) plus the instrument's (:eq:`rf-omega-kernel`,
independent by (A4)). Write :math:`s_{kh}` for the offset's standard deviation over the population's photons. In row
:math:`b` the photon's weight is :math:`w(\delta) = P(u(\delta))`, with :math:`P` the beam's profile as the voxel sees
it (:eq:`int-beam-weight`) and :math:`u = \text{dty}_b - \text{dty}_v` the voxel's offset from the row along the
scan's path. Its rate :math:`u'` is :math:`\zeta` plus the rate :math:`r_f` of dty with omega in a fly scan
(:eq:`int-dty-motion`). Taylor's theorem with the chain rule gives

.. math::
    :label: rf-beam-taylor

    \big|w(\delta) - a_{bk} - w'(0)\,\delta\big| \le \tfrac{1}{2}\big(\|P''\|\,(r + |r_f|)^2 + \|P'\|\,r\big)\,\delta^2,
    \qquad w'(0) = P'(u)\,(\zeta + r_f),
    \qquad \|P'\| = \frac{e^{-1/2}}{\sigma_b},\quad \|P''\| = \frac{1}{\sigma_b^2}

for a Gaussian profile of sd :math:`\sigma_b` and peak 1. A voxel's own extent convolves the profile with a probability
density, which raises neither norm, so these hold for voxels of any shape. The parameter is
:math:`\kappa_{kh} = (r + |r_f|)\,s_{kh}/\sigma_b`: how many beam widths the voxel crosses while the population
diffracts.

**Proof:** ``tests/theory/test_refiner.py::test_beam_taylor`` (the second derivative by the chain rule; the Gaussian's
critical points and values).

For a Gaussian beam, a Gaussian offset and linear motion, the weight is exactly :eq:`int-fold` with :math:`\beta =
-u_0 c/\sigma_b^2` and :math:`\gamma = -c^2/\sigma_b^2` (:math:`c = \zeta + r_f`, :math:`u_0` the row's offset at
:math:`\bar\omega`). In row :math:`b` the population then keeps, and is centred at,

.. math::
    :label: rf-beam-gauss

    \frac{\sigma_b}{\sqrt{\sigma_b^2 + c^2 s^2}}\exp\!\left(-\frac{u_0^2}{2(\sigma_b^2 + c^2 s^2)}\right),
    \qquad
    \operatorname{E}_b[\delta] = -\frac{u_0\, c\, s^2}{\sigma_b^2 + c^2 s^2}:

the beam it sees is widened to :math:`\sigma_b\sqrt{1 + \kappa^2}`, by its own spread, and each row sees a different
part of its omega profile. At FWHM 1 µm, :math:`c = 200` µm and :math:`s = 0.1°`, :math:`\kappa = 0.82`, and a row one
:math:`\sigma_b` off the voxel sees the omega offset's mean moved by :math:`8.6 \times 10^{-4}` rad, against
orientation contrasts of :math:`10^{-4}`.

**Proof:** ``tests/theory/test_refiner.py::test_beam_gauss``

No finite set of moments fixes a row's light. Two omega distributions with the same mass, mean and variance, A
(:math:`\pm s`, half each) and B (0 with :math:`1 - q`, :math:`\pm s/\sqrt{q}` with :math:`q/2` each), lit by a Gaussian
beam centred on the voxel, keep

.. math::
    :label: rf-beam-closure

    e^{-\kappa^2/2}
    \quad\text{and}\quad
    1 - q + q\,e^{-\kappa^2/2q},
    \qquad \text{B} - \text{A} = \frac{(1/q - 1)\,\kappa^4}{8} + O(\kappa^6):

0.607 against 0.784 at :math:`q = 1/4`, :math:`\kappa = 1`. In general the row's light is the series
:math:`\sum_m P^{(m)}(u_0)\,c^m \operatorname{E}[\delta^m]/m!`, so moments up to order :math:`n` fix it only to order
:math:`\kappa^n` (here :math:`n = 2`; the third moments, zero for both, leave the fourth order). A moment model is
therefore an expansion in :math:`\kappa`, not an identity.

**Proof:** ``tests/theory/test_refiner.py::test_beam_closure``

What this does to the statistics. For a centred feature :math:`\tilde f` (:eq:`rf-centre`), the misfit of
:math:`a_{bk}\int\tilde f\,d\mu_k` against the true :math:`\int w(\delta)\tilde f\,d\mu_k` has a first-order part
:math:`w'(0)\int\delta\tilde f\,d\mu_k`. With :math:`\delta` measured from the population's mean, the counts
(:math:`\tilde f = 1`) have none, and every other feature's is a covariance. To first order
:math:`\delta = \vec{c}_h\cdot(\matr{F} - \matr{I})\vec{g}_0`, with :math:`\vec{c}_h` the gradient of the diffraction
omega with :math:`\vec{g}` (its rotation part is :eq:`dif-rotation-motion`), so for a first-moment feature

.. math::
    :label: rf-beam-first

    w'(0)\int\delta\,(\matr{F}\vec{g}_0 - \vec{g}_R)\,d\mu_k
    \ \text{is linear in}\ Y^{(0)}_k, \matr{Y}^{(1)}_k, \matr{Y}^{(2)}_k,
    \qquad
    \Big|w'(0)\int\delta\tilde f\,d\mu_k\Big| \le e^{-1/2}\,\kappa_{kh}\,V_k\,\operatorname{sd}_k(\tilde f).

**Proof:** ``tests/theory/test_refiner.py::test_beam_first_order_linear`` (three sub-volumes, symbolic; the covariance
bound by Cauchy-Schwarz).

So the first-order term could enter :math:`\matr{G}` through the second moments, with coefficients of the geometry
alone. :doc:`limits` does not use second moments for the means (a free spread absorbs them), and modelling this term
would tie every mean to its spread by :math:`\kappa`. So it is bounded, not modelled: both terms of
:eq:`rf-beam-taylor` and :eq:`rf-beam-first` go into :math:`\bar\Delta`. For the rotation about the axis
(:math:`\operatorname{sd}(\tilde f) = s`), at FWHM 1 µm and :math:`r = 200` µm, the first-order bound
:math:`e^{-1/2}\kappa s` is :math:`8.7 \times 10^{-6}`, :math:`7.8 \times 10^{-5}` and :math:`8.7 \times 10^{-4}`
rad at :math:`s = 0.01°`, :math:`0.03°` and :math:`0.1°` (:math:`\kappa` = 0.082, 0.25, 0.82). It stays below
:math:`10^{-4}` rad for :math:`s` up to 0.068°, 0.034° and 0.021° at :math:`r` = 50, 200 and 500 µm. Near
:math:`\eta = 0` and 180° a rotation's omega offset is magnified by :math:`|\cot\eta|` (:eq:`dif-rotation-motion`), so
:math:`s` is larger there than the population's spread.

**Proof:** ``tests/theory/test_refiner.py::test_beam_numbers``

The moment refiner is therefore sound where every population's omega extent, times its voxel's distance from the axis,
is well below the beam: undeformed and annealed grains (instrument-limited, :math:`s \lesssim 0.01°`), or small
samples. For maps wanted accurate to a voxel, the condition is weaker (:eq:`rf-beam-voxel`). Where it is not, the rows do not see one common unknown per population: they see different parts of its omega
profile, and the bound grows as :math:`\kappa s`. The light is still exactly linear in each population's
distribution (A3), and the expectation of any region's sum is

.. math::
    :label: rf-beam-exact

    \operatorname{E}\big[T_{R,b}[f]\big] = \sum_k |F_h|^2 A_{kh}\int w_{bk}\big(\bar\omega_{kh} + \delta(\matr{F})\big)
    f(\matr{F}\vec{g}_0)\, K_R(\matr{F})\, d\mu_k(\matr{F}) - (\text{the cut and the group rule}),

with :math:`K_R` the probability that a photon of :math:`\matr{F}` lands in :math:`R`. Where the instrument's own
omega offset matters, the weight is averaged with :math:`K_R` over it. This is the indexer's model (:eq:`idx-linear`), whose
unknowns are occupancies of orientations, each with its own projection angle.

**Definition:** the expectation of a region's sum, by (A1)-(A4); :eq:`rf-hist` is its special case.

**What** :math:`\kappa` **is not.** It is not a window around a starting point. The solve is linear in the moments
wherever it starts, and the indexer's orientation only places the boxes, whose margins hold for rotations of any size
(:eq:`rf-box-margin-exact`): a start further off needs a larger box, not a smaller :math:`\kappa`. :math:`\kappa`
measures what is treated as one unknown: the omega extent of one population's own light. Two populations of one
voxel each have their own mean omega and weight, and orientation changing from voxel to voxel, boundaries included,
enters :math:`\matr{G}` through each population's mean omega. Only the spread within a population enters
:math:`\kappa`. That mean omega is the indexer's, known only within :math:`e/|\sin\eta|`. Taken as exact, its error
moves the population across the ray by :math:`(r + |r_f|)\,e/|\sin\eta|`: 0.71 :math:`\sigma_b` for :math:`e =
10^{-4}` rad at 1.5 mm from the axis, :math:`|\sin\eta| = 0.5` and a 1 µm FWHM. That changes the weight of the rows a
beam width away by 58 %. So the weight is expanded about the indexer's omega, not evaluated at it: its first order is
linear in the population's first moment (:eq:`rf-window`, with the window a box), and only the remainder is bounded,
with :math:`e` added to the spread in :math:`\kappa_w` (:eq:`rf-window-norms`; the numbers are
``tests/theory/test_refiner.py::test_window_beam_numbers``).

Misplacement, and maps accurate to a voxel
------------------------------------------

The moment model's error has a plain form. Weighting a photon by the beam at its population's mean omega, instead of
at its own, is the same as moving its light across the ray, at the mean angle, by the voxel's move
(:eq:`rf-beam-motion`):

.. math::
    :label: rf-beam-misplace

    w_{bk}(\bar\omega + \delta) = P\big(\text{dty}_b - \text{dty}_v(\bar\omega) - m(\delta)\big), \qquad
    m(\delta) = -\zeta\sin\delta - \upsilon(\cos\delta - 1), \qquad |m| \le r|\delta| .

So the moment refiner is an exact tomography of each reflection's light, with every photon moved across the ray by
:math:`m(\delta)`: by about :math:`\zeta\delta`, with an rms of :math:`|\zeta| s_{kh} \le r\, s_{kh}` over the
population. This holds for a profile that does not turn with omega (a point or round voxel); a square voxel's
footprint also turns by :math:`\delta`, which moves its light by at most its half-diagonal times :math:`|\delta|`, far
less. Summed over the rows, the moved light is kept, up to the rows' ripple :math:`\sum_b P(\text{dty}_b - y)`, whose
relative amplitude is :math:`2T` at the dty step (:eq:`lim-transfer`): 0.057 when the beam's FWHM is the step.

**Proof:** ``tests/theory/test_refiner.py::test_beam_misplace`` (the weight as a moved profile; the ripple by
Poisson summation, and its number).

At the edge of a map :math:`N` steps across, scanned with the beam's FWHM :math:`c` steps wide, the sample's radius is
:math:`N/2` steps and :math:`\sigma_b = c/(2\sqrt{2\ln 2})` steps, so

.. math::
    :label: rf-beam-edge

    \kappa_{\text{edge}} = \frac{N\sqrt{2\ln 2}}{c}\, s = 1.18\,\frac{N s}{c}:

3532 :math:`s` (radians) for a 3000-step map at :math:`c = 1`, whatever the sample's size, because the beam is chosen
in proportion to it. At a fraction :math:`\rho` of the radius, :math:`\kappa = \rho\,\kappa_{\text{edge}}`.

**Proof:** ``tests/theory/test_refiner.py::test_beam_edge``

A map meant as an image, accurate to a voxel, needs the light moved by less than a step. This is the tomographic
sampling criterion, a standard result: at radius :math:`r`, a turn of more than step / :math:`r` moves a point by more
than a resolution element. Here the turn is not the spacing between projections but the spread of angles within one:
a population that diffracts over an omega range :math:`s` is projected over that range of angles, and its light is
smeared across the ray by :math:`r s`, as in continuous-rotation tomography. With the rms move :math:`r s` against one
step:

.. math::
    :label: rf-beam-voxel

    r\, s_{kh} \le \text{step}
    \iff \kappa_{kh} \le \frac{\text{step}}{\sigma_b} = \frac{2\sqrt{2\ln 2}}{c}
    \iff s_{kh} \le \frac{2}{N\rho}:

:math:`\kappa \le 2.35` at :math:`c = 1` and :math:`r_f = 0`, against :math:`\kappa \ll 1` for a bias of
:math:`10^{-4}` rad (:eq:`rf-beam-first`). On a 3000-step map, :math:`s \le` 0.038°, 0.076°, 0.15° and 0.38° at the
edge, :math:`R/2`, :math:`R/4` and :math:`R/10`. A voxel split equally between two parts whose omega offsets differ by
0.5° has :math:`s = 0.25°`, and its light is spread over :math:`\pm 6.5\rho` steps across the ray.

**Definition:** the condition for a map accurate to a voxel, as an rms move of one step; the equivalences and numbers
are ``tests/theory/test_refiner.py::test_beam_voxel``.

What is particular to diffraction is the source of the spread: the sample's own orientations, not the scan. Two
things the criterion does not say. The move is a different component of the spread in each reflection, along a different
direction, so the reflections do not agree on where the light went. That disagreement is a misfit that varies from
voxel to voxel, and it reaches the weak combinations amplified by up to :math:`1/\sin\theta` (:eq:`rf-amplify`). And
that the solved map then looks blurred by about the move is argued, not derived: the move is exact, its effect through
the solve is not written out.

The instrument
--------------

By (A4), a photon's measured vector is :math:`\hat{\vec{g}} = s(\vec{g} + \vec{D})`. The scale :math:`s =
\lambda/\lambda_0` (the wavelength) and the shift :math:`\vec{D}` (the incoming wavevector less its mean) are
independent of :math:`\vec{g}`, with :math:`\operatorname{E}[\vec{D}] = 0`. Then, exactly for this model of the
measurement,

.. math::
    :label: rf-instrument

    \operatorname{E}[\hat{\vec{g}}] = \operatorname{E}[s]\operatorname{E}[\vec{g}], \qquad
    \operatorname{E}|\hat{\vec{g}}|^2 = \operatorname{E}[s^2]\left(\operatorname{E}|\vec{g}|^2 + \operatorname{E}|\vec{D}|^2\right).

The model leaves one thing out: a photon from another incoming direction or wavelength diffracts at a slightly
different omega, while the statistic turns every photon back by its frame's centre, a rotation about the axis
correlated with :math:`\vec{D}`. Its mean is zero to first order; its second order is not bounded here.
Each is a factor and an offset common to every population: a scale fixed by calibration, or left free as one number
for the whole map (:eq:`lim-common`: it biases only region means, like :math:`d_0`). The offset is common per
reflection, not per ring's strain: read as a strain it is :math:`\operatorname{E}|\vec{D}|^2/(2|\vec{g}|^2)`, about
:math:`10^{-6}` at ID11's convergence.

**Proof:** ``tests/theory/test_refiner.py::test_instrument_independent``

The independence holds because every sub-volume rotates through the whole spectrum and every incoming direction:
the frames integrate the rotation, so a region holding all of a population's frames in a reflection samples them
all. The detector's displacement enters through :math:`\hat{\vec{g}}(\vec{x}_p)` at the displaced position. Its mean
is zero (the point spread, by definition) or calibrated (the sensor's), and its second moments give a term
:math:`\tfrac{1}{2}\operatorname{tr}(\matr{H}_f \matr{\Sigma}_e)`, with :math:`\matr{H}_f` the feature's Hessian
on the detector. For a feature of the detector radius :math:`\rho` alone, such as :math:`|\vec{g}|^2 =
(2/\lambda^2)(1 - L/\sqrt{L^2 + \rho^2})` on a detector normal to the beam at distance :math:`L`, the Hessian's
eigenvalues are :math:`f''` (radial) and :math:`f'/\rho` (tangential), so

.. math::
    :label: rf-displacement

    \tfrac{1}{2}\left(f''\sigma_r^2 + \frac{f'}{\rho}\sigma_t^2\right) = f\,\frac{\sigma_r^2 + \sigma_t^2}{\rho^2}\,
    \big(1 + O(\rho^2/L^2)\big):

:math:`5.7 \times 10^{-6}` of :math:`|\vec{g}|^2` for a point spread of 0.5 px² per axis at :math:`\rho = 420` px.
It is the same for every population at one place on the detector, but not one number for the map: it goes as
:math:`1/\rho^2`, so it differs from ring to ring (:math:`5.7 \times 10^{-5}` at :math:`\rho = 132` px, Si 111 at
72 keV and 180 mm). As one scale (:eq:`lim-common`) it would read as a strain varying with the ring, which an
incomplete set of reflections turns into a deviatoric strain. It is known from the point spread and the sensor, so
it is computed per cell and subtracted.

**Proof:** ``tests/theory/test_refiner.py::test_displacement_common_term``

**Parallax.** :math:`\hat{\vec{g}}_p` is computed from the lab origin. A photon from a voxel at :math:`\vec{x}_v`
reaches the cell that the origin's ray :math:`\Pi_v(\vec{g})` would. :math:`\Pi_v` is a known smooth map, the
identity plus :math:`O(|\vec{x}_v|/L)`, with :math:`L` the detector's distance. Expanded about
:math:`\vec{g}_0`, :math:`\operatorname{E}[f(\Pi_v(\vec{g}))]` is linear in :math:`\matr{Y}^{(1)}` and
:math:`\matr{Y}^{(2)}` with known coefficients. The remainder is the third order: :math:`|\vec{x}_v|/L` times the
spread squared.

The linear model and its estimator
----------------------------------

Regions and features are stacked into one vector :math:`\vec{T}`, and the populations' moments (:eq:`rf-moments`)
into :math:`\vec{Y}`. By (A1)-(A5) and :eq:`mom-raysum`, the expected statistic of a region holding all of its
populations' light is a ray sum:

.. math::
    :label: rf-linear

    \vec{T} = \matr{G}\vec{Y} + \vec{\Delta} + \vec{\xi}, \quad \operatorname{E}[\vec{\xi}] = 0;
    \qquad
    \hat{\vec{Y}} = \matr{A}\vec{T},\ \matr{A}\matr{G} = \matr{I}
    \ \Rightarrow\
    \operatorname{E}[\hat{\vec{Y}}] - \vec{Y} = \matr{A}\vec{\Delta},\quad
    |(\matr{A}\vec{\Delta})_i| \le \sum_j |A_{ij}|\,\bar\Delta_j .

:math:`\matr{G}` is built from geometry alone: :math:`a_{bk}|F_h|^2 A_{kh}`, the powers of :math:`\vec{g}_0` and
the parallax coefficients. :math:`\vec{\Delta}` collects everything (A1)-(A5) do not make linear: the cut, the group
rule, the pixels' binning, light outside the region, and the beam's weight within each population's omega extent
(:eq:`rf-beam-taylor`, :eq:`rf-beam-first`), each bounded below by :math:`\bar\Delta_j`. The identity
holds for any distribution of the noise :math:`\vec{\xi}`: the noise biases nothing. :math:`\matr{A}` is any left
inverse, typically weighted least squares; its weights change efficiency, never the identity (:eq:`ref-bias`). The
residuals :math:`\vec{e} = (\matr{I} - \matr{H})\vec{T}`, :math:`\matr{H} = \matr{G}\matr{A}`, have
:math:`\operatorname{E}[\vec{e}\vec{e}^T] = (\matr{I} - \matr{H})(\matr{\Sigma} + \vec{\Delta}\vec{\Delta}^T)
(\matr{I} - \matr{H})^T`.

**Proof:** ``tests/theory/test_refiner.py::test_linear_estimator``

**Cited:** the linear model of a ray's mean diffraction vector in the nine components of :math:`\matr{U}\matr{B}`,
and its strain counterpart in the six of :math:`\varepsilon`, and their factorisation into scalar tomographic
projections followed by diagonal weights (the Miller indices, or the strain's directional cosines, over the path
length), so that the operator and its adjoint are never assembled [Henningsson2023]_. :eq:`rf-linear` is that model
with three changes. Its unknowns are volume integrals, fitted from unnormalised sums of recorded values together with
the counts, not volume averages over a path length; so it stays linear where density, beam or absorption vary along
the ray. Its strain is read from :math:`|\vec{g}|^2` per cell (:eq:`rf-invariant`), not from the centroid by a Taylor
expansion that needs the mosaicity to be moderate (:eq:`ref-spread-mean` gives the bias). And its cells are divided by
their own Lorentz and polarisation factors (:eq:`rf-weight`). The factorisation carries over unchanged: :math:`\matr{G}`
is a sum of scalar projections, one per component of each moment, weighted by powers of :math:`\vec{g}_0`. Their
demonstration regularises with a smooth radial basis, which removes the voxel grid's aliases (:eq:`rf-discrete`), and
generates its data with the model itself, so that no misfit reaches the weak directions (:eq:`rf-amplify`); anri does
neither (AGENTS.md rules out basis-function priors and coupling between voxels), so it reports each voxel's error bar
and bias bound instead (:eq:`rf-linear`).

The model is linear in the unknowns. No linearisation in the deformation is made, except the beam's weight across
each population's omega extent and about the indexer's mean omega: expanded to first order (:eq:`rf-window`) and
bounded beyond it (:eq:`rf-beam-taylor`). What stays non-linear is where
each soft box sits and how wide it is, functions of the indexer's populations. They are fixed once, from the
indexer, and never re-made from the refiner's own estimates. Re-making them would choose the weights from the data
being fitted, which voids the selection bound (:eq:`rf-sandwich`) and the background's unchosen complement
(:eq:`rf-background`).

**Regions and soft boxes.** The chapter's first statistic was a hard box per population, merged with every box it
meets into a region, so that each region holds all of its populations' light (:eq:`rf-forced`). In a deformed sample
those regions join along whole rings (:eq:`rf-coverage`), so the method uses soft boxes instead
(:ref:`theory_refiner_windows`). Hard boxes and regions remain below where a lemma is stated for them, and a hard box
is a soft box with an indicator for its weight. Which voxel along a ray holds which part of the light is never decided
within a box. It is decided by the tomography: by the same populations' boxes in other rows and other reflections.

What a soft box estimates: each population's own moments, :math:`V_k`, :math:`\matr{Y}^{(1)}_k` and its metric
(:eq:`rf-moments`), the same for every width. The width changes only the remainder and the noise. Light no
population's soft box weights is recorded in cells it does not reach; it is reported, never fitted.

The pixels
----------

The data are binned, so :math:`\hat{\vec{g}}_p` is the cell's centre, not the photon's position: a rounding
:math:`u = \operatorname{round}(x) - x` per photon and axis. Under (A5), a spot's characteristic function is
:math:`\chi = \chi_{\text{psf}}\,\chi_\nu` with :math:`|\chi_\nu| \le 1`, so for any spot,

.. math::
    :label: rf-alias-bound

    |\operatorname{E}[u]| \le \min\left(\tfrac{1}{2},\ \sum_{k \ge 1} \frac{|\chi_{\text{psf}}(2\pi k)|}{\pi k}\right),
    \qquad |\operatorname{E}[\sin 2\pi k x]| \le |\chi(2\pi k)|,

from the sawtooth's series (:eq:`det-pixel-moments`), symmetric or not. It is the general form of :eq:`ref-alias`, which
is the error of one wrongly shaped model. The bound is 0.0676 px for the measured point
spread (a core of 0.25 px holding 72 %, a wing of 1.3 px). A feature's first-order binning error is its gradient times
:math:`\operatorname{E}[u]`, and :math:`\bar\Delta` takes it per region with the gradient's largest value there.

**Proof:** ``tests/theory/test_refiner.py::test_alias_bound_any_spot`` (the bound; asymmetric spots, the point spread
convolved with exponentials of either sign, against their cells' masses).

A cell :math:`a` pixels wide across the ring is one pixel of a coarser grid, on which the point spread's
characteristic function at :math:`2\pi k` per cell is :math:`\chi_{\text{psf}}(2\pi k/a)` per pixel. In strain the
rounding moves :math:`|\vec{g}|` with the ring's radius :math:`\rho` (pixels, :math:`\tan 2\theta = \rho\,\text{px}/L`):

.. math::
    :label: rf-alias-wide

    |\operatorname{E}[u]| \le a\,\min\Big(\tfrac{1}{2},\ \sum_{k \ge 1}\frac{|\chi_{\text{psf}}(2\pi k/a)|}{\pi k}\Big),
    \qquad
    \varepsilon_{\text{alias}} = \frac{\sin\theta(\rho + |\operatorname{E}[u]|)}{\sin\theta(\rho)} - 1
    \approx \frac{|\operatorname{E}[u]|}{\rho}:

0.0676 px for a pixel and 0.414 px for a merged shared pixel (:math:`a = 2`, :eq:`rec-shared`). For Si at 72.24 keV,
180 mm and 75 µm pixels the pixel's bound is :math:`5.1 \times 10^{-4}` in strain on 111 (:math:`\rho = 132` px) and
:math:`1.3 \times 10^{-4}` on 620 (:math:`\rho = 487` px); a shared pixel's is :math:`3.1 \times 10^{-3}` on 111. These
are worst cases, reached by the sharpest spots, where :math:`\kappa` is smallest. So a sharp population is where the
bias bound, not the error bar, sets what is determined. A window can fade out over the shared pixels' columns
(:eq:`rf-fade`), at the cost of their light.

**Proof:** ``tests/theory/test_refiner.py::test_alias_wide`` (the rescaled bound at :math:`a = 1, 2`; the strains
from Bragg's law; the small-angle form within 5 %).

**Omega.** Frames bin omega as pixels bin the detector, and (A6) does for omega what (A5) does for the pixels. With
no lattice rotation, :eq:`ps-omega` gives a reflection's omega shift as three independent terms, so the instrument's
omega kernel has variance

.. math::
    :label: rf-omega-kernel

    v(\eta, \theta) = \sigma_h^2 + \sigma_v^2\cot^2\eta + \sigma_\lambda^2\,\frac{\tan^2\theta}{\sin^2\eta}
    \quad (\text{radians}^2), \qquad
    N(0, v) = N(0, v_{\text{lo}}) * N(0, v - v_{\text{lo}}),

with :math:`\sigma_h`, :math:`\sigma_v` the horizontal and vertical convergence and :math:`\sigma_\lambda` the
bandwidth. A lower variance :math:`v_{\text{lo}} \le v` is still a factor of the kernel, so the low end of the
measured widths can be used safely.

**Proof:** ``tests/theory/test_refiner.py::test_omega_kernel_variance``

**Which floor is a factor.** A Gaussian is a factor only of kernels that are positive everywhere:

.. math::
    :label: rf-omega-factor

    k = N(0, v_{\text{lo}}) * \nu,\quad \nu \ge 0,\quad \int d\nu = 1
    \ \Rightarrow\ k(x) = \int \varphi_{v_{\text{lo}}}(x - y)\, d\nu(y) > 0 \ \text{ for every } x, \qquad
    |\chi_k(t)| = |\chi_{\text{lo}}(t)|\,|\chi_\nu(t)| \le |\chi_{\text{lo}}(t)|.

So a part of the kernel with compact support, such as a top-hat aperture (planar lenses, nearly transparent across
their aperture) or a bandwidth profile with steep edges, has no Gaussian factor. The kernel then has one only through
its other parts (the source's size, a CRL's absorption apodisation), and only of those parts' variance. A Gaussian
fitted to the whole kernel returns about its total variance, which is not a factor when the rest is not Gaussian: the
unsafe direction for (A6), as the tails are (:eq:`rf-si-tails`). So :math:`v_{\text{lo}}` is the variance of the parts
that are Gaussian, from the optics. Alternatively, :eq:`rf-omega-bound` takes the characteristic function of any
measured factor in place of :math:`e^{-2\pi^2k^2r^2}`. Which parts of ID11's kernel are Gaussian, for each optic, is
the maintainer's to say.

**Proof:** ``tests/theory/test_refiner.py::test_omega_factor`` (a Gaussian convolved with any positive atoms is
positive; a top-hat vanishes; the characteristic functions multiply, and :math:`|\chi_\nu| \le 1`).

With :math:`r = \sqrt{v_{\text{lo}}}/h` the floor's sd in frames, :eq:`rf-alias-bound` in frames gives

.. math::
    :label: rf-omega-bound

    |\operatorname{E}[\omega_j - \omega]| \le h\,\min\Big(\tfrac{1}{2},\ \sum_{k \ge 1} \frac{e^{-2\pi^2k^2r^2}}{\pi k}\Big):
    \quad 0.5,\ 0.355,\ 0.151,\ 0.054,\ 0.0023 \text{ frames at } r = 0.05,\ 0.1,\ 0.2,\ 0.3,\ 0.5.

**Proof:** ``tests/theory/test_refiner.py::test_omega_floor_table``

The guarantee is useful once the instrument alone spreads every peak over 0.2-0.3 of a frame. At ID11 with 0.05°
frames, the bandwidth gives 0.012 frames at :math:`|\sin\eta| = 1` and 0.058 at 0.2 (3e-4 FWHM, :math:`\tan\theta =
0.08`), and horizontal convergence of :math:`8 \times 10^{-5}` rad gives 0.092. So the bound pins omega near
:math:`\eta = 0` and 180°, where vertical convergence times :math:`|\cot\eta|` widens the kernel. Elsewhere sharp
peaks keep a worst case of about a third of a frame. Finer frames shrink it in proportion. The bound concerns only the
rotation about the axis: it does not touch :math:`|\vec{g}|^2` (:eq:`rf-invariant`), nor the rotations that move a peak
along or across the ring. Over :math:`M` reflections whose sub-frame positions are independent and uniform, the errors
have mean 0 and rms at most :math:`h/\sqrt{12}`, so a voxel's rotation about the axis is off by :math:`h/\sqrt{12M}` in
rms. The guarantee stays the worst case, because the positions are set by the geometry, not drawn.

**The sawtooth, modelled for narrow populations.** The bound is the absolute value of a series whose signed sum is
known wherever the omega profile is. A cell is read at its frame's centre, so a photon diffracting at :math:`\omega`
is seen at :math:`R_z(u)\vec{g}`, with :math:`u(\omega) = \omega - \omega_c(\omega) \in [-h/2, h/2)` its offset from
the centre :math:`\omega_c` of its frame: a sawtooth of period :math:`h`. With :math:`\bar x` the population's mean
omega in the reflection measured from a frame centre of its row, and its profile the kernel's floor (a Gaussian of
variance :math:`v_{\text{lo}}`, (A6), :eq:`rf-omega-kernel`) convolved with the rest, :math:`q` (the kernel beyond its
floor, the population's own spread; mean 0, sd :math:`s_q`):

.. math::
    :label: rf-omega-saw

    u(x) = \frac{h}{\pi}\sum_{k \ge 1}\frac{(-1)^{k+1}}{k}\sin\frac{2\pi k x}{h}, \qquad
    \operatorname{E}[u] = \frac{h}{\pi}\sum_{k \ge 1}\frac{(-1)^{k+1}}{k}\,
    e^{-2\pi^2k^2v_{\text{lo}}/h^2}\,\operatorname{Im}\!\big[\chi_q(2\pi k/h)\,e^{2\pi i k\bar x/h}\big],

    \Big|\operatorname{E}[u] - \frac{h}{\pi}\sum_{k \ge 1}\frac{(-1)^{k+1}}{k}e^{-2\pi^2k^2v_{\text{lo}}/h^2}
    \sin\frac{2\pi k\bar x}{h}\Big| \le \frac{h}{\pi}\sum_{k \ge 1}\frac{e^{-2\pi^2k^2v_{\text{lo}}/h^2}}{k}
    \min\Big(2,\ \frac{2\pi^2k^2s_q^2}{h^2}\Big).

The model takes :math:`q` as a point (:math:`\chi_q = 1`): the second sum, the population's binning offset, known from
its mean omega, the row's frames and the kernel's floor. The last line bounds what that leaves, since
:math:`|\chi_q(t) - 1| \le t^2s_q^2/2` for a profile of mean 0. A population is narrow, and its sawtooth modelled, where
that bound is small against the offset; elsewhere the bound stands, as before. The offset turns the population's
light about the rotation axis, so its first moment gains :math:`V\operatorname{E}[u]\,\hat{\vec{z}}\times\bar{\vec{g}}`
in every feature, and its window coefficient is taken at the binned mean :math:`R_z(\operatorname{E}[u])\bar{\vec{g}}`.
Both use the current mean (:eq:`rf-mean-omega`), so the model stays linear in the moments. The beam's weight stays at
the true omega: binning moves no photon across the ray. :math:`|\vec{g}|^2` is unchanged (:eq:`rf-invariant`).
Replacing :math:`\operatorname{E}[R_z(u)\vec{g}]` by :math:`R_z(\operatorname{E}[u])\vec{g}` leaves at most
:math:`\operatorname{E}[u^2]/2 \le h^2/8` of :math:`|\vec{g}|`: :math:`5.9 \times 10^{-7}` at 0.125° frames.

**Proof:** ``tests/theory/test_refiner.py::test_omega_saw`` (the sawtooth's Fourier coefficients; a Gaussian's
damping of each sine; :math:`|e^{iy} - 1 - iy| \le y^2/2`, by :math:`e^{iy} - 1 - iy = i\int_0^y (e^{it} - 1)\,dt`
and :math:`|e^{it} - 1| = 2|\sin(t/2)| \le |t|`; the rotation's second order; the number).

**Measured:** on the cell bed (0.125° frames, an instrument-limited kernel), the truth's first-moment misfit along
:math:`\hat{\vec{z}}\times\vec{c}` fell from 110 to 24 with the binning offset at each source's true omega, against a
counting noise of about 25, and nothing else changed; the offsets' rms was 0.0362°, :math:`h/\sqrt{12}` = 0.0361°.

**The three widths are determined by one Si rotation.** A peak narrower than a frame cannot show its own width in its
own frames. What shows the kernel is many reflections whose predicted omegas fall at different places in their
frames. Si's orientation is known after calibration far better than a frame, so each reflection's predicted position
:math:`\mu` within its frame is known. Two facts then decide it.

.. math::
    :label: rf-omega-identify

    \frac{\partial}{\partial v}\Big[\Phi\big(\tfrac{a}{\sqrt{v}}\big) - \Phi\big(\tfrac{b}{\sqrt{v}}\big)\Big]
    = -\frac{a\,\varphi(a/\sqrt{v}) + |b|\,\varphi(b/\sqrt{v})}{2v^{3/2}} < 0, \qquad
    \det\begin{bmatrix} 1 & c_1 & t_1(1 + c_1) \\ 1 & c_2 & t_1(1 + c_2) \\ 1 & c_1 & t_2(1 + c_1) \end{bmatrix}
    = (c_2 - c_1)(t_2 - t_1)(1 + c_1),

with :math:`a = \tfrac{1}{2} - \mu > 0 > b = -\tfrac{1}{2} - \mu` (in frames), :math:`c = \cot^2\eta` and
:math:`t = \tan^2\theta`. First, the share of a reflection's light in its own frame falls strictly with its kernel's
variance, so each reflection's frames determine its :math:`v`. That needs only some light outside the frame: zero
information comes only from a peak wholly inside it. Second, :math:`v = \sigma_h^2 + \sigma_v^2 c +
\sigma_\lambda^2 t(1 + c)` is linear in the three variances, and three reflections on two rings at two values of
:math:`\eta` determine them (the determinant). On one ring the third column is :math:`t` times the sum of the first
two, and the rank is 2 for any number of reflections. Bandwidth and convergence then cannot be told apart.

**Proof:** ``tests/theory/test_refiner.py::test_omega_identifiable`` (the derivative; the determinant; one ring's rank).

So 500 or more Si reflections on two or more rings determine the kernel, if their peaks are the kernel alone (the
tails below change that); the condition is the rings, not the count.
Only reflections within a few kernel widths of a frame's edge carry information. With a kernel of sd :math:`\sigma`
frames that is about a fraction :math:`6\sigma` of them, about 35 of 500 at :math:`\sigma = 0.012`: still many more
than three unknowns.

**How precisely.** A Si reflection's counts in its frames are Poisson with means :math:`N P_j(\mu, v)`. Its unknown
intensity :math:`N` costs nothing: the cross information with :math:`v` is :math:`\sum_j \partial_v P_j = 0`. Through
:math:`v_r = \vec{x}_r\cdot\vec{\vartheta}`, with :math:`\vec{\vartheta}` the three squared widths and :math:`\vec{x}_r =
(1, \cot^2\eta_r, \tan^2\theta_r/\sin^2\eta_r)/h^2`, the Fisher information on the widths is

.. math::
    :label: rf-si-fisher

    \matr{I}(\vec{\vartheta}) = \sum_r I_r\, \vec{x}_r\vec{x}_r^T, \qquad
    I_r = N_r \sum_j \frac{(\partial_v P_j)^2}{P_j},

exactly, from each reflection's own predicted position. Its inverse bounds the widths' covariance.

**Proof:** ``tests/theory/test_refiner.py::test_si_fisher``

For a kernel of sd :math:`s` frames, much narrower than a frame, only the nearer edge matters. At distance :math:`d`
from it, :math:`q = \Phi(-d/s)` spills over, :math:`\partial_v q = d\,\varphi(d/s)/(2s^3)`, and over reflections spread
evenly in :math:`d`,

.. math::
    :label: rf-si-narrow

    \overline{I_r} = \frac{N K}{2 s^3}, \quad K = \int_0^\infty \frac{z^2\varphi(z)^2}{\Phi(z)\Phi(-z)}\,dz = 1.10,
    \qquad
    \frac{\operatorname{sd}(s)}{s} = \frac{1}{\sqrt{2 M N K s}} \quad (M \text{ reflections}).

So the narrower the kernel, the more information each reflection gives on its variance, but the fewer reflections give
any: only those within a few :math:`s` of an edge, a fraction of about :math:`s`. That is why :math:`s` stays in the
relative precision. For :math:`M = 500` reflections of :math:`N = 10^4` photons it is 0.27 % at :math:`s = 0.012`
frames (the bandwidth's) and 0.099 % at 0.092 (the horizontal convergence's); 0.87 % at :math:`N = 10^3`. The limit
holds while the far edge is negligible, :math:`s \lesssim 0.15`. Beyond that, :eq:`rf-si-fisher` is summed in full.

**Proof:** ``tests/theory/test_refiner.py::test_si_fisher_narrow`` (the derivative; the change of variables
:math:`d = sz`; :math:`K`; the numbers).

The positions must be fitted with the widths, never taken as given. The frame masses are :math:`G(j - \mu, v)` with
:math:`G` even in its first argument, so :math:`G_x` is odd and :math:`G_v` even. The cross information between a
reflection's position and :math:`v` is therefore odd in :math:`\mu`. Over reflections spread symmetrically within their
frames it vanishes, so the Si orientation fitted jointly costs the widths nothing on average. Left unfitted, a position
error of sd :math:`\tau` adds :math:`\tau^2` to every :math:`v` (:eq:`rf-omega-kernel`: Gaussians convolve). That
raises the floor, the one unsafe direction for (A6). Si's orientation error after calibration, about the pixel
angle over :math:`\sqrt{M}`, is of the order of 0.02 frames at ID11. That is larger than the bandwidth's 0.012, so
fitting the positions jointly is necessary, not optional.

**Proof:** ``tests/theory/test_refiner.py::test_si_position_orthogonal``,
``tests/theory/test_refiner.py::test_si_position_number``

**Tails raise the floor.** Bright Si peaks have weak tails over 5-9 frames, most likely thermal diffuse scattering
(measured on undeformed Si, AGENTS.md). Write a reflection's light as a core, the Bragg peak through the kernel,
holding :math:`1 - \tau` of it, and a tail holding :math:`\tau`, of which a share :math:`t_o` lies outside the
reflection's own frame. With :math:`S(v)` the core's share outside its frame, the light outside the frame is

.. math::
    :label: rf-si-tails

    S_{\text{obs}} = (1 - \tau)S(v) + \tau t_o, \qquad S_{\text{obs}} - S(v) = \tau\,(t_o - S(v)), \qquad
    \frac{\hat v - v}{v} = \frac{\tau\,(t_o - S)}{v\,\partial_v S} + O(\tau^2), \qquad
    v\,\partial_v S = \tfrac{1}{2}z\varphi(z) \le \tfrac{1}{2}\varphi(1) = 0.121,

with :math:`z = d/s` in the narrow limit (:eq:`rf-si-narrow`). :math:`S` rises strictly with :math:`v`
(:eq:`rf-omega-identify`). A fit with the kernel alone solves :math:`S(\hat v) = S_{\text{obs}}`, so it returns
:math:`\hat v > v` whenever the tail lies outside the frame more than the core does, :math:`t_o > S(v)`. For a tail
spread over several frames that is always. It is the unsafe direction for (A6), and taking the low end of the fit's
uncertainty does not undo a bias. At the reflections that carry the most information (:math:`z = 1`, :math:`S =
\Phi(-1) = 0.159`), a tail of 1 % lying almost wholly outside the frame raises :math:`v` by 7.0 % (:math:`s` by
3.4 %). Elsewhere the rise is larger.

**Proof:** ``tests/theory/test_refiner.py::test_si_tails`` (the mixture; the implicit derivative; the maximum of
:math:`z\varphi(z)`; the numbers).

What the data give: for :math:`s \lesssim 0.15` frames the core puts less than :math:`\Phi(-1/0.15) = 1.3 \times
10^{-11}` of its light two or more frames from its own, so those frames hold tail alone and measure it. The tail's
light in the reflection's own frame and the one beside it is not measured. There it is mixed with the core's spill,
and telling them apart needs a model of the tail within one frame of the Bragg point: a shape. So the floor
:math:`v_{\text{lo}}` cannot be taken from a fit of the frame shares to the kernel alone. It must come from a fit
that includes the tails. Which tail model to use (a diffuse-scattering form near the Bragg point, or a bound from the
measured decay) is the maintainer's choice, not made here.

The cut
-------

No estimator can remove the cut's bias:

.. math::
    :label: rf-no-unbiased

    c \ge 1:\quad \nexists\, h \text{ with } \operatorname{E}\big[h(r_1, r_2, \dots)\big] = \sum_p f_p \lambda_p
    \text{ for all } \lambda \ge 0, \text{ unless every } f_p = 0.

In :math:`e^{\sum\lambda}\operatorname{E}[h]`, the coefficient of :math:`\lambda_p` alone comes from a count of one in
cell :math:`p`, which is recorded as 0. So it equals the constant term, :math:`h(0, 0, \dots)`. The constant term must
be 0, and the coefficient of :math:`\lambda_p` must be :math:`f_p`.

**Proof:** ``tests/theory/test_refiner.py::test_no_unbiased_estimator`` (one cell, :math:`c = 1, 2, 3`; two cells,
:math:`c = 1`).

So a region's recorded sum misses the light the cut removes, and the miss can only be bounded. Per cell it is the
light below the cut, :math:`\lambda P(n \le c - 1)` (:eq:`mom-deficit`), and whatever :math:`\lambda`,

.. math::
    :label: rf-cut-bound

    0 \le \lambda P(n \le c - 1) \le \kappa_c, \qquad \kappa_1 = e^{-1}, \quad \kappa_2 = \phi^3 e^{-\phi} = 0.840,

(:math:`\phi` the golden ratio). The bias of a region's feature about a population's mean :math:`m` is therefore at
most :math:`\kappa_c \sum_{p \in R} |f_p - m| / (L P)_p`. That depends only on the region's cells, not on the light.
For a box of 7 × 7 pixels and 3 frames (with :math:`LP` constant over it, and :math:`N` counted in its units),
:math:`\sum |x - m| = 252` cell-pixels along one axis. At :math:`c = 1` a first moment of :math:`N` photons is off by at most :math:`92.7/N` px: 0.0093 px at :math:`10^4`. Its noise is
:math:`\sigma/\sqrt{N}`, so the bound is below the noise once :math:`N \ge (92.7/\sigma)^2`: 8600 photons for a
spot of :math:`\sigma = 1` px.

**Proof:** ``tests/theory/test_refiner.py::test_cut_deficit_bound``

The bound falls as :math:`1/N` and the noise as :math:`1/\sqrt{N}`. Faint spots are therefore the ones whose cut bias
can exceed their noise, by a factor this bound gives. The bound is tight in the worst case: light of one photon per
cell over the whole box. For a soft box every cell is weighted by its window, :math:`\kappa_c\sum_p|\phi_p(f_p -
m)|/(LP)_p`. The group rule
--------------

Every kept neighbour of a kept pixel is in its group, so :math:`|G_p| \ge 1 +` (its kept neighbours) on every
pattern. The probability of a small group then falls in each neighbour's :math:`a_q`. So if every neighbour of
:math:`p` is kept with probability at least :math:`a_*`,

.. math::
    :label: rf-group

    1 - w_p = P(|G_p| < m \mid p \text{ kept}) \le \sum_{j \le m - 2} \binom{8}{j} a_*^j (1 - a_*)^{8 - j}
    \quad (m = 3:\ (1 - a_*)^8 + 8 a_* (1 - a_*)^7),

:math:`8.2 \times 10^{-5}` when each neighbour holds 3 photons (:math:`a_* = P(n > 1)` at :math:`\lambda = 3`). The
group rule's loss is then :math:`e_p(1 - w_p)` per cell (:eq:`mom-deficit`).

**Proof:** ``tests/theory/test_refiner.py::test_group_rule_bound`` (the pattern inequality on every pattern checked,
through :func:`anri.io.imaged11.segment`; the derivative; the number; and the lone pair).

Without a bound on the neighbours' light there is none on the loss: two adjacent bright pixels with dark
neighbours are removed whole at :math:`m = 3`, however bright. (A5) rules such spots out, with one more property of
the point spread: that it is radially non-increasing, as a mixture of centred Gaussians is. Two facts follow.

**Leak inside a cell.** For a photon arriving anywhere in cell :math:`p`, each edge neighbour receives at least

.. math::
    :label: rf-psf-leak

    \ell = \sum_c f_c\left[\Phi(2/s_c) - \Phi(1/s_c)\right]\left[\Phi(1/s_c) - \tfrac{1}{2}\right]

of it (components of share :math:`f_c` and sd :math:`s_c`, in pixels). Each component's mass factorises; the mass
across the edge grows as the photon nears it; the mass along the edge falls as the photon leaves the middle. So the
least is at the far corner. For the measured point spread, :math:`\ell = 0.0124`.

**Reflection outside a cell.** A photon arriving beyond an edge of :math:`p` puts at least as much light in the cell
across that edge as in :math:`p`. Reflecting across the edge's line maps :math:`p` onto that cell and brings every
point of :math:`p` closer to the photon.

**Proof:** ``tests/theory/test_refiner.py::test_psf_leak_number`` (the monotonicities and the number),
``tests/theory/test_refiner.py::test_reflection_lemma``

Together, whatever the light arriving on the detector, the four edge neighbours of a cell hold at least
:math:`\ell\lambda_p`, and those of a pair of cells (six) at least :math:`\min(\ell, \tfrac{1}{2})` of the pair's
light. The largest of :math:`n` cells holds at least their mean, and :math:`P(n \le c)` falls with the light. So a cell
is in a group smaller than 3 with probability

.. math::
    :label: rf-group-psf

    1 - w_p \le 9\, P\big(n \le c \mid \ell\lambda_p/6\big), \qquad
    e_p(1 - w_p) \le 9\lambda_p P\big(n \le c \mid \ell\lambda_p/6\big) \le \frac{54\,\kappa_{c+1}}{\ell},

for any spot. The first term is the cell alone, the other eight the cell with one kept neighbour. The constant is
:math:`3.6 \times 10^3` photons per cell for the measured point spread, reached near :math:`\lambda_p \approx
800`.

**Proof:** ``tests/theory/test_refiner.py::test_group_rule_psf_bound``

The bound is rigorous and weak. It takes every photon at the worst place in its cell (the corner), every neighbour
at its least, and a union over eight pairs. A spot centred on a pixel leaks about three times :math:`\ell` into each
neighbour, and :doc:`recording`'s table shows such spots kept above about 100 photons. Only a model of where in the
cell the light falls would close the gap, and that is a shape. The page's own conclusion stands: in faint compact
spots the group rule's loss is bounded, not known. :eq:`rf-group-psf` puts it in :math:`\bar\Delta` as the
worst case; :eq:`rf-group` is the sharper bound wherever the neighbours' recorded light shows them bright.

Noise and error bars
--------------------

Each recorded value is a non-decreasing function of every cell's count: a kept pixel stays kept with more counts, and
more kept pixels only join groups. The counts are independent, so by Harris' inequality (the one-variable step,
:math:`2\operatorname{Cov}(f, g) = \operatorname{E}[(f(X) - f(Y))(g(X) - g(Y))] \ge 0`, applied one count at a time
by conditioning)

.. math::
    :label: rf-harris

    \operatorname{Cov}(r_p, r_q) \ge 0 \quad \text{for all } p, q,

and :math:`\operatorname{Cov}(r_p, r_q) = 0` beyond the :math:`(4m - 3) \times (4m - 3)` stencil (:doc:`recording`).
A sum with non-negative weights therefore has a variance at least the sum of its cells' variances: treating cells, or
regions closer than :math:`2(m - 1)` pixels in a frame, as independent understates every error bar, never overstates
it.

**Proof:** ``tests/theory/test_refiner.py::test_recorded_values_increasing`` (monotonicity through
:func:`anri.io.imaged11.segment`, every pattern of counts 0-3 on a strip, :math:`m = 1, 2, 3`; the one-variable
identity).

Error bars that need no noise model come from the residuals (:eq:`rf-linear`). Group the regions into blocks
independent of each other: connected components of the graph joining regions of one frame and dty row that are
within :math:`2(m - 1)` pixels, so different frames, rows and far regions are independent exactly, and
:math:`\matr{\Sigma}` is block-diagonal. The estimate's covariance is then :math:`\sum_b
\matr{A}_{:b}\matr{\Sigma}_{bb}\matr{A}_{:b}^T`. The block sandwich :math:`\sum_b
\matr{A}_{:b}\vec{e}_b\vec{e}_b^T\matr{A}_{:b}^T` puts the block of :eq:`rf-linear`'s residual covariance,
:math:`[(\matr{I} - \matr{H})(\matr{\Sigma} + \vec{\Delta}\vec{\Delta}^T)(\matr{I} - \matr{H})^T]_{bb}`, in place
of :math:`\matr{\Sigma}_{bb}`. So it errs large by the bias and small by the leverage :math:`\matr{H}`, whose share
falls as the number of unknowns over the number of blocks. It is consistent as the blocks per unknown grow, with no
model of the noise.

Counting the unknowns
---------------------

Merged light is seen only through ray sums, so a merged domain's unknowns cannot outnumber its independent rows. A
reflection's Friedel mate, :math:`-\vec{h}` at :math:`\omega + \pi`, sees the same rays, since :math:`\text{dty}_v(\omega
+ \pi) = 2y_0 - \text{dty}_v(\omega)`, with :math:`\vec{g} \to -\vec{g}`. Its first-moment rows of :math:`\matr{G}` are
minus this reflection's, and its count and metric rows are equal: it adds photons, not equations. For a domain
:math:`D` voxels across (a disc of :math:`\pi D^2/4` voxels, rows at the beam's FWHM), seen by :math:`M'` reflections
with distinct rays (Friedel pairs once), each reflection gives at most :math:`D` rows per statistic, so

.. math::
    :label: rf-count

    \operatorname{rank}\matr{G} \le \#\text{rows}
    \ \Rightarrow\
    D \le \frac{4M'}{\pi}\ \ (V), \qquad
    D \le \frac{4M'}{3\pi}\ \ (\matr{Y}^{(1)}:\ 3 \text{ per row, } 9 \text{ per voxel}), \qquad
    D \le \frac{2M'}{3\pi}\ \ (\text{the metric}:\ 1 \text{ per row, } 6 \text{ per voxel}),

as necessary conditions, not sufficient ones. For :math:`M = 300` reflections (:math:`M' = 150`) the limits are 191, 64
and 32 voxels. A uniformly oriented grain of 50-100 µm, scanned at 1 µm, exceeds the metric's. Its per-voxel strain is
then not determined by any statistic, before noise, the weak combinations or the beam's transfer enter, and the
singular values say so (:eq:`rf-smin`). Windows (:eq:`rf-window`) add rows only where the populations' light separates
along the ring, as in a deformed grain, not where it coincides.

**Proof:** ``tests/theory/test_refiner.py::test_count`` (the Friedel mate's rays and signs, symbolic; the counts'
arithmetic; the numbers).

**Resolution in a merged domain.** The count says whether a domain's fields are determined voxel by voxel; when they
are not, the Fourier slice says what is. Let a field of :math:`m` components :math:`\vec{e}(\vec{x})` (:math:`m = 1`
for :math:`V`, 3 for a row of the first moments, 6 for the metric) be supported in a disc of radius :math:`R = D/2`
voxels. A reflection with distinct rays sees the scalar :math:`\vec{q}_h^T\vec{e}`, and its rows' transform is that of
:math:`\vec{q}_h^T\hat{\vec{e}}(\vec{k})` on the line through the origin normal to its rays: two points of every circle
:math:`|\vec{k}| = \rho`. On that circle :math:`\hat{\vec{e}}` is a sum of angular harmonics :math:`e^{in\psi}`, each
an integral of :math:`J_n(\rho r)` over :math:`r \le R`, and :math:`|J_n(x)| \le (x/2)^n/n!` makes those with
:math:`|n| > \rho R` negligible. So the circle carries about :math:`m(2\rho R + 1)` unknowns against :math:`2M'`
samples, and

.. math::
    :label: rf-resolution

    \rho_{\max} = \frac{M'/m - 1/2}{R}, \qquad
    \Delta = \frac{\pi}{\rho_{\max}} = \frac{\pi m D}{2M' - m}\ \text{voxels}, \qquad
    \Delta \le 1 \iff D \le \frac{2M' - m}{\pi m}:

below :math:`\rho_{\max}` every frequency is determined where the :math:`\vec{q}_h` of the reflections near each
direction span the :math:`m` components; above it only frequencies near the reflections' own lines are. The
half-period :math:`\Delta`, the smallest feature resolved in every direction, grows linearly with the domain's width.
Full resolution needs half the width :eq:`rf-count` allows, which is necessary only. For Ni with 30 rings
(:math:`M' = 868`) the metric (:math:`m = 6`) is resolved voxel by voxel up to 92 voxels across; in a domain 348
voxels across (z45's largest grain), :math:`\Delta = 3.8` voxels.

**Proof:** ``tests/theory/test_refiner.py::test_resolution`` (the Bessel bound and its fall, at 30 digits; the count of
unknowns and samples on a circle; the numbers).

What an estimate gives there is a projection. With :math:`\matr{G}` rank-deficient there is no left inverse, and any
solution of the normal equations reached from :math:`\vec{Y}_{\text{ref}}` (the start, or a prior) is

.. math::
    :label: rf-null-bias

    \hat{\vec{Y}} = \matr{P}\vec{Y} + (\matr{I} - \matr{P})\vec{Y}_{\text{ref}}, \qquad
    \operatorname{E}[\hat{\vec{Y}}] - \vec{Y} = -(\matr{I} - \matr{P})(\vec{Y} - \vec{Y}_{\text{ref}}), \qquad
    \|\matr{P}(\vec{Y} - \vec{Y}_{\text{ref}})\| \le \|\vec{Y} - \vec{Y}_{\text{ref}}\|,

with :math:`\matr{P}` the projector on the row space (in the solver's metric). A combination whose functional lies in
the row space is unbiased; the domain's mean (:math:`\vec{k} = 0`, seen by every reflection) is one. Finer variation is
pulled towards the reference, in total never enlarged, though single voxels can over- or undershoot and the
components can mix (the projector couples them). So a map of a large merged domain is smoothed to about
:math:`\Delta` and damped towards its start, whatever the solver; the guard is to report each merged domain's
:math:`\Delta`, computed from its own reflections' angles and :math:`\vec{q}_h` (the reflections near each direction must
span the components), beside its map. Separated populations (deformed grains whose light the windows separate) are
not limited this way.

**The guard, per direction.** Locally the same count gives :math:`\Delta(\psi) = R\,\Theta_m(\psi)`, with
:math:`\Theta_m(\psi)` the narrowest arc of Fourier-line directions about :math:`\psi` whose reflections span the
:math:`m` components: an arc of width :math:`\Theta` carries :math:`m\rho R\Theta/\pi` unknowns on the circle of
radius :math:`\rho` against one sample per line in it. For :math:`M'` evenly spread lines :math:`\Theta_m = m\pi/M'`
and :math:`\Delta = \pi m D/(2M')`, :eq:`rf-resolution` without its zero harmonic. Two choices make it a number. Spanning
is measured against how the data set sees each component: the arc's Gram matrix, whitened by that of every line's rows
at its own direction (where its component along the ray is :math:`\pm\sin\theta`), must have its smallest
eigenvalue at least :math:`\tau^2` of its mean (:math:`\tau = 0.1`); so the weak block's :math:`\sin\theta` is the
baseline, and its cost is reported as the gains :math:`s_{\text{rms}}`, :math:`s^2_{\text{rms}}` (:eq:`rf-amplify`),
not as resolution. And :math:`R` is the domain's circumscribed radius, which errs large. On z45 (30 Ni rings, 0.25 µm
voxels, 5° flood-fill grains each with one mean orientation, which errs large too) the metric's half-period is 1.2
voxels in the median direction of the median grain and 6.8 in the largest grain, whose worst direction reaches 17.9
voxels (4.5 µm): the reflections' angles cluster.

**Definition:** the guard's measure of spanning and its :math:`\tau`; the uniform limit is
``tests/theory/test_refiner.py::test_resolution``. **Measured:** the z45 numbers, ``anri/sandbox/refine_soft/resolution.py``.

**Proof:** ``tests/theory/test_refiner.py::test_resolution`` (the Bessel bound and its decay, at 30 digits; the count
of unknowns and samples on a circle and the resolution, symbolic; the projection's bias and norm for a
rank-deficient system, symbolic; a functional in the row space unbiased; the numbers).

The weak directions
-------------------

Two months of refiners (tomography, pixel-wise EM, first moments, second moments, Gaussian populations) have
shared one failure: misfits between model and data are absorbed by the weak combinations of :doc:`limits` and by
free variables such as spreads, which run to unphysical values. This section derives why, for any statistic, and
what estimate avoids it.

**No statistic sees them.** A reflection carries the in-plane spatial frequency :math:`\vec{k}` only if its ray runs
along :math:`\vec{\xi} = \hat{\vec{z}} \times \hat{\vec{k}}` (the Fourier slice, :eq:`lim-slice`). Its
:math:`\vec{g}_0` is then :math:`a\hat{\vec{k}} + c\hat{\vec{z}} + s\hat{\vec{\xi}}`, with :math:`s` of the order
of :math:`\sin\theta` (:eq:`lim-ray`). Each of its photons has :math:`\vec{g} = \matr{F}\vec{g}_0`, so for every
function :math:`f`,

.. math::
    :label: rf-weak-any

    f\big((\matr{F} + \vec{v}\hat{\vec{\xi}}^T)\,\vec{g}_0\big) = f(\matr{F}\vec{g}_0) \quad \text{at } s = 0,
    \qquad
    \vec{g}_0^T\matr{C}\vec{g}_0 = a^2 C_{kk} + c^2 C_{zz} + 2ac\, C_{kz} + 2as\, C_{k\xi} + 2cs\, C_{z\xi} + s^2 C_{\xi\xi}.

So the data at frequency :math:`\vec{k}` see each population's :math:`\matr{F}` acting on :math:`\hat{\vec{k}}`
and :math:`\hat{\vec{z}}`, and its action on :math:`\hat{\vec{\xi}}` only through :math:`s`. To first order
:math:`\matr{F}\hat{\vec{\xi}} - \hat{\vec{\xi}} = -\matr{\beta}^T\hat{\vec{\xi}}`, the row :math:`\hat{\vec{\xi}}` of the
real-space distortion (:eq:`lim-slice`, :eq:`lim-weak-parts`). This holds whatever is
computed from them: pixels, histograms or moments of any order, the cut and the group rule included, since all of
these are functions of the photons' :math:`\vec{g}`. The metric's :math:`C_{\xi\xi}` is seen through :math:`s^2`. The
weak combinations are a property of single-axis scanning, not of a method. The second moments
:math:`\matr{Y}^{(2)}[\vec{g}_0, \vec{g}_0]` carry the same weights, so a population's spread has weak components too:
its spread of :math:`\matr{F}\hat{\vec{\xi}}`.

**Proof:** ``tests/theory/test_refiner.py::test_weak_for_any_statistic``

**How a misfit reaches them.** With :math:`\matr{G} = \matr{U}\matr{S}\matr{V}^T` (whitened by the weights), the
least-squares estimate's bias along the right singular vector :math:`\vec{v}_i` is
:math:`\langle\vec{u}_i, \vec{\Delta}\rangle / s_i` (:eq:`rf-linear`). A weak combination has :math:`s_i \propto
\sin\theta`, or :math:`\sin^2\theta` for :math:`C_{\xi\xi}`, so any misfit with any overlap on its data pattern
:math:`\vec{u}_i` is amplified by :math:`1/s_i`. For Ni (111 at 70 keV, 111 and 420 at 43 keV)
:math:`\sin\theta` = 0.0435, 0.0709 and 0.183: amplification by 5.5-23, and by 30-530 for :math:`C_{\xi\xi}`. A
nuisance fitted alongside (a free spread, a width) can only lower the effective :math:`s_i`, never raise it: its
Schur complement :math:`\vec{g}^T\matr{P}\vec{g} \le \vec{g}^T\vec{g}`. A misfit that a free spread could absorb is
absorbed there, at whatever value of the spread it takes.

.. math::
    :label: rf-amplify

    \vec{b} = \sum_i \frac{\langle\vec{u}_i, \vec{\Delta}\rangle}{s_i}\,\vec{v}_i, \qquad
    s_{\text{weak}} \propto \sin\theta, \qquad
    \vec{g}_w^T\matr{P}_\eta\vec{g}_w \le \vec{g}_w^T\vec{g}_w .

**Proof:** ``tests/theory/test_refiner.py::test_weak_amplification``,
``tests/theory/test_refiner.py::test_sin_theta_numbers``

**On a voxel grid they are seen through the model's geometry.** :eq:`rf-weak-any` is exact for continuous fields.
A reciprocal deformation constant on voxels of step :math:`h`, :math:`\matr{\beta}^*(\vec{x}) = \sum_v \matr{B}_v\chi(\vec{x} -
\vec{x}_v)`, has the transform :math:`\hat\chi(\vec{k})\matr{B}(\vec{k})`, with :math:`\matr{B}(\vec{k}) = \sum_v
\matr{B}_v e^{-i\vec{k}\cdot\vec{x}_v}` periodic on the reciprocal lattice. The reflections that carry an alias
:math:`\vec{k}_n = \vec{k} + 2\pi\vec{n}/h` see :math:`\matr{B}(\vec{k})` applied to :math:`\hat{\vec{k}}_n` and
:math:`\hat{\vec{z}}`, and :math:`\hat{\vec{k}}_n` has a component along :math:`\hat{\vec{\xi}}(\vec{k})`:

.. math::
    :label: rf-discrete

    \matr{B}(\vec{k} + 2\pi\vec{n}/h) = \matr{B}(\vec{k}), \qquad
    \matr{B}\hat{\vec{k}}_n = (\hat{\vec{k}}_n\cdot\hat{\vec{k}})\,\matr{B}\hat{\vec{k}}
    + \sin(\psi_n - \psi)\,\matr{B}\hat{\vec{\xi}},

with :math:`\psi`, :math:`\psi_n` the directions of :math:`\vec{k}` and :math:`\vec{k}_n`. So a voxel model sees its
weak combination :math:`\matr{B}(\vec{k})\hat{\vec{\xi}}(\vec{k})` with the coefficient :math:`\sin(\psi_n -
\psi)\,\hat\chi(\vec{k}_n)\,T(\vec{k}_n)`: through the voxel's assumed shape :math:`\hat\chi` and the beam's
transfer :math:`T` at frequencies beyond the beam's resolution. At the first alias of a beam whose FWHM is the voxel
step, :math:`T = e^{-\pi^2/(4\ln 2)} = 0.028` (:eq:`lim-transfer`, :math:`\Lambda = 1`), before :math:`\hat\chi`'s
factor: of the same order as the combination's physical visibility, :math:`\sin\theta = 0.04`-0.18 times its
coefficient. A voxel model therefore sees its weak combinations about as much through its own discretisation as
through the physics.

**Proof:** ``tests/theory/test_refiner.py::test_discrete_weak_directions`` (the periodicity; the decomposition; the
number).

The real sample is not constant on voxels: its content at :math:`\vec{k}_n` is its own structure at that frequency,
unrelated to :math:`\matr{B}(\vec{k})`. So a voxel model fits its weak combinations from the high-frequency tails of
its beam profile and voxel shape, which are exactly what a wrong beam profile or an unmodelled runout makes wrong.
That is the mechanism of the failures: the weak combinations are set by the model's errors, not by the data.

**Errors in the geometry.** An error :math:`\delta\matr{G}` (beam weights, a runout of about 1 µm, a beam profile
known only roughly) gives a misfit :math:`\delta\matr{G}\,\vec{Y}`, and :math:`\vec{Y}` is dominated by the lattice
itself: :math:`\matr{Y}^{(1)} \approx V\matr{I}`. How much of it reaches the deformation comes in three parts.

The features' form does not matter to a fit that keeps the statistics' covariance. An invertible recombination
:math:`\vec{T}' = \matr{Q}\vec{T}`, such as centring, maps :math:`\matr{G}` to :math:`\matr{Q}\matr{G}` and
:math:`\matr{\Sigma}` to :math:`\matr{Q}\matr{\Sigma}\matr{Q}^T`. Since :math:`\matr{Q}^T(\matr{Q}\matr{\Sigma}
\matr{Q}^T)^{-1}\matr{Q} = \matr{\Sigma}^{-1}`, the generalised-least-squares estimate is unchanged, and so is its
bias. Centring the features on a reference per region, :math:`\vec{g} - \vec{g}_R` and :math:`|\vec{g}|^2 -
|\vec{g}_R|^2` with the counts alongside, matters only for weights that drop the covariance, such as diagonal weights.
The uncentred :math:`T[\vec{g}]` is almost :math:`\vec{g}_R T[1]`; centring removes that correlation, and diagonal
weights then come close to the full ones.

A population's error common to all of its rows is absorbed exactly. Write the weights' error as :math:`\delta a_{bk}
= a_{bk}(\epsilon_k + \nu_{bk})`, with :math:`\epsilon_k` the part common to every row and reflection of population
:math:`k`. Then :math:`(V_k, \matr{Y}_k) \to (1 + \epsilon_k)(V_k, \matr{Y}_k)` reproduces the data, and the mean
deformation :math:`\matr{Y}_k/V_k` does not change. The rest, :math:`\nu_{bk}`, which varies from row to row, cannot
be absorbed by any per-population unknown. It reaches a region's centred first moment as

.. math::
    :label: rf-centre

    \sum_k a_{bk}\,\nu_{bk}\,V_k\,(\vec{m}_k - \vec{g}_R), \qquad \vec{m}_k = \matr{Y}^{(1)}_k\vec{g}_0/V_k,

proportional to each population's deviation from the region's reference. Nothing here assumes grains. A region is
whatever populations overlap in that reflection and row. With :math:`\vec{g}_R` the region's predicted light-weighted
mean, the deviation is the spread of those populations' mean scattering vectors. Where they are nearly co-oriented it
is about :math:`10^{-3}` of the lattice. Where a region merges misoriented populations (a strongly deformed voxel's
populations, or unrelated spots that overlap on the ring) it is their misorientation, up to degrees. So the
protection holds region by region, and is weakest where regions are most merged. The misfit left for the deformation
is the row-to-row part :math:`\nu` of the geometry's relative error, times that spread. A runout that is common to
every voxel and periodic in omega is also of the drift's form (:mod:`anri.index.drift`, measured from Friedel pairs),
and can be fitted as one function of omega for the whole map.

**Proof:** ``tests/theory/test_refiner.py::test_centred_features`` (the recombination identity; the common scale
absorbed; the misfit's form)

**What to estimate.** Every voxel's numbers are estimated by the left inverse of :eq:`rf-linear`, each with its own
covariance and its own bias bound :math:`\sum_j |A_{ij}|\bar\Delta_j`, and reported as not determined where the bound
or the error bar exceeds the precision sought. Nothing is removed from the estimate and no voxel's value depends on a
prior over its neighbours'; the singular directions (:eq:`rf-smin`) are a diagnostic of which combinations are weak,
not a step of the estimate.

**Anri's rule:** no truncation. Keeping only the singular directions with :math:`s_i \ge s_{\min}` would estimate
:math:`P_{\text{seen}}\vec{Y}` (:eq:`rf-project`), not :math:`\vec{Y}`: the right singular vectors span many voxels,
so each voxel's value would become a combination of its neighbours' (the resolution matrix :math:`P_{\text{seen}} =
\sum_{s_i \ge s_{\min}}\vec{v}_i\vec{v}_i^T`), and the directions dropped include those the beam's transfer
attenuates (:eq:`lim-transfer`): a coupling between voxels and a low-pass filter. Its bias bound, below, is stated so
that the cost of what Anri does not do is known.

.. math::
    :label: rf-project

    \hat{\vec{Y}}_{\text{seen}} = \sum_{s_i \ge s_{\min}} \frac{\langle\vec{u}_i, \vec{T}\rangle}{s_i}\,\vec{v}_i,
    \qquad
    |\operatorname{E}[\hat{\vec{Y}}_{\text{seen}}] - P_{\text{seen}}\vec{Y}| \le \frac{|\vec{\Delta}|}{s_{\min}}.

**Proof:** ``tests/theory/test_refiner.py::test_projected_estimator``

No constraint between voxels fills the weak combinations (:doc:`limits`, Anri's rule): a no-dislocation
constraint would fill two of the three and couple neighbouring voxels. Separated populations are not affected: alone
in their regions, they are seen in every reflection with all nine numbers (:doc:`limits`), with no tomography to
weaken them.

Are regions needed?
-------------------

The regions (boxes and their unions) are the refiner's most delicate part: they come from a model, they must hold
all of their populations' light, and a region chosen from the data is biased (:eq:`mom-select`). This section asks
whether a shape-free refiner can do without them, and what their data-dependence actually costs.

**Why regions.** Any statistic summed over a fixed set :math:`R` of cells has the expectation :math:`\sum_k a_{bk}\int
K_R(\matr{F})\,d\mu_k(\matr{F})` (:eq:`rf-hist`, at :math:`\kappa = 0`; :eq:`rf-beam-exact` in general), with :math:`K_R(\matr{F})` the probability that a photon of a
sub-volume :math:`\matr{F}` lands in :math:`R`. The unknowns of a moment refiner are a few moments of each population
(:eq:`rf-moments`), not its whole distribution. :math:`\int K_R\,d\mu` is a function of those moments for every
:math:`\mu` only if :math:`K_R` is constant on the population's support: only if :math:`R` holds all of its light.
Otherwise two distributions with the same mass and mean put different light in :math:`R`. For an edge of the
instrument's kernel (width :math:`w`) at distance :math:`c` from a population's mean, one point at the mean and two
points :math:`\pm e` either side of it differ by

.. math::
    :label: rf-forced

    \Phi\!\left(\frac{c}{w}\right) - \tfrac{1}{2}\left[\Phi\!\left(\frac{c + e}{w}\right) + \Phi\!\left(\frac{c - e}{w}\right)\right]
    \ne 0 \quad (c \ne 0,\ e > 0),

while a region holding every photon of both gives each exactly its mass. So a refiner whose unknowns are moments, with
no model of the sample's spread, needs regions complete for their populations. Fixed bins do not escape this: a bin
defined on the detector cuts a population's light by its shape, and a bin defined in orientation space (a cell of
:math:`\matr{F}`, so that it means the same sub-population in every reflection) has, in each reflection, the image
of the cell widened by the instrument as its complete region: a box.

**Proof:** ``tests/theory/test_refiner.py::test_regions_forced`` (the difference at the page's example; a complete
region's sum is the mass for any distribution).

**The alternative, and its cost.** Without complete regions, the unknowns must be the distributions themselves,
resolved finely enough that :math:`K_R` is linear across each cell of :math:`\matr{F}`: each voxel's mass and first
moment per cell, with the instrument's kernel known. For a cell of half-width :math:`\delta` and a kernel of width
:math:`w`, the mass of a pixel or frame :math:`K(\mu) = \Phi((b - \mu)/w) - \Phi((a - \mu)/w)` has
:math:`|K''| \le 2\varphi(1)/w^2` (since :math:`|z\varphi(z)| \le \varphi(1)`), so linearising it across the cell errs
by

.. math::
    :label: rf-cell-linear

    |K(\mu + \delta) - K(\mu) - K'(\mu)\,\delta| \le \varphi(1)\left(\frac{\delta}{w}\right)^2 = 0.242\left(\frac{\delta}{w}\right)^2,
    \qquad
    n_{\text{cells}} = \left(\frac{\Delta}{2\delta}\right)^3,

of the cell's light, in every cell of the data it reaches; :math:`n_{\text{cells}}` cells cover a population of
rotation range :math:`\Delta`. At ID11's instrument width (:math:`w \approx 0.01°`), :math:`\delta = w/10` keeps the
error at :math:`2.4 \times 10^{-3}`, and needs :math:`1.25 \times 10^5` cells for a population spread over 0.1° and
:math:`1.25 \times 10^8` over 1°, each with ten unknowns, in every voxel. The moments need sixteen. For a deformed
sample the regions are therefore not a convenience: without them, the problem is the indexer's tomography
(:doc:`indexing`) at a thousand times its orientation resolution. For a nearly perfect crystal, whose spread is the
instrument's, the cells are few and the alternative is affordable.

**Proof:** ``tests/theory/test_refiner.py::test_cell_linearisation`` (the bound on :math:`|z\varphi(z)|`; Taylor's
remainder; the numbers).

**What a data-chosen region costs.** The regions come from the indexer, fitted to the same data, so they are random.
That alone does not bias the statistic beyond a measurable amount. If the chosen region :math:`\hat{R}` lies between
two fixed regions, :math:`R_0 \subseteq \hat{R} \subseteq R_1`, then for any features :math:`f_p`,

.. math::
    :label: rf-sandwich

    \Big|\sum_{p \in \hat{R}} r_p f_p - \sum_{p \in R_0} r_p f_p\Big| \le \sum_{p \in R_1 \setminus R_0} r_p |f_p|,
    \qquad
    \Big|\operatorname{E}\Big[\sum_{p \in \hat{R}} r_p f_p\Big] - \sum_{p \in R_0}\operatorname{E}[r_p] f_p\Big|
    \le \sum_{p \in R_1 \setminus R_0}\operatorname{E}[r_p]\,|f_p| :

the sum over :math:`R_0` is a fixed region's, unbiased (:eq:`mom-expect`), and everything the choice can change lies
in the band :math:`R_1 \setminus R_0`, whose light is the expectation of a fixed region's sum and so is measured
without bias by the data there. With the indexer's orientation within :math:`e` of the truth (:eq:`rf-box-margin`),
:math:`R_0` and :math:`R_1` are the boxes for the extreme placements within :math:`e`, both fixed by the truth: the
band is a shell of width about :math:`2e` in the box margins, far from the spots' centres, and its light is the
selection bias's bound. Where the indexer's error exceeds :math:`e` (a probability its confidence gives), the bound
does not hold, and the report says so. Splitting the data (boxes from some frames, statistics from the others) is not
needed: it would halve the counts to remove a bias the band already bounds.

**Proof:** ``tests/theory/test_refiner.py::test_sandwich`` (every region between :math:`R_0` and :math:`R_1` on a
strip, exactly; the triangle inequality).

.. _theory_refiner_windows:

Windows instead of regions
--------------------------

**When regions merge.** A region is a connected union of boxes, so it grows wherever boxes overlap, and overlap is
what deformed metals do: many populations along each ray, with small accumulating misorientations, lay their boxes
side by side along each ring (the bananas). Take a ring of multiplicity :math:`m_h` (Friedel mates included) and
:math:`N` populations of unrelated orientation lit in a row. Each population's reflections on the ring cross the Ewald
sphere twice per turn. With boxes :math:`b_\eta \times b_\omega` placed independently and uniformly on the ring's
:math:`(\eta, \omega)` torus:

.. math::
    :label: rf-coverage

    \lambda = \frac{2 m_h N\, b_\eta b_\omega}{4\pi^2}, \qquad
    P(\text{a point in no box}) = \Big(1 - \frac{\lambda}{2 m_h N}\Big)^{2 m_h N} \le e^{-\lambda}, \qquad
    \operatorname{E}[\text{other boxes meeting a box}] = 4\lambda\,\frac{2 m_h N - 1}{2 m_h N},

the last for boxes of one size, which meet when their centres are within :math:`2b_\eta \times 2b_\omega`. For Ni 220
(:math:`m_h = 12`) and :math:`N = 3000`, one population per voxel along a ray of a 3000-step map, boxes of 1° give
:math:`\lambda = 0.56`: each box meets 2.2 others, so the regions join along the ring. Boxes of 5° give
:math:`\lambda = 13.9`, and only :math:`9.3 \times 10^{-7}` of the ring is in no box. Boxes of 0.2° meet 0.089 others,
and a 400-step map at 1° meets 0.30. Populations of one grain overlap by design and are merged on purpose; :math:`N`
counts unrelated orientations, which in a texture is every voxel along the ray. The real region sizes are known from
the indexer's boxes before the fit. A region that holds most of a ring gives a handful of moments for thousands of
populations.

**Proof:** ``tests/theory/test_refiner.py::test_coverage`` (:math:`\log(1 - x) \le -x`; the meeting count; the
numbers).

**Soft boxes.** The completeness that :eq:`rf-forced` demands comes from a region's edge: an indicator, whose sum
over a population depends on how its light lies about the edge. A weight that is smooth where every population's
light lies needs no completeness at all. Each population :math:`k` gets, in each reflection, a window
:math:`\phi_k`: a Gaussian of peak 1 and width :math:`W_k` in the angles of :math:`\vec{g}` along and across the
ring and in omega, centred on its predicted spot, and faded to zero before every unmeasured cell (below). It is fixed
before the data, from the indexer's populations and the detector's mask. Its statistic is :eq:`rf-statistic` with each
cell weighted by :math:`\phi_{k,p} = \phi_k(\hat{\vec{g}}_p)`:

.. math::

    T_k[f] = \sum_p \frac{M_{\text{ref}}}{M_j}\,\frac{r_p\,\phi_{k,p}\, f(\hat{\vec{g}}_p)}{L(\hat{\vec{g}}_p) P(\hat{\vec{g}}_p)},
    \qquad f \in \{1,\ \vec{g} - \vec{c}_k,\ |\vec{g}|^2 - |\vec{c}_k|^2\},

(the basis :math:`\{1,\ \vec{g} - \vec{c}_k,\ |\vec{g} - \vec{c}_k|^2\}` spans the same statistics, :eq:`rf-features`;
the code keeps the basis written above, in float64, :eq:`rf-round`).

The soft boxes of other populations overlap it freely. Every population whose light reaches it is in its model: a
photon of population :math:`k'` with scattering vector :math:`\vec{g}` has the weight :math:`\chi(\vec{g}) =
\phi_k(\vec{g})\, w_{bk'}(\omega_h(\vec{g}))`, the window times the beam's weight at the omega where :math:`\vec{g}`
diffracts (A3). The cut, the group rule, the binning and the instrument enter as for regions (below and above). For
any distribution :math:`\mu_{k'}` and any feature :math:`f`, Taylor's theorem for :math:`\chi` about that population's
prediction :math:`\vec{c} = \vec{g}_0` gives

.. math::
    :label: rf-window

    \begin{aligned}
    \int\chi f\, d\mu_{k'} &= \chi(\vec{c})\int f\, d\mu_{k'} + f(\vec{c})\,\nabla\chi(\vec{c})\cdot\vec{m}_1 + R, \qquad
    \vec{m}_1 = (\matr{Y}^{(1)}_{k'} - V_{k'}\matr{I})\,\vec{g}_0, \\
    |R| &\le \tfrac{1}{2}\|\nabla^2\chi\|\int|\vec{g} - \vec{c}|^2\,|f|\, d\mu_{k'}
    + |\nabla\chi(\vec{c})|\int|\vec{g} - \vec{c}|\,|f - f(\vec{c})|\, d\mu_{k'},
    \end{aligned}

with :math:`\|\nabla^2\chi\|` the largest second directional derivative between :math:`\vec{c}` and the light.
:math:`\int f\,d\mu` is linear for each feature: :math:`V`, :math:`\matr{Y}^{(1)}\vec{g}_0 - V\vec{c}_k` and
:math:`\vec{g}_0^T\matr{Y}^C\vec{g}_0 - V|\vec{c}_k|^2` (:eq:`rf-moments`). The metric stays exact under any
rotation (:eq:`rf-invariant`): only the weight is expanded, never the feature.

**Proof:** ``tests/theory/test_refiner.py::test_window_taylor`` (the identity, exact for every affine weight and any
three sub-volumes with any feature values; the moments' linearity; the first-order integral remainder and its
constant).

So each soft box's statistics are linear in :math:`(V, \matr{Y}^{(1)}, \matr{Y}^C)` of every population whose light
reaches it, with coefficients :math:`\chi(\vec{c}_{k'})` and :math:`\nabla\chi(\vec{c}_{k'})` from the geometry,
however the populations overlap. No population needs to be complete in any soft box, and nothing is merged. Two
populations of one voxel are told apart by the difference of their weights in each other's soft boxes, and
:eq:`rf-identify` says what is determined, from those weights. A hard box is the case of an indicator weight. Its
derivatives vanish inside, so a complete box has no remainder, and an incomplete one has no bound (:eq:`rf-forced`).

**What sets the remainder.** :math:`\chi` is the window times the beam's weight, each smooth on its own angular scale:
the window's :math:`W`, and the angle :math:`\sigma_b|\sin\eta|/(r + |r_f|)` of :math:`\vec{g}` over which the voxel
crosses the beam (:eq:`rf-beam-taylor`; a turn of :math:`\vec{g}` moves its omega by the turn over
:math:`|\sin\eta|`). With :math:`a` a population's rms extent about its prediction, which holds the indexer's error
:math:`e` and its spread :math:`s` (:math:`a^2 = e^2 + s^2` for an offset and a spread), the remainder relative to the
population's light is of order :math:`\kappa_w^2`, for

.. math::
    :label: rf-window-norms

    \kappa_w = \frac{a}{W_{\text{eff}}}, \quad
    W_{\text{eff}} = \min\Big(W,\ \frac{\sigma_b|\sin\eta|}{r + |r_f|}\Big); \qquad
    \|\phi'\| = \frac{e^{-1/2}}{\sigma}, \quad \|\phi''\| = \frac{1}{\sigma^2}

for a Gaussian window or beam profile of peak 1 and sd :math:`\sigma`. :math:`\kappa_w` is :eq:`rf-beam-taylor`'s
:math:`\kappa` with the indexer's error added, and the window's own width.

**Proof:** ``tests/theory/test_refiner.py::test_window_norms`` (the critical points of the Gaussian's derivatives and
their values).

**The widths.** For the counts (:math:`f = 1`) the remainder is at most :math:`\tfrac{1}{2}\|\nabla^2\chi\|\,N a^2`
for a population of :math:`N` photons in the row and reflection. Holding it below their counting noise
:math:`\sqrt{N}` (:math:`\rho = 1`, as for the cut in :eq:`rf-bias-neff`), with :math:`\|\nabla^2\chi\| = C/W^2`:

.. math::
    :label: rf-window-width

    W \ge a\,\Big(\frac{C\sqrt{N}}{2}\Big)^{1/2}, \qquad
    C = 1 \ \text{(a Gaussian)}, \qquad C = 13.5 \ \text{(within } W \text{ of an unmeasured cell)}:

7.07 and 22.4 times :math:`a` at :math:`N = 10^4` and :math:`10^6` photons, and 26.0 and 82.2 within the fade
(:eq:`rf-fade`), a widening of :math:`\sqrt{13.5} = 3.68`. A soft box takes the largest width that any population whose light reaches
it asks for. :math:`a` and :math:`N` are the indexer's, so the widths are fixed before the fit. The beam's scale in
:eq:`rf-window-norms` must pass the same test, for the population's spread alone once the beam is taken at its own mean
(:eq:`rf-mean-omega`): :math:`s \le W_{\text{beam}}\,(2/\sqrt{N})^{1/2}`. At 1.5 mm from the axis, a 1 µm beam and
:math:`|\sin\eta| = 0.5`, :math:`W_{\text{beam}} = 1.4 \times 10^{-4}` rad, so a population of :math:`10^4` photons there
would need :math:`s \le 2.0 \times 10^{-5}` rad, against :math:`1.7 \times 10^{-4}` for an instrument-limited one
(0.01°). No width achieves that, since the window cannot make the beam smoother. Such a population is reported as
beyond the beam's limit, with its :math:`\kappa_w`. The first moments' and the metric's remainders are bounded by the same terms of :eq:`rf-window` and
are tested by the doubled widths (:eq:`rf-width-check`).

**Proof:** ``tests/theory/test_refiner.py::test_window_width`` (the inequality solved for :math:`W`; the numbers),
``tests/theory/test_refiner.py::test_window_beam_numbers`` (the beam's scale and the extent it allows).

**Anisotropic windows.** A spot's light is not equally extended in every direction of :math:`\vec{g}`. The detector's
point spread and pixels move :math:`\hat{\vec{k}}_{\text{out}}` across the detector, so they spread :math:`\vec{g}`
radially by :math:`\sigma_{2\theta}/(2\tan\theta)` and along the ring by :math:`\sigma_{2\theta}/(2\sin\theta)` of
:math:`|\vec{g}|`, about equal at low angles and large there: 0.26° on Ni 111 at 0.18972 Å and 139 mm, for a point
spread of 0.7 pixel and the pixel itself. Along :math:`\hat{\vec{k}}_{\text{out}}`, close to the direction a turn in
omega moves :math:`\vec{g}` at low angles, they spread it not at all, and the light there is as narrow as the
indexer's error and the frame allow (0.05°). An isotropic window must then be as wide as the largest extent in
every direction. Take instead a Gaussian of covariance :math:`\matr{\Sigma}_W`, :math:`\phi = \exp(-\tfrac{1}{2}
\vec{y}^T\vec{y})` with :math:`\vec{y} = \matr{\Sigma}_W^{-1/2}(\vec{g} - \vec{c})`. In :math:`\vec{y}` its Hessian
has norm at most 1, so :math:`(\vec{g} - \vec{c})^T\nabla^2\phi\,(\vec{g} - \vec{c}) \le C|\vec{y}|^2`, and the counts'
remainder of :eq:`rf-window` is at most :math:`\tfrac{1}{2}C N \operatorname{tr}(\matr{\Sigma}_W^{-1}\matr{S})`, with
:math:`\matr{S} = \operatorname{E}[(\vec{g} - \vec{c})(\vec{g} - \vec{c})^T]` the light's second moment about the
prediction. Held below the counting noise as in :eq:`rf-window-width`,

.. math::
    :label: rf-window-aniso

    \operatorname{tr}(\matr{\Sigma}_W^{-1}\matr{S}) \le \frac{2}{C\sqrt{N}}, \qquad
    \matr{\Sigma}_W = \frac{3C\sqrt{N}}{2}\,\matr{S}
    \ \text{is the smallest such window}, \qquad
    \frac{\det\matr{\Sigma}_W}{\det(W^2\matr{I})} = \frac{27\det\matr{S}}{(\operatorname{tr}\matr{S})^3} \le 1,

the last against the isotropic window of :eq:`rf-window-width` (:math:`a^2 = \operatorname{tr}\matr{S}`, which is the
case :math:`\matr{\Sigma}_W = W^2\matr{I}` of the first inequality). Smallest means of least volume
(:math:`\det\matr{\Sigma}_W`): it maximises :math:`\log\det\matr{\Sigma}_W^{-1}` under the constraint, and each
principal axis is :math:`\sqrt{3}` times the isotropic factor times its own extent. For the example above (0.26° in
the detector's two directions, 0.05° in the third) the window is 1.21 times the isotropic width in the first two and
0.23 times it in the third, and holds 0.12 of its volume: 8.5 times fewer cells and less of other populations' light. :math:`\matr{S}` needs only an upper bound
in the Loewner order, since :math:`\operatorname{tr}(\matr{\Sigma}_W^{-1}\matr{S})` grows with :math:`\matr{S}`: the
indexer's error contributes :math:`(\vec{\delta}\times\vec{c})(\vec{\delta}\times\vec{c})^T \preceq e^2|\vec{c}|^2
\matr{P}_t` (:math:`\matr{P}_t` the projector on the tangent plane), and the spread and the instrument's independent
offsets (point spread and pixel, sensor depth, the frame's omega width, bandwidth, convergence) add their covariances,
each pushed through its Jacobian to :math:`\vec{g}`. A wider window in the Loewner order keeps the condition, so a
component (:eq:`rf-blocks`) may share one :math:`\matr{\Sigma}_W` that dominates its members'. The fade
(:eq:`rf-fade`) is defined in :math:`\vec{y}`, over unit width, where its constants hold unchanged. Since
:math:`|\vec{y}| \ge |\vec{g} - \vec{c}|/W_{\max}`, with :math:`W_{\max}` the largest principal width,
:eq:`rf-truncate` and :eq:`rf-blocks` hold with :math:`W = W_{\max}`; the gradient's bound becomes
:math:`(R/W_{\min})e^{-R^2/2}`. Joins measured in the windows' own metric would be tighter; they are not derived here.

**Proof:** ``tests/theory/test_refiner.py::test_window_aniso`` (the whitened Hessian's norm; the chain rule for the
quadratic form; Lagrange's stationarity and the constraint for the least volume; the volume ratio by AM-GM; the
Loewner bound for the rotation error; the numbers).

**The beam at each population's own mean.** In :math:`\nabla\chi(\vec{c})` the beam's factor contributes
:math:`w'\,\nabla(\text{dty}\circ\omega_h)`: the light moves between rows by its first moment. So the indexer's error in
a population's mean omega enters :math:`\matr{G}` linearly, through :math:`\vec{m}_1`, with a known coefficient. Its
remainder, though, still holds that error: :math:`a^2 = e^2 + s^2`, and far from the axis :math:`e` alone fails the
beam's test. Under (A7) the weight is known in closed form at any omega, so it need not be expanded about the indexer's
prediction at all. Taken instead about the population's own mean scattering vector, from its first moment,

.. math::
    :label: rf-mean-omega

    \bar{\vec{g}}_k = \frac{\matr{Y}^{(1)}_k\vec{g}_0}{V_k}
    \ \Rightarrow\ \int(\vec{g} - \bar{\vec{g}}_k)\, d\mu_k = \vec{0}, \qquad
    \int\chi f\, d\mu_k = \chi(\bar{\vec{g}}_k)\int f\, d\mu_k + R, \qquad
    P' = -\frac{u}{\sigma_b^2}P, \quad P'' = \frac{u^2 - \sigma_b^2}{\sigma_b^4}P,

the first-order term of :eq:`rf-window` vanishes identically. :math:`R` is :eq:`rf-window`'s remainder with
:math:`\vec{c}` replaced by :math:`\bar{\vec{g}}_k`, and the extent :math:`a` is the spread :math:`s` alone. The
indexer's error is gone from the model and from its remainder. The means come from the fit, so the solve is
iterated: solve with the weights at the current means, take each population's new mean from its fitted first moment,
and repeat. Each step is the linear solve of :eq:`rf-window` expanded about the current means, whose first-order term
is the weights' derivative: Gauss-Newton on the exact Gaussian weight. The soft boxes stay where the indexer put
them; only :math:`\matr{G}`'s weights move. Its convergence is local and is not proved here: each run reports the
means' last step against their error bars, and the first step starts within the indexer's :math:`\kappa_w`. Windows
do not relax :math:`\kappa`, which the spread alone now sets.

**Proof:** ``tests/theory/test_refiner.py::test_mean_omega`` (the first moment about the mean vanishes for any three
sub-volumes; an affine weight about the mean leaves only the covariance term; the Gaussian's derivatives). The beam crossing a population's own omega extent
is a sampling limit (:eq:`rf-beam-voxel`). Soft boxes remove the merging, which comes from the overlap of many
populations, each compact.

**The cut, the choice and the error bars.** The cut's bound for a soft box weights every cell by :math:`|\phi_p|`
(:eq:`rf-cut-bound`). The weights come from the indexer, fitted to the same data. As for regions (:eq:`rf-sandwich`),
the choice can change a statistic by at most the recorded light times the weights' change over the indexer's
uncertainty. The soft boxes overlap, but cells in different frames and rows are independent exactly, so the
sandwich's blocks (:eq:`rf-harris`) are (row, frame) pairs, whatever the soft boxes.

**The check.** Every estimate targets the same moments, whatever the widths. So the solve with every width doubled,
:math:`\hat{\vec{Y}}' = \matr{A}'\vec{T}'`, estimates what :math:`\hat{\vec{Y}} = \matr{A}\vec{T}` does, and the two
differ only by their remainders and their noise:

.. math::
    :label: rf-width-check

    \operatorname{E}\big[\hat{\vec{Y}} - \hat{\vec{Y}}'\big] = \matr{A}\vec{\Delta} - \matr{A}'\vec{\Delta}', \qquad
    \operatorname{Cov}\big[\hat{\vec{Y}} - \hat{\vec{Y}}'\big] = \sum_b (\matr{A}_{:b}\vec{\xi}_b - \matr{A}'_{:b}\vec{\xi}'_b)
    (\matr{A}_{:b}\vec{\xi}_b - \matr{A}'_{:b}\vec{\xi}'_b)^T \text{ in expectation},

with :math:`b` the (row, frame) blocks, :math:`\vec{\xi}` the noise, and the block sandwich estimating the covariance
from the residuals. A difference beyond :math:`z` of its standard deviations shows a remainder that the bound did not
hold, and the population is reported as not determined. The check is necessary, not sufficient. Where the beam's
scale sets :math:`W_{\text{eff}}`, doubling :math:`W` leaves the remainder alone and the check cannot see it, so
:math:`\kappa_w` is reported beside it.

**Proof:** ``tests/theory/test_refiner.py::test_width_check`` (two left inverses of two systems with the same
unknowns: the expectation of the difference, and its covariance from shared and separate noise, symbolic).

Cells with no data
------------------

On cells that were never measured (the gaps between modules, masked pixels, the area beyond the detector's edges, the
frames beyond the scan), the data are missing, not zero, and so is the light that fell there. This is not censoring.
A censored cell was measured and said "below the cut"; an unmeasured one says nothing. A window that vanishes on the
whole unmeasured area :math:`U` (as a set of positions, not only of cell centres) makes the mask invisible:

.. math::
    :label: rf-mask

    \phi = 0 \text{ on } U \ \Rightarrow\
    \sum_{p \notin U} r_p\,\phi_p f_p = \sum_p r_p\,\phi_p f_p, \qquad
    \operatorname{E}\Big[\sum_{p \notin U} \frac{r_p\,\phi_p f_p}{(LP)_p}\Big]
    = \sum_{k'} |F_h|^2 A_{k'h}\int\chi f\, d\mu_{k'} - (\text{the cut and the group rule}).

A photon that lands in :math:`U` is lost, and has weight 0 in the model; any other lands in a measured cell. So the
statistic is the window's on a detector without gaps, exactly, and :eq:`rf-window` holds as written. A masked pixel is
never kept, so near :math:`U` the group rule removes more (:eq:`rec-animal` with :math:`a_q = 0`). The window therefore
vanishes also within the rule's reach of :math:`U`, :math:`m - 1` pixels (:eq:`rec-reach`). A spot that straddles a gap
keeps the information of its measured part. The light in the gap costs information, never accuracy, and no spot is
dropped.

**Definition:** the masked window; the two sums agree term by term, and every photon's weight is :math:`\phi` at
where it lands.

The window fades to zero before each edge of :math:`U`, over its own width :math:`W`, so the fade adds no number to
choose. The fade is one fixed curve, the step

.. math::
    :label: rf-fade

    S(z) = 10z^3 - 15z^4 + 6z^5 \ \text{on } [0, 1], \qquad
    S^{(k)}(0) = S^{(k)}(1) = 0\ \ (k = 1, 2), \qquad
    \|S'\| = \tfrac{15}{8}, \quad \|S''\| = \tfrac{10}{\sqrt{3}} = 5.77,

extended by 0 below and 1 above, twice continuously differentiable, as a first-order expansion needs. Let :math:`B` be
1 on an interval (the masked cells, grown by the group rule's reach) and fall to 0 through :math:`S` over :math:`W` on
either side. Then each masked rectangle (a gap, a masked pixel, the detector's edge; in omega, the scan's ends)
contributes the factor :math:`1 - B_s(s)\,B_f(f)`, which is 0 on it and 1 beyond the fade. Rectangles closer than
:math:`2W` are first merged into one, so that at most one factor fades at any point. The window is :math:`\phi` times
the factors. At a rectangle's corner the factor's gradient is at most :math:`\sqrt{2}\|S'\|/W` and its second
directional derivative :math:`(\|S''\| + \|S'\|^2)/W^2`. So the product rule bounds the faded window's second
derivative by :math:`C/W^2`, with :math:`C = \|\phi''\|W^2 + 2\|\phi'\|W\cdot\sqrt{2}\|S'\| + \|S''\| + \|S'\|^2 =
13.5` (9.05 along an edge), the constant of :eq:`rf-window-width`.

**Proof:** ``tests/theory/test_refiner.py::test_fade`` (the end values and derivatives; their largest values; the
corner's derivatives; the product rule's constants).

A hard box cannot do this. It is an indicator, and a box meeting :math:`U` loses whatever its population put there, by
its shape (:eq:`rf-forced`). In a likelihood with a model of every cell's light, such as the indexer's, unmeasured
cells simply drop out (:doc:`indexing`, :eq:`idx-coverage`).

Shared pixels (:eq:`rec-shared`) are not corrected for yet: their outputs are cells like any other. Where it matters,
on about 1 % of the pixels, the cut can remove more light from them, their binning bound is that of a cell two pixels
wide (:eq:`rf-alias-wide`), and their noise is correlated.

One linear solve, and its split
-------------------------------

**Boxes from the indexer are complete at once.** The regions depend on where the spots are, and so on
:math:`\vec{Y}`. Iterating them is unnecessary if the first boxes already hold the light. The indexer's orientation
is within a rotation :math:`|\vec{\delta}| \le e` of a population's mean (:doc:`localsearch` gives :math:`e` per
level). A rotation moves a spot by :math:`\Delta\omega = \vec{j}_\omega\cdot\vec{\delta}` and :math:`\Delta\eta =
\vec{j}_\eta\cdot\vec{\delta}` (:eq:`dif-rotation-motion`). A strain moves the spot in two ways. It turns
:math:`\vec{g}`, by an angle :math:`\varepsilon_t`, which acts as a rotation and adds to :math:`e`. And it changes
:math:`|\vec{g}|` at a fixed direction, by a fraction :math:`\varepsilon_g`. That changes the Bragg angle, and so the
omega at which the same direction diffracts. For :math:`\vec{g}` at its diffraction, the implicit function theorem on
the Ewald condition (:eq:`dif-ewald`) gives, to first order,

.. math::
    :label: rf-box-strain

    \Delta\omega = -\varepsilon_g\frac{\tan\theta}{\sin\eta}, \qquad
    \Delta\eta = -\varepsilon_g\tan^2\theta\cot\eta, \qquad
    \Delta 2\theta = 2\varepsilon_g\tan\theta, \qquad
    \varepsilon_t^2 + \varepsilon_g^2 = |\varepsilon\hat{\vec{g}}|^2 \le \|\varepsilon\|^2 .

The last holds because :math:`\varepsilon\hat{\vec{g}}` splits into its part along :math:`\hat{\vec{g}}` (the stretch)
and across it (the turn).

**Proof:** ``tests/theory/test_refiner.py::test_box_strain``

So, by Cauchy-Schwarz, for a rotation :math:`|\vec{\delta}| \le e` and a strain of operator
norm at most :math:`\varepsilon_{\max}`,

.. math::
    :label: rf-box-margin

    |\Delta\omega| \le \frac{e + \varepsilon_{\max}\sec\theta}{|\sin\eta|}, \qquad
    |\Delta\eta| \le e J + \varepsilon_{\max}\sqrt{J^2 + \tan^4\theta\cot^2\eta}, \qquad
    |\Delta 2\theta| \le 2\varepsilon_{\max}\tan\theta, \qquad
    J = \sqrt{1 + \frac{\tan^2\theta}{\sin^2\eta}},

each rotation term attained for :math:`\vec{\delta}` along its :math:`\vec{j}`. The strain's terms are first order in
:math:`\varepsilon_{\max}`. The stretch's omega term, :math:`\varepsilon_{\max}\tan\theta/|\sin\eta|`, is as large as
the turn's times :math:`\tan\theta`. An earlier version of this page left it out, which made the boxes too small. A
box whose half-widths exceed these margins plus the light's own extent :math:`t` holds all of the population's light
within :math:`t` of its true centre, wherever that is.

**Proof:** ``tests/theory/test_refiner.py::test_box_margin`` (the lengths of :math:`\vec{j}`; Cauchy-Schwarz as
:math:`|\vec{j}|^2|\vec{\delta}|^2 - (\vec{j}\cdot\vec{\delta})^2 = |\vec{j}\times\vec{\delta}|^2`; Bragg's law
differentiated), ``tests/theory/test_refiner.py::test_box_strain`` (the Ewald condition's implicit derivatives, in
the convention that reproduces :eq:`dif-rotation-motion`; the split of :math:`\varepsilon\hat{\vec{g}}`; the
combined bounds).

To all orders, along the rotation :math:`\exp(t[\vec{\delta}]_\times)`, :math:`t \in [0, 1]`, the spot moves at
:eq:`dif-rotation-motion`'s rates evaluated where it is. With :math:`s_0 = |\sin\eta|` at the start and :math:`s_*`
the larger root of :math:`s = s_0 - e(1 + \tan\theta/s)`, :math:`|\sin\eta|` stays above :math:`s_*` along the
whole path. At a first touch it would be at least :math:`s_0 - e\sqrt{1 + \tan^2\theta/s_*^2} > s_*`. So, exactly,

.. math::
    :label: rf-box-margin-exact

    |\Delta\omega| \le \frac{e}{s_*} = \frac{e}{s_0} + \frac{e^2(s_0 + \tan\theta)}{s_0^3} + O(e^3), \qquad
    |\Delta\eta| \le e\sqrt{1 + \frac{\tan^2\theta}{s_*^2}};
    \qquad
    \sin\angle\big((\matr{I} + \varepsilon)\vec{u}, \vec{u}\big) \le \frac{\|\varepsilon\|}{1 - \|\varepsilon\|},
    \quad \frac{|(\matr{I} + \varepsilon)\vec{u}|}{|\vec{u}|} \in [1 - \|\varepsilon\|, 1 + \|\varepsilon\|],

for real :math:`s_*` (:math:`(s_0 - e)^2 \ge 4e\tan\theta`). These margins hold for rotations of any size.
Reflections too close to the axis for a real :math:`s_*` are left out. A strain, of operator norm
:math:`\|\varepsilon\|`, turns :math:`\vec{g}` by the angle on the right (since :math:`(\matr{I} +
\varepsilon)\vec{u}\times\vec{u} = \varepsilon\vec{u}\times\vec{u}`), which adds to :math:`e`, and changes
:math:`|\vec{g}|` within the factors given. This bounds :math:`2\theta` exactly through Bragg's law. The stretch's
omega and :math:`\eta` terms (:eq:`rf-box-strain`) are added to first order. Their second order, relative
:math:`\varepsilon_{\max} \lesssim 10^{-2}` of themselves, is not bounded here.

**Proof:** ``tests/theory/test_refiner.py::test_box_margin_exact`` (the root and its expansion; :math:`\sqrt{1 +
T^2/s^2} < 1 + T/s`; the strain's cross product).

So the regions are fixed once, from the indexer's populations. The estimand is the light within these fixed boxes,
a fixed linear functional of the light, and :eq:`rf-linear` is one linear system, solved once. The price is box size:
the omega margin grows as :math:`1/|\sin\eta|`, and with it the cut's bound (:eq:`rf-cut-bound`). This is a second
reason, beyond :eq:`dif-rotation-motion`'s smearing, for leaving out reflections near the rotation axis.

**What is determined per population.** Write a population's first moment absolutely, :math:`\matr{Z}_k = \int
\matr{F}\matr{U}_k\matr{B}\, d\mu_k`, so that it adds :math:`\matr{Z}_k\vec{h}` to every region it is in, whatever
its reference orientation. Two populations of one voxel in the same region of a row then have columns that differ
only by their beam weights :math:`a_{bk}`, :math:`a_{bk'}`, taken at their own mean omegas (A3). Those differ by the
beam's slope times the omegas' difference, the same small term that :eq:`rf-beam-taylor` bounds as a misfit. A
separation drawn from it would rest on the beam profile's derivative, the model detail that :eq:`rf-discrete` warns
of, and it is not reported as determined. To that order the columns are equal, and only :math:`\matr{Z}_k +
\matr{Z}_{k'}` is seen. Their difference is seen only in the rows where they are in
different regions, through :math:`(\matr{Z}_k - \matr{Z}_{k'})\vec{h}` for those reflections, and

.. math::
    :label: rf-identify

    \matr{Z} = [\matr{Z}\vec{h}_1, \matr{Z}\vec{h}_2, \matr{Z}\vec{h}_3]\,\matr{H}^{-1}
    \ \text{if } \det\matr{H} \ne 0, \qquad
    (\matr{Z} + \vec{v}\vec{n}^T)\vec{h} = \matr{Z}\vec{h}\ \ \forall \vec{h} \perp \vec{n}.

The difference of two populations' first moments is therefore determined if and only if the reflections that
separate them span three dimensions. Their metrics' difference needs reflections whose :math:`\vec{h}\vec{h}^T` span
the symmetric matrices, six at least (100, 010, 001, 110, 101, 011 do; any five of them do not). Otherwise the two
are one population as far as the data can tell. The refiner reports their sum, with its spread, as AGENTS.md asks.
This is decided from the regions alone, before any fit.

**Proof:** ``tests/theory/test_refiner.py::test_identify_populations``

**The split, for the first moments.** :math:`\matr{Z}` maps Miller indices to the sample frame, so its columns are
not sample directions. With a reference :math:`\matr{U}_0\matr{B}` for a merged domain, :math:`\matr{M} =
\matr{Z}(\matr{U}_0\matr{B})^{-1}` is the domain's first moment of :math:`\matr{F}\matr{U}_k\matr{U}_0^{-1}`, a map of
the sample frame to itself, and :math:`\matr{Z}\vec{h} = \matr{M}\vec{g}_0` with :math:`\vec{g}_0 =
\matr{U}_0\matr{B}\vec{h}`. Within the domain, the field :math:`\matr{M}(\vec{x})` (zero outside the domain
:math:`\Omega`, whose other populations sit in other regions) is seen by its Fourier slices. At an in-plane
:math:`\vec{k}`, with :math:`\hat{\vec{\xi}} = \hat{\vec{z}}\times\hat{\vec{k}}`, each row :math:`i` of
:math:`\hat{\matr{M}}` has the in-plane columns :math:`(\hat M_{ix}, \hat M_{iy})`. These split as

.. math::
    :label: rf-split

    \hat{\vec{k}}\hat{\vec{k}}^T + \hat{\vec{\xi}}\hat{\vec{\xi}}^T = \matr{I}_2, \qquad
    |\vec{k}|\,\hat{\vec{\xi}}\cdot(\hat M_{ix}, \hat M_{iy}) = k_x\hat M_{iy} - k_y\hat M_{ix}
    = -i\,\widehat{(\operatorname{curl}\matr{M})}_{iz}, \qquad
    L^2(\Omega)^2 = \nabla H^1(\Omega) \oplus \{\vec{w} : \nabla\cdot\vec{w} = 0,\ \vec{w}\cdot\vec{n}|_{\partial\Omega} = 0\}.

The weak part is each row's solenoidal in-plane field, and the seen part its gradient. The third column
:math:`\matr{M}\hat{\vec{z}}` and the mean are seen whole. On the domain, the two parts are the Helmholtz
decomposition: the seen part is :math:`\nabla\phi_i`, with :math:`\phi_i` from the Neumann problem
:math:`\Delta\phi_i = \nabla\cdot\vec{v}_i` in :math:`\Omega`, :math:`\partial_n\phi_i = \vec{v}_i\cdot\vec{n}` on
its boundary. Orthogonality is :math:`\nabla\cdot(\phi\vec{w}) = \nabla\phi\cdot\vec{w} + \phi\nabla\cdot\vec{w}` and
the divergence theorem. It is three scalar Poisson problems per domain: sparse, local, and computable at any scale.

**Proof:** ``tests/theory/test_refiner.py::test_split_first_moments``

A domain :math:`\Omega` exists only where the same populations share regions in every reflection. In a strongly
deformed sample, which populations merge changes from reflection to reflection, and no such :math:`\Omega` exists:
the split is then not defined by this construction. The estimate does not need it, since it is per voxel either way
(the solve, below). Only the split's diagnostics and its use for conditioning (:eq:`rf-cost`) need a domain.

The curl of :math:`\matr{M}`'s rows is not the dislocation density. To first order :math:`\matr{M} - V\matr{I} = V
\matr{\beta}^* = -V\matr{\beta}^T` (per unit volume :math:`V`), and with :math:`\matr{\beta} = \varepsilon +
[\vec{w}]_\times`,

.. math::
    :label: rf-curl-reciprocal

    \epsilon_{jkl}\,\partial_k\beta^*_{il} = \alpha_{ij} - 2\,\epsilon_{jkl}\,\partial_k\varepsilon_{il},

the Nye tensor less twice the curl of the strain. So the weak (solenoidal) parts hold the dislocation density and
strain gradients together. Which entries the dislocations fix is :eq:`lim-weak-parts`: in :math:`\matr{M}`, the
solenoidal part of row :math:`z` (:math:`\beta_{\xi z}`, :math:`\alpha_{\xi\xi}`) and the entry
:math:`\hat{\vec{\xi}}^T\hat{\matr{M}}\hat{\vec{\xi}}` of the in-plane rows' solenoidal parts (:math:`\varepsilon_{\xi\xi}`,
:math:`\alpha_{\xi z}`), while the solenoidal parts of rows :math:`x` and :math:`y` along :math:`\hat{\vec{k}}`
(:math:`\hat{\vec{k}}^T\hat{\matr{M}}\hat{\vec{\xi}} = -\hat\beta_{\xi k}`) are fixed by none.

**Proof:** ``tests/theory/test_refiner.py::test_curl_reciprocal`` (fields :math:`\varepsilon(\vec{x})`,
:math:`\vec{w}(\vec{x})`, by differentiation).

**The split, for the metric and the spreads.** :math:`|\vec{g}|^2` sees :math:`\vec{g}_0^T\matr{C}\vec{g}_0`
(:eq:`rf-weak-any`). The out-of-plane parts follow the same pattern: :math:`C_{zz}` is seen whole, and the vector
:math:`(C_{xz}, C_{yz})` splits as in :eq:`rf-split`, its solenoidal part seen through :math:`s`. The in-plane block
splits in the orthonormal basis :math:`\hat{\vec{k}}\hat{\vec{k}}^T`, :math:`(\hat{\vec{k}}\hat{\vec{\xi}}^T +
\hat{\vec{\xi}}\hat{\vec{k}}^T)/\sqrt{2}`, :math:`\hat{\vec{\xi}}\hat{\vec{\xi}}^T`, seen through :math:`s^0`,
:math:`s^1`, :math:`s^2`, and

.. math::
    :label: rf-split-metric

    |\vec{k}|^2\,\hat{\vec{\xi}}^T\hat{\matr{C}}\hat{\vec{\xi}} = k_y^2\hat C_{xx} + k_x^2\hat C_{yy} - 2k_xk_y\hat C_{xy}
    = -\widehat{(\operatorname{inc}\matr{C})}_{zz},

Saint-Venant's incompatibility. The doubly weak part is the field's incompatibility: zero for a compatible field
:math:`\operatorname{sym}\nabla\vec{u}`, and all of an Airy field :math:`(\psi_{yy}, \psi_{xx}, -\psi_{xy})`. The seen
part is the Hessians :math:`\nabla\nabla\phi`, which have only a :math:`\hat{\vec{k}}\hat{\vec{k}}^T` part. The second
moments :math:`\matr{Y}^{(2)}[\vec{g}_0, \vec{g}_0]` carry the same weights, so a population's spread splits the same
way: its weak parts are the spread of :math:`\matr{F}\hat{\vec{\xi}}`. These are the spreads that ran away in earlier
refiners.

**Proof:** ``tests/theory/test_refiner.py::test_split_metric``

**The solve.** In each merged domain the in-plane columns of :math:`\matr{M}` are written as :math:`\nabla\phi_i +
\vec{w}_i`, with the third column, the mean, and the populations of separated light as they are. This is an invertible
change of variables (:eq:`rf-split-grid`: the seen part and its complement span every field), so the least-squares
estimate in it is the per-voxel estimate exactly: it couples no voxels. It separates the weak part for its error bars
and for the iteration's conditioning (:eq:`rf-cost`). One estimate follows:

- :math:`\vec{w}_i` fitted with everything else, per voxel, reported with its covariance and flagged as seen only
  through :math:`\sin\theta` (or as not determined where its bias bound or error bar exceeds the precision sought).
  The same split applies to the metric and the spreads, with the Hessian in place of the gradient; there the doubly
  weak part is the strain's incompatibility (:eq:`rf-split-metric`), the same entry as :math:`\varepsilon_{\xi\xi}`
  above.

What the split does not remove is the beam's own weak family. A seen component at frequency :math:`\vec{k}` is
attenuated by the beam's transfer :math:`T(\vec{k})` (:eq:`lim-transfer`), so its noise and bias are amplified by
:math:`1/T`, by more than 4 at periods below 1.6 beam FWHM
(``tests/theory/test_refiner.py::test_beam_quarter_period``). That is the map's resolution. It is reported as a
resolution, through each voxel's error bar, never filtered: filtering would couple voxels.

**The split on the voxel grid.** On a grid the split needs no boundary conditions of its own. Let :math:`\matr{D}` be
the discrete gradient (for the first moments' in-plane columns) or the discrete Hessian (for the metric's in-plane
block), restricted to the domain's voxels, with its gauge removed: a constant for the gradient, an affine function
for the Hessian. Then :math:`\matr{D}` has full column rank, and

.. math::
    :label: rf-split-grid

    \matr{P} = \matr{D}(\matr{D}^T\matr{D})^{-1}\matr{D}^T, \qquad
    \matr{P} = \matr{P}^T = \matr{P}^2, \qquad \matr{P}\matr{D} = \matr{D}

is the orthogonal projector onto the seen fields; the weak part is :math:`(\matr{I} - \matr{P})`. The normal equations
:math:`\matr{D}^T\matr{D}\vec{\phi} = \matr{D}^T\vec{v}` carry the boundary conditions implicitly (in the continuum
limit: Neumann for the gradient; for the Hessian, those of a free plate edge, :eq:`rf-plate`). They are sparse,
symmetric and positive definite: conjugate gradients per domain. Their conditioning grows with the domain. They are
a discrete Laplacian and bilaplacian, whose symbols :math:`|\vec{k}|^2` and :math:`|\vec{k}|^4` span factors of about
:math:`(n/2)^2` and :math:`(n/2)^4` on a domain :math:`n` voxels wide (as in :eq:`rf-cost`). So unpreconditioned
conjugate gradients need of order :math:`n` and :math:`n^2` steps (:eq:`rf-cg`), and domains of hundreds of voxels
need a multigrid or Fourier preconditioner, not derived here. In one dimension every field is a gradient and nothing
is weak, as the slice argument says.

**Proof:** ``tests/theory/test_refiner.py::test_discrete_projector``

**The continuum limit.** The projections are least-squares problems, and their natural boundary conditions follow by
integrating the first variation by parts. For the gradient, :math:`\min \tfrac{1}{2}\int_\Omega |\nabla\phi -
\vec{v}|^2` gives Neumann's problem (:eq:`rf-split`). For the Hessian, with :math:`\matr{M} = \nabla\nabla\phi -
\matr{C}`, :math:`n` the boundary's normal, :math:`s` its arc length and :math:`Q_n = (\partial_i M_{ij}) n_j`,

.. math::
    :label: rf-plate

    \matr{M} : \nabla\nabla\psi = \partial_i(M_{ij}\partial_j\psi) - \partial_j\big((\partial_i M_{ij})\psi\big)
    + (\partial_i\partial_j M_{ij})\psi
    \ \Rightarrow\
    \partial_i\partial_j M_{ij} = 0 \text{ in } \Omega, \qquad
    M_{nn} = 0, \quad Q_n + \partial_s M_{nt} = 0 \text{ on } \partial\Omega,

with :math:`M_{nt}` continuous at corners. Inside, it is the biharmonic :math:`\Delta^2\phi = \partial_i\partial_j
C_{ij}`. On the boundary the normal moment and Kirchhoff's effective shear vanish: a free plate edge. The boundary
term :math:`n_i M_{ij}\partial_j\psi - (\partial_i M_{ij}) n_j\psi` becomes :math:`M_{nn}\partial_n\psi - (Q_n +
\partial_s M_{nt})\psi` after the tangential derivative is moved off :math:`\psi`, a total derivative along the
boundary. Then :math:`\psi` and :math:`\partial_n\psi` are free there.

**Proof:** ``tests/theory/test_refiner.py::test_free_plate_edge`` (the pointwise identity; the boundary term on an
edge, up to that total derivative).

The level :math:`s_{\min}`
--------------------------

Whitened by the noise covariance, a unit data pattern :math:`\vec{u}_i` has noise of variance
:math:`\vec{u}_i^T\vec{u}_i = 1`. Its bias, with each misfit component bounded by :math:`\bar\Delta_j`
(:eq:`rf-linear`), is at most :math:`\sum_j |u_{ij}|\bar\Delta_j` by the triangle inequality. So the estimate along
:math:`\vec{v}_i` errs, at :math:`z` standard deviations, by at most :math:`(z + \sum_j |u_{ij}|\bar\Delta_j)/s_i`, and

.. math::
    :label: rf-smin

    \vec{v}_i \text{ determined} \iff s_i \ge s_{\min,i} = \frac{z + \sum_j |u_{ij}|\bar\Delta_j}{\epsilon},
    \qquad
    \frac{s_{\text{weak}}^2}{s_{\text{seen}}^2} = \frac{\sum_h s_h^2 a_h^2}{\sum_h a_h^2},

with :math:`\epsilon` the precision the map must reach. A weak column's coefficient in reflection :math:`h` is
:math:`s_h a_h`, where the seen column's is :math:`a_h`. So its gain relative to the seen one is the rms of the
reflections' :math:`s_h \sim \sin\theta_h`, weighted by how much each reflection sees.

**Proof:** ``tests/theory/test_refiner.py::test_smin``

The level is per direction and comes from the bounds of :eq:`rf-cut-bound`, :eq:`rf-group` and
:eq:`rf-alias-bound`, not from a choice. Where the bias bound is small, the noise sets it, and where the bias bound is
large it sets it. Only :math:`\epsilon` and :math:`z` are choices: the precision sought, and the confidence. The level
says which combinations the map determines; it removes none of them from the estimate (no truncation, above).

What the bias bound costs
-------------------------

A reported number is a linear combination of the statistics, :math:`\hat{x}_i = \sum_j c_j T_j` (:math:`\vec{c}` the
row :math:`i` of :math:`\matr{A}`). Its bias bound is :math:`B_i = \sum_j |c_j|\bar\Delta_j`, and, for independent
statistics of sd :math:`\sigma_j`, its noise is :math:`\sigma_i = (\sum_j c_j^2\sigma_j^2)^{1/2}`. Biases add with
their signs at worst aligned, noise in quadrature. With every statistic's bound a fixed multiple of its noise,
:math:`\bar\Delta_j = \rho\,\sigma_j`,

.. math::
    :label: rf-bias-neff

    \frac{B_i}{\sigma_i} = \rho\sqrt{n_{\text{eff}}}, \qquad
    n_{\text{eff}} = \frac{\big(\sum_j |c_j|\sigma_j\big)^2}{\sum_j c_j^2\sigma_j^2}, \qquad
    1 \le n_{\text{eff}} \le n,

by Cauchy-Schwarz over the :math:`n` statistics it uses, with :math:`n_{\text{eff}} = n` when every
:math:`|c_j|\sigma_j` is equal. A voxel's estimate draws on every region its rays reach, at least one per reflection,
and a voxel seen equally in :math:`M` regions has :math:`n_{\text{eff}} = M`. The cut's bound equals the noise at 8600
photons per region (:eq:`rf-cut-bound`, :math:`\rho = 1`). Such a voxel in :math:`M = 300` regions then has a bias bound
17 times its error bar. Since :math:`\rho \propto N^{-1/2}`, the two meet only at :math:`M` times the photons,
:math:`2.6 \times 10^6` per region. :eq:`rf-smin`'s sum :math:`\sum_j |u_{ij}|\bar\Delta_j` is the same kind of
sum: a unit pattern spread evenly over :math:`n` entries has :math:`\sum_j |u_{ij}| = \sqrt{n}`. So a pattern spread
over a whole map's regions is marked not determined unless :math:`s_i \ge \sqrt{n}\,\bar\Delta/\epsilon`. These
are worst cases over the sign of every term. Where the signs vary, the bias is far below the bound, but no
shape-free argument says by how much.

**Proof:** ``tests/theory/test_refiner.py::test_bias_neff`` (Cauchy-Schwarz and its equality; the numbers).

**What can be computed.** :math:`B_i` needs the whole row :math:`i` of :math:`\matr{A}`: one solve of the normal
equations per reported number. For 3000 × 3000 voxels and 16 numbers each, that is :math:`1.4 \times 10^8` solves,
which is not feasible. The block-sandwich variances can be computed. With independent signs :math:`z_b = \pm 1`, one
per block, and :math:`\vec{w}_b = \matr{A}_{:b}\vec{e}_b`,

.. math::
    :label: rf-probe

    \operatorname{E}\Big[\Big(\sum_b z_b w_{bi}\Big)^2\Big] = \sum_b w_{bi}^2, \qquad
    \operatorname{Var}\Big[\Big(\sum_b z_b w_{bi}\Big)^2\Big] = 2\Big(\sum_b w_{bi}^2\Big)^2 - 2\sum_b w_{bi}^4
    \le 2\Big(\sum_b w_{bi}^2\Big)^2,

so :math:`n_p` solves, one per probe :math:`\matr{A}\sum_b z_b\vec{e}_b`, give every voxel's sandwich variance at
once, to a relative sd of at most :math:`\sqrt{2/n_p}`. The same probes with :math:`z_j\bar\Delta_j` in place of the
residuals give :math:`\sum_j A_{ij}^2\bar\Delta_j^2`: the bias the terms would give if their signs were independent.
That is a scale, not a bound. The exact bound can then be computed only for chosen functionals (region means, a sample
of voxels), at one solve each. Which ones is the maintainer's choice.

**Proof:** ``tests/theory/test_refiner.py::test_sign_probes`` (three blocks: the expectation and variance over the eight
sign patterns; the bound).

Histograms
----------

The moments keep a few numbers per region. The arc's profile, how its light is spread along the ring and in omega,
carries each voxel's whole orientation distribution: its populations, not only their mean and spread (AGENTS.md).
The same linearity holds for it. For any bin :math:`B` of cells (in rotation space, along the arc), the expected
recorded sum over :math:`B`, each cell divided by its :math:`LP`, is

.. math::
    :label: rf-hist

    \sum_k |F_h|^2 A_{kh} \int w_{bk}\big(\bar\omega_{kh} + \delta(\matr{F})\big)\, K_B(\matr{F})\, d\mu_k(\matr{F}),

with :math:`K_B(\matr{F})` the probability that a photon of a sub-volume :math:`\matr{F}` is counted in :math:`B`
(:eq:`rf-beam-exact` with :math:`f = 1`): linear in each population's distribution, for any bins. The beam's weight
stays inside the integral: a bin narrow in omega is lit at the omega of its own light. The moments are linear functionals of the finest histogram,
the cells themselves. So the histogram keeps everything the moments keep and more. Its tomography is the indexer's
linear model (:eq:`idx-linear`) with the exact kernel and the bounds of this page, at bins as fine as the kernel
allows.

**Proof:** ``tests/theory/test_refiner.py::test_histogram_linear``

The kernel's shape is the instrument's: the point spread (trusted, (A5)), the bandwidth and the beam's divergence
(A4). Those last two are known only roughly. Bins much wider than the instrument need only its variance
:math:`\sigma^2`. A photon at distance :math:`d` from its bin's edge leaves the bin only if the instrument moves it by
at least :math:`d`, so for any instrument shape

.. math::
    :label: rf-bin-edge

    |K_B(\matr{F}) - \mathbb{1}_B(\matr{F}\vec{g}_0)| \le \frac{\sigma^2}{d^2}.

**Proof:** ``tests/theory/test_refiner.py::test_bin_edge`` (:math:`\mathbb{1}(|e| \ge d) \le |e|^2/d^2`).

Light within a few :math:`\sigma` of a bin's edge is the bins' misfit, bounded like the box's tails. Bins of a few
instrument widths are the finest that need no instrument shape. Finer bins need the instrument's kernel, as
deconvolution does. The weak combinations are the same for histograms (:eq:`rf-weak-any`): bins resolve a voxel's
populations, not what single-axis data cannot see.

Two more bounds
---------------

**The mean rotation at large spreads.** The fit gives :math:`\int\matr{F}` exactly at any spread. Its polar factor is
the rotations' chordal mean [Moakher2002]_ (:eq:`pop-mean`) only if strain does not enter. Write :math:`\matr{F} =
\matr{R}(\matr{I} + \varepsilon)`. The polar factor :math:`\matr{Q}` of :math:`\matr{M} = \matr{Q}\matr{S}` moves,
to first order in a change :math:`d\matr{M}`, by :math:`\matr{Q}\matr{\Omega}`, with

.. math::
    :label: rf-polar

    \matr{S}\matr{\Omega} + \matr{\Omega}\matr{S} = \matr{Q}^T d\matr{M} - d\matr{M}^T\matr{Q}, \qquad
    \Omega_{ij} = \frac{W_{ij}}{s_i + s_j}\ (\matr{S} \text{ diagonal}), \qquad
    \operatorname{skew}\operatorname{E}[\matr{R}\varepsilon] = \operatorname{skew}\operatorname{E}\big[[\vec{d}]_\times\varepsilon\big]
    \ (\matr{R} = \matr{I} + [\vec{d}]_\times).

A symmetric strain does not turn the mean. Only the correlation of a sub-volume's rotation :math:`\vec{d}` with its
strain does, and :math:`|\matr{\Omega}| \lesssim |\operatorname{E}[[\vec{d}]_\times\varepsilon]|`: a spread of
:math:`10^{-2}` rad fully correlated with a strain spread of :math:`10^{-3}` turns it by :math:`10^{-5}`. Elastic
bending is fully correlated (:doc:`limits`), so this is the case to bound.

**Proof:** ``tests/theory/test_refiner.py::test_polar_mean``

**Light that is not the population's.** Diffuse scattering about a Bragg point (thermal, from dislocation walls) is
part of the light no spot model is trusted with. Its variance can grow without bound with the box (one-phonon
scattering falls as :math:`1/|\vec{q}|^2`), so :eq:`ref-tail` does not bound it. Two properties do, with no model of
its shape. Light centrosymmetric about the Bragg point adds nothing to a first moment over a box symmetric about that
point (:eq:`ref-symmetric`). A box off centre by :math:`\delta` differs from the centred one by slabs of width
:math:`\delta` at its faces, and for any light :math:`\rho` along an axis

.. math::
    :label: rf-shift

    \int_{-t+\delta}^{t+\delta} x\rho\, dx - \int_{-t}^{t} x\rho\, dx
    = \int_{t}^{t+\delta} x\rho\, dx - \int_{-t}^{-t+\delta} x\rho\, dx,
    \qquad |\cdot| \le (t + \delta)\,\rho(\text{slabs}).

The box's centre is the indexer's prediction, within the margin of :eq:`rf-box-margin`. So such light biases a centred
first moment by at most the box's half-width times the light in the slabs at its faces. That light is in the data:
the recorded light of the faces' cells, plus at most :math:`\kappa_c` per cell (:eq:`rf-cut-bound`). Second moments
are another matter: any light in the box adds its own second moment, and nothing tells it from the population's
spread. A spread read from second moments is therefore an upper bound on the population's own, including whatever
diffuse light the box holds.

**Proof:** ``tests/theory/test_refiner.py::test_box_shift``

**Boxes that follow arcs.** A population's box in a reflection is a set of directions of :math:`\vec{g}`, not a
rectangle in :math:`(s, f, \omega)`. A rotation :math:`\exp([\vec{d}]_\times)` turns :math:`\hat{\vec{g}}` by
:math:`\vec{d}\times\hat{\vec{g}} = -[\hat{\vec{g}}]_\times\vec{d}` to first order. A linear map :math:`\matr{L}` takes
the ellipsoid :math:`\vec{d}^T\matr{S}^{-1}\vec{d} \le k^2` onto the ellipse :math:`\vec{y}^T(\matr{L}\matr{S}\matr{L}^T)^{-1}\vec{y}
\le k^2`: both have the support function :math:`k\sqrt{\vec{w}^T\matr{L}\matr{S}\matr{L}^T\vec{w}}`. So a population
whose rotations lie within :math:`k` of its mean, in the metric of its spread :math:`\matr{S}`, has its light's
directions within

.. math::
    :label: rf-arc-box

    \vec{y}^T\left([\hat{\vec{g}}]_\times\matr{S}[\hat{\vec{g}}]_\times^T\right)^{+}\vec{y} \le k^2, \qquad
    \left|\tfrac{1}{2}\vec{d}_\perp(\vec{d}\cdot\hat{\vec{g}})\right| \le \tfrac{1}{4}|\vec{d}|^2,

in the tangent plane at the mean :math:`\hat{\vec{g}}`. The ellipse is its first-order image (:math:`^{+}` the
pseudo-inverse in the plane). The second term bounds the second order, the arc's curvature, by which the box must be
widened. The box is that ellipse, widened by the indexer's error :math:`e` (:eq:`rf-box-margin`) and by the curvature
term, crossed with the :math:`2\theta` interval, and mapped to the cells whose :math:`\hat{\vec{g}}_p` fall in it.

**Proof:** ``tests/theory/test_refiner.py::test_arc_box`` (the image's covariance; the support function attained
and, by Cauchy-Schwarz in the metric :math:`\matr{S}`, not exceeded; the second-order term).

Most bananas need no such box. A banana on the detector is the sum, in each frame, of the spots of every voxel the
beam lights along its ray over the frame's omega range. Their slightly different orientations (dislocation cells, a
random walk of misorientation) spread it along the arc. After the indexer it is many populations with small spreads. Their region is
the union of their small boxes, and it follows the arc by construction. Only a single population with a large
anisotropic spread (bending about one axis, AGENTS.md) needs the ellipse. Its :math:`\matr{S}` comes from the
indexer, since boxes are fixed once (:eq:`rf-box-margin`).

Runout
------

The TDXRD stage moves the sample across the beam by up to about 1 µm, periodically in omega. A voxel at
:math:`(x, y)` is then in the beam at :math:`\text{dty} = y_0 - (x\sin\omega + y\cos\omega) + r(\omega)`
(:eq:`dif-dty`). Two facts decide what can be done with :math:`r`:

.. math::
    :label: rf-runout

    \text{translation by } (s_x, s_y):\ \Delta\text{dty} = -(s_x\sin\omega + s_y\cos\omega), \qquad
    \text{dty}(\omega + \pi) - \big(2y_0 - \text{dty}(\omega)\big) = r(\omega) + r(\omega + \pi).

The runout's first harmonic is exactly a translation of the whole sample, so it moves the map's origin and is not
a measurement: nothing needs it. Friedel pairs (:mod:`anri.index.drift`) see :math:`r(\omega) + r(\omega + \pi)`,
which holds its mean (:math:`y_0`) and its even harmonics, and none of its odd ones. So the second harmonic, a
stage's ellipticity, is measured by the pairs the indexer already fits. The odd harmonics from the third up are not
seen by the pairs. They enter :math:`\matr{G}` as a function of omega common to every voxel, a few global unknowns,
bilinear with :math:`\vec{Y}`. They are fitted by alternating with the linear solve, or bounded, and centring
(:eq:`rf-centre`) limits what they do to the deformation.

**Proof:** ``tests/theory/test_refiner.py::test_runout_harmonics`` (harmonics 1-4).

The odd harmonics from the third up are determined by the populations themselves. A population's counts against dty,
at the omega of each of its reflections, are the projection of its voxels. Their centroid is :math:`y_0 -
(\bar{x}\sin\omega + \bar{y}\cos\omega) + r(\omega)`, with :math:`(\bar{x}, \bar{y})` the centre of its light: a
constant and a first harmonic from the population, plus the runout shared by all. Over a full turn the harmonics are
orthogonal. So the runout's harmonics from the second up are fixed by the populations' centroid curves, less their
own first harmonics, once each population's reflections fall at enough distinct omegas (:math:`2n + 1` for
harmonics up to :math:`n`). Fitting them by alternating with the linear solve never raises the misfit. Near the
solution it contracts the error, per sweep, by the squared cosine of the angle between the runout's data pattern and
the map's:

.. math::
    :label: rf-runout-fit

    \text{centroid}(\omega) = y_0 - \bar{x}\sin\omega - \bar{y}\cos\omega + r(\omega), \qquad
    r - r_* \ \to\ \frac{(\vec{a}\cdot\vec{b})^2}{|\vec{a}|^2|\vec{b}|^2}\,(r - r_*) \ \text{per sweep}.

It stalls (cosine 1) only on a pattern the map can make itself, the first harmonic, which is fixed as the map's origin
instead.

**Proof:** ``tests/theory/test_refiner.py::test_runout_identifiable`` (the centroid; the harmonics' orthogonality),
``tests/theory/test_refiner.py::test_alternation_rate`` (one column per block).

Reflections at the ends of the omega range are complete only if their box lies within the scanned range. One whose
box (:eq:`rf-box-margin`) reaches past an end is left out: (A3) needs the whole rotation through the reflection.

Histograms and moments together
-------------------------------

The two statistics combine without a new model. Partition each reflection's directions into bins a few instrument
widths wide (:eq:`rf-bin-edge`), and take within each bin the counts and moments of :eq:`rf-statistic`. Then each
(population, bin) pair contributes, linearly (:eq:`rf-hist`),

.. math::
    :label: rf-bin-moments

    \sum_k |F_h|^2 A_{kh} \int_{\matr{F}\vec{g}_0 \in B} w_{bk}\big(\bar\omega_{kh} + \delta(\matr{F})\big)\,
    f(\matr{F}\vec{g}_0)\, d\mu_k(\matr{F}) + O\!\left(\frac{\sigma^2}{d^2}\right)\sup|f|,

the moments of the part of the population whose light falls in the bin, up to the light within reach of the bin's
edges. These bins are per reflection: the part of a population whose light falls in a bin of one reflection is not
the part that falls in a bin of another, so per-reflection bins are not common unknowns of a tomography. Common
sub-populations are cells of :math:`\matr{F}`, the same in every reflection, and each cell's light in a reflection lies in its
image widened by the instrument: a box (:eq:`rf-forced`). The bins give the profile along the arc; the moments give
each cell's mean and spread below the cell's width.

**Definition:** the combined statistic; its linearity is :eq:`rf-hist`'s and its edge term :eq:`rf-bin-edge`'s.

The populations of :doc:`populations` are such bins, grown to what the indexer resolves. Sub-populations of one voxel
whose bins are disjoint in a reflection are separated there by construction, so :eq:`rf-identify` applies to them:
they are told apart where the reflections that separate them span three dimensions. A rotation about
:math:`\vec{g}` maps a bin onto itself, so those reflections are never all of them. Along a ray, the same bin of
different voxels is merged and is a tomography. So the one linear system of :eq:`rf-linear` has a block of unknowns
per (voxel, occupied bin). How many are occupied, and so the system's size, is the indexer's to say.

Remainders
----------

Three effects were stated in size only: the per-cell :math:`LP` division (evaluated at the cell, not at the photon),
absorption's variation within a spot, and parallax. Each is now bounded.

**A weight known to a factor.** If a photon's weight is used as :math:`w e^{a}` instead of :math:`w`, with
:math:`|a| \le G r` (the log-weight's gradient :math:`G` times the distance :math:`r` between where the weight is
evaluated and where it should be), then each photon's weight is off by :math:`e^a - 1`, and

.. math::
    :label: rf-weight-bound

    |e^a - 1| \le e^{|a|} - 1 \ \Rightarrow\
    \Big|\sum_p \lambda_p (e^{a_p} - 1)(x_p - m)\Big| \le (e^{Gr} - 1)\sum_p \lambda_p |x_p - m|:

a first moment about the population's mean is off by at most :math:`e^{Gr} - 1` of the light's mean absolute
deviation, for any light. For :math:`LP`, :math:`r` is the cell's half-diagonal and :math:`G` the gradient of
:math:`\log(LP)` in pixels: with :math:`\log L = -\log\sin 2\theta - \log|\sin\eta|`, it is :math:`|\cot\eta|`
per radian of :math:`\eta` and :math:`2|\cot 2\theta|` per radian of :math:`2\theta`, times the radians a pixel
spans. For absorption, :math:`r` is the spot's angular extent and :math:`G` the derivative of :math:`\mu\ell` with
the diffracted direction. That one is known per voxel, and can enter linearly through :math:`\matr{Y}^{(2)}` instead.

**Proof:** ``tests/theory/test_refiner.py::test_weight_lemma`` (:math:`e^{-a} - 1 - (1 - e^{a}) = 2(\cosh a - 1)`).

**Parallax.** A photon from :math:`\vec{x}_v` reaching the detector at :math:`\vec{X}` is seen from the origin
turned by

.. math::
    :label: rf-parallax

    \sin\alpha = \frac{|\vec{x}_v \times \vec{X}|}{|\vec{X} - \vec{x}_v|\,|\vec{X}|}
    \le \frac{|\vec{x}_v|}{|\vec{X}| - |\vec{x}_v|},

since :math:`(\vec{X} - \vec{x}_v)\times\vec{X} = -\vec{x}_v\times\vec{X}`: :math:`5.6 \times 10^{-4}` for 100 µm at
180 mm.

**Proof:** ``tests/theory/test_refiner.py::test_parallax_angle``

The map itself is exact and simple. A photon leaving :math:`\vec{x}_v` along the unit :math:`\vec{u}` meets the
detector plane :math:`\hat{\vec{n}}\cdot\vec{X} = D` at :math:`\vec{X} = (D/\hat{\vec{n}}\cdot\vec{u})\,(\vec{u} +
\hat{\vec{n}}\times(\vec{x}_v\times\vec{u})/D)`. So the direction the origin sees is a linear map, normalised:

.. math::
    :label: rf-parallax-exact

    \Pi_v(\vec{u}) = \frac{(\matr{I} + \epsilon\matr{A})\vec{u}}{|(\matr{I} + \epsilon\matr{A})\vec{u}|}
    = \vec{u} + \epsilon\,\vec{T}(\vec{u}) + O(\epsilon^2), \quad
    \matr{A} = [\hat{\vec{n}}]_\times[\hat{\vec{e}}]_\times,\ \epsilon = \frac{|\vec{x}_v|}{D},\
    \vec{T}(\vec{u}) = (\matr{I} - \vec{u}\vec{u}^T)\matr{A}\vec{u}, \qquad
    \vec{T}(\vec{u}_0 + \vec{\delta}) = \vec{T}(\vec{u}_0) + D\vec{T}\,\vec{\delta}
    + \tfrac{1}{2}D^2\vec{T}[\vec{\delta}, \vec{\delta}] - \vec{\delta}\,(\vec{\delta}^T\matr{A}\vec{\delta}),

with :math:`\hat{\vec{e}} = \vec{x}_v/|\vec{x}_v|` and :math:`\|\matr{A}\| \le 1`. :math:`\vec{T}` is a cubic, so its
expansion ends at the written third-order term. A first-moment feature :math:`\vec{\ell}\cdot\hat{\vec{g}}`, after its
expansion to second order (with :math:`\matr{Y}^{(1)}` and :math:`\matr{Y}^{(2)}`), keeps exactly the remainder
:math:`-\epsilon|\vec{k}|\,(\vec{\ell}\cdot\vec{\delta})(\vec{\delta}^T\matr{A}\vec{\delta})`. That is at most
:math:`\epsilon|\vec{k}||\vec{\ell}||\vec{\delta}|^3`, and its mean is a third moment of the spread, zero for a
centrosymmetric one. :math:`|\hat{\vec{g}}|^2` gives the same with :math:`\vec{\ell} = -2|\vec{k}|\hat{\vec{k}}_{\text{in}}`,
because :math:`\vec{u}\cdot\vec{T}(\vec{u}) = (\vec{u}^T\matr{A}\vec{u})(1 - |\vec{u}|^2) = 0` on the sphere.
:math:`\epsilon|\vec{\delta}|^3` is :math:`3.0 \times 10^{-9}` for 100 µm at 180 mm and a 1° spread.

**Proof:** ``tests/theory/test_refiner.py::test_parallax_exact`` (the plane's intersection; the first order; the
cubic's third-order term; :math:`\vec{u}\cdot\vec{T}`; :math:`\|[\hat{\vec{n}}]_\times\| = 1`; the number).

Background
----------

Light that belongs to no population (air scatter, fluorescence, a diffuse floor) adds to every cell. Over a region,
a background :math:`b(\vec{x}) = b_0 + \vec{b}_1\cdot(\vec{x} - \vec{x}_R)` adds to the counts, first and second
moments :math:`b_0(S_0, \vec{S}_1, \matr{S}_2) + \vec{b}_1\cdot(\vec{S}_1, \matr{S}_2, S_3)`, with :math:`S_n` the
region's own moments (cells weighted by :math:`1/LP`): a linear term in :eq:`rf-linear`. Which background model is
allowed is decided by what it can mimic. In a box symmetric about its centre the odd :math:`S_n` vanish, and then

.. math::
    :label: rf-background

    \big(N,\ N\vec{m},\ N(\matr{\Sigma} + \vec{m}\vec{m}^T)\big)
    = \big(N,\ \vec{0},\ N(\matr{\Sigma} + \vec{m}\vec{m}^T)\big) + \vec{b}_1\cdot(\vec{S}_1, \matr{S}_2, S_3)
    \quad\text{at } \vec{b}_1 = N\matr{S}_2^{-1}\vec{m}, \qquad
    b_0\vec{S}_1 = \vec{0}.

A population shifted by :math:`\vec{m}` is, in all three statistics, exactly an unshifted one with a wider spread plus
a background slope. So a background slope free in each region removes that region's information on position: the
deformation. A constant background per region leaves the centred first moment alone and adds :math:`b_0\matr{S}_2` to
the second moments, where it is confounded with the spread, which is reported as an upper bound already
(:eq:`rf-shift`).

**Proof:** ``tests/theory/test_refiner.py::test_background_confound`` (a symmetric 2D box, symbolic weights).

So background is never a free slope per region. It is estimated from the cells outside every box: those boxes are
fixed by the indexer (:eq:`rf-box-margin`), so the complement is not chosen by the data and is unbiased
(:eq:`mom-select`). Its model is smooth across the detector over scales much larger than a box. At worst it varies
with omega, for a stress rig whose small-angle scattering reaches the detector at some angles. Its prediction in each
region is subtracted. A residual slope :math:`\delta\vec{b}_1` across a box then moves a centred
first moment by :math:`\matr{S}_2\,\delta\vec{b}_1/N` (:eq:`rf-background`), which enters :math:`\bar\Delta`. A
residual constant moves the counts and second moments only. Background below the cut is in the cut's bound already,
which holds per cell for any light (:eq:`rf-cut-bound`).

The cost of the solve
---------------------

One iteration applies :math:`\matr{G}` and :math:`\matr{G}^T` once each. With regions, by the factorisation into
scalar projections [Henningsson2023]_ that is :math:`2F` projections for :math:`F` moment components (16 with the
metric, 61 with the second moments), each touching every voxel once per reflection it is in. Soft boxes break that
factorisation, since a box weights each population's light by its own window; their cost is :eq:`rf-block-cost`. For example, 3000 × 3000 voxels
seen in 300 reflections each with :math:`F = 16` is :math:`8.6 \times 10^{10}` voxel-ray weights per iteration, and
:math:`1.7 \times 10^{12}` for 20.

The number of iterations follows from the condition number. For a symmetric positive definite operator with
eigenvalues in :math:`[\ell, L]`, :math:`\kappa = L/\ell`, the step :math:`2/(\ell + L)` contracts the error by
:math:`(\kappa - 1)/(\kappa + 1)` per iteration. That reaches a tolerance :math:`\tau` within :math:`(\kappa/2)\ln(1/\tau)`
iterations, since :math:`\ln\frac{\kappa - 1}{\kappa + 1} = -2\operatorname{atanh}(1/\kappa) \le -2/\kappa`. Conjugate
gradients do better. Their error after :math:`k` steps is the least :math:`\|p(\matr{A})\vec{e}_0\|_{\matr{A}}` over
polynomials of degree :math:`k` with :math:`p(0) = 1`, and the Chebyshev polynomial :math:`T_k` shifted onto
:math:`[\ell, L]` is one of them, so

.. math::
    :label: rf-cg

    \frac{\|\vec{e}_k\|_{\matr{A}}}{\|\vec{e}_0\|_{\matr{A}}} \le \frac{1}{T_k\big(\frac{\kappa + 1}{\kappa - 1}\big)}
    \le 2\left(\frac{\sqrt\kappa - 1}{\sqrt\kappa + 1}\right)^k, \qquad
    k \ge \frac{\sqrt\kappa}{2}\ln\frac{2}{\tau}\ \text{steps reach } \tau,

since :math:`|T_k| \le 1` on :math:`[-1, 1]`, :math:`T_k(x) \ge \tfrac{1}{2}(x + \sqrt{x^2 - 1})^k` for :math:`x \ge
1`, and :math:`x + \sqrt{x^2 - 1} = (\sqrt\kappa + 1)/(\sqrt\kappa - 1)` at :math:`x = (\kappa + 1)/(\kappa - 1)`.
The count goes as :math:`\sqrt\kappa`, not :math:`\kappa`.

**Proof:** ``tests/theory/test_refiner.py::test_cg_bound`` (:math:`T_k(\cos t) = \cos kt` and the closed form, for
:math:`k \le 6`; the identity at :math:`x = (\kappa + 1)/(\kappa - 1)`; the logarithm's bound; the numbers).

The ray sums' normal operator is a convolution:

.. math::
    :label: rf-cost

    \matr{R}^T\matr{R} f(\vec{x}) = \int_0^\pi\!\!\int f(\vec{x} + t\hat{\vec{\theta}})\, dt\, d\theta
    = \Big(f * \frac{1}{|\vec{z}|}\Big)(\vec{x}), \qquad
    \widehat{\tfrac{1}{|\vec{z}|}} = \frac{2\pi}{|\vec{k}|}, \qquad
    \kappa = \frac{1}{T(k_{\max})^2}\ \text{after a ramp } |\vec{k}|.

With the beam's profile on both sides it falls as :math:`T(\vec{k})^2/|\vec{k}|`. On an :math:`n`-voxel-wide grid
:math:`|\vec{k}|` spans a factor :math:`n/2` (from the grid's size to its Nyquist), so :math:`\kappa \gtrsim n/2`. A ramp preconditioner :math:`|\vec{k}|` along dty, per reflection (as in filtered
back-projection), leaves :math:`T(\vec{k})^2`. Then :math:`\kappa = 1/T(k_{\max})^2`: 5.9 when the beam's FWHM is the
dty step (the Nyquist period is 2 FWHM, :math:`T = 0.41`). Then 20 plain iterations reach :math:`\tau = 10^{-3}`, and
10 of conjugate gradients (:eq:`rf-cg`). With the FWHM two steps wide, :math:`T = 0.028` and :math:`\kappa = 1.2
\times 10^3`: 4300 plain iterations, 134 of conjugate gradients. The weak combinations, estimated in place, would
multiply :math:`\kappa` by :math:`1/\sin^2\theta` (30-530) for the first moments. For the metric's
:math:`C_{\xi\xi}`, seen through :math:`\sin^2\theta` (:eq:`rf-amplify`), they would multiply it by
:math:`1/\sin^4\theta` (890 to :math:`2.8 \times 10^5`). Solving in the split parameterisation (:eq:`rf-split-grid`) with the weak block
scaled by its gain (:eq:`rf-smin`) is a change of units, not a filter; the condition number of the scaled system is
not derived here.

**Filter:** an iteration stopped before it converges keeps the well-conditioned directions and leaves the rest near
their starting values: a spectral filter, like :eq:`rf-project`'s. The solve runs until :eq:`rf-stop`'s
:math:`\|\vec{e}\|_{\matr{A}} \le \varepsilon`, never to a fixed count chosen to stop early, and never on the residual's
norm (:eq:`rf-stop`).

**Proof:** ``tests/theory/test_refiner.py::test_richardson_bound`` (the contraction; the logarithm's bound), ``tests/theory/test_refiner.py::test_ray_normal_symbol`` (the transform; the numbers),
``tests/theory/test_refiner.py::test_cost_numbers``.

**The split as a preconditioner.** In one merged domain with a reference orientation, take an in-plane frequency
:math:`\vec{k}` and write each reflection's :math:`\vec{g}_0` in the basis :math:`(\hat{\vec{k}}, \hat{\vec{z}},
\hat{\vec{\xi}})`, :math:`\vec{q}_h = (a_h, c_h, s_h)` with :math:`s_h \propto \sin\theta_h` (:eq:`rf-weak-any`). A
row of the first moments' deviation sees :math:`a\,\matr{D}\hat{\vec{k}} + c\,\matr{D}\hat{\vec{z}} +
s\,\matr{D}\hat{\vec{\xi}}`, so the normal operator, per row and frequency, is :math:`(2\pi/|\vec{k}|)\,T^2\matr{N}` with
:math:`\matr{N} = \sum_h w_h\vec{q}_h\vec{q}_h^T` over the reflections whose rays carry :math:`\vec{k}`. Split
:math:`\matr{N}` into its seen block :math:`\matr{A}` (:math:`\hat{\vec{k}}, \hat{\vec{z}}`), the coupling
:math:`\vec{b}` and the weak :math:`C = \sum_h w_h s_h^2`, and precondition by the ramp and the blocks' inverses:

.. math::
    :label: rf-split-precond

    \matr{M} = \operatorname{diag}(\matr{A}^{-1}, C^{-1}) \ \Rightarrow\
    \operatorname{eig}(\matr{M}\matr{N}) = \{1,\ 1 \pm \rho\}, \quad
    \rho^2 = \frac{\vec{b}^T\matr{A}^{-1}\vec{b}}{C}, \quad
    \kappa = \frac{1 + \rho}{1 - \rho}; \qquad
    \matr{N} \to \matr{\Lambda}\matr{N}\matr{\Lambda},\ \matr{M} \to \matr{\Lambda}^{-1}\matr{M}\matr{\Lambda}^{-1}
    \ \Rightarrow\ \matr{M}\matr{N} \to \matr{\Lambda}^{-1}\matr{M}\matr{N}\matr{\Lambda}.

So the weak block's scale, :math:`\sin^2\theta`, drops out of the iteration: scaling the weak coordinates by any
:math:`\matr{\Lambda}` leaves :math:`\matr{M}\matr{N}` similar to itself. What remains is :math:`\rho`, the correlation
between the seen and the weak columns over the reflections carrying :math:`\vec{k}`. :math:`\rho < 1` exactly when
:math:`\matr{N}` is positive definite (its Schur complement is :math:`C(1 - \rho^2)`), the condition of
:eq:`rf-identify` at that frequency. With the ramp (:eq:`rf-cost`) the preconditioned system's condition number is at
most :math:`(1 + \rho)/((1 - \rho)\,T(k_{\max})^2)` where the domain's weights are uniform; varying weights add the
diagonal scaling's own spread. The metric's deviation splits into three blocks, seen (:math:`kk, zz, kz`), weak once
(:math:`k\xi, z\xi`, gain :math:`s`) and twice (:math:`\xi\xi`, gain :math:`s^2`); the same similarity removes both
gains, leaving the blocks' correlations. Two things are not derived here: :math:`\matr{N}` at a frequency between the
reflections' projection angles (a single orientation lights each reflection at two omegas, so :math:`\matr{N}` must be
pooled over the angles within the sampling :eq:`rf-count` requires), and the bound for the three blocks in closed
form.

**Proof:** ``tests/theory/test_refiner.py::test_split_precond`` (the characteristic polynomial of the 2 + 1 block
form; the reduction to it by :math:`\matr{A}^{-1/2}` and :math:`C^{-1/2}`; the Schur complement; the similarity under
any block-diagonal :math:`\matr{\Lambda}`, symbolic).

**A block per population.** A population's 16 unknowns, :math:`V`, :math:`\matr{D} = \matr{Y}^{(1)} - V\matr{I}` and
the metric's :math:`\matr{E}`, are measured from its own reference :math:`\vec{g}_{0j}`, and a box's first moment from
its centre :math:`\vec{c}_k`. Population :math:`j`'s light in population :math:`k`'s box gives that moment
:math:`\matr{Y}^{(1)}_j\vec{g}_{0j} - V_j\vec{c}_k = \matr{D}_j\vec{g}_{0j} + V_j(\vec{g}_{0j} - \vec{c}_k)`, times
its weight there. So :math:`V_j`'s column carries the light's offset from the box's centre: zero in its own box, and in
a neighbour's the difference of their references, a rotation of :math:`\vec{g}_{0j}` by their misorientation and
starting errors. After the box's weights, that part is :math:`r = |\vec{g}_{0j} - \vec{c}_k|/a` times the count's
(:math:`a` the light's width), up to about 5 in the cell bed's merged boxes (:eq:`rf-features`). The part of it common
to all of :math:`j`'s boxes, :math:`j`'s own starting error, is a column of :math:`\matr{D}_j` too. So :math:`V` and
:math:`\matr{D}` of one population are correlated, as are the rotation and the strain within :math:`\matr{D}` and the
features within one box. Scaling each unknown by its diagonal cannot remove a correlation: two unknowns with
correlation :math:`\rho` keep :math:`\kappa = (1 + \rho)/(1 - \rho)` after it. Precondition instead by each
population's whole block of the normal operator, :math:`\matr{A}_{\text{b}} = \operatorname{blockdiag}_p
\matr{A}_{pp}`, and write :math:`\matr{C} = \matr{A}_{\text{b}}^{-1/2}\matr{A}\matr{A}_{\text{b}}^{-1/2}`:

.. math::
    :label: rf-block-precond

    \matr{T} = \operatorname{blockdiag}_p\matr{T}_p:\
    (\matr{T}^T\matr{A}_{\text{b}}\matr{T})^{-1}\,\matr{T}^T\matr{A}\matr{T}
    = \matr{T}^{-1}(\matr{A}_{\text{b}}^{-1}\matr{A})\,\matr{T};
    \qquad
    \matr{C}_{pp} = \matr{I},\ \ \|\matr{C}_{pq}\| \le 1,\ \
    \operatorname{eig}(\matr{A}_{\text{b}}^{-1}\matr{A}) \subset \big[\lambda_{\min}(\matr{C}),\
    \max_p \textstyle\sum_q \|\matr{C}_{pq}\|\big];
    \qquad
    \det\begin{pmatrix} (x - 1)\matr{I} & -\matr{K} \\ -\matr{K}^T & (x - 1)\matr{I}\end{pmatrix}
    = \det\big((x - 1)^2\matr{I} - \matr{K}^T\matr{K}\big).

The first: any invertible change of each population's own unknowns (its units, :math:`V` mixed into :math:`\matr{D}`,
the rotation and the strain) leaves the preconditioned operator similar to itself, so the population's own scales and
correlations drop out of the iteration, as the weak block's scale does in :eq:`rf-split-precond`. Diagonal scaling has
this only for diagonal :math:`\matr{T}_p`. The second: :math:`\matr{C}` is positive semidefinite, so each principal
submatrix :math:`\left(\begin{smallmatrix}\matr{I} & \matr{K} \\ \matr{K}^T & \matr{I}\end{smallmatrix}\right)`,
:math:`\matr{K} = \matr{C}_{pq}`, is too. It is congruent to :math:`\operatorname{diag}(\matr{I}, \matr{I} -
\matr{K}^T\matr{K})`, so :math:`\|\matr{K}\| \le 1`. For an eigenvector, take :math:`p` with the largest
:math:`\|\vec{x}_p\|`: :math:`|\lambda|\,\|\vec{x}_p\| \le \sum_q \|\matr{C}_{pq}\|\,\|\vec{x}_q\| \le \sum_q
\|\matr{C}_{pq}\|\,\|\vec{x}_p\|`. So the largest eigenvalue is at most the number of populations whose light meets
:math:`p`'s in some box or row, itself included. The third: two populations alone have eigenvalues :math:`1 \pm
\sigma_i`, with :math:`\sigma_i` the singular values of :math:`\matr{C}_{pq}`, their columns' canonical correlations,
which generalises :eq:`rf-split-precond`'s :math:`1 \pm \rho`. With the ramp, :math:`\matr{M} =
\matr{A}_{\text{b}}^{-1/2}\matr{F}\matr{A}_{\text{b}}^{-1/2}` (:math:`\matr{F}` :eq:`rf-cost`'s filter on the voxel grid,
the same for every component) is symmetric positive definite by congruence, and is :math:`\matr{A}_{\text{b}}^{-1}` at
:math:`\matr{F} = \matr{I}`.

What a block leaves is the coupling between populations: through the rays they share (the tomography, which the ramp
treats) and through light they share in boxes (the :math:`\sigma_i`). A block also leaves the weak combinations
(:eq:`rf-amplify`): they depend on the frequency, through :math:`\hat{\vec{\xi}}(\vec{k})`, not on one population, so
:math:`\matr{A}_{pp}`, which pools every direction, sees them at full weight and the factors :math:`1/\sin^2\theta` and
:math:`1/\sin^4\theta` of :eq:`rf-cost` remain. :eq:`rf-split-precond` removes those. Not derived here:
:math:`\lambda_{\min}(\matr{C})`, the composition with the ramp in closed form, and the composition with the split.

**Proof:** ``tests/theory/test_refiner.py::test_block_precond`` (the first moment's split into
:math:`\matr{D}_j\vec{g}_{0j}` and the offset, symbolic; :math:`(1 + \rho)/(1 - \rho)` after diagonal scaling; the
similarity, two blocks of 2, symbolic; the congruence to :math:`\operatorname{diag}(\matr{I}, \matr{I} -
\matr{K}^T\matr{K})` and the determinant identity, :math:`\matr{K}` 2 × 2 symbolic; the block Gershgorin bound on an
exact rational example of three blocks).

**When the solve has converged.** The solve minimises :math:`\chi^2(\vec{Y}) = (\matr{G}\vec{Y} -
\vec{T})^T\matr{W}(\matr{G}\vec{Y} - \vec{T})` with symmetric positive definite weights :math:`\matr{W}`, by conjugate
gradients on :math:`\matr{A}\vec{Y} = \matr{G}^T\matr{W}\vec{T}`, :math:`\matr{A} = \matr{G}^T\matr{W}\matr{G}` (the
operator of :eq:`rf-cg`, not :eq:`rf-linear`'s left inverse), with a symmetric positive definite preconditioner
:math:`\matr{M}`. Let :math:`\vec{Y}^*` be the solution it reaches from its start (:eq:`rf-null-bias`), :math:`\vec{e}
= \vec{Y} - \vec{Y}^*`, and at step :math:`k` the residual :math:`\vec{r}_k = \matr{G}^T\matr{W}(\vec{T} -
\matr{G}\vec{Y}_k) = -\matr{A}\vec{e}_k`, :math:`\vec{z}_k = \matr{M}\vec{r}_k`, the direction :math:`\vec{p}_k` and the
step :math:`\alpha_k = \vec{r}_k^T\vec{z}_k / \vec{p}_k^T\matr{A}\vec{p}_k`. Then

.. math::
    :label: rf-stop

    \chi^2(\vec{Y}) - \chi^2(\vec{Y}^*) = \|\vec{e}\|_{\matr{A}}^2; \qquad
    |\vec{c}^T\vec{e}| \le \|\vec{e}\|_{\matr{A}}\,(\vec{w}^T\matr{A}\vec{w})^{1/2}
    \le \frac{\|\vec{e}\|_{\matr{A}}}{\sqrt{\lambda_W}}\,\operatorname{sd}(\vec{c}^T\hat{\vec{Y}})
    \quad (\vec{c} = \matr{A}\vec{w});

    \|\vec{e}_k\|_{\matr{A}}^2 - \|\vec{e}_{k+1}\|_{\matr{A}}^2 = \alpha_k\,\vec{r}_k^T\vec{z}_k; \qquad
    \ell\,\|\vec{e}_k\|_{\matr{A}}^2 \le \vec{r}_k^T\vec{z}_k \le L\,\|\vec{e}_k\|_{\matr{A}}^2,

with :math:`\lambda_W` the smallest eigenvalue of :math:`\matr{W}^{1/2}\matr{\Sigma}\matr{W}^{1/2}` (:math:`\matr{\Sigma}`
the statistics' noise covariance; :math:`\lambda_W = 1` when :math:`\matr{W} = \matr{\Sigma}^{-1}`) and :math:`\ell`,
:math:`L` the smallest nonzero and the largest eigenvalue of :math:`\matr{M}\matr{A}`. The first holds because the
normal equations cancel the cross term. The second is Cauchy-Schwarz in :math:`\matr{A}`'s inner product. The third
uses the least-squares estimate :math:`\vec{c}^T\hat{\vec{Y}} = \vec{w}^T\matr{G}^T\matr{W}\vec{T}`, whose variance is
:math:`\vec{y}^T\matr{\Sigma}\vec{y} \ge \lambda_W\vec{y}^T\matr{W}^{-1}\vec{y} = \lambda_W\vec{w}^T\matr{A}\vec{w}`
with :math:`\vec{y} = \matr{W}\matr{G}\vec{w}`. The fourth: :math:`\vec{e}_{k+1} = \vec{e}_k + \alpha_k\vec{p}_k`,
with :math:`\vec{p}_k^T\vec{r}_k = \vec{z}_k^T\vec{r}_k` (as :math:`\vec{p}_k = \vec{z}_k + \beta_k\vec{p}_{k-1}` and
:math:`\vec{p}_{k-1}^T\vec{r}_k = 0`). The last: :math:`\vec{r}^T\matr{M}\vec{r} = \vec{u}^T\matr{S}\matr{M}\matr{S}
\vec{u}` with :math:`\matr{S} = \matr{A}^{1/2}` and :math:`\vec{u} = \matr{S}\vec{e}` in its range, where
:math:`\matr{S}\matr{M}\matr{S}` has the eigenvalues of :math:`\matr{M}\matr{A}`.

So the measure of convergence is :math:`\|\vec{e}\|_{\matr{A}}`: the excess of :math:`\chi^2` over its minimum, in
units of the noise. A solve with :math:`\|\vec{e}\|_{\matr{A}} \le \varepsilon` has every combination the data
determine (every :math:`\vec{c}` in the row space) within :math:`\varepsilon` of its sd under the weights, and within
:math:`\varepsilon/\sqrt{\lambda_G}` of its true sd (:eq:`rf-stop-col`, which also shows when that second form is
empty). That is the stopping rule. Stopping there is not :eq:`rf-cost`'s filter beyond :math:`\varepsilon`
:math:`\operatorname{sd}_W`. In true sds the margin is :math:`\varepsilon/\sqrt{\lambda_G}`, which can be large for the
combinations that separate populations in merged blocks (:eq:`rf-stop-col`). There stopping does act as a filter. The
sandwich gives each reported number's true sd, and with it the margin :math:`\varepsilon\operatorname{sd}_W/\operatorname{sd}`;
it does not measure the stopping error itself. Combinations outside the row space are not determined. A preconditioned solver still moves them, obliquely in its
own metric, so their values depend on the solver and its start (:eq:`rf-null-bias`). The
residual's norm relative to its start, :math:`|\vec{r}_k|/|\vec{r}_0|`, is no such measure. It mixes unknowns of
different units, and by the last relation (with :math:`\matr{M} = \matr{I}`) it can differ from
:math:`\|\vec{e}_k\|_{\matr{A}}/\|\vec{e}_0\|_{\matr{A}}` by up to :math:`\kappa(\matr{A})^{1/2}` either way. That
factor is unbounded where :math:`\matr{A}` has a tail of small eigenvalues (a merged domain beyond its resolution,
:eq:`rf-resolution`; the weak combinations, :eq:`rf-amplify`).

How far the solve must go: a start whose error is distributed like :math:`s` times the noise (:math:`\vec{e}_0` of
covariance :math:`s^2\matr{A}^+` when :math:`\matr{W} = \matr{\Sigma}^{-1}`) has :math:`\operatorname{E}
\|\vec{e}_0\|_{\matr{A}}^2 = s^2\operatorname{rank}\matr{A}`. So the solve must reduce :math:`\|\vec{e}\|_{\matr{A}}`
by :math:`\tau = \varepsilon/(s\sqrt{\operatorname{rank}\matr{A}})`. That needs :math:`\matr{W} =
\matr{\Sigma}^{-1}`; under the per-box weights in use (:eq:`rf-box-bias`) the noise's covariance is the sandwich, and
the example below only shows the scale. For example :math:`s = 100` (a start 0.05° off
against a noise of 5 × 10\ :sup:`-4` °), rank :math:`10^5` and :math:`\varepsilon = 0.1` give :math:`\tau = 3.2 \times
10^{-6}`. :eq:`rf-cg` reaches that in 17 iterations at :math:`\kappa = 5.9`, 212 at :math:`10^3` and 668 at
:math:`10^4`.

During the solve, the fourth relation gives the error's fall per iteration from conjugate gradients' own numbers.
Summed over the next :math:`d` iterations it is a lower bound on :math:`\|\vec{e}_k\|_{\matr{A}}^2`. The last relation
gives an upper bound, :math:`\vec{r}_k^T\vec{z}_k/\ell`, once :math:`\ell` is known. The Ritz values from the same
coefficients approach from above the least eigenvalue that the start excites, which may exceed :math:`\ell`. So
they give an upper bound only once the smallest has converged, and only if the start excites it. That they
approach from above is the standard Lanczos interlacing, not proved here. Not derived here:
how far these relations hold for the iterates computed in floating point, with an operator rounded differently at
each application. The weights and :math:`\matr{\Sigma}` are below (:eq:`rf-box-cov`, :eq:`rf-gls-bias`).

**Proof:** ``tests/theory/test_refiner.py::test_stop`` (the excess of :math:`\chi^2` and the variance of
:math:`\vec{c}^T\hat{\vec{Y}}` as polynomial identities given the normal equations, any rank; Cauchy-Schwarz by
Lagrange's identity; :math:`\matr{\Sigma} - \lambda\matr{W}^{-1}` congruent to :math:`\matr{W}^{1/2}\matr{\Sigma}
\matr{W}^{1/2} - \lambda\matr{I}`; one step's fall, symbolic, and its sum over a whole run equal to
:math:`\|\vec{e}_0\|_{\matr{A}}^2`, in exact rationals on a rank-deficient system; the quadratic form of the last
relation; :math:`\operatorname{tr}(\matr{A}\matr{A}^+) = \operatorname{rank}\matr{A}`, exact; the numbers).

**The tail of the spectrum.** :eq:`rf-cg` bounds the iterations by the smallest eigenvalue. Where the spectrum runs
on towards zero (a merged domain beyond its resolution, :eq:`rf-resolution`; the weak combinations,
:eq:`rf-amplify`), what matters is how much of the start's error lies there. Write :math:`\matr{S} =
\matr{A}^{1/2}`, :math:`\matr{B} = \matr{S}\matr{M}\matr{S}` with eigenpairs :math:`(\beta_i, \vec{v}_i)`, :math:`L`
its largest eigenvalue, and :math:`\omega_i = (\vec{v}_i^T\matr{S}\vec{e}_0)^2`, the start's share of the excess
:math:`\chi^2` along :math:`\vec{v}_i` (:math:`\sum_i\omega_i = \|\vec{e}_0\|_{\matr{A}}^2`). Preconditioned conjugate
gradients make :math:`\|\vec{e}_k\|_{\matr{A}}` the least :math:`\|p(\matr{M}\matr{A})\vec{e}_0\|_{\matr{A}}` over
polynomials of degree :math:`k` with :math:`p(0) = 1`, in exact arithmetic (the standard optimality, which :eq:`rf-cg`
also uses; not proved here). Then, for every :math:`\beta^* \in (0, L)`,

.. math::
    :label: rf-cg-tail

    \|p(\matr{M}\matr{A})\vec{e}_0\|_{\matr{A}}^2 = \sum_i p(\beta_i)^2\,\omega_i, \qquad
    \|\vec{e}_k\|_{\matr{A}}^2 \le \sum_{\beta_i < \beta^*}\omega_i
    + 4\left(\frac{\sqrt{\kappa^*} - 1}{\sqrt{\kappa^*} + 1}\right)^{2k}\sum_{\beta_i \ge \beta^*}\omega_i,
    \qquad \kappa^* = \frac{L}{\beta^*}.

The first holds because :math:`\matr{S}\,p(\matr{M}\matr{A}) = p(\matr{B})\,\matr{S}`. For the second, take
:eq:`rf-cg`'s Chebyshev polynomial shifted onto :math:`[\beta^*, L]`. Below :math:`\beta^*` its argument lies between
1 and its value at 0, where :math:`T_k` is positive and increasing (:math:`T_k(\cosh t) = \cosh kt` for every
:math:`k`, by the recurrences of both sides), so
:math:`0 < p \le 1` there. On :math:`[\beta^*, L]`, :math:`|p| \le 2((\sqrt{\kappa^*} - 1)/(\sqrt{\kappa^*} + 1))^k`
as in :eq:`rf-cg`. So the eigenvalues below :math:`\beta^*` cost at most their share of the start's excess
:math:`\chi^2`, however small they are.

**Proof:** ``tests/theory/test_refiner.py::test_cg_tail`` (:math:`\matr{S}(\matr{M}\matr{S}^2)^j =
(\matr{S}\matr{M}\matr{S})^j\matr{S}` for :math:`j \le 3` and the quadratic form for a polynomial of degree 3,
2 × 2 symbolic; :math:`T_k(\cosh t) = \cosh kt` for :math:`k \le 6`; the shifted polynomial's argument on
:math:`[0, \beta^*]`).

To reach :eq:`rf-stop`'s :math:`\|\vec{e}_k\|_{\matr{A}} \le \varepsilon`,
choose :math:`\beta^*` with :math:`\sum_{\beta_i < \beta^*}\omega_i \le \varepsilon^2/2`. Then

.. math::
    :label: rf-cg-tail-k

    k \ge \frac{\sqrt{\kappa^*}}{2}\,\ln\frac{2\sqrt{2}\,\|\vec{e}_0\|_{\matr{A}}}{\varepsilon}

iterations suffice. The count is set by the start's error across the spectrum, not by the smallest eigenvalue. Two
starts differ here. A start distributed like the noise (:eq:`rf-stop`) puts :math:`\operatorname{E}\omega_i = s^2` on
every direction of the row space, so every eigenvalue counts and :math:`\kappa^*` is the full condition number. A
start whose error is white in the unknowns, of variance :math:`\sigma_0^2` (an indexer's error independent from voxel
to voxel), puts :math:`\operatorname{E}\omega_i = \sigma_0^2\,\vec{v}_i^T\matr{A}\vec{v}_i`, which is
:math:`\sigma_0^2\beta_i/m` when :math:`\matr{M} = m\matr{I}`. Then the small eigenvalues carry little of it, and
:math:`\beta^*` falls only as far as their summed weight requires. Under the ramp or split preconditioner (:eq:`rf-cost`,
:eq:`rf-split-precond`), :math:`\vec{v}_i^T\matr{A}\vec{v}_i` need not follow :math:`\beta_i`; that case is not
derived. Not derived here: :math:`\omega` for the bed's
operator and start, and the floating-point iteration, which delays conjugate gradients beyond this exact-arithmetic
bound.

**Proof:** ``tests/theory/test_refiner.py::test_cg_tail`` (the iteration count from :math:`\ln((\sqrt{\kappa} + 1)/(\sqrt{\kappa} - 1)) \ge 2/\sqrt{\kappa}`;
the white start's weight, :math:`\operatorname{E}(\vec{v}^T\matr{S}\vec{e})^2 = \sigma_0^2\vec{v}^T\matr{A}\vec{v}`).

**Computed products.** Every product is computed with some error: in float32, a sum of :math:`n` terms is off by up
to :math:`\gamma_n = nu/(1 - nu)` of the sum of their magnitudes. That is :math:`u = 2^{-24}` in float32, with matrix
products at full float32 precision as :func:`anri.utils.setup` sets, :math:`2^{-11}` at TF32, and :math:`2^{-53}` in
float64, which the refiner uses (:eq:`rf-round`). On a GPU the order of the sum,
and so the error, can change from call to call. Let a solver keep :math:`\vec{Y}_k = \vec{Y}_0 + \sum_{j<k}\alpha_j
\vec{p}_j` and :math:`\vec{r}_k = \vec{r}_0 - \sum_{j<k}\alpha_j\vec{q}_j`, with computed :math:`\vec{r}_0 = \vec{b} -
\matr{A}\vec{Y}_0 + \vec{f}_0` and :math:`\vec{q}_j = \matr{A}\vec{p}_j + \vec{f}_j`. Whatever the errors
:math:`\vec{f}`,

.. math::
    :label: rf-cg-gap

    \vec{b} - \matr{A}\vec{Y}_k = \vec{r}_k + \vec{g}_k, \quad \vec{g}_k = \sum_{j<k}\alpha_j\vec{f}_j - \vec{f}_0,
    \qquad
    \|\vec{e}_k\|_{\matr{A}} \le \|\vec{r}_k\|_{\matr{A}^+} + \|\vec{g}_k\|_{\matr{A}^+},

with :math:`\|\vec{v}\|_{\matr{A}^+} = (\vec{v}^T\matr{A}^+\vec{v})^{1/2}` on the range of :math:`\matr{A}`. The
error stops falling once the logged residual is below the gap. The gap is the products' errors weighted by
:math:`\matr{A}^+`, so it is largest along the same tail as :eq:`rf-cg-tail`: an error white in the residual's space
weights each eigenvalue :math:`\lambda` of :math:`\matr{A}` by :math:`1/\lambda`, the opposite of a white
start. Its floor is set by the operator's rounding
and its tail together, not by either alone. The gap holds the products' errors only. The rounding of the updates of
:math:`\vec{Y}` and :math:`\vec{r}` themselves adds a term of order :math:`u\,|\alpha_j|\,(|\vec{p}_j| +
|\matr{A}\vec{p}_j|)` per step, not bounded here.

**Proof:** ``tests/theory/test_refiner.py::test_cg_gap`` (the gap as a polynomial identity over three steps,
symbolic; the triangle inequality in the :math:`\matr{A}`-norm from Cauchy-Schwarz, as ``test_stop``; the float32
sum's bound, :math:`|\text{fl}(\sum x) - \sum x| \le \gamma_n\sum|x|`, by induction over the additions).

Iterative refinement removes the accumulation. Compute the true
residual to an error :math:`\bar{\vec{f}}` once per outer step, solve :math:`\matr{A}\vec{d} = \vec{r}` to a relative
:math:`\eta` in the :math:`\matr{A}`-norm in any precision, and step :math:`\vec{Y} + \hat{\vec{d}}`:

.. math::
    :label: rf-refine

    \vec{e}_{t+1} = (\hat{\vec{d}} - \vec{d}) + \matr{A}^+\bar{\vec{f}}, \qquad
    \|\vec{e}_{t+1}\|_{\matr{A}} \le \eta\,\|\vec{e}_t\|_{\matr{A}} + (1 + \eta)\,\|\bar{\vec{f}}\|_{\matr{A}^+}.

The first holds in the :math:`\matr{A}`-norm. With :math:`\matr{A}` singular, the vector identity leaves out the
error's part outside the range, which the norm does not see. So each outer step contracts the error by :math:`\eta`
down to the floor of one accurate residual, not the sum of
every product's error. The inner solve needs only :math:`\eta < 1`, so its own floor need only lie below
:math:`\eta` of the current error. Not derived here: the size of :math:`\|\vec{f}\|_{\matr{A}^+}` for the bed's
products. It needs their rounding and the tail's weights, and is measured by the dot test and repeated products
against a higher precision.

**Proof:** ``tests/theory/test_refiner.py::test_cg_gap`` (the error's identity after one outer step, symbolic, given
:math:`\vec{d} = \matr{A}^+(\vec{r}_{\text{true}} + \bar{\vec{f}})`; the bound by the triangle inequality, as
above).

**The statistics' covariance.** A soft box's statistic is a fixed linear combination of recorded cells,
:math:`T_k[f] = \sum_p F_{(k,f),p}\, r_p` with :math:`F_{(k,f),p} = u_p\,\phi_{k,p}\,f_k(\hat{\vec{g}}_p)` and
:math:`u_p = M_{\text{ref}}/(M_j L_p P_p)`, so

.. math::
    :label: rf-box-cov

    \matr{\Sigma} = \matr{F}\matr{C}\matr{F}^T, \qquad
    C_{pq} = \operatorname{Cov}(r_p, r_q),

with :math:`C_{pp}` from :eq:`rec-expected`, :math:`C_{pq}` from :eq:`rec-cov-pair`, :math:`C_{pq} = 0` between frames, between dty rows, and between cells of one frame more than :math:`2(m - 1)`
pixels apart. :math:`\matr{\Sigma}` is dense within a (row, block) of :eq:`rf-blocks`. Two blocks are coupled where
their truncated windows (:eq:`rf-truncate`) reach the same cells. Components are joined when their spots are within
:math:`(R + 1)W`, so windows of different components can overlap over up to :math:`(R - 1)W`. Each :math:`C_{pq}`
needs the cells' expected light :math:`\lambda`. It is taken from the start's populations, rendered once at pixel
level, and fixed before the fit like the windows. The weights then depend on the data only through the indexer's
populations, which were fitted to the same data, as the windows do. No bound like :eq:`rf-sandwich`'s for regions is
derived for that dependence.

**Definition:** the statistics' covariance, from :doc:`recording`; the light it is evaluated at.

**Not the full covariance as weights.** Weighting by :math:`\matr{W} = \matr{\Sigma}^{-1}` is generalised least
squares, and it breaks the window's bound. The boxes of one block share one width (:eq:`rf-blocks`). Take :math:`n`
of them at :math:`c_0 + \delta t_k` (distinct :math:`t_k`, one dimension), and let :math:`S_j = \sum_i
\partial_c^j\phi(x_i - c)|_{c_0}`, :math:`\phi(x) = e^{-x^2/2W^2}`. Then :math:`T_k = \sum_j (\delta t_k)^j S_j/j!`,
since :math:`\phi` is entire. With :math:`\matr{D}_\delta` the Vandermonde matrix :math:`(\delta t_k)^j/j!`
(:math:`j < n`), :math:`\matr{D}_\delta^{-1}\vec{T} \to (S_0, \dots, S_{n-1})` as :math:`\delta \to 0`. Generalised
least squares is unchanged by any invertible map :math:`\matr{B}` of the data (:math:`\matr{G} \to \matr{B}\matr{G}`,
:math:`\matr{\Sigma} \to \matr{B}\matr{\Sigma}\matr{B}^T`): the estimate, its covariance and its bias are the same.
So :math:`n` close boxes are the statistics :math:`S_0 \dots S_{n-1}` (checked for :math:`n = 3`; for any
:math:`n` by Taylor's theorem, :math:`\matr{D}_\delta` being invertible for distinct :math:`t_k`), which measure the light's moments up to order
:math:`n - 1` at counting precision. The first-moment model (:eq:`rf-window`) leaves the second of these, the
spread, in its remainder. For one population of :math:`V` photons, Gaussian with spread :math:`s`, centred on the
boxes (:math:`c_0` at its mean, Poisson, no cut), generalised least squares on :math:`(S_0, S_1, S_2)` with unknowns
:math:`V` and the mean gives the count a bias, in units of its sd,

.. math::
    :label: rf-gls-bias

    \frac{b_V}{\operatorname{sd}_V} = -\sqrt{\frac{V}{6}} - \frac{5\sqrt{6}}{12}\sqrt{V}\,\frac{s^2}{W^2} + O(s^4),
    \qquad \text{against} \qquad
    \frac{R_0}{\operatorname{sd}(T_0)} = -\frac{\sqrt{V}}{2}\frac{s^2}{W^2} + \frac{\sqrt{V}}{8}\frac{s^4}{W^4} + O(s^6)

for one box's count, the quantity :eq:`rf-window-width` holds below the noise. The first does not vanish as
:math:`s \to 0`: 58 sd at :math:`V = 2 \times 10^4`, whatever the width. A model with second moments moves the same
failure to the next order, since more boxes resolve higher moments.

**Proof:** ``tests/theory/test_refiner.py::test_box_weights`` (invariance under :math:`\matr{B}`, symbolic; the
Vandermonde limit to :math:`(S_0, S_1, S_2)` as a series in :math:`\delta`; the Gaussian integrals in closed form,
the bias with both unknowns and both series; the number).

So the weights are per box: each box's own features, :math:`\matr{W} = \operatorname{diag}_k(\matr{\Sigma}_{kk}^{-1})`. Then, for every :math:`\vec{c} =
\matr{A}\vec{w}` (as :eq:`rf-stop`), the remainder :math:`\vec{R}` biases the estimate by

.. math::
    :label: rf-box-bias

    |\vec{c}^T\vec{b}| = |\vec{w}^T\matr{G}^T\matr{W}\vec{R}|
    \le (\vec{w}^T\matr{A}\vec{w})^{1/2}\Big(\sum_k \vec{R}_k^T\matr{\Sigma}_{kk}^{-1}\vec{R}_k\Big)^{1/2},

each box's remainder measured against its own noise.

**Proof:** ``tests/theory/test_refiner.py::test_box_weights`` (the bias as :math:`\vec{w}^T\matr{G}^T\matr{W}
\vec{R}`, symbolic), ``tests/theory/test_refiner.py::test_stop`` (Cauchy-Schwarz by Lagrange's identity).

**Many boxes.** The bound is a root sum of squares over the boxes, and it is reached. Take one unknown informed by
:math:`n` boxes, with whitened sensitivities :math:`g_k` and remainders :math:`\rho_k` in units of each box's sd. Then

.. math::
    :label: rf-box-bias-n

    \frac{b}{\operatorname{sd}} = \frac{\sum_k g_k\rho_k}{\big(\sum_k g_k^2\big)^{1/2}} \le \Big(\sum_k\rho_k^2\Big)^{1/2},
    \qquad = \sqrt{n}\,\rho\ \text{ for } g_k = g,\ \rho_k = \rho; \qquad
    W \ge a\Big(\frac{C\sqrt{N}\sqrt{n_{\text{eff}}}}{2\varepsilon}\Big)^{1/2}
    \ \Rightarrow\ \frac{b}{\operatorname{sd}} \le \varepsilon .

A remainder of one sign in every box adds coherently. The counts' and the central second moment's
(:eq:`rf-features-remainder`) have one sign in a population's own boxes. So :eq:`rf-window-width`, which holds each box
to :math:`\rho = 1`, allows :math:`\sqrt{n}` sds on an unknown that :math:`n` of its boxes inform equally, as
:eq:`rf-bias-neff` found for the cut. Holding the bias to :math:`\varepsilon` sds needs each box at
:math:`\varepsilon/\sqrt{n_{\text{eff}}}`, which widens the windows by :math:`n_{\text{eff}}^{1/4}`. For example, 29.4
times :math:`a` instead of 7.07 at :math:`N = 10^4`, :math:`n_{\text{eff}} = 300`, :math:`\varepsilon = 1`, :math:`C = 1`.
That counts the counts' remainder alone. With all of a box's features weighted, a population's own box costs more
(:eq:`rf-features-remainder`), a further :math:`(5/3)^{1/4}` for isotropic light.
Remainders whose sign changes from box to box, like the pulls of populations on different sides of a box's centre, add
less than this; no bound below :math:`\sqrt{n}` is derived for them.

**Proof:** ``tests/theory/test_refiner.py::test_box_bias_n`` (the estimate's bias over its sd for one unknown, symbolic;
Cauchy-Schwarz; equality for equal boxes; the width solved from :math:`\tfrac{1}{2}C\sqrt{N}a^2/W^2 =
\varepsilon/\sqrt{n}`; the numbers).

**The weights against the true noise.** For :math:`\vec{c} = \matr{A}\vec{w}` the estimate's variance under the weights
is :math:`\operatorname{sd}_W^2 = \vec{w}^T\matr{A}\vec{w}`, and under the full :math:`\matr{\Sigma}` it is the sandwich.
With :math:`\vec{v} = \matr{W}^{1/2}\matr{G}\vec{w}` and :math:`\matr{C}_W = \matr{W}^{1/2}\matr{\Sigma}\matr{W}^{1/2}`,

.. math::
    :label: rf-stop-col

    \operatorname{sd}_W^2 = |\vec{v}|^2, \qquad \operatorname{sd}^2 = \vec{v}^T\matr{C}_W\vec{v}, \qquad
    \lambda_G\,\operatorname{sd}_W^2 \le \operatorname{sd}^2 \le \Lambda_G\,\operatorname{sd}_W^2,

with :math:`\lambda_G`, :math:`\Lambda_G` the extreme Rayleigh quotients of :math:`\matr{C}_W` on the column space of
:math:`\matr{W}^{1/2}\matr{G}`. Only that subspace matters, so :eq:`rf-stop`'s :math:`\lambda_W` can be replaced by
:math:`\lambda_G \ge \lambda_W`. Two boxes with correlation :math:`\rho` show both ways it can go. If they inform one
unknown with sensitivities of one sign, :math:`\lambda_G \ge 1`: treating them as independent overcounts their
information, and the error bar errs small, the safe side for :eq:`rf-stop`. If they inform two unknowns,
:math:`\lambda_G = 1 - \rho`, which goes to zero as the boxes coincide. In a merged block every population's box
weights the same light, so the combinations that separate populations have :math:`\lambda_G` near zero. There,
:eq:`rf-stop`'s :math:`\varepsilon/\sqrt{\lambda_G}` guarantee is empty. So :eq:`rf-stop` guarantees each combination
to :math:`\varepsilon\operatorname{sd}_W`. Each reported number's true sd comes from the sandwich, estimated by
:eq:`rf-probe`, and is reported beside it. No a priori bound on :math:`\lambda_G` is derived.

**Proof:** ``tests/theory/test_refiner.py::test_box_bias_n`` (both variances as quadratic forms in :math:`\vec{v}`,
symbolic; the two-box cases, symbolic in :math:`\rho` and the sensitivities).

**The weights in use: the cells' variances.** Each box's :math:`\matr{\Sigma}_{kk}` is computed with :math:`\matr{C}`
replaced by its diagonal, :math:`\sum_p F_{(k,f),p}F_{(k,g),p}\operatorname{Var}(r_p)`: one pass over the cells, where
the cells' covariances (:eq:`rec-cov-pair`) need a pass over every pair in each cell's stencil. Weights fixed
independently of the data would keep the noise from biasing the estimate (:eq:`rf-linear`). These depend on the data
through the indexer (:eq:`rf-box-cov`). Either way the weights set how the model's remainder biases the estimate
(:eq:`rf-gls-bias`). They also cost efficiency and their fit to the noise, which :eq:`rf-stop-col`'s :math:`\lambda_G`
measures against the modelled :math:`\matr{\Sigma}`. The covariances left out are non-negative
(:eq:`rf-harris`), so :math:`\matr{\Sigma}_{kk}` errs small for the counts. :math:`\matr{\Sigma}_{kk}` is factorised in
float64 and applied as :math:`\matr{A}_k = \matr{\Sigma}_{kk}^{-1/2}` to the statistics and the model, in the
code's basis (:math:`T_0`, :math:`\vec{T}_1`, :math:`T_2`). A combination with no variance in the start's light gets weight zero and is counted: an
eigenvalue below :math:`10^{-12}` of the box's largest, after each feature is scaled by its own sd
(:eq:`rf-features`).

**Definition:** the weights in use; their omission of the cells' covariances, and the light they are evaluated at
(:eq:`rf-box-cov`).

**A box's features.** For :math:`\vec{g} = \vec{c} + \vec{x}` the windows' third feature splits as :math:`(|\vec{g}|^2 -
|\vec{c}|^2)/|\vec{c}|^2 = 2\hat{\vec{c}}\cdot\vec{x}/|\vec{c}| + |\vec{x}|^2/|\vec{c}|^2`. So the basis :math:`f \in
\{1,\ \vec{x}/|\vec{c}|,\ |\vec{x}|^2/|\vec{c}|^2\}` (:math:`T_0`, :math:`\vec{T}_1`, :math:`Q`) spans the same
statistics; it is the one in which a box's information is read. Its model is
exact in the moments, like the others: :math:`\int|\vec{g} - \vec{c}|^2\,d\mu = \vec{g}_0^T\matr{Y}^C\vec{g}_0 -
2\vec{c}^T\matr{Y}^{(1)}\vec{g}_0 + |\vec{c}|^2V`. :math:`Q` holds everything :math:`T_2` adds to :math:`\vec{T}_1`,
so it carries the metric. For light :math:`\mathcal{N}(\vec{m}, \matr{S})` of :math:`V` photons (Poisson, the window
flat over the light), the features' covariance is :math:`V\operatorname{E}[\vec{f}\vec{f}^T]`, from the Gaussian moments
:math:`\operatorname{E}|\vec{x}|^2 = |\vec{m}|^2 + \operatorname{tr}\matr{S}`, :math:`\operatorname{E}[\vec{x}|\vec{x}|^2]
= \vec{m}(|\vec{m}|^2 + \operatorname{tr}\matr{S}) + 2\matr{S}\vec{m}` and :math:`\operatorname{E}|\vec{x}|^4 =
(|\vec{m}|^2 + \operatorname{tr}\matr{S})^2 + 2\operatorname{tr}\matr{S}^2 + 4\vec{m}^T\matr{S}\vec{m}`. For isotropic
light, :math:`\matr{S} = a^2\matr{I}`, at :math:`|\vec{m}| = d`, :math:`r = d/a`, :math:`\tau = a/|\vec{c}|`:

.. math::
    :label: rf-features

    \kappa_J\big(T_0, \vec{T}_1, T_2\big) = \tfrac{8}{3}\tau^{-2} + O(1)\ (r = 0),\ \approx 103\,\tau^{-2}\ (r = 5,\ \text{offset along } \hat{\vec{c}});
    \qquad \kappa_J\big(T_0, \vec{T}_1, Q\big) = 4 + \sqrt{15} = 7.87\ (r = 0),\ \approx 2.0 \times 10^3\ (r = 5),

with :math:`\kappa_J` the condition number after scaling each feature by its own sd (Jacobi), the scaling the weights
use before their eigenvalue cut. :math:`T_2` is :math:`2\hat{\vec{c}}\cdot\vec{T}_1` plus a part :math:`\tau` times
smaller, so the old basis's near-dependence grows as :math:`\tau^{-2}`: 2.7e6 at :math:`\tau = 10^{-3}`. The new
basis's does not depend on :math:`\tau`. It grows only with the light's offset, as the scaled covariance's exact
eigenstructure shows. Scaled by :math:`a`, its determinant is 6 at every :math:`r`, its largest eigenvalue grows as
:math:`r^4` and its least falls as :math:`6r^{-4}`. The near-null combination is the light's second moment about its
own mean, :math:`|\vec{x} - \vec{m}|^2/a^2 - 3`, of variance 6 at every :math:`r`. In the cell bed's merged blocks
:math:`r \lesssim L/a = 5` (:math:`L \approx 0.3°`, :math:`a \approx 0.06°`). Unscaled, with :math:`\vec{x}` in units
of :math:`|\vec{c}|`, any basis has :math:`\lambda_{\min}/\lambda_{\max} \sim \tau^4`. A cut on that ratio, such as
:math:`10^{-12}`, would zero the metric's combination for light narrower than about 0.04°. So the cut is applied after
the Jacobi scaling.

**Proof:** ``tests/theory/test_refiner.py::test_features`` (the split and the exact moment identity, symbolic; the
Gaussian moments from the moment-generating function in three dimensions, symbolic; the Jacobi-scaled covariances:
the new basis's eigenvalues at :math:`r = 0` exact, the old basis's least eigenvalue as a series in :math:`\tau` and
largest as the limit matrix's, exact; the :math:`r = 5` values from the exact characteristic polynomials; the
:math:`a`-scaled determinant, limits and near-null combination).

The weights give each combination its own noise. That is safe where each combination's remainder is small against
that noise, not just against the largest feature's. In one dimension (a Gaussian window of width :math:`W` at the box's
centre, light :math:`\mathcal{N}(m, s^2)` with :math:`m = ts`, the model of :eq:`rf-window` at the light's mean), at
leading order in :math:`s` at fixed :math:`t` (the relative error is :math:`O(s^2(1 + t^2)/W^2)`, so these hold for light well
inside the window):

.. math::
    :label: rf-features-remainder

    \frac{R}{\operatorname{sd}} = -\frac{\sqrt{V}s^2}{2W^2}\ (T_0), \qquad
    -\frac{\sqrt{V}s^2}{2W^2}\frac{5t^2 + 3}{\sqrt{t^4 + 6t^2 + 3}}\ (Q), \qquad
    -\frac{\sqrt{2}}{2}\frac{\sqrt{V}s^2}{W^2}\ \big((x - m)^2 - s^2\big).

All three are second order, the counts' order; :math:`Q`'s factor runs from :math:`\sqrt{3}` at :math:`t = 0` to 5
far off. Only the first moment about the light's own mean is first order (:eq:`rf-window-pull`). Weighting all
features at once costs more than any one does. For one population centred in its own box,
:math:`\vec{R}^T\matr{\Sigma}^{-1}\vec{R}` is 3 times the counts' alone in one dimension, and :math:`5/3` times for
isotropic light in three. So :eq:`rf-box-bias`'s bound on the bias over its sd is :math:`\sqrt{3}` or 1.29 times the counts', and
:eq:`rf-box-bias-n`'s widths need a further :math:`3^{1/4} = 1.32` or :math:`(5/3)^{1/4} = 1.14`. Several populations
in one box, and anisotropic light, are not derived. Rounding is taken path by path in the next section.

**Proof:** ``tests/theory/test_refiner.py::test_features`` (the three remainders' leading terms from closed-form
Gaussian integrals with :math:`m = ts`; the combined :math:`\vec{R}^T\matr{\Sigma}^{-1}\vec{R}` against the counts', in
one dimension and in three by separability).

**Rounding.** Everything is computed in float64 (:math:`u = 2^{-53}`). That covers the pass over the cells, the
whitening, the model and its transpose, and both the inner and outer solves of :eq:`rf-refine`. Float32 is not enough. The
per-cell :math:`|\vec{g}|^2 - |\vec{c}|^2` takes 9 roundings of size :math:`|\vec{c}|^2`:
- :math:`|\vec{g}|^2`, three squares and two additions;
- :math:`|\vec{c}|^2` formed as :math:`(\sqrt{\sum c_i^2})^2`;
- the subtraction.

In float32 that can reach :math:`9u\sqrt{V}(|\vec{c}|/a)^2/\sqrt{6} = 69` times the noise below in the example's light. A
float32 inner solve with the model in its current form has a relative error up to :math:`6\gamma_{m+8}(|\vec{c}|/a)^2/\sqrt{6}
\approx 150` at :math:`a/|\vec{c}| = 10^{-3}`, whatever :math:`V`, so :eq:`rf-refine` cannot contract.

A rounding error biases the estimate as a remainder does (:eq:`rf-box-bias`), so each box's errors are measured in
:math:`\matr{\Sigma}_{kk}`'s norm, :math:`\rho = |\matr{\Sigma}_{kk}^{-1/2}\delta\vec{T}_k|`. Take one population, Gaussian
light :math:`\mathcal{N}(\vec{m}, a^2\matr{I})` of :math:`V` photons under Poisson, the window flat over the light. Then
the per-photon combinations :math:`1`, :math:`\vec{x} - \vec{m}` and :math:`|\vec{x} - \vec{m}|^2 - 3a^2` are
uncorrelated, with noises :math:`\sqrt{V}`, :math:`\sqrt{V}a` and :math:`\sqrt{6V}a^2`, so :math:`\rho^2` is the sum
of the three parts' squares. An error of at most :math:`\delta x` in every photon's position, or errors of at most
:math:`\gamma` times the sum of the terms' magnitudes in each of a box's sums (the code's basis :math:`T_0`,
:math:`\vec{T}_1`, :math:`T_2`), give

.. math::
    :label: rf-round

    \rho_x = \sqrt{3}\,\sqrt{V}\,\frac{\delta x}{a}, \qquad
    \rho_\gamma = \gamma\sqrt{V}\,\Big[1 + \big(\sqrt{r^2 + 3} + r\big)^2 + \Big(\frac{4}{\sqrt{6}}\frac{|\vec{c}|}{a}\sqrt{r^2 + 3}\Big)^2\Big]^{1/2},

the second at leading order in :math:`a/|\vec{c}|`, the dropped terms being :math:`O(ra/|\vec{c}|)` of it. Under position
errors the first-moment part changes by :math:`\sum_p\delta\vec{x}_p` and the second-moment part by :math:`\sum_p
2(\vec{x}_p - \vec{m})\cdot\delta\vec{x}_p`, with :math:`\operatorname{E}|\vec{x} - \vec{m}| \le a\sqrt{3}`. For the sums,
the three parts are written in the features: :math:`\sum(\vec{x} - \vec{m}) = |\vec{c}|\vec{T}_1 - \vec{m}T_0` and
:math:`\sum(|\vec{x} - \vec{m}|^2 - 3a^2) = |\vec{c}|^2T_2 - 2|\vec{c}|(\vec{c} + \vec{m})\cdot\vec{T}_1 + (|\vec{m}|^2
- 3a^2)T_0`. Their magnitudes are bounded by :math:`\operatorname{E}|\vec{x}| \le a\sqrt{r^2 + 3}`.

Errors of one sign add over the boxes an estimate draws on (:eq:`rf-box-bias-n`), and a box's paths add. Rounding is
given a share :math:`\varepsilon_r` of the bias, so each box's paths must sum below
:math:`\varepsilon_r/\sqrt{n_{\text{eff}}}`: :math:`5.77 \times 10^{-3}` at :math:`\varepsilon_r = 0.1`, :math:`n_{\text{eff}} =
300`. Values below are at :math:`r = 5` for an example (:math:`V = 10^5`, :math:`a/|\vec{c}| = 10^{-3}`, :math:`n = 10^3`
cells per box) and an extreme (:math:`V = 10^8`, :math:`a/|\vec{c}| = 1.7 \times 10^{-4}`, 0.01° light, :math:`n = 10^5`),
with :math:`m = 1024` sources per block. Three requirements decide the outcome:

- **R1: the coordinates in float64.** Each cell's distortion-corrected pixel coordinates are formed in float64 from the
  stored integers and corrections. Stored in float32, a half-ulp at pixel 2000 is :math:`6 \times 10^{-5}` pixel, or
  :math:`1.7 \times 10^{-7}` Å\ :sup:`-1` in :math:`\vec{g}` at 139 mm with 75 µm pixels. That is :math:`\rho_x` of 0.19 and
  36.
- **R2: the model and its transpose in difference form.** The code holds :eq:`rf-moments`' unknowns as :math:`V`,
  :math:`\matr{D} = \matr{Y}^{(1)} - V\matr{I}` and :math:`\matr{E} = \matr{Y}^C - V\matr{I}`. Take each source with
  beam weight :math:`w`, binning turn :math:`\matr{M}` (:eq:`rf-omega-saw`), :math:`a_0 = Vw`, and window
  :math:`\phi` at :math:`\bar{\vec{g}}`. Its terms in box :math:`k` are
  :math:`|\vec{c}|\,T_1 \leftarrow \phi\,[\,a_0(\matr{M}\vec{g}_0 - \vec{c}) + w\matr{M}\matr{D}\vec{g}_0\,]` and
  :math:`|\vec{c}|^2\,T_2 \leftarrow \phi\,[\,a_0(\vec{g}_0 - \vec{c})\cdot(\vec{g}_0 + \vec{c}) + w\,\vec{g}_0^T\matr{E}\vec{g}_0\,]`,
  identities of the current model. :math:`\matr{M}\vec{g}_0 - \vec{c}` is formed as :math:`(\matr{M} -
  \matr{I})\vec{g}_0 + (\vec{g}_0 - \vec{c})`. :math:`\matr{M} - \matr{I}` comes from the turn's angle :math:`\alpha`
  about its axis :math:`\matr{K}` as :math:`\sin\alpha\,\matr{K} + 2\sin^2(\alpha/2)\matr{K}^2`. A naive
  :math:`\text{fl}(\matr{M}\vec{g}_0)` errs by about :math:`3u|\vec{c}|`, and since it changes :math:`T_1` but not
  :math:`T_2`'s :math:`|\vec{g}_0|^2`, that would cost about :math:`2 \times 10^{-4}` at the extreme. :eq:`rf-kernel`'s
  terms, at :math:`\bar{\vec{g}}`, are formed the same way: :math:`|\vec{c}|T_1` gets :math:`a_0[\tfrac{1}{2}\operatorname{tr}
  (\nabla^2\phi\matr{S}_I)(\bar{\vec{g}} - \vec{c}) + \matr{S}_I\nabla\phi]`, and :math:`|\vec{c}|^2T_2` gets
  :math:`a_0[\tfrac{1}{2}\operatorname{tr}(\nabla^2\phi\matr{S}_I)(\bar{\vec{g}} - \vec{c})\cdot(\bar{\vec{g}} + \vec{c}) +
  2\bar{\vec{g}}^T\matr{S}_I\nabla\phi + \phi\operatorname{tr}\matr{S}_I]`. The transpose is the adjoint of these
  expressions, as one function: the code's present two-step transpose cancels in the same way. The current form,
  :math:`s_1 - s_0\vec{c}` and :math:`s_2 - s_0|\vec{c}|^2`, subtracts terms totalling :math:`6V|\vec{c}|^2`. Over
  :math:`m + 8` roundings that is :math:`6\gamma_{m+8}\sqrt{V}(|\vec{c}|/a)^2/\sqrt{6}`: :math:`8.9 \times 10^{-5}` and 0.097.
  The difference form's terms total at most :math:`6V|\vec{c}|a\sqrt{r^2 + 3}`, giving :math:`4.7 \times 10^{-7}` and
  :math:`8.7 \times 10^{-5}`. That assumes :math:`\vec{g}_0` lies near the light: :math:`|\matr{M}\vec{g}_0 - \vec{c}|`,
  :math:`|\matr{M}\matr{D}\vec{g}_0|/V` and :math:`\vec{g}_0^T\matr{E}\vec{g}_0/(2V|\vec{c}|)` each at most
  :math:`a\sqrt{r^2 + 3}`. Taking :math:`\vec{g}_0` at the current means (:eq:`rf-mean-omega`) keeps it so.
- **R3: a box's cells summed pairwise beyond** :math:`10^4` **cells** (a choice that holds the extreme to a tenth of the
  budget). Sequential sums carry :math:`\gamma_n` in
  :math:`\rho_\gamma`: :math:`3.0 \times 10^{-7}` and :math:`5.6 \times 10^{-3}`, the latter using up the extreme's
  budget at :math:`n = 10^5`. At :math:`n = 10^4` it is :math:`5.6 \times 10^{-4}`. Pairwise sums carry
  :math:`\gamma_{\lceil\log_2 n\rceil}`.

Every other path is estimated, not bounded, at :math:`10^{-4}` of the budget or less in the example and a fortieth of
it at the extreme. The fortieth is the per-cell features' :math:`9u\sqrt{V}(|\vec{c}|/a)^2/\sqrt{6} = 1.4 \times
10^{-4}`; the others are smaller. The paths are each cell's :math:`\vec{g}`, the per-cell features, the metric's part,
the whitening and the residuals. Each is to be measured on the built code by emulating it against 40-digit arithmetic.
So is the transpose's rounding: it enters the normal equations as :math:`\delta\matr{G}^T` acting on the residual,
not as an error in the statistics. An error in
:math:`\matr{A}_k` itself, from its factorisation or from ``box_cov``'s rounding, changes the weights and creates no bias of its own,
since the same :math:`\matr{A}_k` whitens the data and the model. The weights still set how the remainders bias the
estimate (:eq:`rf-gls-bias`). Not derived:

- several populations per box, a window not flat over the light, and anisotropic light (the thinnest direction then
  takes :math:`a`'s place);
- cells correlated by the point spread;
- offsets other than :math:`r = 5`;
- :math:`\matr{M}`'s own departure from a rotation;
- the inputs' own accuracy, a matter of calibration.

**Proof:** ``tests/theory/test_refiner.py::test_rounding`` (the three combinations' orthogonality and noises from the
Gaussian moments; the changes under position errors; the features' rewriting, symbolic; the magnitudes; R2's two forms
of the model against :eq:`rf-moments` per source, symbolic; the numbers). **Measured:** the other paths, by emulation
of the built code (pending).

**The first moments off a box's centre.** A window of covariance :math:`\matr{\Sigma}_W` centred at :math:`\vec{c}`,
times Gaussian light of mean :math:`\vec{m}` and covariance :math:`\matr{S}`, is Gaussian light again, with its mean
pulled towards the window's centre:

.. math::
    :label: rf-window-pull

    \vec{m}_\phi - \vec{m} = -\matr{S}(\matr{S} + \matr{\Sigma}_W)^{-1}(\vec{m} - \vec{c}), \qquad
    \frac{R_c}{\operatorname{sd}} = -\sqrt{V}\,\frac{s\,(m - c)}{W^2} + O(s^3), \qquad
    \frac{b_{\hat m}}{\operatorname{sd}_{\hat m}} = -\sqrt{V}\,\frac{s\,(m - c)}{W^2} + O(s^3).

The first-moment model (:eq:`rf-window`, the prediction at the light's mean) does not have the pull. It is the second
term of :eq:`rf-window`'s remainder, the window's gradient times the light's second moment. In one dimension
(:math:`\matr{\Sigma}_W = W^2`, :math:`\matr{S} = s^2`, :math:`V` photons, Poisson, no cut), the second relation is
that remainder in the box's first moment about the light's own mean, :math:`\sum_p \phi_p(x_p - m)r_p`, over that
statistic's counting noise. The third is the bias of the mean that one box's two statistics, :math:`T_0` and
:math:`T_1`, give under the model, over its sd. The pull itself is :math:`-(m - c)s^2/(W^2 + s^2)`, exactly. All three
are first order in :math:`s/W` against the noise, where the counts' remainder is second order
(:eq:`rf-gls-bias`, :math:`-\sqrt{V}s^2/2W^2`). In a population's own box, :math:`m - c` is its prediction's error
:math:`e`, and :eq:`rf-window-width`'s least width, :math:`W^2 = (s^2 + e^2)\sqrt{V}/2`, holds the ratio to
:math:`2se/(s^2 + e^2) \le 1`. The hazard is other populations' light in shared boxes, at offsets the width rule does
not see. For the cell bed's light (:math:`s \approx 0.06°`, windows :math:`W \approx 1°`,
:math:`V = 2 \times 10^4`), a population whose light lies 0.3° from a box's centre, at the edge of a merged block, is
off by 2.5 sds in that box. In its own box, :math:`m - c` is its prediction's error: 0.42 sd at 0.05°. Holding every
population a box weights below :math:`\rho` would need :math:`W^2 \ge \sqrt{V}s|m - c|/\rho`. The pull is linear in
:math:`\matr{S}` to first order (exactly :math:`-\matr{S}(\matr{S} + \matr{\Sigma}_W)^{-1}(\vec{m} - \vec{c})`), so it is
a model term, not a remainder, wherever :math:`\matr{S}` is in the model: the instrument's
part is known (:eq:`rf-window-aniso`), the sample's spread is the second moments' (:eq:`rf-moments`).

**Proof:** ``tests/theory/test_refiner.py::test_window_pull`` (the stationary point of the two Gaussians' exponent
and the pull identity, 2 × 2 symbolic; the one-dimensional integrals in closed form, the exact pull, both series, the
second through the exact covariance of the box's estimate; the own box's ratio at the width rule's least width; the
numbers).

**The instrument's kernel in the model.** The instrument displaces each photon's recorded :math:`\vec{g}` from its
sub-volume's by :math:`\vec{u}`, independent of the sub-volume and of the other photons: the point spread (through the
detector's Jacobian, as in :eq:`rf-window-aniso`), the bandwidth and the convergence (:eq:`rf-kernel-beam`). A known
mean of :math:`\vec{u}` is part of the prediction; let :math:`\vec{u}` have mean zero and covariance
:math:`\matr{S}_I`, known per spot. The pixels' and the frames' binning are not such displacements (each is a
function of where the photon lands). For light with no spread of its own along their grids, the expansion below
needs only the recorded light's mean and covariance, and :eq:`rf-bin-cov` gives what binning does to them: its
covariance terms join :math:`\matr{S}_I` and its mean's second order joins the prediction. The beam's weight
depends on where the sub-volume diffracts, not on :math:`\vec{u}`, so a box's statistic of one population is
:math:`\int w(\vec{g})\operatorname{E}_{\vec{u}}[(\phi f)(\vec{g} + \vec{u})]\,d\nu(\vec{g})`, with :math:`\nu` the
sub-volumes' distribution. Taylor's theorem to second order in :math:`\vec{u}` gives, for :math:`h = \phi f`,

.. math::
    :label: rf-kernel

    \begin{aligned}
    \operatorname{E}_{\vec{u}}[h(\vec{x} + \vec{u})] &= h(\vec{x}) + \tfrac{1}{2}\operatorname{tr}\big(\nabla^2 h(\vec{x})\,\matr{S}_I\big) + R_u,
    \qquad |R_u| \le \tfrac{1}{6}\max\|\nabla^3 h\|\operatorname{E}|\vec{u}|^3, \\
    f = 1:&\quad \tfrac{1}{2}\operatorname{tr}(\nabla^2\phi\,\matr{S}_I), \\
    f = \vec{x} - \vec{c}:&\quad \tfrac{1}{2}\operatorname{tr}(\nabla^2\phi\,\matr{S}_I)(\vec{x} - \vec{c}) + \matr{S}_I\nabla\phi, \\
    f = |\vec{x}|^2 - |\vec{c}|^2:&\quad \tfrac{1}{2}\operatorname{tr}(\nabla^2\phi\,\matr{S}_I)(|\vec{x}|^2 - |\vec{c}|^2)
    + 2\vec{x}^T\matr{S}_I\nabla\phi + \phi\operatorname{tr}\matr{S}_I,
    \end{aligned}

with :math:`\nabla\phi = -\phi\,\matr{\Sigma}_W^{-1}(\vec{x} - \vec{c})` and :math:`\nabla^2\phi =
\phi\,(\matr{\Sigma}_W^{-1}(\vec{x} - \vec{c})(\vec{x} - \vec{c})^T\matr{\Sigma}_W^{-1} - \matr{\Sigma}_W^{-1})`. Each
term enters the model as :math:`w\,V\,\Delta_f` at the population's prediction: a known coefficient on :math:`V`, so
:math:`\matr{G}` gains no unknowns. In the first moments, :math:`\matr{S}_I\nabla\phi` is :eq:`rf-window-pull`'s
pull to first order. In the metric, :math:`\phi\operatorname{tr}\matr{S}_I` is what the point spread adds to every
photon's :math:`|\vec{g}|^2`.

**Proof:** ``tests/theory/test_refiner.py::test_kernel`` (the second-order expectation of a quadratic in
:math:`\vec{u}`, symbolic in three dimensions; the three terms from :math:`\nabla^2(\phi f)` for any :math:`\phi`,
symbolic; the gradient and Hessian of the Gaussian window). The integral form of Taylor's remainder bounds
:math:`R_u`, as in :eq:`rf-window`.

In one dimension, for a population of no spread of its own seen through a Gaussian kernel of sd :math:`s`, the model
with these terms leaves one box's estimate of the mean biased by

.. math::
    :label: rf-kernel-bias

    \frac{b_{\hat m}}{\operatorname{sd}_{\hat m}} = \sqrt{V}\,\frac{s^3 (m - c)}{W^4}\Big(\frac{3}{2} - \frac{(m - c)^2}{2W^2}\Big) + O(s^5),

against :eq:`rf-window-pull`'s :math:`-\sqrt{V}s(m - c)/W^2` without them, and its count's remainder falls from
second to fourth order in :math:`s/W`. For the cell bed's numbers above (light 0.3° off the centre) that is 0.013
sd instead of 2.5, if all of :math:`s` is the known kernel. These terms remove nothing of the sample's own spread. What remains is :eq:`rf-window`'s remainder for the sample's own extent (the indexer's error and
the spread, the second moments' part), the kernel's third moments (the sensor's depth kernel is skewed), and the
terms' variation over the light, of order :math:`\matr{S}_I/\matr{\Sigma}_W` times :eq:`rf-window`'s first-order
term.

**Proof:** ``tests/theory/test_refiner.py::test_kernel`` (in one dimension the box's estimate with the terms, in
closed form; its bias series through the exact covariance; the count's remainder series; the number).

**The beam's spreads.** A cell's :math:`\vec{g}` is reconstructed with the nominal incident wavevector
:math:`\vec{k}`: :math:`\vec{g}_{\text{rec}} = \matr{R}^T(\vec{k}_{\text{out}}|\vec{k}|/|\vec{k}_{\text{out}}| -
\vec{k})`, with :math:`\matr{R}` the sample's rotation (wedge, chi and omega) at the omega it is read at. A photon
whose incident wavevector is :math:`\vec{k}'` diffracts from :math:`\vec{G} = \matr{R}\vec{g}` where :math:`|\vec{G} +
\vec{k}'| = |\vec{k}'|`, so :math:`\vec{k}_{\text{out}} = \vec{G} + \vec{k}'` has length :math:`|\vec{k}'|`. Read at the
omega where it diffracts:

.. math::
    :label: rf-kernel-beam

    \vec{k}' = \vec{k} + \delta\vec{k},\ |\vec{k}'| = |\vec{k}|:\ \ \vec{g}_{\text{rec}} = \vec{g} + \matr{R}^T\delta\vec{k};
    \qquad \vec{k}' = (1 + \beta)\vec{k}:\ \ \vec{g}_{\text{rec}} = \frac{\vec{g}}{1 + \beta};
    \qquad \varepsilon = -\frac{\vec{G}\cdot\delta\vec{k} + \beta\,\vec{k}\cdot\vec{G}}{\vec{k}\cdot(\hat{\vec{a}}\times\vec{G})},

with :math:`\hat{\vec{a}}` the rotation axis in the lab (:math:`\hat{\vec{z}}` without wedge and chi). Both
displacements are exact. The convergence displaces :math:`\vec{g}` by the tilt itself, :math:`\matr{R}^T\delta\vec{k}`,
whatever the reflection. The bandwidth scales it, :math:`-\beta\vec{g}` to first order. The third expression is the
first-order shift :math:`\varepsilon` of the omega where the photon diffracts. With tilts :math:`\delta\vec{k} =
|\vec{k}|(a_h\hat{\vec{e}}_h + a_v\hat{\vec{e}}_v)` across the beam, of sds :math:`\sigma_h, \sigma_v`, and :math:`\beta`
of sd :math:`\sigma_\lambda`, all independent, write :math:`\varepsilon = \ell_h a_h + \ell_v a_v + \ell_\beta\beta`. Then

- :math:`\matr{S}_I` gains :math:`|\vec{k}|^2\matr{R}^T(\sigma_h^2\hat{\vec{e}}_h\hat{\vec{e}}_h^T +
  \sigma_v^2\hat{\vec{e}}_v\hat{\vec{e}}_v^T)\matr{R} + \sigma_\lambda^2\vec{g}\vec{g}^T`;
- :math:`v_I = \operatorname{Var}\varepsilon = \sigma_h^2\ell_h^2 + \sigma_v^2\ell_v^2 + \sigma_\lambda^2\ell_\beta^2`. For
  :math:`\vec{k}` along :math:`x` and no wedge or chi it is :eq:`rf-omega-kernel`'s :math:`\sigma_h^2 +
  \sigma_v^2\cot^2\eta + \sigma_\lambda^2\tan^2\theta/\sin^2\eta`;
- :math:`\vec{c}_I = \operatorname{Cov}(\vec{g}_{\text{rec}}, \varepsilon) = |\vec{k}|\matr{R}^T(\sigma_h^2\ell_h
  \hat{\vec{e}}_h + \sigma_v^2\ell_v\hat{\vec{e}}_v) - \sigma_\lambda^2\ell_\beta\,\vec{g}`, which the frames' binning
  needs (:eq:`rf-bin-cov`).

:math:`\sigma_\lambda` is relative, :math:`\Delta\lambda/\lambda`: the simulator's ``sig_wavelength`` is in ångström.

**Proof:** ``tests/theory/test_refiner.py::test_kernel_beam`` (the length of :math:`\vec{k}_{\text{out}}` from the
Ewald condition, and both displacements from it, symbolic; :math:`\varepsilon` by implicit differentiation, symbolic;
the covariances of the linear forms, symbolic; the variance on the cone at :math:`(\theta, \eta)`, symbolic).

**The binning's second moment.** A grid of step :math:`h` reads each photon at its cell's centre: omega at its frame's
centre, the detector position at its pixel's. Let :math:`y` be the photon's coordinate along the grid (omega, or a
detector axis) and :math:`u(y) = y - y_c(y)` the sawtooth of :eq:`rf-omega-saw` (:eq:`det-pixel-moments`'s
:math:`-s`). The reading is :math:`\vec{g}_{\text{rec}}(\vec{\xi}, -u)`: the reconstruction :math:`\vec{\xi}` of the
photon's true place, read :math:`u` earlier along the grid. Let :math:`\vec{n} = \partial\vec{g}_{\text{rec}}/\partial
y`, :math:`\vec{n}_2` its second derivative and :math:`\matr{A} = \partial\vec{n}/\partial\vec{\xi}`. For frames,
:math:`y` is the omega where the photon diffracts (:math:`\bar x + \varepsilon`) and the reading is a turn about the
axis: :math:`\vec{n} = -\hat{\vec{z}}\times\bar{\vec{g}}` (a later reading turns the light back),
:math:`\vec{n}_2 = -\bar{\vec{g}}_{xy}`, :math:`\matr{A}\vec{c} = -\hat{\vec{z}}\times\vec{c}`, in the sample frame. For
pixels, :math:`\vec{n}` is the detector Jacobian's column. Let :math:`(\vec{\xi}, y)` be jointly Gaussian with
:math:`\operatorname{Var}y = v`, :math:`\operatorname{Cov}(\vec{\xi}, y) = \vec{c}`, mean :math:`(\bar{\vec{\xi}}, \bar
x)` and covariance :math:`\matr{S}` of :math:`\vec{\xi}`. Taylor's theorem in :math:`(\vec{\xi} - \bar{\vec{\xi}}, u)`
to second order gives the recorded light's mean and covariance:

.. math::
    :label: rf-bin-cov

    \vec{m}_{\text{rec}} = \bar{\vec{\xi}} - \operatorname{E}[u]\,\vec{n} + \tfrac{1}{2}\operatorname{E}[u^2]\,\vec{n}_2
    - \kappa\,\matr{A}\vec{c}, \qquad
    \matr{S}_{\text{rec}} = \matr{S} + \operatorname{Var}(u)\,\vec{n}\vec{n}^T - \kappa\,(\vec{c}\,\vec{n}^T + \vec{n}\,\vec{c}^T),
    \qquad \kappa = \frac{\operatorname{Cov}(y, u)}{v}.

:math:`\operatorname{E}[u]`, :math:`\operatorname{Var}(u) = \operatorname{E}[u^2] - \operatorname{E}[u]^2` and
:math:`\operatorname{Cov}(y, u)` are :eq:`det-pixel-moments`'s series, with :math:`e_k = e^{-2\pi^2k^2v/h^2}` for
:math:`\rho_k` and the offset :math:`\bar x` from a cell's centre: :math:`\kappa = 2\sum_{k \ge 1}(-1)^{k+1}e_k\cos(2\pi
k\bar x/h)`. :eq:`rf-bin-cov`'s one-dimensional case (:math:`\vec{n} = 1`, :math:`\vec{c} = v`) is
:eq:`det-pixel-moments`' :math:`\operatorname{Var}[i]`. In more dimensions :math:`\operatorname{Cov}(\vec{\xi}, u) =
\kappa\vec{c}`, because :math:`\vec{\xi} - \vec{c}y/v` is uncorrelated with :math:`y`, hence independent of it.

The mean's first two terms are :eq:`rf-omega-saw`'s offset, and :math:`\tfrac{1}{2}\operatorname{E}[u]^2\vec{n}_2` is the
second order of its exact turn :math:`\matr{R}_z(\operatorname{E}[u])`, which the model takes. The rest,
:math:`\delta\vec{m} = \tfrac{1}{2}\operatorname{Var}(u)\,\vec{n}_2 - \kappa\matr{A}\vec{c}`, is of the covariance terms'
order and enters the model with them, as a known coefficient on :math:`V`. For frames,
:math:`2\bar{\vec{g}}\cdot\delta\vec{m} + \operatorname{tr}\Delta\matr{S} = 0` exactly: a turn keeps :math:`|\vec{g}|`,
where the covariance alone would add :math:`\operatorname{Var}(u)|\bar{\vec{g}}_{xy}|^2` to every photon's
:math:`|\vec{g}|^2`. For pixels on the Ewald sphere, :math:`\vec{n}_2` changes :math:`|\vec{g}|^2` by
:math:`-2\sin^2\theta` times the covariance's trace (2.2 % at the bed's (400), :math:`\sin\theta = 0.106`). It is left
out, as it is for the point spread in :eq:`rf-kernel`.

Where the terms hold:

- **Only the instrument's spread.** A population with no spread of its own along :math:`y` has one binning offset for
  all its sub-volumes, so the recorded light's mean and covariance are all that :eq:`rf-kernel`'s expansion needs. A
  population with its own spread along :math:`y` (a turn about the axis for frames, a spread across the detector for
  pixels) has an offset per sub-volume, which neither the mean nor :math:`\matr{S}_I` holds. Its spread adds to
  :math:`v` and :math:`\vec{c}`, with coefficients linear in the second moments once :math:`\kappa` and
  :math:`\operatorname{Var}(u)` are fixed. That part is NOT YET in the model.
- **Gaussian light.** A rest that is not Gaussian changes :math:`\operatorname{E}[u]` and :math:`\operatorname{E}[u^2]`
  term by term by at most :eq:`rf-omega-saw`'s factor :math:`\min(2, 2\pi^2k^2s_q^2/h^2)`, since
  :math:`|\operatorname{Re}(\chi_q e^{i\phi}) - \cos\phi| \le |\chi_q - 1|`. :math:`\kappa` and
  :math:`\operatorname{Cov}(\vec{\xi}, u) = \kappa\vec{c}` need the joint Gaussian and are not bounded for another rest.
- **One grid at a time.** The covariance between two grids' offsets (frames and pixels, or a pixel's two axes) is left
  out. Where one grid is wide, its offset given everything else has variance at least :math:`v_{\min}`, the light's
  own along it (the point spread, independent of omega), so the covariance is at most
  :math:`(h_1h_2/\pi)\sum_k e_k(v_{\min})/k`, with :math:`e_k(v_{\min})` the wide grid's.
- **Second order.** The remainder is third order in :math:`(u, \vec{\xi} - \bar{\vec{\xi}})`, with :math:`|u| \le h/2`.
  Terms are taken at the current mean (through :math:`\bar x`, as :eq:`rf-omega-saw`'s offset is), so the model stays
  linear.

Two limits:

- **A wide grid** (:math:`v \gtrsim h^2/4`): :math:`|\operatorname{Var}(u) - h^2/12| \le (h^2/\pi^2)\sum e_k/k^2 +
  ((h/\pi)\sum e_k/k)^2` and :math:`|\kappa| \le 2\sum e_k`, with :math:`e_k = e_1^{k^2} \le e_1^k`. The offset then
  has variance :math:`h^2/12` and is uncorrelated with the light to within those bounds (:eq:`rec-sheppard`'s average
  case, here at every position).
- **A narrow turn** (the sample's own, the case left out above): a turn :math:`\psi` diffracts at :math:`\bar x - \psi`,
  so :math:`\vec{\xi} = \bar{\vec{g}} + \varepsilon\vec{n}` and :math:`\vec{c} = v\vec{n}`. The variance along
  :math:`\vec{n}` is :math:`v + \operatorname{Var}(u) - 2\kappa v`, the variance of the frame centre it is read at:
  0 with all its light in one frame, :math:`p(1 - p)h^2 \le h^2/4` split between two with shares :math:`p, 1 - p`.

**Sizes.** For Gaussian light the central second moment :math:`\sum(|\vec{x} - \vec{m}|^2 - \operatorname{tr}\matr{S})`
of :math:`V` photons has mean 0 and variance :math:`2V\operatorname{tr}\matr{S}^2`. A covariance :math:`\Delta\matr{S}`
missing from the model shifts its mean by :math:`V\operatorname{tr}\Delta\matr{S}`, so it is off by
:math:`\sqrt{V}\operatorname{tr}\Delta\matr{S}/\sqrt{2\operatorname{tr}\matr{S}^2}` sds in that combination, which the
weights see (:eq:`rf-features`). The cell bed has a 0.7 px point spread, 75 µm pixels at 139 mm, :math:`\sigma_h =
\sigma_v = 10^{-4}` rad, :math:`\sigma_\lambda = 3 \times 10^{-5}` Å / 0.18972 Å, 0.125° frames, and a = 3.589 Å.

- **The pixels** are wide (:math:`v = 0.49h^2`, :math:`e_1 = 6.3 \times 10^{-5}`). They add :math:`h^2/12`, 17 % of
  the point spread's variance.
- **The convergence** is 0.19 px at the detector, 7 %.
- **The frames** are narrow (:math:`v/h^2 = 2 \times 10^{-3}` at :math:`\eta = 90°`).

  - Averaged over the light's place in its frame, :math:`\kappa` averages 0 and :math:`\operatorname{Var}(u)` averages
    :math:`(h^2/2\pi^2)\sum_k (1 - e_k^2)/k^2` (Parseval), a turn of :math:`1.1 \times 10^{-7}` rad². That is 0.7 % of
    one direction's point spread at (111) and 3.6 % at (400), at :math:`\eta = 90°`.
  - The average is not the typical case. Light inside one frame (:math:`\kappa \approx 1`,
    :math:`\operatorname{Var}(u) \approx v`) changes the trace along :math:`\vec{n}` by :math:`v|\vec{n}|^2 -
    2\vec{c}\cdot\vec{n}`. That is 0 for horizontal convergence at :math:`\eta = 90°`
    (:math:`\vec{c}\cdot\vec{n} = \tfrac{1}{2}\sigma_h^2|\vec{n}|^2`).
  - Light split between two frames changes it by up to :math:`h^2/4`.

The pixels and the convergence together are 24 % of the point spread's variance in both of its directions. As
:math:`2\theta \to 0`, where the convergence's plane is the detector's, that is :math:`0.19\sqrt{V}` sds per
population in the central second moment. On a flat detector the point spread's part shrinks with :math:`2\theta`
(by :math:`\cos^2 2\theta` across the ring, :math:`\cos^4 2\theta` along its radius) and the convergence's does not,
so the figure grows with :math:`2\theta`. The sample's own spread :math:`\matr{S}_s` lowers it, because
:math:`\operatorname{tr}(\matr{S}\matr{S}_s) \ge 0`. Each population's error has the sign of
:math:`\operatorname{tr}\Delta\matr{S} > 0`, so a box's populations add with one sign.

**Proof:** ``tests/theory/test_refiner.py::test_bin_cov``:

- the joint-Gaussian covariance with a sawtooth, as a double integral;
- the mean and covariance from the reading's Taylor series;
- for frames, the turn's :math:`\vec{n}`, :math:`\vec{n}_2` and :math:`\matr{A}\vec{c}`, and the kept :math:`|\vec{g}|`;
- for pixels, the sphere's curvature against the trace;
- the narrow limit, :math:`p(1 - p) \le 1/4`;
- the wide limit's bounds, term by term, and :math:`e_k = e_1^{k^2}`;
- the bound on two grids' covariance;
- Parseval, by the products' orthogonality;
- the quadratic form's mean and variance, and :math:`\operatorname{tr}(\matr{S}\matr{S}_s) \ge 0`;
- the flat detector's :math:`\cos^2 2\theta` and :math:`\cos^4 2\theta`;
- the numbers.

The one-dimensional series are :eq:`det-pixel-moments`'s proofs.

**Measured:** on the 6-ring cell bed (float64, weighted by the cells' variances), the truth's whitened residual rms
(:math:`T_0`; :math:`\vec{T}_1`; :math:`T_2`) changes as the model gains each term:

- with the point spread and a bandwidth of 3e-5 alone: 3.9; 155, 154, 231; 321;
- with the pixels' :math:`h^2/12`: 3.8; 43, 44, 67; 98;
- with the convergence too: 3.8; 13, 20, 6.6; 10;
- with the bed's bandwidth: no change.

Adding the frames' terms to that model raised the median whitened residual per box, from 15.9 to 20.5. Three
other terms were corrected next, each measured on its own: the factor divided out per cell (:eq:`rf-kernel-lp`;
15.9 to 13.4), the parallax (:eq:`rf-parallax-exact`, not yet in the code then; to 11.3) and the closed form
(:eq:`rf-kernel-exact`; to 10.5). With these three, the frames' terms lower it instead. The light's own statistics
(the truth rendered at pixel level, no cut, no noise) against the model at the truth then have a median of 0.65
sds per box (90 % below 1.47). The data against the model give 2.19, and the data against the light's expected
record (the Poisson noise) 2.04; the expected record against the light (the cut) 0.09. A few faint boxes (beam
weight :math:`3 \times 10^{-4}`) are at up to 1.3e4 sds against the data and 2.5e3 against the light: most of it
the cut.

**The kernel's terms in closed form.** :eq:`rf-kernel` expands the window to second order in :math:`\matr{S}_I`. For
the counts that leaves a relative error of :math:`O(s^4/W^4)`, but not for the second moment, whose own size is
:math:`s^2`. In one dimension, for light :math:`\mathcal{N}(c, s^2)` at a box's centre and a window of width
:math:`W`, the expansion errs in the windowed central second moment per count by :math:`+\tfrac{3}{2}s^2/W^2 +
\tfrac{3}{4}s^4/W^4 + \dots` (relative), and in the counts by :math:`-\tfrac{3}{8}s^4/W^4`. That combination has the
least noise of all (:eq:`rf-features`). So the light's Gaussian part enters in closed form instead. A Gaussian window
times Gaussian light is Gaussian. For light :math:`\mathcal{N}(\vec{m}, \matr{S})` of :math:`V` photons, with
:math:`\vec{d} = \vec{m} - \vec{c}` and :math:`\matr{K} = \matr{S}(\matr{S} + \matr{\Sigma}_W)^{-1}`:

.. math::
    :label: rf-kernel-exact

    \operatorname{E}[\phi f] = \phi_e\operatorname{E}'[f], \qquad
    \phi_e = \det(\matr{I} + \matr{S}\matr{\Sigma}_W^{-1})^{-1/2}\exp\!\big(-\tfrac{1}{2}\vec{d}^T(\matr{S} +
    \matr{\Sigma}_W)^{-1}\vec{d}\big), \qquad \vec{\mu} = \vec{m} - \matr{K}\vec{d}, \qquad
    \matr{P} = \matr{S} - \matr{K}\matr{S},

with :math:`\operatorname{E}'` over :math:`\mathcal{N}(\vec{\mu}, \matr{P})`. So the features are :math:`\phi_e`,
:math:`\phi_e(\vec{\mu} - \vec{c})` and :math:`\phi_e\big(|\vec{\mu}|^2 - |\vec{c}|^2 + \operatorname{tr}\matr{P}\big)`.
:math:`\vec{\mu}` is :eq:`rf-window-pull`'s pulled mean, and to first order in :math:`\matr{S}` the three are
:eq:`rf-kernel`'s terms. :math:`\matr{S}` is the instrument's (:math:`\matr{S}_I`, with :eq:`rf-bin-cov`'s frame terms
where they are used).

The model stays linear as before. :math:`\phi_e`, :math:`\matr{K}` and :math:`\operatorname{tr}\matr{P}` are taken at
the current mean, all of it (the moments' part, the binning, the parallax), as the window is. :math:`V`'s
coefficients are the three features with :math:`\vec{m}` that mean. The moments beyond :math:`V`'s then enter with
:math:`\phi_e` as they did with :math:`\phi`, their own pull being in the current mean's. That is the linearisation at
the current mean: its Jacobian drops the change of :math:`\phi_e`, :math:`\matr{K}` and :math:`\vec{\mu}` with the
moments (for a radial shift :math:`2\phi_e\vec{c}^T(\matr{I} - \matr{K})\vec{c}` in :math:`T_2` against
:math:`2\phi_e|\vec{c}|^2`, an :math:`O(s^2/W^2)` difference), as :eq:`rf-mean-omega`'s outer iteration does for the
window. The model's value at the current mean is exact.

The window's truncation (:eq:`rf-truncate`) is not in the closed form. It changes each feature by at most the
predicted light beyond the truncation radius times :math:`e^{-R^2/2}|f|`. The terms of :eq:`rf-kernel-lp` stay at
second order. Their expansion parameter is :math:`s|\nabla\ln\ell|`, not :math:`s/W`, and it is small (measured on the cell
bed: a median of 0.002).

**Proof:** ``tests/theory/test_refiner.py::test_kernel_exact`` (completing the square for a Gaussian window and
Gaussian light, symbolic in two dimensions, and the determinant identity; the first-order series of
:math:`\phi_e`, :math:`\vec{\mu}` and :math:`\operatorname{tr}\matr{P}`, and of the assembled features against
:eq:`rf-kernel`'s, for any Gaussian window; in one dimension the exact counts and second moment and the expansion's
errors, as series).

**The factor each cell is divided by.** :eq:`rf-statistic` divides each cell by :math:`\ell = LP` at the cell's own
:math:`\hat{\vec{g}}_p`: the read :math:`\hat{\vec{k}}_{\text{out}}` with the nominal :math:`\hat{\vec{k}}`. A photon
carries the factor of its own directions, :math:`\ell(\hat{\vec{k}}', \hat{\vec{k}}'_{\text{out}})`. The two differ by
how the instrument moved it:

- **The point spread and the pixels** move :math:`\hat{\vec{k}}_{\text{out}}` at a fixed :math:`\hat{\vec{k}}`. The
  ratio is :math:`\ell(\vec{g})/\ell(\vec{g} + \vec{u})`, with :math:`\ell` a function of :math:`\vec{g}` through
  :math:`\vec{k}_{\text{out}} = \vec{k} + \matr{R}\vec{g}` at the omega where it diffracts.
- **The bandwidth** leaves both directions as they are (:math:`\vec{g}/(1 + \beta)` read with the nominal
  :math:`\vec{k}` is the true :math:`\hat{\vec{k}}_{\text{out}}`). The division is exact.
- **The convergence** tilts :math:`\hat{\vec{k}}`. The ratio's logarithm, read over own, is to first order
  :math:`\lambda_h a_h + \lambda_v a_v`, from the exact ratio through the omega where the photon diffracts.
- **The frames** turn :math:`\vec{g}` at a fixed :math:`\vec{k}_{\text{out}}`. :math:`\ell` depends on the two
  directions alone (with the axis and the polarisation fixed in the lab), so the frames do not enter.

For the first, with :math:`h = \phi f`, :math:`\lambda(\vec{u}) = \ln\ell(\vec{g} + \vec{u}) - \ln\ell(\vec{g})`,
:math:`\vec{a} = \nabla\ln\ell` and :math:`\matr{B} = \nabla^2\ln\ell` at :math:`\vec{g}`, and :math:`\matr{S}` the
point spread's and the pixels' covariance, to second order in :math:`\vec{u}`:

.. math::
    :label: rf-kernel-lp

    \operatorname{E}_{\vec{u}}\Big[h(\vec{g} + \vec{u})\,e^{-\lambda(\vec{u})}\Big]
    = h + \tfrac{1}{2}\operatorname{tr}(\nabla^2h\,\matr{S}) - \nabla h^T\matr{S}\vec{a}
    + h\,q, \qquad q = \tfrac{1}{2}\vec{a}^T\matr{S}\vec{a} - \tfrac{1}{2}\operatorname{tr}(\matr{B}\matr{S}).

For the convergence, :math:`\matr{S}\vec{a}` is replaced by :math:`\operatorname{Cov}(\vec{u}, \lambda) =
|\vec{k}|\matr{R}^T(\sigma_h^2\lambda_h\hat{\vec{e}}_h + \sigma_v^2\lambda_v\hat{\vec{e}}_v)` and :math:`q` gains
:math:`\tfrac{1}{2}\operatorname{Var}\lambda`; :math:`\lambda`'s second derivatives are of the tilt's order squared
and left out. The first two terms are :eq:`rf-kernel`'s. To this order the rest is the light moved by
:math:`-\matr{S}\vec{a}` and scaled by :math:`1 + q`: per feature,

- :math:`T_0`: :math:`-s + \phi q`;
- :math:`\vec{T}_1`: :math:`(\vec{x} - \vec{c})(-s + \phi q) - \phi\matr{S}\vec{a}`;
- :math:`T_2`: :math:`(|\vec{x}|^2 - |\vec{c}|^2)(-s + \phi q) - 2\phi\vec{x}^T\matr{S}\vec{a}`,

with :math:`s = \nabla\phi^T\matr{S}\vec{a}`. Each is a known coefficient on :math:`V`, so :math:`\matr{G}` gains
no unknowns.

The rotation Lorentz factor is :math:`1/|\hat{\vec{a}}_\omega\cdot(\hat{\vec{k}}\times\hat{\vec{k}}_{\text{out}})|`,
:math:`1/(\sin 2\theta\,|\sin\eta|)` for a vertical axis with :math:`0 < 2\theta, \eta < \pi`. Its logarithm's
derivatives are :math:`-\cot\eta` along :math:`\eta` and :math:`-\cot 2\theta` along :math:`2\theta`, largest where
:math:`|\sin\eta|` and :math:`2\theta` are small. Light spread along the ring by the point spread and the pixels alone,
by :math:`\sigma_\eta`, has its mean moved by :math:`\sigma_\eta^2\cot\eta`, which is :math:`\sigma_\eta|\cot\eta|` of
its own sd per photon. A sample's own spread adds to the sd but not to the shift. For a sample's own spread the factor
divided out is the sub-volume's own, as :eq:`rf-weight` requires: the terms concern the instrument's displacement
only.

**Proof:** ``tests/theory/test_refiner.py::test_kernel_lp`` (the expansion with Gaussian moments, symbolic in three
dimensions; the three features' terms from :math:`\nabla(\phi f)` by differentiation, for any :math:`\phi`; the
Lorentz factor for a vertical axis and its logarithmic derivatives, symbolic; the bandwidth's exact division,
symbolic).

**One forward model.** The statistics' model and the renderer (:mod:`anri.fwd.render`) must be one model, not two
that each approximate the same physics. The renderer gives every cell :math:`p` of a peak's window, in one dty row, its
expected light :math:`\lambda_p`: the peak's amplitude (density, :math:`|F|^2`, Lorentz and polarisation, the beam's
weight folded over its omega profile and each frame's residual of it, transmission) times the cell's share of its
Gaussian (point spread, bandwidth, convergence, the population's own spread), and nothing outside the window
(:func:`anri.fwd.render.render_peaks`). A source (one population's peak in one row, :eq:`rf-blocks`) is read by a box
as :math:`T_k[f] = \sum_p u_p\,\lambda_p\,\phi_k(\vec{g}_p)f_k(\vec{g}_p)` without the cut and the noise
(:eq:`rf-statistic`): :math:`\vec{g}_p` and :math:`u_p` are the cell's reading and the factor it is divided by. So the
statistic is :math:`\int h\,dQ` with :math:`h = \phi_k f_k` and :math:`Q = \sum_p u_p\lambda_p\,\delta_{\vec{g}_p}`,
the source's light as the statistics read it. Let :math:`M`, :math:`\vec{m}` and :math:`\matr{S}` be :math:`Q`'s mass,
mean and covariance. The model replaces :math:`Q` by :math:`M\,\mathcal{N}(\vec{m}, \matr{S})` and takes each
feature in closed form (:eq:`rf-kernel-exact`). For every polynomial :math:`p` of degree at most 2, :math:`\int p\,dQ =
M\operatorname{E}_{\mathcal{N}}[p]`, since both are :math:`M(p(\vec{m}) + \tfrac{1}{2}\operatorname{tr}(\nabla^2 p\,
\matr{S}))`. So, with :math:`T_2h` the second-order Taylor polynomial of :math:`h` at :math:`\vec{m}`,
:math:`\|\vec{v}\|_W = (\vec{v}^T\matr{\Sigma}_W^{-1}\vec{v})^{1/2}` and :math:`W` the window's largest sd,

.. math::
    :label: rf-render-equiv

    \Delta_f = \int h\,dQ - M\operatorname{E}_{\mathcal{N}}[h] = \int (h - T_2h)\,d(Q - M\mathcal{N}), \qquad
    |\Delta_f| \le \frac{L_f}{6}\Big(\sum_p u_p\lambda_p\|\vec{g}_p - \vec{m}\|_W^3 + M\big((\operatorname{tr}\matr{S}_W)^2
    + 2\operatorname{tr}\matr{S}_W^2\big)^{3/4}\Big),

    L_1 = \ell_0, \qquad L_{\vec{x} - \vec{c}} = \frac{W}{|\vec{c}|}\big(e^{-1/2}\ell_0 + \ell_1\big), \qquad
    L_{|\vec{x}|^2 - |\vec{c}|^2} = \frac{2W|\vec{c}|(e^{-1/2}\ell_0 + \ell_1) + W^2(2e^{-1}\ell_0 + 2e^{-1/2}\ell_1 +
    \ell_2)}{|\vec{c}|^2},

with :math:`\matr{S}_W = \matr{\Sigma}_W^{-1}\matr{S}` and :math:`\ell_k = \max_s |d^3(s^ke^{-s^2/2})/ds^3|`:
:math:`\ell_0 = 1.3801` (at :math:`s^2 = 3 - \sqrt{6}`), :math:`\ell_1 = 3` (at 0), :math:`\ell_2 = 4.4560`. The bound is
Taylor's remainder, :math:`|h - T_2h| \le \tfrac{1}{6}L_f\|\vec{x} - \vec{m}\|_W^3`, with :math:`L_f` bounding
:math:`h`'s third derivative along any line, per unit of :math:`\|\cdot\|_W`. In the window's whitened coordinates a line
is :math:`\vec{z}_\perp + s\hat{\vec{v}}`, with :math:`b = |\vec{z}_\perp|` its distance from the box's centre. On it
:math:`\phi = e^{-b^2/2}e^{-s^2/2}` and :math:`f` is a polynomial in :math:`s` of degree :math:`k \le 2`, whose
coefficients are at most :math:`W b` and :math:`W` (:math:`\vec{x} - \vec{c}`, over :math:`|\vec{c}|`), or
:math:`2|\vec{c}|Wb + W^2b^2`, :math:`2|\vec{c}|W + 2W^2b` and :math:`W^2` (the metric's, over
:math:`|\vec{c}|^2`); :math:`b^ne^{-b^2/2}` is at most :math:`e^{-1/2}` (:math:`n = 1`) and :math:`2e^{-1}` (:math:`n = 2`).
The Gaussian's third absolute moment is at most its fourth's to the power 3/4, which is the bracket's second term.

So the model and the renderer have the same mass, mean and covariance in every source by construction, and differ in
each feature only by :math:`Q`'s departure from its moment-matched Gaussian under the window, of third order in
:math:`\|\vec{g} - \vec{m}\|_W`: the light's extent over the window's width, cubed. Everything the renderer puts into
:math:`Q` (the beam's fold and residuals, the pixels and frames, every factor and every spread, and its own
approximations, such as its window and its joint of slow, fast and omega) is then in the model too. The model computes
none of it again. :eq:`rf-kernel-beam`, :eq:`rf-bin-cov`, :eq:`rf-kernel-lp` and :eq:`rf-parallax-exact` describe what
:math:`Q`'s moments hold and give their sizes; they are not separate paths of the code. The bound is the worst case,
over the sign of every term; where :math:`Q` is symmetric about :math:`\vec{m}` the third-order term vanishes and the
difference is of fourth order. Two more terms, each bounded as before: the window's truncation (:eq:`rf-truncate`;
the model's window is not truncated, so it differs from the statistic by at most :math:`e^{-R^2/2}\sum u_p\lambda_p
|f(\vec{g}_p)|` over the cells beyond :math:`R`), and light of another block's sources (:eq:`rf-blocks`). Whether the
renderer's cells are right is the renderer's question, settled against an exact integral of its Gaussian, not here.

The model stays linear in the unknowns as before: :math:`M`, :math:`\vec{m}` and :math:`\matr{S}` are taken from the
renderer at the current state, once per outer step (:eq:`rf-mean-omega`), and :eq:`rf-kernel-exact`'s linearisation
applies to them.

**Proof:** ``tests/theory/test_refiner.py::test_render_equiv`` (a polynomial of degree 2 against a discrete measure and
against the Gaussian of the same mass, mean and covariance, symbolic; the difference's form; the three
:math:`\ell_k` from the roots of their derivatives, at 30 digits; :math:`b^ne^{-b^2/2}`'s maxima; the coefficients on a
line, symbolic; the Gaussian's fourth absolute moment, symbolic, and Lyapunov's inequality).

The cost per iteration is set by :math:`F` and the reflections per voxel. Sub-populations per bin
(:eq:`rf-bin-moments`) multiply :math:`F` by the bins each voxel lights. The iterations are set by the beam's
sampling, not by the grid's size, once preconditioned.

Soft boxes in blocks
--------------------

A soft box's coefficient for another population's light is its window at that population's spot,
:math:`\phi_k(\bar{\vec{x}}_{k'})`, with :math:`\vec{x}` a spot's angles along and across the ring and in omega
(:eq:`rf-window`, :eq:`rf-mean-omega`). It depends on both populations, so :math:`\matr{G}` is not a sum of
projections with one weight per voxel: in each row, a box couples to every population whose spot its window reaches.
Three exact steps make that cost finite.

**Truncation.** The window is cut at :math:`RW` from its centre :math:`\vec{x}_k`, in the statistic's cells and in
the model's coefficients alike. Beyond the cut, for :math:`R \ge 1`, the Gaussian and its gradient are at most

.. math::
    :label: rf-truncate

    e^{-|\vec{x} - \vec{x}_k|^2/2W^2} \le e^{-R^2/2}, \qquad
    \big|\nabla e^{-|\vec{x} - \vec{x}_k|^2/2W^2}\big| \le \frac{R}{W}\,e^{-R^2/2}
    \qquad (|\vec{x} - \vec{x}_k| \ge RW),

and the fade (:eq:`rf-fade`) only multiplies them by a factor in :math:`[0, 1]`. So the cut changes a statistic by at
most :math:`e^{-R^2/2}` times the recorded light beyond :math:`RW` (each cell's :math:`|f|/(LP)`), and the model by as
much of the predicted light there: :math:`1.5 \times 10^{-8}` of it at :math:`R = 6`. Both are computed from the data
and the predictions and go into :math:`\bar\Delta` (:eq:`rf-linear`); the gradient's bound does the same for the
mean-omega step.

**Proof:** ``tests/theory/test_refiner.py::test_window_truncate`` (the Gaussian and its gradient's length fall beyond
:math:`W`; the number at :math:`R = 6`).

**Blocks.** On one ring, join two populations when their spots predicted by the indexer are within :math:`(R + 1)W`
of each other, :math:`W` the larger of their widths (:eq:`rf-window-width`). Within each connected component
:math:`C`, every window takes the component's width :math:`W_C = \max_{k \in C} W_k`, and the joins are made again with
it until the components stop growing; widths only grow, so this ends. :math:`W_C` is at least each member's own
width, so :eq:`rf-window-width` holds in every box: a wider window costs noise, never accuracy. The extra :math:`W` in
the joins is the margin for the means' moves in :eq:`rf-mean-omega`: :eq:`rf-window-width` gives :math:`W \ge a \ge e`
wherever :math:`C\sqrt{N} \ge 2`, so a mean that moves by less than :math:`W` from the indexer's spot never comes within
:math:`RW` of another component's box; a run reports any that moves further. Then, in row :math:`b`,

.. math::
    :label: rf-blocks

    \matr{G}_{bC} = \matr{\Phi}_{bC}\,\matr{D}_{bC}, \qquad
    (\matr{\Phi}_{bC})_{kk'} = e^{-|\vec{x}_k - \bar{\vec{x}}_{k'}|^2/2W_C^2}
    \ \text{ if } |\vec{x}_k - \bar{\vec{x}}_{k'}| \le RW_C, \text{ else } 0, \qquad
    \matr{G}_{bC}^T = \matr{D}_{bC}\,\matr{\Phi}_{bC}^T,

with :math:`k` over the boxes of :math:`C` in row :math:`b`, :math:`k'` over its populations lit in that row, and
:math:`\matr{D}_{bC}` holding, per population, the beam's weight, :math:`|F_h|^2 A_{k'h}`, the fade at its spot and
the features' coefficients (:eq:`rf-window`). :math:`\matr{G}` is block-diagonal over (row, component). The box
centres stay at the indexer's spots and the sources move to the current means, so :math:`\matr{\Phi}_{bC}` is not
symmetric; its transpose costs the same.

So computed by blocks, :math:`\matr{G}` equals the full :math:`\matr{G}` with every window truncated at :math:`RW`,
exactly; the truncation itself is bounded by :eq:`rf-truncate`, not exact.

**Proof:** ``tests/theory/test_refiner.py::test_blocks`` (the window times the source's factors, for any three
populations and features; zero across components), ``tests/theory/test_refiner.py::test_blocks_exact`` (the reverse
triangle inequality, with Cauchy-Schwarz by Lagrange's identity; the margin; :math:`W \ge a` iff
:math:`C\sqrt{N} \ge 2`). The components and their widths are a **Definition**.

**Cost.** A block of :math:`m` spots holds :math:`m^2` pairs, and each of its :math:`m` boxes meets all :math:`m`, so
one application of :math:`\matr{G}` or :math:`\matr{G}^T` evaluates

.. math::
    :label: rf-block-cost

    n_{\text{pairs}} = \sum_{b, C} m_{bC}^2 = \sum_{\text{boxes}} m_{\text{box}}

kernel entries, each an exponential shared by every feature and unknown. Nothing is stored: each application
recomputes the kernel.

**Proof:** ``tests/theory/test_refiner.py::test_block_cost`` (the double count).

**Measured:** on the z45 index (2026-11-14; 611,224 populations), a box's population has on the same ray (within the
beam's FWHM) a mean of 294 populations within 1° of its orientation (median 238, 90th percentile 621, 99th 873), and
305 within 4°: the grain's chord, whatever :math:`W` in that range. With :math:`1.15 \times 10^9` box rows
(:math:`|\sin\eta| > 0.2`), that is :math:`3.5 \times 10^{11}` pairs per application, about :math:`10^{13}`
floating-point operations: minutes or less on one GPU, against the :math:`10^9` spot rows of a first-moment fit
without soft boxes.

A Taylor expansion of the kernel's cross term :math:`e^{\vec{x}_k\cdot\bar{\vec{x}}_{k'}/W^2}` about a component's
centre would replace :math:`m^2` by about :math:`2\binom{p + 3}{3}m` terms, 35 per side at order 4. At :math:`m \approx
300` that saves a few times, at the price of a truncation bound that grows where :math:`|\cot\eta|` stretches the spots
in omega. It is not used.

Several slices
--------------

Everything above treats one slice. A stack of slices has frequencies along :math:`z` too. The rays are horizontal,
so a frequency :math:`\vec{k} = \vec{k}_h + k_z\hat{\vec{z}}` is carried by :math:`\hat{\vec{\xi}} =
\hat{\vec{z}}\times\hat{\vec{k}}_h` whatever :math:`k_z`, and the weak part is still the row
:math:`\hat{\vec{\xi}}^T\hat{\matr{\beta}}` (:eq:`lim-slice`). With :math:`\hat{\vec{n}} =
\hat{\vec{k}}\times\hat{\vec{\xi}}`, the Nye tensor of a plane wave is :math:`\hat{\matr{\alpha}}\vec{m} =
i\hat{\matr{\beta}}(\vec{m}\times\vec{k})` for any :math:`\vec{m}`, and

.. math::
    :label: rf-3d

    \hat{\vec{n}}\times\vec{k} = |\vec{k}|\,\hat{\vec{\xi}}, \qquad
    \hat{\vec{\xi}}\times\vec{k} = -|\vec{k}|\,\hat{\vec{n}}, \qquad
    \hat\beta_{\xi\xi} = \frac{\hat\alpha_{\xi n}}{i|\vec{k}|}, \qquad
    \hat\beta_{\xi n} = -\frac{\hat\alpha_{\xi\xi}}{i|\vec{k}|}, \qquad
    \frac{\partial\hat{\matr{\alpha}}}{\partial\hat\beta_{\xi k}} = 0:

:eq:`lim-weak-parts` with :math:`\hat{\vec{z}}` replaced by :math:`\hat{\vec{n}}`, normal to :math:`\vec{k}`, which
leans from :math:`\hat{\vec{z}}` towards :math:`\vec{k}_h` as :math:`\vec{k}` tilts. Two weak numbers are dislocation
content with Burgers vector along the ray; the third, :math:`\beta_{\xi k}`, is the gradient along :math:`\vec{k}` of the
displacement along the ray, which no dislocation density fixes. A frequency along :math:`z` itself (:math:`\vec{k}_h =
0`) is carried by every horizontal ray, whose :math:`\vec{g}_0` span all directions: it is seen whole. So a stack adds
no weak directions beyond the slice's.

**Proof:** ``tests/theory/test_refiner.py::test_three_dimensional_weak``

The guarantee
-------------

Under (A1)-(A6). Soft boxes taken from an indexer fitted to the same data are random. Their selection changes a
statistic by at most the recorded light times the weights' change over the indexer's uncertainty (:eq:`rf-sandwich`),
measured from the data and added to the bias bound. Each population's extent :math:`a` in :eq:`rf-window-width` comes
from the indexer's error and spread, and is a statistical bound, not a hard one. Light below the cut is not recorded,
so no measurement gives that extent: it is an input of the bound, from a model. The doubled widths test it
(:eq:`rf-width-check`).

1. **Noise** biases nothing (:eq:`rf-linear`). Error bars come from blocks that are independent exactly
   (:eq:`rf-harris`), with no noise model.
2. **Spot shape** enters nowhere in :math:`\matr{G}`. It enters only through the bounded terms 3-7.
3. **The cut** biases each region's statistics by at most :math:`\kappa_c \sum_R |f_p - m|/(LP)_p`
   (:eq:`rf-cut-bound`), a number of the geometry. No estimator can do better than bound it (:eq:`rf-no-unbiased`).
4. **The group rule** biases by at most :eq:`rf-group` where every lit cell's neighbours hold enough light, and by an
   unbounded amount otherwise: the faint compact spots of :doc:`recording`.
5. **The pixels** bias a feature by at most its gradient times :eq:`rf-alias-bound`. Omega binning biases nothing in
   the strain (:eq:`rf-invariant`) and, in the rotation about the axis, at most :eq:`rf-omega-bound` under (A6).
6. **The beam's weight within a peak** biases a centred feature by at most :eq:`rf-beam-first` plus
   :eq:`rf-beam-taylor`'s remainder, growing as :math:`\kappa\,\operatorname{sd}(\tilde f)`. This is the only term in
   which a population's own omega profile matters, and it is small only where :math:`\kappa \ll 1`
   (:eq:`rf-beam-closure`). The indexer's error in each population's mean omega enters linearly, and its remainder
   with :math:`\kappa_w` (:eq:`rf-window-norms`).
7. **Overlap** costs nothing: each soft box's statistics are linear in the moments of every population they reach,
   within the remainder of :eq:`rf-window`, held below the noise by the widths (:eq:`rf-window-width`). No region has to
   be complete or merged.
8. **Unmeasured cells** (module gaps, masked pixels, the detector's and the scan's edges) bias nothing, since every
   window fades to zero before them (:eq:`rf-mask`), and no spot is dropped. Shared pixels are not corrected for
   (:eq:`rec-shared`, :eq:`rf-alias-wide`).

The refiner reports, per population, :math:`\hat{\vec{Y}}`, its block-sandwich covariance, and the bias bound
:math:`\sum_j |A_{ij}|\bar\Delta_j`, and the doubled widths' verdict with :math:`\kappa_w`. That bound is computed from
the geometry, the soft boxes and the point spread's
:math:`\chi(2\pi k)`, not from any spot shape, but it needs one solve per reported number and grows as
:math:`\sqrt{n_{\text{eff}}}` against the noise (:eq:`rf-bias-neff`). At the scale of a map it is computed for chosen
functionals only, and every voxel gets the sign-probe scale instead (:eq:`rf-probe`). Where the bound exceeds the error
bar, the estimate is limited by what the data cannot say, and the report says so.

What it costs, against :doc:`limits`:

- Information within a cell (the pixels' sub-cell information for spots narrower than about 0.3 px,
  :eq:`det-crlb`) is unused, since only a shape could use it.
- Merged populations are determined only through the tomography of their ray sums. That is the Fourier slice's limit,
  with its weak combinations (:eq:`lim-seen-weak`); the bias terms reach the map along those combinations amplified by
  up to :math:`1/\sin\theta` for the first moments and :math:`1/\sin^2\theta` for the metric's :math:`C_{\xi\xi}`
  (:eq:`rf-amplify`).

What is left out
----------------

- **The instrument's omega shift** correlated with :math:`\vec{D}` (:eq:`rf-instrument`), at second order.
- **The beam's weight within a peak, modelled.** Its first-order term is linear in :math:`\matr{Y}^{(2)}`
  (:eq:`rf-beam-first`) but is only bounded here. Deformed populations far from the axis have :math:`\kappa \gtrsim 1`
  and no moment model holds for them (:eq:`rf-beam-closure`). With soft boxes held at their noise, the limit is
  stricter: :math:`a \le W_{\text{beam}}(2/\sqrt{N})^{1/2}` (:eq:`rf-window-width`). How to refine those populations
  is not decided: populations split finer by the indexer, or the occupancy model :eq:`rf-beam-exact` itself, in which
  unmeasured cells simply drop out. An earlier version of this page had regions that follow the sinogram, bounding the
  move by the merged length and the frame's width instead of the distance from the axis; they are in the repository's
  history, not in the method.
- **Parallax at second order in** :math:`\epsilon`: :eq:`rf-parallax-exact` is exact, but its expansion is written to
  first order only.
- **Anisotropic boxes**: windows are anisotropic (:eq:`rf-window-aniso`), with the instrument's anisotropy, but the
  indexer gives only an isotropic spread per population (:doc:`populations`), so the spread's part of
  :math:`\matr{S}`, and :eq:`rf-arc-box`, use an isotropic bound until it reports an anisotropic one.
- **Absorption's variation within a spot** is bounded by :eq:`rf-weight-bound`; its exact coefficient through
  :math:`\matr{Y}^{(2)}` is not written out.
- **The omega kernel's Gaussian form** (:eq:`rf-omega-kernel`) is the instrument's, as the point spread's mixture
  is; a non-Gaussian bandwidth or convergence profile would change :eq:`rf-omega-bound`'s numbers, not its form.
- **The Si peaks' tails** within one frame of the Bragg point: a kernel-only fit raises the floor (:eq:`rf-si-tails`),
  and the tail model the fit needs is not chosen here.
- **The Si fit's three-width covariance** for a given set of reflections is :eq:`rf-si-fisher` inverted; its
  conditioning depends on the rings and :math:`\eta` spread (:eq:`rf-omega-identify`), not written out for a typical
  scan.
- **The group rule's bound** (:eq:`rf-group-psf`) is rigorous but weak; a sharper one needs where in a cell the light
  falls.
- **The precision** :math:`\epsilon` and confidence :math:`z` of :eq:`rf-smin` are the maintainer's to set.
- **The system's size** with sub-populations per bin (:eq:`rf-bin-moments`) is set by how many bins each voxel
  lights (:eq:`rf-cost` gives the cost per bin); the count needs a phantom.
- **The background's smooth model** (its form across the detector, and in omega where it must) is not chosen here;
  :eq:`rf-background` only rules out a free slope per region.
- **The beam profile and runout** enter :math:`\matr{G}`; :eq:`rf-centre` bounds how they reach the deformation,
  but their own sizes are estimates (runout about 1 µm).
- **Multi-phase overlaps**: populations of different phases sharing a region add their ray sums like any others;
  nothing more is needed, but nothing is checked.
- **The expansion's order**: the method is first order (:eq:`rf-window`). A second order would add each population's
  second moments, tie its counts to its spread through the beam (:eq:`rf-beam-gauss`), and allow narrower soft boxes.
  It is not used. The widths and the fades follow from the indexer's numbers, with nothing to set.
- **The fade's map**: the fade is defined on the detector, with its width the window's :math:`W` mapped through the
  detector's angular scale at the spot. The map's curvature adds a term of relative order :math:`W` (radians) to the
  second derivative, left out.
- **Each population's extent** :math:`a`: :eq:`rf-window`'s remainder needs it, from the indexer's error and spread,
  an input of the bound like the variance of :eq:`ref-tail`. The doubled widths test it where the window, not the
  beam, sets the remainder.
- **Shared pixels** (:eq:`rec-shared`) are not corrected for: about 1 % of the pixels, where the cut, the binning and
  the noise's correlation are those of a divided pixel. Their layout is known from the detector; the readout's rule
  for dividing a count is not.
- **The mean-omega iteration's convergence** (:eq:`rf-mean-omega`) is local, reported per run, not proved.
- **A beam that is not Gaussian** (a slit-defined flat top, or a focused beam's tails) breaks (A7): the weight and
  its derivatives are then :eq:`int-profile`'s, and its tails' are not modelled.
- **The count** (:eq:`rf-count`) is a necessary condition; the conditioning of a merged domain near it is not derived.
- **Code**: none of the refiner is in anri yet.

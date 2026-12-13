.. _theory_detector:

The detector
============

:doc:`peak_shape` gives each peak a Gaussian in :math:`(s, f, \omega)` on an ideal detector. This chapter is what lies
between that Gaussian and a pixel's value: where a photon stops in a thick sensor, how far its signal spreads, how the
detector's pixels are distorted, and the pixels themselves. In the order a photon meets them:

1. it reaches the sensor's surface at a point of the ideal detector (the Gaussian);
2. it is absorbed at some depth along its ray, so further out than where it arrived (:ref:`theory_detector_sensor`);
3. its signal is spread, by fluorescence and by the charge cloud (:ref:`theory_detector_psf`);
4. it is counted in the pixel where it ends up, a pixel whose place on the ideal detector is given by the distortion
   (:ref:`theory_detector_spatial`, :ref:`theory_detector_pixels`).

Steps 2 and 3 move the photon continuously; step 4 is the only discrete one.

.. _theory_detector_pixels:

Pixels
------

A pixel counts every photon that ends up within its area. Its value is the mass of the spot's density over the pixel's
cell, :math:`[i - \tfrac{1}{2}, i + \tfrac{1}{2})` in pixel coordinates (pixel centres at the integers), and likewise a
frame's is the mass over its omega range:

.. math::
    :label: det-pixel

    I_i = I \int_{i - 1/2}^{i + 1/2} p(x)\, dx
    = I \left[\Phi\!\left(\frac{i + \tfrac{1}{2} - \mu}{\sigma}\right) - \Phi\!\left(\frac{i - \tfrac{1}{2} - \mu}{\sigma}\right)\right]
    \ \text{(Gaussian)},
    \qquad
    \sum_{i=-n}^{n} I_i = I\left[\Phi\!\left(\frac{n + \tfrac{1}{2} - \mu}{\sigma}\right) - \Phi\!\left(\frac{-n - \tfrac{1}{2} - \mu}{\sigma}\right)\right].

**Definition:** a pixel's value. **Proof:** ``tests/theory/test_detector.py::test_box_masses_sum`` (the masses telescope,
so a row of pixels holds exactly the spot's mass over its extent, whatever the spot's width).

**Anri's rule:** a spot is integrated over each pixel's area and each frame's omega range, never sampled at their
centres. A spot narrower than a pixel sampled at pixel centres has its intensity wrong by any factor (the density at
the nearest centre times the area), and its sum over pixels is not its intensity.

**Code:** :func:`anri.maths.utils.bin_fractions` (through :func:`anri.fwd.render.render_peaks`).

What the pixels do to a spot's moments follows from writing the pixel index as :math:`\operatorname{round}(x) = x + s(x)`,
with :math:`s` the sawtooth :math:`-x` on :math:`[-\tfrac{1}{2}, \tfrac{1}{2})`, of period 1. Its Fourier series, those of
:math:`s^2`, the Gaussian's characteristic function and Stein's identity give, for :math:`x \sim N(\mu, \sigma^2)` and
:math:`\rho_k = e^{-2\pi^2 k^2 \sigma^2}`, exactly:

.. math::
    :label: det-pixel-moments

    \operatorname{E}[i] = \mu + \sum_{k \ge 1} \frac{(-1)^k}{\pi k}\, \rho_k \sin 2\pi k\mu,
    \qquad
    \operatorname{Var}[i] = \sigma^2 + \frac{1}{12}
    + \sum_{k \ge 1} (-1)^k \rho_k \cos 2\pi k\mu \left(4\sigma^2 + \frac{1}{\pi^2 k^2}\right)
    - \left(\operatorname{E}[i] - \mu\right)^2.

**Proof:** ``tests/theory/test_detector.py::test_sawtooth_series`` (the coefficients of :math:`s` and :math:`s^2`),
``tests/theory/test_detector.py::test_gaussian_fourier`` (the characteristic function, and
:math:`\operatorname{E}[(x - \mu) e^{i\omega x}] = i\omega\sigma^2 \operatorname{E}[e^{i\omega x}]`, which gives
:math:`\operatorname{Cov}(x, s(x))` term by term), ``tests/theory/test_detector.py::test_pixel_moments_code`` (the moments
of :func:`anri.maths.utils.bin_fractions`' masses against the series, summed until :math:`\rho_k < 10^{-30}`).

So a spot's pixel variance is its own plus :math:`1/12` (a uniform over one pixel), and its pixel centroid is its true
centroid, up to terms in :math:`\rho_1 = e^{-2\pi^2\sigma^2}` that oscillate with the spot's position within a pixel. The
centroid's bias has amplitude :math:`\rho_1/\pi` to leading order: 0.145 pixel at :math:`\sigma = 0.2`, 0.0539 at 0.3, and
0.00229 at 0.5 (``tests/theory/test_detector.py::test_pixel_bias_numbers``). Model and data are integrated alike, so a fit
of pixel values carries no such bias; a fit of centroids does.

How well can a spot's position be known from its pixel counts? Each count is Poisson with mean
:math:`\lambda_i = N p_i(\mu)` (:math:`N` photons, :math:`p_i` the box mass), so the Fisher information about :math:`\mu` and the
Cramér-Rao bound on any unbiased estimate are

.. math::
    :label: det-crlb

    \mathcal{I}(\mu) = N \sum_i \frac{\left(\partial p_i/\partial\mu\right)^2}{p_i},
    \qquad
    \frac{\partial p_i}{\partial\mu} = \frac{\varphi(a_i) - \varphi(b_i)}{\sigma},
    \qquad
    \sigma_\mu \ge \mathcal{I}^{-1/2},

with :math:`a_i, b_i` the cell's standardised edges. With no pixels (infinitely small ones) the information is
:math:`N/\sigma^2`.

**Proof:** ``tests/theory/test_detector.py::test_poisson_fisher`` (a Poisson count's information
:math:`\lambda'^2/\lambda`; the mass's derivative; :math:`\int \varphi'^2/\varphi = 1`).

The bound, as :math:`\sqrt{N}\,\sigma_\mu` in pixels, for a spot centred on a pixel and on the edge between two, against
:math:`\sqrt{\sigma^2 + 1/12}`:

.. list-table::
    :header-rows: 1

    * - :math:`\sigma` (pixels)
      - centred
      - on an edge
      - :math:`\sqrt{\sigma^2 + 1/12}`
    * - 0.1
      - 25.5
      - 0.125
      - 0.306
    * - 0.2
      - 0.636
      - 0.251
      - 0.351
    * - 0.3
      - 0.466
      - 0.374
      - 0.416
    * - 0.5
      - 0.579
      - 0.575
      - 0.577
    * - 1
      - 1.04
      - 1.04
      - 1.04

(``tests/theory/test_detector.py::test_crlb_numbers``, evaluated at 30 digits.) From half a pixel up, the pixels cost what
a uniform within a pixel adds, :math:`1/12`. Below about 0.3 pixel the bound depends on where the spot falls: centred
in a pixel, nearly all its light is in that pixel, which says almost nothing of where within it; on an edge, the split
between two pixels places it well. A spot much narrower than a pixel keeps its position only where it straddles pixels.
The same holds in omega, in units of the frame width: a peak much narrower than a frame is placed within its frame only
by its neighbouring frames: an ID11 peak whose core is narrower than one frame says little about its own omega width.

.. _theory_detector_psf:

Point spread
------------

The point spread is a continuous kernel: a photon absorbed at :math:`x` is counted as if it had arrived at
:math:`x + \epsilon`, with :math:`\epsilon` from the kernel. A Gaussian spot convolved with a Gaussian kernel is Gaussian with
the variances added:

.. math::
    :label: det-psf

    \int \frac{1}{\sigma_1}\varphi\!\left(\frac{x - y}{\sigma_1}\right) \frac{1}{\sigma_2}\varphi\!\left(\frac{y}{\sigma_2}\right) dy
    = \frac{1}{\sigma}\varphi\!\left(\frac{x}{\sigma}\right),
    \qquad \sigma^2 = \sigma_1^2 + \sigma_2^2.

**Proof:** ``tests/theory/test_detector.py::test_gaussian_convolution``,
``tests/theory/test_detector.py::test_psf_code`` (the renderer adds :math:`\sigma_{\text{psf}}^2` to the slow and fast
variances, and nothing else).

**Anri's rule:** kernels act on the continuous spot, before the pixels integrate it, and the pixels integrate it once.
Integrating first and then convolving the pixel values with a pixel-integrated kernel counts the pixel's :math:`1/12`
twice:

.. math::
    :label: det-box-once

    \operatorname{Var} = \sigma^2 + \sigma_k^2 + \tfrac{1}{12} \ \text{(kernel, then pixels)},
    \qquad
    (\sigma^2 + \tfrac{1}{12}) + (\sigma_k^2 + \tfrac{1}{12}) \ \text{(pixels, then a pixel-integrated kernel)}.

**Proof:** ``tests/theory/test_detector.py::test_box_once``.

The renderer follows the rule: the point spread is added to the Gaussian's covariance (:eq:`ps-total`), and the sensor's
kernel is a mixture of Gaussians, each integrated over the pixels once (:eq:`det-sensor-mix`).

**Code:** :func:`anri.fwd.render.render_peaks`.

A photon-counting CdTe detector's point spread is not one Gaussian: a sharp core, and a wing from fluorescence (a Cd or
Te K photon that escapes and is absorbed a pixel or two away, and counted there when the lower threshold is below it).
The renderer takes a mixture, rendering is linear in intensity, so each component is rendered with its share:

.. math::
    :label: det-psf-mix

    I_{\text{pixel}} = \sum_k f_k\, I_{\text{pixel}}(\sigma_k), \qquad \sum_k f_k = 1.

**Definition:** the point spread as a mixture of Gaussians, by linearity of the convolution.

**Measured:** a core of ~0.2-0.3 pixel and a wing of ~1.1-1.5 pixel holding ~28% of the counts at 43.6 keV, ~8% at
72 keV, with ``python -m anri.calib detector`` (AGENTS.md). Both were fitted with every spot's tangential width free
and the rate-widened spots included, so the core is too wide (:ref:`theory_detector_silicon`): tangential widths of
weak spots at 72 keV allow ~0.1 pixel. The 72 keV wing cannot be fluorescence (:eq:`det-threshold`). Measure it per
energy and threshold: a wrong one is absorbed by whatever else is fitted.

**Code:** :func:`anri.fwd.render.render_row` (geom "psf_mix").

**Anri's choice:** the charge cloud of a photon counted with its threshold at half its energy goes, whole, to the pixel
holding most of its charge, nearly the pixel holding its centre: a box integration of where it stopped, not a blur. The
core :math:`\sigma` stands for what is measured (convergence, residual charge sharing), not for the cloud's size.

A detector's core need not be round: a CCD's pixels are not built the same along its two pixel axes (one is the
parallel transfer, the other the serial register), and a spread along one need not match the other. The core is
then a Gaussian of sds :math:`\sigma_s` and :math:`\sigma_f` along the slow and fast pixel axes. Every component of
the mixture holds the core convolved with something round of variance :math:`s_k^2` (the halo's Gaussians, a taper's,
or nothing), so its round sd is :math:`\sigma_k^2 = \sigma_f^2 + s_k^2`, and by :eq:`det-psf` along each axis its
covariance is

.. math::
    :label: det-psf-slow

    \Sigma_k = \operatorname{diag}(\sigma_s^2, \sigma_f^2) + s_k^2 I
    = \sigma_k^2 I + \operatorname{diag}(\sigma_s^2 - \sigma_f^2,\ 0).

**Definition:** the core, a Gaussian along the pixel axes. **Proof:** ``tests/theory/test_detector.py::test_psf_slow``
(the covariances of the convolution, from :eq:`det-psf` along each axis),
``tests/theory/test_detector.py::test_psf_slow_code`` (the renderer adds :math:`\sigma_s^2 - \sigma_f^2` to the slow
variance and nothing else). It is positive definite for any :math:`\sigma_s, \sigma_f > 0`, since
:math:`\sigma_k \ge \sigma_f`.

So the mixture of round components is rendered as before with the fast width as its core, and each component's slow
variance gains :math:`\sigma_s^2 - \sigma_f^2`: one more number, and no more rendering. Without :math:`\sigma_s` the
core is round (:math:`\sigma_s = \sigma_f`).

Assumptions: the core's axes are the pixel axes; it is the same at every signal below
saturation (refuted if the spots' slow excess grows with their brightest pixel); and it is the same across the field.

**Measured:** ID11's Frelon (camera 36) at 54 keV, MA-6512's Si cube: spots are wider along the slow axis than the
round model by :math:`0.039 \pm 0.006` px² in variance (within 3 px of each centroid, frame-summed; 400 spots), the
same at every :math:`\eta`, from 2,000 to 60,000 ADU in the brightest pixel, and with no skew (not a one-sided bleed).
The slow axis is this CCD's parallel transfer: each stored row carries its own offset in every frame (neighbours along
a row correlate by ~0.12 out to 200 px, along a column by ~0.01), so the serial register runs along the fast axis.
It is read through four outputs (its offsets step at row and column 1024): if, as in a quadrant readout, the top and
bottom halves transfer towards opposite edges, charge left behind in the parallel transfer would skew the spots in opposite directions in the two halves; the excess is there in both (:math:`0.054 \pm 0.011`
and :math:`0.032 \pm 0.011` px²), and its skew has the same sign in both, near zero. So it is not a transfer trail,
and not the residual charge in the serial register reported for the Frelon (Coan et al., 2006), which would act along
the fast axis. Its cause is not known.
The beam cannot make it (the same beam as the Eiger's, unfocused at this station). The crystal can: its vertical
variance adds to every spot's vertical variance exactly as this excess does (:eq:`det-box-determines`), and
0.039 px² is a crystal 5 % taller than it is wide (105 µm high, 100 µm across), which nobody has measured. So the Si
spots cannot tell the two apart, and the excess fitted to them is conditional on the crystal's shape. The 2024 grid
image (no synchrotron beam, no crystal), through holes that the spline makes a regular lattice to 0.3 px, is wider
along the slow axis too: :math:`0.13 \pm 0.015` px² within 12 px of the central holes, so the detector has a slow-axis
excess of its own, not of the same size. ``frelon3/box_beam/detector_trial/field_check`` (``vert_*.py``, ``linenoise.py``, ``halves.py``,
``taper/grid_aniso.py``) in the calibration tree.

**Code:** ``anri.fwd.render._peak_shape`` (geom "sig_psf_slow2", :math:`\sigma_s^2 - \sigma_f^2`),
:func:`anri.calib.detector.fit_spots` (``slow``).

Which fluorescence makes the wing follows from the lower threshold :math:`E_t`. A photon of energy :math:`E` absorbed
by a K shell may emit a K photon of energy :math:`E_K` that leaves its pixel and is absorbed in another: its own pixel
then collects :math:`E - E_K` and the other :math:`E_K`, and each counts it if its share reaches the threshold
(:math:`[\cdot]` is 1 if true, 0 if not):

.. math::
    :label: det-threshold

    c_{\text{own}} = [E - E_K \ge E_t], \quad c_{\text{other}} = [E_K \ge E_t];
    \qquad
    E_t = \tfrac{E}{2}:\ c_{\text{own}} + c_{\text{other}} = 1 \ \ (E_K \ne \tfrac{E}{2}),
    \quad c_{\text{other}} = [E \le 2E_K].

**Proof:** ``tests/theory/test_detector.py::test_threshold_counts_once`` (with :math:`E_t = E/2` the two shares sit on
opposite sides of the threshold: :math:`(E - E_K) - E/2 = -(E_K - E/2)`).

So a threshold at half the photon energy counts every photon once, never twice and never lost: in its own pixel if
the escaped line is below :math:`E/2`, in the other pixel if above. A lower threshold counts both shares when
:math:`E_t \le \min(E_K, E - E_K)`, a higher one neither when :math:`E_t > \max(E_K, E - E_K)`. The wing therefore holds
only the lines above :math:`E/2`:

.. list-table::
    :header-rows: 1

    * - line (keV)
      - 43.5 keV, :math:`E_t` 21.75
      - 54.25 keV, :math:`E_t` 27.1
      - 72 keV, :math:`E_t` 36
    * - Cd Kα 23.17
      - other pixel
      - own pixel
      - own pixel
    * - Cd Kβ 26.09
      - other pixel
      - own pixel
      - own pixel
    * - Te Kα 27.47
      - other pixel
      - other pixel
      - own pixel
    * - Te Kβ 31.00
      - other pixel
      - other pixel
      - own pixel

**Cited:** the line energies from xraylib (``xraylib.LineEnergy``, KL3 and KM3 lines). The table is
``tests/theory/test_detector.py::test_fluorescence_table``.

Above 62 keV (:math:`2 \times 31.00`) no fluorescence leaves its pixel counted, so the point spread has no fluorescence
wing; at 54 keV only Te's; at 43.5 keV all four lines'. The wing's weight (how many photons fluoresce and escape)
depends on the energy through where they are absorbed, and is measured, not derived.

The detector stage measures it on a silicon rotation (:ref:`theory_detector_stage`).

.. _theory_detector_halo:

A phosphor's K-fluorescence halo
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An integrating detector behind a phosphor (the Frelon's P43, :math:`\mathrm{Gd_2O_2S{:}Tb}`) has a wing for the same
reason, but no threshold: above the Gd K edge (50.24 keV) most photons absorbed in the screen are absorbed by a Gd K
shell, and 93 % of those vacancies emit a K photon (42-50 keV). Its absorption length in the screen (300-460 µm) is
several times the screen's thickness, so it travels up to many pixels before it is absorbed, or escapes. Wherever it
is absorbed the screen makes light in proportion to its energy. The halo is the distribution of that light around
where the incident photon stopped. Its shape follows from the screen's thickness :math:`T`, the incident photon's
absorption length :math:`1/\mu`, and each line's energy :math:`E_l`, yield :math:`y_l` (photons per K vacancy) and
absorption length :math:`1/\mu_l`. Those are the detector's, supplied with it (the sensor's ``fluorescence_*`` keys);
only the halo's share of the light :math:`f` is fitted.

An incident photon at normal incidence stops at depth :math:`z` with density
:math:`p(z) = \mu e^{-\mu z} / (1 - e^{-\mu T})` on :math:`[0, T]`. A K photon emitted there isotropically is absorbed at
depth :math:`z'` and lateral distance :math:`r` with density :math:`\mu_l e^{-\mu_l R} / (4\pi R^2)` per unit volume,
:math:`R^2 = r^2 + (z' - z)^2`. Integrated over the screen's depth, with :math:`z' - z = r \tan\phi`, its light per
unit area at :math:`r` is

.. math::
    :label: det-halo

    k_l(r \mid z) = \int_0^T \frac{\mu_l e^{-\mu_l R}}{4\pi R^2}\, dz'
    = \frac{\mu_l}{4\pi r} \int_{\phi_1}^{\phi_2} e^{-\mu_l r / \cos\phi}\, d\phi,
    \qquad \phi_1 = -\arctan\frac{z}{r},\ \ \phi_2 = \arctan\frac{T - z}{r},

    \int_0^\infty 2\pi r\, k_l(r \mid z)\, dr = 1 - \tfrac{1}{2} E_2(\mu_l z) - \tfrac{1}{2} E_2(\mu_l (T - z)),
    \qquad
    h(r) = \frac{\sum_l w_l \int_0^T p(z)\, k_l(r \mid z)\, dz}
                {\sum_l w_l \int_0^T p(z) \left(1 - \tfrac{1}{2} E_2(\mu_l z) - \tfrac{1}{2} E_2(\mu_l (T - z))\right) dz},
    \qquad w_l = y_l E_l \ \text{(integrating)}, \quad w_l = y_l\,[E_l \ge E_t] \ \text{(counting)},

with :math:`E_2(x) = \int_1^\infty e^{-xt} t^{-2}\, dt`. The second line is the share of a line's photons absorbed in the
screen: half go down, half up, and :math:`\tfrac{1}{2}(1 - E_2(\mu_l d))` of a hemisphere is absorbed within a depth
:math:`d`. The halo :math:`h` integrates to one over the plane.

**Proof:** ``tests/theory/test_detector.py::test_halo_substitution`` (the change of variable),
``tests/theory/test_detector.py::test_halo_escape`` (the absorbed share, through :math:`E_2`),
``tests/theory/test_detector.py::test_line_weights_code`` (the weights, exactly),
``tests/theory/test_detector.py::test_halo_code`` (:func:`anri.fwd.response.halo_kernel` against the double integral
in 30 digits).

**Code:** :func:`anri.fwd.response.halo_kernel`, :func:`anri.fwd.response.line_weights`.

The point spread is the core, with the halo's light
around it, each blurred by the core (the light's spread in the screen and the taper's):

.. math::
    :label: det-halo-psf

    \text{psf} = (1 - f)\, G_{\sigma_c} + f\, G_{\sigma_c} \ast h
    \approx (1 - f)\, G_{\sigma_c} + f \sum_m a_m\, G_{\sqrt{\sigma_c^2 + s_m^2}},
    \qquad \sum_m a_m = 1,\ a_m \ge 0,

with :math:`h \approx \sum_m a_m G_{s_m}` on fixed sds :math:`s_m` (0.05 to 12.8 pixels, doubling), so the renderer draws
it as a mixture (:eq:`det-psf-mix`, :eq:`det-psf`).

**Definition:** for the mixture: the halo convolved with the core (:eq:`det-psf`), and :math:`h` fitted.

**Proof:** ``tests/theory/test_detector.py::test_psf_mixture_code`` (the variances added, the shares).

**Code:** :func:`anri.fwd.response.halo_mixture`, :func:`anri.fwd.response.psf_mixture`.

**Measured:** Gauss-Legendre quadrature with 48 nodes in :math:`z` and :math:`\phi` is within :math:`4 \times 10^{-8}`
(relative) of the double integral at 0.01 to 20 pixels for the Frelon's screen (73 µm at 6.6 g/cm³, 54 keV). The
mixture's encircled energy is within 0.01 of the halo's at every radius from 0.005 to 100 pixels
(:func:`anri.fwd.response.halo_mixture` returns the difference; the stages log it). Its sds are fixed, its
shares non-negative: a fit by non-negative least squares, not an identity.

Assumptions, each a bound on what it leaves out:

- **Normal incidence.** A photon at :math:`2\theta` from the normal goes :math:`1/\cos 2\theta` further for the same depth:
  within 3.5 % in :math:`\mu` up to 15°. The halo around the stopping point is unchanged; where it stops along the
  ray is the sensor's parallax (:ref:`theory_detector_sensor`).
- **An integrating detector records the energy absorbed**, wherever in the sensor, so :math:`w_l = y_l E_l`; a photon
  counter counts a K photon where it is absorbed if it reaches the threshold (:eq:`det-threshold`), so
  :math:`w_l = y_l [E_l \ge E_t]`. Weights common to every line (the share of photons absorbed by a K shell, the K
  edge's jump, and for a counter the primary pixel's own count, :math:`[E - E_l \ge E_t]`) go into :math:`f`.
- **One core at both sites.** A K photon absorbed deeper makes light that spreads differently on its way to the taper:
  the halo's light is blurred by the core of the incident light.
- **Only K lines leave.** L lines (6-8 keV) stop within a few µm, inside the core; Compton scattering and the
  photoelectron's range (a few µm at 4 keV) too.
- **One kernel for every sensor.** The same physics makes the Frelon's Gd halo and the Eiger's Cd and Te halo
  (:eq:`det-threshold`'s wing); the sensor's lines are the detector's parameters (``fluorescence_*``), its threshold
  decides which count.

Predicted for the Frelon at 54 keV, by Monte Carlo over the same model: 0.29 of the light in the halo, its encircled
energy reaching a half at 1.2 pixels and 90 % at 6.5 pixels. The fitted :math:`f` measures it.

.. _theory_detector_sensor:

A thick sensor
--------------

A photon reaching the sensor at an angle :math:`\phi` to its normal travels a path :math:`\ell` before it is absorbed,
:math:`\ell \sim` Exp(:math:`\mu`), or passes through, uncounted, beyond :math:`T/\cos\phi` (:math:`T` the thickness). It is counted
where it stops, :math:`\ell\sin\phi` further along the in-plane direction of its ray. In pixels, with :math:`\hat{k}` the ray
from the sample (the lab origin) to the spot, :math:`\hat{n}` the sensor's normal, and :math:`\matr{A} = [\vec{s}, \vec{f}]` the
pixel steps:

.. math::
    :label: det-sensor

    x = L\,\ell \ \text{along } \hat{u}, \quad \ell \sim \mu e^{-\mu\ell} \text{ on } [0, T/\cos\phi],
    \qquad
    L\hat{u} = (\matr{A}^T\matr{A})^{-1}\matr{A}^T\left(\hat{k} - (\hat{n}\cdot\hat{k})\hat{n}\right),
    \quad \cos\phi = |\hat{n}\cdot\hat{k}|,

so the displacement in pixels is a truncated exponential of scale :math:`L/\mu` and cut :math:`LT/\cos\phi`, along
:math:`\hat{u}`.

**Definition:** Beer-Lambert absorption along the ray, counted where it stops. **Proof:**
``tests/theory/test_detector.py::test_in_plane_solve`` (the written-out 2 × 2 solve recovers an in-plane vector's
pixel coordinates exactly), ``tests/theory/test_detector.py::test_sensor_kernel_code`` (direction, scale, cut and
slices against :eq:`det-sensor` and :eq:`det-slices`).

**Code:** :func:`anri.fwd.render.render_row` (geom "sensor"), through ``_sensor_kernel``.

The exponential is not Gaussian, so the renderer cuts it into :math:`n` slices of equal probability (:math:`n = 4`) and
puts a Gaussian of each slice's mean and variance in its place. With :math:`P = 1 - e^{-R/b}` (scale :math:`b`, cut :math:`R`),

.. math::
    :label: det-slices

    e_k = -b\log\!\left(1 - \frac{k}{n}P\right),
    \quad
    m_k = b + \frac{e_k e^{-e_k/b} - e_{k+1} e^{-e_{k+1}/b}}{Z_k},
    \quad
    \overline{x^2}_k = \frac{\left[e^{-x/b}(x^2 + 2xb + 2b^2)\right]_{e_{k+1}}^{e_k}}{Z_k},
    \quad
    Z_k = e^{-e_k/b} - e^{-e_{k+1}/b} = \frac{P}{n},

with :math:`e_n = R`. Each slice holds :math:`1/n` of the truncated distribution, so the mixture of the slices' Gaussians,
each of weight :math:`1/n`, has exactly the truncated exponential's mean and variance (the law of total variance), and
tends to its shape as :math:`n` grows.

**Proof:** ``tests/theory/test_detector.py::test_exponential_slices`` (the quantiles, each slice's mass, mean and second
moment, and the mixture's mean), ``tests/theory/test_detector.py::test_exponential_slices_code``.

**Code:** :func:`anri.maths.utils.exponential_slices`.

The spot is then rendered as the mixture, each slice's Gaussian shifted along :math:`\hat{u}` by its mean :math:`r_k`
(the slices' mean removed) and widened along it by its variance :math:`v_k`:

.. math::
    :label: det-sensor-mix

    \frac{1}{n}\sum_k N\!\left(\vec{\mu} + r_k\hat{u},\ \matr{\Sigma} + v_k\hat{u}\hat{u}^T\right),
    \qquad
    \frac{1}{n}\sum_k (v_k + r_k^2) = \operatorname{Var}(x),

all over one window, placed for the whole kernel's covariance :math:`\matr{\Sigma} + \operatorname{Var}(x)\,\hat{u}\hat{u}^T`.

**Definition:** the renderer's sensor kernel (omega is not changed). The window's variance is the mixture's, by the
law of total variance (:eq:`det-slices`).

**Code:** :func:`anri.fwd.render.render_peaks`.

**Anri's choice:** the kernel's mean shift is left out: a geometry calibrated on spots or rings measured with the same
sensor holds it. It is not exactly a moved detector. Untruncated, a photon at angle :math:`\phi` is shifted by
:math:`\sin\phi/\mu` on average, while a detector normal to the beam moved back by :math:`\Delta` shifts it by
:math:`\Delta\tan\phi`; the best :math:`\Delta = 1/\mu` leaves

.. math::
    :label: det-sensor-shift

    \frac{\sin\phi - \tan\phi}{\mu} = -\frac{\phi^3}{2\mu} + O(\phi^5),

a radial distortion of third order in :math:`2\theta` (:math:`\phi = 2\theta`): -0.297 µm at :math:`2\theta = 10°` for
:math:`1/\mu = 111` µm (CdTe at 43.6 keV), a few thousandths of a 75 µm pixel. A calibration that fits a radial
distortion absorbs it too.

**Proof:** ``tests/theory/test_detector.py::test_sensor_mean_shift`` (the series; the exponential's mean :math:`1/\mu`;
the number).

.. _theory_detector_blur:

A phosphor's light spread with depth
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A phosphor screen makes light where the photon stops, and the light spreads sideways on its way out to the optics
behind the screen (the Frelon's fibre-optic taper): light made far from that face spreads more than light made close
to it. The incident face is :math:`z = 0`, the output face :math:`z = T`. **Anri's choice** (no measurement of the
screen's own spread was at hand): the light made at depth :math:`z` spreads as a Gaussian of sd :math:`\beta (T - z)/T`
in pixels, :math:`\beta` the spread of light made at the incident face. Within each slice of the sensor's kernel
(:eq:`det-slices`) the spread's variance is replaced by its mean over the slice. With the slice's path :math:`\ell`
having mean :math:`m_k` and variance :math:`v_k` (in µm, scale :math:`1/\mu`, cut :math:`T/\cos\phi`), and depth
:math:`z = \ell\cos\phi`:

.. math::
    :label: det-blur

    w_k = \frac{\beta^2}{T^2}\,\mathrm{E}\!\left[(T - z)^2 \mid k\right]
        = \frac{\beta^2}{T^2}\left[(T - m_k\cos\phi)^2 + v_k\cos^2\phi\right],
    \qquad
    \frac{1}{n}\sum_k N\!\left(\vec{\mu} + r_k\hat{u},\ \matr{\Sigma} + v_k L^2\hat{u}\hat{u}^T + w_k \matr{I}\right),

where :math:`L` is pixels per µm of path (:eq:`det-sensor`, :math:`r_k = L m_k` less the mean) and :math:`\matr{I}`
is the identity on the ideal detector's pixels (raw pixels: :math:`\matr{A}^{-1}\matr{A}^{-T}`, :eq:`det-spatial`).
The window is placed for the mixture's covariance, :math:`\matr{\Sigma} + \operatorname{Var}(x)\,\hat{u}\hat{u}^T +
\bar{w}\matr{I}`. The core :math:`\sigma_c` of the point spread is then what does not depend on depth: the optics, the
CCD, and the incident beam's own convergence.

**Proof:** ``tests/theory/test_detector.py::test_blur_moments`` (the second moment of :math:`T - \ell\cos\phi`),
``tests/theory/test_detector.py::test_blur_code`` (:func:`anri.fwd.render._sensor_kernel` against the truncated
exponential's slices integrated in 30 digits).

**Code:** ``anri.fwd.render._sensor_kernel`` (geom "sensor_blur"), :func:`anri.fwd.render.render_peaks`.

Assumptions: the spread is linear in the distance to the output face (a cone of light; diffusion in a powder screen
gives a shape of its own, not a Gaussian, at each depth); it is Gaussian within a slice, so with :math:`n = 4` slices
the kernel's cusp is drawn by 4 Gaussians; and a K photon's light (:eq:`det-halo-psf`) spreads as that of the photon
that made it. The fitted :math:`\beta` measures the screen together with these choices.

.. _theory_detector_taper:

A fibre-optic taper's spread across the field
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Behind the screen, a fibre-optic taper carries the light to a smaller CCD (the Frelon's). Its point spread is not
the same everywhere: on a grid image of Frelon36 the holes keep their size from the middle to the corners, as the
spatial distortion says (its local scale changes by 1.5 %), while the light beyond each hole's edge doubles to
triples, and the edges soften. Towards the edge of the field the fibres at the taper's large face tilt away from its
axis, and the flat field falls with the same radial shape; how the tilt spreads the light is not derived here. On
the axis too, a sixth of the light lands 4-16 pixels away: an optical wing the screen's core, its spread by depth
(:eq:`det-blur`) and its K-fluorescence halo (:eq:`det-halo`) cannot draw, so a fit without it stretches the halo's
share to stand in for it. So the optics behind the screen are measured, as a kernel :math:`K_\rho` applied to the
light leaving it, spreading a share :math:`\tau_j` by Gaussians of fixed sds :math:`w_j`: :math:`\alpha_j` on the
taper's axis :math:`\vec{x}_t`, growing with distance from it:

.. math::
    :label: det-taper

    \text{psf}(\vec{x}) = P \ast K_\rho,
    \qquad
    K_\rho = \Bigl(1 - \sum_j \tau_j(\rho)\Bigr)\delta + \sum_j \tau_j(\rho)\, G_{w_j},
    \qquad
    \tau_j(\rho) = \alpha_j + \beta_j \rho^2 + \gamma_j \rho^4,
    \quad
    \rho = \frac{|\vec{x} - \vec{x}_t|}{r_t},

    P = \sum_i a_i G_{s_i}
    \ \Rightarrow\
    \text{psf}(\vec{x}) = \sum_i \Bigl(1 - \sum_j \tau_j\Bigr) a_i\, G_{s_i}
    + \sum_{i,j} \tau_j a_i\, G_{\sqrt{s_i^2 + w_j^2}},

with :math:`\vec{x}` and :math:`\vec{x}_t` in raw pixels, :math:`r_t` a length that scales :math:`\rho`, and
:math:`P` the screen's point spread (:eq:`det-psf-mix`, :eq:`det-halo-psf`, :eq:`det-blur`), fitted at each energy.
The shares stay a mixture: they sum to one, and are non-negative while :math:`\alpha_j, \beta_j, \gamma_j \ge 0` and
:math:`\sum_j \tau_j \le 1` (refused otherwise). Each spot is drawn with its own shares on the same sds, so the
renderer draws :math:`P`'s components and their widened copies once for every spot.

**Definition:** :math:`K_\rho`, the taper's measured kernel. **Proof:** ``tests/theory/test_detector.py::test_taper_mixture``
(two Gaussians convolved add their variances; the shares sum to one), ``tests/theory/test_detector.py::test_taper_code``
(the shares and sds against the expression).

**Code:** :func:`anri.fwd.response.taper_shares`, :func:`anri.fwd.response.taper_mixture`,
:func:`anri.calib.detector.fit_spots` (``taper``).

Assumptions, each with what would show it wrong:

- **Position, not angle.** :math:`K_\rho` depends on where light leaves the screen, not on the X-rays' direction: the
  grid was lit by a laboratory tube 2.25 m away, at most 1.5° from the normal, while diffraction spots arrive at up
  to :math:`2\theta \approx 18°`. The angle's own effect is the sensor's parallax (:ref:`theory_detector_sensor`).
- **One kernel at every energy.** It acts on light, after the screen: measured below the Gd K edge (a 40 kV tube),
  applied above it. The screen's own response, which depends on the energy, is in :math:`P`, fitted. Which of the
  grid's components are the screen's and which the optics' the grid cannot say: those of 1 and 2 pixels on the axis
  are left to :math:`P`'s fitted core and blur (light made deeper spreads less, so they change with the energy),
  those of 4 pixels and more are :math:`\alpha`. A detector fit whose misfit still grows with distance from the axis,
  or whose halo's share departs from its prediction, would refute this.
- **The axis's wing and the field's spread add.** The grid measures :math:`\tau_j(\rho) - \alpha_j` against the
  axis's response, so the exact kernel is the axis's convolved with the field's; adding them draws a share of at most
  :math:`\sum_j \alpha_j \sum_k (\tau_k - \alpha_k)` (0.16 × 0.18 = 0.03 at :math:`\rho` = 1.3) at sd :math:`w_j`
  or :math:`w_k` instead of :math:`\sqrt{w_j^2 + w_k^2}`.
- **Isotropic.** The taper's components are round. The core is not: it is wider along the slow pixel axis
  (:eq:`det-psf-slow`), and each component gains that core's slow excess.
- **A spot's shares at its predicted pixel.** :math:`\tau` changes by at most ~0.01 across a 15-pixel window at the
  field's edge.

**Measured:** on Frelon36's grid image (2024-11-22: holes ~8.8 pixels across every ~100 pixels, 30 s from the
tube; ID11's detector files). Each hole was fitted as a disk convolved with :math:`P` and then with :math:`K`'s
components, plus a flat background: its radius and centre by least squares, the shares by non-negative least
squares. :math:`P` was the median response of the 41 holes within 400 pixels of the middle: a core of 0.45 pixel and
Gaussians of 1, 2, 4, 8 and 16 pixels convolved with it, holding 0.234, 0.402, 0.208, 0.079, 0.068 and 0.010: the last
three are :math:`\alpha`. The 304 holes whose windows lie in the lit field were then
refitted, with :math:`K`'s components of :math:`w_j` = 1, 4, 8 and 16 pixels (a 2-pixel component took no share). The
fits with :math:`K` are within 2 % in residual of fits free at each hole. :math:`\tau_j(\rho)` were fitted by
non-negative least squares, with :math:`r_t` = 1000 pixels and the axis found by a search over a grid (row 1000,
column 1030; the array's middle fits as well):

.. list-table::
    :header-rows: 1

    * - :math:`w_j` (pixels)
      - :math:`\alpha_j`
      - :math:`\beta_j`
      - :math:`\gamma_j`
      - :math:`\tau_j - \alpha_j` at :math:`\rho` = 0.5, 1.0, 1.3
    * - 1
      - 0
      - 0.1701
      - 0.0215
      - 0.044, 0.192, 0.349
    * - 4
      - 0.0790
      - 0
      - 0.0093
      - 0.001, 0.009, 0.027
    * - 8
      - 0.0676
      - 0.0139
      - 0.0291
      - 0.005, 0.043, 0.107
    * - 16
      - 0.0102
      - 0
      - 0.0170
      - 0.001, 0.017, 0.049

The summed :math:`\tau - \alpha` against the holes' (medians, in bins of 200 pixels from the axis): 0.003 (0.000 measured) within 200
pixels, 0.056 (0.047) at 400-600, 0.201 (0.199) at 800-1000, 0.313 (0.314) at 1000-1200, 0.483 (0.485) at 1200-1400.

.. _theory_detector_spatial:

Spatial distortion
------------------

A measured detector's pixels are not on the ideal grid. A distortion map (dx, dy) [n_slow, n_fast], sampled at the raw
pixels' centres, says where each raw pixel :math:`\vec{x}` (row, column) is on the ideal detector:
:math:`\vec{c}(\vec{x}) = \vec{x} + \vec{d}(\vec{x})`, with :math:`\vec{d}` interpolated bilinearly between centres.

**Anri's rule:** a raw pixel's value is the spot's mass over the image of its cell on the ideal detector (its corners
mapped through :math:`\vec{c}`), equivalently the spot's density pulled back to raw coordinates, times
:math:`|\det \partial\vec{c}/\partial\vec{x}|`, integrated over the raw cell. Never the density at its mapped centre, and
never pixel values resampled from one grid to the other.

Where :math:`\vec{c}` is affine over a spot, with Jacobian :math:`\matr{A}`, a Gaussian :math:`N(\vec{\mu}_c, \matr{S})` on the
ideal detector is, on the raw pixels,

.. math::
    :label: det-spatial

    N\!\left(\vec{x}_0,\ \matr{A}^{-1}\matr{S}\matr{A}^{-T}\right), \quad \vec{c}(\vec{x}_0) = \vec{\mu}_c,
    \qquad
    \operatorname{Cov}(\vec{x}, \omega) = \matr{A}^{-1}\operatorname{Cov}(\vec{c}, \omega),
    \qquad
    \vec{x}_{j+1} = \vec{x}_j - \matr{A}(\vec{x}_j)^{-1}\left(\vec{c}(\vec{x}_j) - \vec{\mu}_c\right),

with the same mass (the density transforms with :math:`|\det\matr{A}|`), so a raw pixel covering more of the ideal detector
gets more light. :math:`\vec{x}_0` is found by Newton's method, exact in one step where :math:`\vec{c}` is affine.

**Proof:** ``tests/theory/test_detector.py::test_pullback`` (the quadratic form and the determinant),
``tests/theory/test_detector.py::test_newton_affine``, ``tests/theory/test_detector.py::test_map_shape_code``,
``tests/theory/test_detector.py::test_undistort_code`` (an affine map, and a bilinear map with a cross term, against the
exact root and Jacobian).

**Code:** :func:`anri.fwd.render.render_row` (geom "spatial"), through ``_undistort`` and ``_map_shape``.

The sensor kernel's direction maps the same way, :math:`\hat{u} \to \matr{A}^{-1}\hat{u}` (no longer of unit length;
:math:`r_k\hat{u}` and :math:`v_k\hat{u}\hat{u}^T` stay right).

The renderer follows the rule to first order in the map's variation across a spot: it takes :math:`\matr{A}` at
:math:`\vec{x}_0` and integrates the pulled-back Gaussian over raw cells. Where the map curves, the true cell edges move
from the affine ones by at most :math:`\tfrac{1}{2}K r^2` pixels at distance :math:`r` from :math:`\vec{x}_0`, with :math:`K` the
largest second derivative of :math:`\vec{c}`. A bilinear interpolation is not affine within a cell (it has a cross term,
so its Jacobian varies there and jumps between cells); Newton's method still converges, quadratically
(``test_undistort_code``).

.. _theory_detector_splat:

Splatting a grain's voxels
--------------------------

For a grain map, ``splat`` renders a spot (a grain's reflection) as one kernel, a single peak's window cells for a point
at an integer pixel, convolved with each voxel's weight shared between the four pixels around the voxel's own centroid.
Along each axis, a voxel at fractional offset :math:`d` gives :math:`1 - d` to one pixel and :math:`d` to the next:

.. math::
    :label: det-splat

    \operatorname{E} = d, \qquad \operatorname{Var} = d(1 - d) \le \tfrac{1}{4}.

**Proof:** ``tests/theory/test_detector.py::test_splat_bilinear``.

**Code:** :func:`anri.fwd.render.render_row` (``splat``).

**Where the code falls short:** this breaks the rule of :eq:`det-pixel`. The kernel is integrated over the pixels once,
for a point at an integer pixel; sharing it between two integer positions is not the pixel integration of the spot at
:math:`d`. Each voxel's intensity and centroid are kept, but its variance grows by :math:`d(1 - d)` per axis, up to
:math:`1/4` pixel², by an amount that depends on where the voxel falls within a pixel. That is small against a spot of
a few pixels, and of the size of the effects above for a spot narrower than a pixel. Splatting also takes the beam's
weight per frame at the frame's mean omega, without :eq:`int-fold`.

**Measured:** against the per-voxel render (``tests/unit/fwd/test_render.py::TestGrainMap::test_splat``: three grains
of 2 µm cubes in a box beam, 1 µm pixels 1 mm away, a point spread of 1 pixel, 0.1° frames): pixels within 2.4% of
the brightest (below 2.5%). With windows of 6.5 sd, each frame's light within :math:`8 \times 10^{-5}` of the
brightest frame's where the spots are on the detector, and :math:`5.5 \times 10^{-4}` where a spot's core falls just
off its edge (the wider spot puts more of its light back onto the edge rows: 3% of that frame's light), the totals
within :math:`1.3 \times 10^{-5}`; with windows of 3.5 sd, which truncate the spots differently, :math:`6.7 \times
10^{-4}` and :math:`7.0 \times 10^{-4}` (both below :math:`8 \times 10^{-4}`).

What an exact splat needs. Rendering the kernel with :math:`\matr{\Sigma}` and sharing a voxel's weight between grid
points is the pixel integration, once, of the continuous mixture :math:`\sum_j s_j N(x - j, \matr{\Sigma})`: the rule of
:eq:`det-box-once` is kept when that mixture has the voxel's spot's mean and variance. Bilinear sharing's variance
:math:`d(1 - d)` changes with :math:`d`, so no shared kernel can make up for it. Quadratic B-spline weights on a grid of
step :math:`1/n` pixel, :math:`w_{\mp} = \tfrac{1}{2}(\tfrac{1}{2} \mp e)^2`, :math:`w_0 = \tfrac{3}{4} - e^2` (:math:`e` the
offset from the nearest grid point, in grid steps), have the offset as mean and a variance that does not depend on
it:

.. math::
    :label: det-splat-exact

    \sum_k w_k\, k = e, \qquad \sum_k w_k\, k^2 - e^2 = \tfrac{1}{4}\ \text{grid step}^2 = \frac{1}{4n^2}\ \text{pixel}^2,

so a kernel rendered with :math:`\tfrac{1}{4n^2}` taken off each detector conditional variance (slow given the frame,
fast given the row and frame, :eq:`ps-condition`, :eq:`ps-condition-f`) gives every voxel its spot's first two
moments exactly, for any subpixel position. It needs those conditional variances above :math:`\tfrac{1}{4n^2}`: a
point spread of 0.25 pixel needs :math:`n = 2`, of 0.2 pixel :math:`n = 3`, and each phase of the finer grid is its own
kernel and convolution, :math:`n^2` of each per spot. The beam's fold differs from voxel to voxel (each crosses the
beam at its own place): its weight per frame and its shift of the frame's mean are per voxel and fit the sharing,
but its narrowing of the profile needs a margin in that variance too.

**Proof:** ``tests/theory/test_detector.py::test_splat_bspline``.

The model's threshold
---------------------

The renderer drops a model pixel whose value, summed over every peak of the row, is below ``min_value``; a peak's own
share of a pixel is never cut, since many weak voxels can light one pixel above it. The data's threshold, the
segmentation's cut, is the measurement's: pixels below it are censored, not zero (:eq:`lik-censored`).

**Code:** :func:`anri.fwd.render.render_row`.

.. _theory_detector_counting:

Counting at high rates
----------------------

A photon-counting pixel registers photons at a mean rate :math:`f(n)` when they arrive at a rate :math:`n`, less than
:math:`n` once their pulses overlap. A conventional counter is paralysable: pulses that pile up hold the discriminator
above threshold and are lost, and at high enough rates it stops counting. The Eiger2's retrigger (on in every scan so
far, AGENTS.md) checks the signal again after a set dead time :math:`\tau`, about one pulse's width, after each count,
and counts again if it is still above threshold, so its counting is non-paralysable [DECTRIS2026]_ (section 3.2.4).
Over a frame of length :math:`T` it registers :math:`R`, and the detector's count-rate correction reports :math:`C`,
inverting :math:`f` as if the rate had been constant over the frame (it is set from the configured count time):

.. math::
    :label: det-count

    R = \int_0^T f\big(n(t)\big)\, dt, \qquad C = T\, f^{-1}(R / T), \qquad N = \int_0^T n(t)\, dt;
    \qquad
    f(n) = \frac{n}{1 + n\tau}.

**Definition:** the textbook non-paralysable counter with dead time :math:`\tau`, and the correction as the Eiger
applies it, frame by frame. **Cited:** non-paralysable counting with retrigger, [DECTRIS2026]_ (section 3.2.4); the
correction inverts the measured count-rate curve, the rate taken as the counts over the exposure time, sub-frame by
sub-frame when the detector sums several readouts into one image, and only up to a cutoff above which the pixel is
set to the cutoff's corrected count (about :math:`2 \times 10^7` counts/s per pixel for CdTe at 35 keV with retrigger
on, :math:`1.25 \times 10^7` for Si at 13 keV); the curve depends on the photon energy, the amplifier's gain and the
threshold [Donath2023]_ (sections 2.1, 2.6 and 3.2.1, figure 4). Neither source gives :math:`\tau`; :math:`f` above is
the textbook form, and the measured curve (below) is close to it, not equal. At ID11 the scans turn auto-summation off for
frames shorter than 5 ms (maintainer), so at the usual 2 ms each frame is one readout and :math:`T` in :eq:`det-count` is the frame's exposure.

:math:`f` is increasing and concave, so by Jensen's inequality the correction is exact only for a constant rate, and
short of it otherwise; to second order in :math:`\tau` the shortfall is the rate's variance over the frame:

.. math::
    :label: det-count-loss

    C \le N, \ \text{equal iff } n(t) \text{ is constant;}
    \qquad
    N - C = \tau \int_0^T \big(n(t) - \bar{n}\big)^2 dt + O(\tau^2), \quad \bar{n} = N / T.

**Proof:** ``tests/theory/test_detector.py::test_counter_concave`` (:math:`f' > 0`, :math:`f'' < 0`),
``tests/theory/test_detector.py::test_count_loss_second_order`` (:math:`f(n) = n - \tau n^2 + O(\tau^2)`,
:math:`f^{-1}(r) = r + \tau r^2 + O(\tau^2)`, so :math:`C/T = \overline{n} - \tau(\overline{n^2} - \overline{n}^2)`).

A spot that crosses its Bragg condition in a time much shorter than the frame delivers its photons in a burst. For
:math:`N` photons in a Gaussian burst of standard deviation :math:`\sigma_t` (the spot's omega width over the rotation
speed) inside the frame:

.. math::
    :label: det-burst

    \int n(t)^2\, dt = \frac{N^2}{2\sqrt{\pi}\,\sigma_t},
    \qquad
    \frac{N - C}{N} = \tau N \left(\frac{1}{2\sqrt{\pi}\,\sigma_t} - \frac{1}{T}\right) + O(\tau^2)
    \approx \frac{\tau\, n_{\text{peak}}}{\sqrt{2}}, \quad n_{\text{peak}} = \frac{N}{\sqrt{2\pi}\,\sigma_t}.

**Proof:** ``tests/theory/test_detector.py::test_burst_loss`` (the Gaussian's square integrates to
:math:`1/(2\sqrt{\pi}\sigma_t)`).

So it is the instantaneous rate during the crossing that counts, not the frame's mean: a perfect crystal's spot with
:math:`|\sin\eta|` not small crosses a 0.05° frame of 2 ms in ~0.1-0.3 ms, and its peak rate is many times what the frame
shows. The loss falls most on the brightest pixels, so it flattens a spot's core.

The dead time can be read off the measured curve. For the CdTe sensor at 35 keV, retrigger on and the threshold at
half the photon energy, the raw counts are ~5.0 at 6.3 and ~9.9 at 21 (10⁶ counts/s per pixel, measured against
incoming), which :eq:`det-count`'s :math:`f` matches with :math:`\tau \approx 41` and 53 ns (it rises with the rate:
the curve is not exactly :math:`f`); corrected, the counts follow the incoming rate to the cutoff. **Cited:** read
off [Donath2023]_ figure 4 (to ~5 %), at an energy below ours (43-72 keV, where the gain and threshold differ). With
:math:`\tau \approx 45` ns, :eq:`det-burst` loses ~3 % of a burst peaking at :math:`10^6` counts/s and ~10 % at
:math:`3 \times 10^6`: the counter alone already flattens spots well below the onset measured below. Whether the
counter accounts for the measured losses, with :math:`\tau` held at this value, and what is left for the front end or
the sensor, is not yet checked.

**Measured:** on Si crystals with the Eiger2 CdTe (E-08-0144) at 43.5, 54 and 72 keV (ma6512, ma7389, ihma936,
id112611), bright spots lose counts and widen, isotropically, by up to +0.6 pixel² in variance (Si 111 at 72 keV),
above an instantaneous rate of order :math:`10^7` counts/s per pixel (uncertain by a factor of a few, through the
predicted :math:`\sigma_t`). The effect follows the instantaneous rate: it does not follow detector position, 2θ or the
frame's mean rate (spots spread over several frames stay sharp at ~10 Mcps sustained), it has no memory over 1-10 s,
and it is the same in the 7/8+1 and 28×12+1 fill modes. In the 43.5 keV attenuation series the brightest pixel of the
strongest spots falls as the flux rises. A non-paralysable counter's count only levels off, towards
:math:`T/\tau`, so with retrigger on the loss must arise before the counter: in the front end (the amplifier or its
baseline at extreme local rates) or in the sensor (space charge or polarisation in the CdTe, which would also spread
charge to neighbouring pixels). The widening is larger than a loss confined to the central pixel gives a spot narrower
than a pixel, and no single :math:`\tau` in :eq:`det-count` fits both the losses and the widening; the mechanism is
not settled.

The onset agrees with the maximum count rate DECTRIS specifies, :math:`1.7 \times 10^9` photons/s/mm², which is
:math:`9.6 \times 10^6` per 75 µm pixel. **Cited:** [DECTRIS2025]_ (table 3.1), the same as for the silicon
sensor. Spots spread over several frames at about that rate sustained stay sharp, as :eq:`det-count-loss` expects of a
constant rate the correction inverts.

**Anri's rule:** a spot whose predicted instantaneous peak rate is above the counter's linear range is not used to
measure the point spread, the sensor or the beam, and a model that does not model the counter does not fit it as if
it were linear. Which spots those are is a prediction from the geometry and the spot's intensity, not a cut on what
was measured.

.. _theory_detector_integrating:

An integrating detector
-----------------------

An indirect detector (a phosphor, a fibre-optic taper and a CCD, such as ID11's Frelon) does not count photons. Each
X-ray photon absorbed in the phosphor makes a flash of light, spread over several pixels and read out, with the
pixels' read noise, as analogue-to-digital units (ADU) at the end of the frame. Photon :math:`p`, arriving at
:math:`\vec{x}_p` on the detector (a Poisson process of density :math:`\lambda(\vec{x})` photons per unit area over the
frame), gives pixel :math:`c` the share :math:`k_c(\vec{x}_p)` of its light :math:`G_p`, the :math:`G_p` independent with
mean :math:`g` (ADU per photon), and the pixel adds read noise :math:`\epsilon_c` of mean 0 and variance
:math:`\sigma_r^2`, independent between pixels. Then, for pixels :math:`c, d`:

.. math::
    :label: det-adu

    y_c = \sum_p G_p\, k_c(\vec{x}_p) + \epsilon_c,
    \qquad
    \mu_c = \operatorname{E}[y_c] = g \int \lambda\, k_c,
    \qquad
    \operatorname{Cov}(y_c, y_d) = \operatorname{E}[G^2] \int \lambda\, k_c k_d + \sigma_r^2\,[c = d].

**Proof:** ``tests/theory/test_detector.py::test_compound_poisson`` (a Poisson number :math:`N` of independent marks
has :math:`\operatorname{E}\sum X = \nu\operatorname{E}X` and :math:`\operatorname{Cov}(\sum X, \sum Z) =
\nu\operatorname{E}[XZ]`, by the laws of total expectation and covariance; each small area of the detector is one
such sum, and the areas are independent).

So the noise is not Poisson in ADU, and neighbouring pixels are correlated: one photon's light lands in several.
Where :math:`\lambda` is constant over the light's spread, :math:`\int k_c` is the pixel's area :math:`s` (every photon's
light is shared out whole, :math:`\sum_c k_c = 1`) and

.. math::
    :label: det-adu-flat

    \operatorname{Var}(y_c) = a\,\mu_c + \sigma_r^2,
    \qquad
    a = \kappa\,\frac{\operatorname{E}[G^2]}{g},
    \quad
    \kappa = \frac{1}{s}\int k_c^2 \in (0, 1],

the photon transfer: the variance linear in the mean, with a slope below the variance-to-mean of one photon's light by
:math:`\kappa`, the share of a photon's light that stays together in one pixel. For a spot narrower than the light's
spread :math:`\kappa` is not one number: a point source at :math:`\vec{x}_0` has :math:`\operatorname{Var}(y_c)/\mu_c =
(\operatorname{E}[G^2]/g)\,k_c(\vec{x}_0)` (read noise aside), largest at the spot's centre. A frame read without its
dark subtracted holds a dark level :math:`D` with no shot noise, and :math:`\operatorname{Var}(y_c) = a\,(\mu_c - D) +
\sigma_r^2`: still linear, with intercept :math:`b = \sigma_r^2 - aD`.

**Proof:** ``tests/theory/test_detector.py::test_compound_poisson`` (:eq:`det-adu` with :math:`\lambda` constant).

A model of the mean, :math:`\mu_c(\vec{\theta})`, is then fitted by its quasi-likelihood: the estimating equation
:math:`\sum_c (y_c - \mu_c)\,\partial_\theta\mu_c / V(\mu_c) = 0` with a working variance :math:`V`. Its expectation is
zero at the true :math:`\vec{\theta}` whatever :math:`V` is and however the pixels are correlated, so the estimate is
consistent; :math:`V` close to the variance makes it efficient. With :math:`V(\mu) = a\mu + b`, the quasi-likelihood
is a Poisson likelihood after one affine change of units, photon-equivalent counts:

.. math::
    :label: det-quasi

    Q(\mu; y) = \int_y^\mu \frac{y - t}{at + b}\, dt
    = \tilde{y}\log\tilde{\mu} - \tilde{\mu} + \text{const}(y),
    \qquad
    \tilde{y} = \frac{y}{a} + \frac{b}{a^2}, \quad \tilde{\mu} = \frac{\mu}{a} + \frac{b}{a^2} = \frac{V(\mu)}{a^2},

and its information in :math:`\tilde{\mu}` is the quasi-information in :math:`\mu`: :math:`(\partial\tilde{\mu})^2/\tilde{\mu}
= (\partial\mu)^2 / V(\mu)`.

**Proof:** ``tests/theory/test_detector.py::test_quasi_poisson`` (:math:`\partial Q/\partial\mu = (y - \mu)/V(\mu)`,
the Poisson form's derivative the same, and the informations equal), ``tests/theory/test_detector.py::test_quasi_code``.

**Code:** :func:`anri.calib.detector.quasi_counts`, :func:`anri.calib.detector.adu`.

So the Poisson fit of :eq:`det-fit` fits ADU unchanged, given :math:`\tilde{y}` for its counts: its background
:math:`b_j > 0` is :math:`\tilde{\mu} > 0`, which is :math:`V > 0`. :math:`\tilde{y}` may be negative (read noise in a
dark pixel); the likelihood is linear in it and stays defined.

The working variance is the detector's photon transfer, measured from data without any model of the spots: the
slope :math:`a` from flat-field pairs at the same exposure (the variance of the difference of two lights, less that of
two darks, against the mean above dark, :eq:`det-adu-flat`; the fixed pattern cancels in each difference and the
illumination's falloff gives the range of means), the intercept from the scan's own frames between its spots,
:math:`b = V - a\mu` at the background (the read noise and the dark level at the scan's exposure). It is held, never
fitted to a fit's residuals: their squares are the noise plus the model's misfit, which grows with the signal, so a
misfitting model passes its misfit into :math:`V` and with it into the weights. **Measured:** on ID11's Frelon
(serial 36), the flats give :math:`a` = 0.25-0.28 ADU over six conditions (2023-2024, a 40 kV lab source with and
without 100 µm of Zr, 11,000-45,000 ADU above dark) and its Si rotation's frames (0.08 s) a background of 94 ADU with
a variance of 40-47 ADU², so :math:`V = 0.27\mu + 18` ADU²; the same variance refitted to a fit's residuals came out
:math:`58.5\mu + 6.2 \times 10^5` from every spot and :math:`0.21\mu + 36` from 40 of them
(``frelon3/box_beam/detector_trial/photon_transfer`` in the calibration tree). Where the light's spread is wider
than the spots, :math:`\kappa` changes across a spot (above) and the flat field's :math:`a` is not the spots' cells'
variance: a working variance, which leaves the estimates consistent, and the sandwich below holds whatever it is.

**Definition:** the working variance :math:`V = a\mu + b`, the detector's, given (``variance``).

The model-based covariance, the inverse of the quasi-information, holds only if :math:`V` is the variance and the
pixels are independent; :eq:`det-adu` says they are not. The spots are independent (distinct photons), so the
covariance of the shared parameters is the sandwich over spots, each spot's own parameters eliminated as in the fit:

.. math::
    :label: det-sandwich

    \operatorname{Cov}(\hat{\vec{\theta}}) = \matr{S}^{-1} \Big(\sum_j \tilde{\vec{u}}_j \tilde{\vec{u}}_j^T\Big) \matr{S}^{-1},
    \qquad
    \tilde{\vec{u}}_j = \vec{u}_{j\theta} - \matr{B}_j^T\matr{D}_j^{-1}\vec{u}_{js},
    \qquad
    \matr{S} = \sum_j \big(\matr{A}_j - \matr{B}_j^T\matr{D}_j^{-1}\matr{B}_j\big),

with spot :math:`j`'s score :math:`(\vec{u}_{j\theta}, \vec{u}_{js})` and information blocks :math:`\matr{A}_j` (shared),
:math:`\matr{B}_j` (own with shared) and :math:`\matr{D}_j` (own). :math:`\matr{S}^{-1}` is the shared block of the whole
information's inverse, and :math:`\matr{S}^{-1}[\matr{I}, -\matr{B}_j^T\matr{D}_j^{-1}]` its shared rows over spot
:math:`j`'s parameters.

**Proof:** ``tests/theory/test_detector.py::test_sandwich_rows`` (the block inverse of the arrow-shaped information,
two spots), ``tests/theory/test_detector.py::test_sandwich_code``.

**Code:** :func:`anri.calib.detector.sandwich`.

**Measured:** a simulated rotation of a Si crystal on a Frelon-like detector (46.2 µm pixels, 65 keV, 100 mm; a 100 µm
chord), its photons drawn from 16 sources along the chord on a grid 8 times finer than the pixels, each with a Gamma
gain (mean 20 ADU, shape 4) and its light spread by a core of 1.0 pixel or, for 20 % of them, a wing of 3.0, read
noise 5 ADU; 48 spots of 4 × 10³ to 2 × 10⁵ photons crossing within a frame, the convergences held. Pearson
residuals have unit variance per cell and a correlation of 0.32 between neighbours. Over 12 draws of the noise, the
fitted core, wing, fraction and chord scatter by 1.0 × 10⁻⁴, 1.4 × 10⁻³, 4.8 × 10⁻⁴ and 2.0 µm about the truth
(the core 0.14 % high, part of it the simulation's own placement within its fine cells); the robust standard errors
are 0.85 × 10⁻⁴, 1.6 × 10⁻³, 3.9 × 10⁻⁴ and 1.4 µm, the model-based ones 0.80 × 10⁻⁴, 0.69 × 10⁻³, 0.62 × 10⁻⁴ and
0.82 µm. The bandwidth (3 × 10⁻⁴ FWHM) scatters by 2.2 %, unbiased: on these pixels its radial variance is
~0.004 pixel² beside the core's 1, so only slow spots' omega widths (:eq:`det-split`, left out here) measure it well.
Its robust standard error is erratic (a factor of 10 between draws): the sandwich estimates each direction from the
spots that carry it, and few carry this one. A photon transfer refitted to these spots' cells has a slope of
0.09-0.19 ADU against the flat field's :math:`\kappa\operatorname{E}[G^2]/g = 1.3`: most cells are in spots' tails,
where :math:`k_c(\vec{x}_0)` is small; the stage holds the measured one.

It holds for the photon counter too, where it tests :eq:`rec-poisson`: a robust standard error well above the
model-based one is noise the model does not have (charge shared between pixels, a misfit of the mean).

**Anri's rule:** an integrating detector's frames are fitted in ADU by the quasi-likelihood of :eq:`det-quasi`, never
by Poisson in ADU, nor after dividing by a guessed gain. The fit reports both covariances. The robust one is the
result's for a parameter many spots carry; where they differ by much more than the model-based one's factor for the
others, few spots carry it, and neither is to be trusted: hold it (``hold``, :eq:`det-held`) or add the spots that
measure it. Its linear range is per pixel and frame, ``max_value`` (ADU), not a rate: the
first fit leaves out cells at or above it (censored: their information dropped, not their value used), the second
fits the spots whose predicted brightest cell is below it.

.. _theory_detector_silicon:

What a silicon rotation determines
----------------------------------

An undeformed single crystal turned once in the beam (a silicon cube, :ref:`theory_calibration`) is the routine
calibrant, and it separates the beam's terms, which change with each experiment, from the detector's, which belong to
the detector, its energy and its threshold. A spot's spread in :math:`(s, f, \omega)` is the beam's, propagated through
the geometry (:doc:`peak_shape`): the bandwidth :math:`\sigma_\delta = \sigma_\lambda/\lambda` and the convergences
:math:`\sigma_y, \sigma_z`, with Jacobian columns :math:`\vec{J}_j`; every detector term (point spread, sensor, pixels)
and the sample's size then blur it in :math:`(s, f)` only:

.. math::
    :label: det-split

    \matr{\Sigma} = \sum_{j \in \{\delta, y, z\}} \sigma_j^2\, \vec{J}_j \vec{J}_j^T
    + \begin{pmatrix} \matr{\Sigma}_{\text{det}} & 0 \\ 0 & 0 \end{pmatrix}
    \ \Rightarrow\
    \Sigma_{\omega\omega} = \sum_j \sigma_j^2 J_{j\omega}^2, \quad
    \Sigma_{x\omega} = \sum_j \sigma_j^2 J_{jx} J_{j\omega} \ \ (x = s, f).

**Proof:** ``tests/theory/test_detector.py::test_split_omega`` (independent terms add their covariances; one with no
omega component leaves the omega row and column unchanged).

So a spot's omega variance and its drift across the detector with omega are the beam's alone, linear in
:math:`\sigma_\delta^2, \sigma_y^2, \sigma_z^2`, whatever the detector does. They are measurable where the crossing spans
more than about half a frame: small :math:`|\sin\eta|`, where the spot is spread over frames and its instantaneous rate is
low, so these spots are also the ones the counter records linearly. The bandwidth and the convergences have different
Jacobians (the bandwidth's omega spread grows with :math:`\tan\theta`, the convergences' does not), so spots over a range of
:math:`2\theta` separate them.

For a reciprocal vector normal to the rotation axis (its spot at :math:`\eta = \pm 90°`), the Ewald condition
:math:`2\vec{k}_{\text{in}} \cdot \vec{g} + |\vec{g}|^2 = 0` with the beam along :math:`x` gives
:math:`\omega = \arccos(-\sin\theta) - b` (:math:`b` the vector's azimuth at :math:`\omega = 0`), so exactly:

.. math::
    :label: det-omega-normal

    \lambda\,\frac{d\omega}{d\lambda} = \tan\theta
    \ \Leftrightarrow\ \frac{\Delta\lambda}{\lambda} = \cot\theta\,\Delta\omega,
    \qquad
    \sigma_\omega^2 = \tan^2\theta\,\sigma_\delta^2 + \sigma_y^2.

A horizontal tilt of the beam turns omega by itself, at every :math:`\theta`; a vertical one by
:math:`\tan\theta\,k_z^2/2` only (second order); a finite change :math:`\epsilon = \Delta\lambda/\lambda` gives
:math:`\tan\theta\,\epsilon\,(1 + \tan^2\theta\,\epsilon/2)`. The variance is :eq:`ps-omega` at :math:`\sin\eta = 1`.

**Proof:** ``tests/theory/test_detector.py::test_omega_normal_to_axis`` (from the Ewald condition, exactly),
``tests/theory/test_detector.py::test_omega_normal_to_axis_code`` (:func:`anri.diffract.scatter.omega_solns` at
:math:`\lambda` and :math:`\lambda(1 \pm 10^{-3})`, Si 111 and 880 at 72 keV, against the exact change).

These spots measure the bandwidth directly, less the horizontal convergence, but their widths are small: at 72 keV a
bandwidth of :math:`1.2 \times 10^{-3}` FWHM (:math:`\sigma_\delta = 5 \times 10^{-4}`) gives
:math:`\tan\theta\,\sigma_\delta = 1.4 \times 10^{-5}` rad for Si 111 (:math:`\theta = 1.6°`) and
:math:`10^{-4}` rad for Si 880, below a frame of 0.05° (:math:`8.7 \times 10^{-4}` rad), so the frame integration
hides them. At small :math:`|\sin\eta|` the bandwidth's and the vertical convergence's terms grow as
:math:`1/|\sin\eta|` and the crossing spans frames, so it is the spots near :math:`\eta = 0` and 180° that measure the
beam, with the vertical convergence fitted beside the bandwidth.

Across the ring, the bandwidth moves a spot along the ring's radius and the convergences in both directions; the detector's
terms are the rest. So:

- **the beam** (:math:`\sigma_\delta`, :math:`\sigma_y`, :math:`\sigma_z`, per experiment and optics): from the omega
  moments of the spots spread over frames, :eq:`det-split`;
- **the point spread's core** (per detector, energy and threshold): from the tangential widths, with the beam's
  tangential terms predicted from those values;
- **the sensor** (:eq:`det-sensor`, its :math:`1/\mu` from the energy and its thickness) and the **wing**
  (:eq:`det-threshold`): from the radial profiles, the sensor's being one-sided;
- **the counter's linear range** (per detector): from the same reflections at several attenuations, :eq:`det-count-loss`.

**Anri's rule:** each term is fitted from the moments that carry it, with the others predicted, and only on spots in
the counter's linear range. A fit that frees each spot's tangential width identifies the core from radial residuals
alone, which then absorb the bandwidth, the sensor and any rate-widened spot: that is how a core too wide and a
bandwidth too narrow were measured before (AGENTS.md).

.. _theory_detector_stage:

The detector stage
------------------

The detector stage (``python -m anri.calib detector``) fits the forward model itself to the raw frames of a single
rotation of an undeformed crystal, calibrated first (:ref:`theory_calibration`, "A single rotation"): every spot is
:func:`anri.fwd.render.render_peaks` of the crystal's reflection at its fitted orientation and centre, through the
beam's spreads, the sensor's depth kernel and the distortion, in a window of frames and pixels around it, every pixel
kept (no segmentation cut). For spot :math:`j` and the cell :math:`c` (frame and pixel) of its window:

.. math::
    :label: det-fit

    \lambda_{jc} = I_j \sum_{q=1}^{Q} \frac{w_q}{2} \Big[(1 - \phi)\, R_{jc}(\sigma_1, x_q) + \phi\, R_{jc}(\sigma_2, x_q)\Big] + b_j,
    \qquad
    -\log L = \sum_{j, c} \big(\lambda_{jc} - n_{jc} \log \lambda_{jc}\big),

**Definition:** :math:`R_{jc}(\sigma, x)` is the rendered fraction of the spot in cell :math:`c` with a point spread of
standard deviation :math:`\sigma` (:eq:`det-psf-mix`'s core :math:`\sigma_1` and wing :math:`\sigma_2`, the wing holding
:math:`\phi`), from a source at :math:`x` along the beam's line (from where it passes closest to the rotation's
centre); :math:`x_q = L(\omega_j)\,\xi_q / 2` and :math:`w_q` the :math:`Q`-point Gauss-Legendre nodes
:math:`\xi_q` and weights over the crystal's chord :math:`L(\omega_j)` along the beam; :math:`n_{jc}` the counts; the counts Poisson (:eq:`rec-poisson`).

**Definition:** :math:`L(\omega)` is the crystal's chord along the beam's line at omega, its path length: the
sources are uniform over it, for any convex crystal (absorption aside; a crystal the line crosses in several
segments is outside the model). Where along the line the chord sits is each spot's offset's (below), so only its
length enters. In a single rotation at one dty the line moves with omega only, so the chord is a function of omega
alone; :math:`\log L` is fitted at :math:`K` knots evenly over the scan's omega range, linear between them. A chord through a convex crystal is continuous in omega with kinks at its
edges (a cube's changes over ~45°): knots ~15° apart follow it. A knot needs spots between its neighbours, or its length has no information and the fit is singular: the fit refuses such knots. One knot is one length at every omega: exact for a crystal of circular section
centred on the axis, and for any other the mean chord, its variation with omega left to the spots' misfit (a 100 µm
cube's chord runs 100-173 µm). With one length, the length and the bandwidth separate by their dependence on θ and by
the bandwidth's omega width, which the length does not widen (:eq:`det-split`); with many, also by omega.

Near the rotation axis a spot's predicted omega errs by the geometry's error over :math:`|\tan\eta|` (the
reflection crosses the Ewald sphere slowly): ten times at :math:`|\sin\eta| = 0.1`. A spot whose light lies a frame
from its prediction cannot be fitted, so the stage's ``etacut`` leaves out the spots with :math:`|\sin\eta|` at or
below it, as the indexer's does (none by default). On the Frelon's silicon rotation (ma6512) four {115} spots at
:math:`|\sin\eta|` 0.09-0.105 sit 0.06-0.12° from their predicted omega while every other spot fits.

A frame records omega over its own exposed range only (:eq:`ps-frame-range`), and an interlaced scan's ranges, moved
apart by a shutter's delay (:eq:`ps-shutter`), leave gaps. A sharp crystal's spot whose crossing falls in a gap, or at
a range's edge, records only the far tail of its omega profile, in the frames on either side; the model's profile
(the beam's spreads, Gaussian) puts nearly no light there, so the spot's intensity runs away and the shared
parameters cannot move without lighting its window. The stage's ``edge`` (degrees; none by default) leaves out the
spots crossing in one frame whose predicted omega lies in a gap or within ``edge`` of a range's edge. **Measured:** on
the Frelon's silicon rotation (ma6512; 0.2° frames, a 12 ms delay), five spots hold 1-4 % of a spot's light, split
between two neighbouring frames, where the others' lies in one; their fitted intensities reached 1e31-1e38 and the fit
stopped by damping at its start.

Why it can be fitted beside the beam's terms: a source at :math:`x` moves the spot along the radius by
:math:`x\,|\hat{u} \cdot \vec{m}(\hat{x})|` (:eq:`det-spot-move`), a variance :math:`(L^2/12) (\tan 2\theta / p)^2` in
pixels² on a detector normal to the beam with pixels of side :math:`p` (the parallax :math:`x \tan 2\theta`,
whatever the distance: ~0.002 px² for a 100 µm chord at 2θ = 6° and 75 µm pixels, ~0.03 px² at 25°). It varies with omega and grows with 2θ; the bandwidth's radial term
depends on θ only, the core shows in the tangential widths too, so spots at the same omega and other θ separate
them. A free length per spot would not: it would absorb the bandwidth's radial signature. The box is the model, not
only its variance: a Gaussian of the same variance differs in its fourth cumulant (:math:`-1.2\,v^2` for a box of
variance :math:`v`), ~:math:`10^{-3}` px⁴ in a spot's radial profile at 25°, which a spot of :math:`10^7` counts
measures to ~:math:`10^{-4}`.

**Measured:** on a simulated 100 µm Si cube at 72 keV, tilted on the axis (90 spots over 90° of omega, ~10⁷ counts
each, rendered from a 2 µm grid of sources in a beam of sd 1 µm, so not from this model), the fit from a start far off
(bandwidth, convergences and point spread off by 30-100 %, a flat 100 µm chord) reaches the same optimum as from the
truth: every shared parameter within 0.2 % of it, the chord within ~4 % at each knot, a half deviance of 42,606 on
88,711 cells (the counts' own), correlations at most 0.77 among the shared parameters and 0.3 with any knot. The
information is ample: standard errors ~0.03 % on the beam's and the point spread's parameters, ~0.5-1 % on each of 7
knots. The remaining offsets from the truth are several standard errors (the knots' linear interpolation of the cube's
kinked chord, and the simulation's discrete sources); 13 knots lower the half deviance by 41, so on real data compare
two knot counts. No tie between omega and omega + 180° (Friedel pairs) is needed.

Its unknowns are shared, the beam's :math:`\sigma_\delta, \sigma_y, \sigma_z` (in :math:`R`, through
:func:`anri.fwd.render._peak_cov`) and the detector's :math:`\sigma_1, \sigma_2, \phi`, and each spot's own: an
intensity :math:`I_j`, a background :math:`b_j` and an offset of its centre on the detector, :math:`(s, f)`: the
pixels a spot lights fix its centre to ~0.003 pixel at :math:`10^5` photons, and the offsets fitted on ID11's Frelon
(sd 0.15 pixel) are the rotation's residuals across the detector (sd 0.12 pixel), local errors of the distortion
that no shared parameter describes. A spot has no omega of its own: its omega is the crystal's, the orientation and
centre fitted to every spot of the rotation, through the goniometer. An omega zero :math:`\delta` is that
orientation's turn about the axis,

.. math::
    :label: det-omega-zero

    \matr{R}_z(\omega + \delta)\,\matr{U} = \matr{R}_z(\omega)\,\big(\matr{R}_z(\delta)\,\matr{U}\big),

**Proof:** ``tests/theory/test_detector.py::test_omega_zero`` (rotations about one axis compose by adding their
angles; the goniometer's fixed tilts stand outside :math:`\matr{R}_z(\omega)`),

so it is in the rotation's UBI already. The rotation's omega residuals (0.045° rms on the Frelon's 0.2° frames) are
the frames' rounding of the measured centroids, not the prediction's error: a spot within one frame is measured at
its centre, :math:`0.2°/\sqrt{12} = 0.058°` rms. An omega offset per spot is not determined where a spot's light is
in one frame (319 of 411 Si spots on the Frelon): moving it within the frame changes no cell, and a step that moves
it into a dark frame leaves the spot's light nowhere, its intensity's maximum at zero.

Nothing else of a spot's shape is free: its widths in every direction
are the prediction's, as :eq:`det-split` requires. A box over the length along the beam is a radial box on the
detector, of width :math:`t\,|\hat{u} \cdot \vec{m}(\hat{x})|`, ~0.1 pixel for 100 µm at 2θ = 6° and 180 mm, with
:math:`\vec{m}` how far the spot moves per unit the source moves, its ray's direction fixed (:math:`\hat{k} =
\vec{P}/|\vec{P}|`, :math:`\matr{A} = [\vec{s}, \vec{f}]`, :math:`\vec{n} = \vec{s} \times \vec{f}`):

.. math::
    :label: det-spot-move

    \vec{m}(\vec{d}) = \matr{A}^+\Big(\vec{d} - \hat{k}\,\frac{\vec{n} \cdot \vec{d}}{\vec{n} \cdot \hat{k}}\Big),
    \qquad \matr{A}^+ = (\matr{A}^T\matr{A})^{-1}\matr{A}^T.

**Proof:** ``tests/theory/test_detector.py::test_spot_move`` (the ray :math:`\vec{o} + \tau\hat{k}` meets the plane
:math:`\vec{n} \cdot (\vec{P} - \vec{d}_0) = 0`; moving :math:`\vec{o}` by :math:`\epsilon\vec{d}` moves the meeting
point by :math:`\epsilon(\vec{d} - \hat{k}\,\vec{n} \cdot \vec{d} / \vec{n} \cdot \hat{k})`).

The crystal's width across the beam is left out: the beam's (a focused beam's ~0.5-2 µm, its profile) moves a spot by
:math:`v\,|\hat{u} \cdot \vec{m}(\hat{y})| \lesssim v / p`, so a 2 µm beam adds :math:`(2/75)^2/12 \approx 6 \times 10^{-5}`
pixel² at 75 µm pixels, 0.6% of a core of 0.1 pixel's variance. The nodes carry the box's moments exactly up to
order :math:`2Q - 1` (Gauss-Legendre's exactness for polynomials of that degree): with Q = 4 the box's mean,
variance :math:`L^2/12` and fourth moment (``tests/theory/test_detector.py::test_spot_move``).

**A crystal in a box beam.** A box beam (``[beam] profile = "box"``: slits of ``size`` (h, v) and no focusing optics,
on ID11's TDXRD slit 7, with slit 8 a little wider) wider than the crystal lights all of it at every omega, so the
width across the beam is the crystal's, not the beam's: a 100 µm crystal spreads its light over :math:`100/46.2 =
2.2` pixels of the Frelon in every direction. The sources are uniform over the crystal, a rectangular box fixed in
the sample frame:

.. math::
    :label: det-box

    \vec{x}(\vec{u}) = \vec{c} + \matr{Q}\operatorname{diag}(\vec{a})\,\vec{u}, \quad \vec{u} \in [-\tfrac12, \tfrac12]^3,
    \qquad
    \operatorname{Cov}(\vec{x}) = \tfrac{1}{12}\,\matr{Q}\operatorname{diag}(\vec{a})^2\matr{Q}^{\mathsf{T}},
    \qquad
    \matr{M}\matr{M}^{\mathsf{T}} = \frac{\matr{I} + \vec{t}\vec{t}^{\mathsf{T}}}{p^2},
    \qquad
    \kappa_4(\vec{d} \cdot \vec{x}) = -\frac{1}{120}\sum_i a_i^4 (\vec{q}_i \cdot \vec{d})^4,

**Definition:** :math:`\vec{c}` is the crystal's centre (the rotation's fit), :math:`\matr{Q}` its edges'
directions :math:`\vec{q}_i`, :math:`\vec{a}` its edges' lengths; :math:`\matr{M} = [\vec{m}(\hat{x}), \vec{m}(\hat{y}), \vec{m}(\hat{z})]` how far a spot moves
per unit a source moves (:eq:`det-spot-move`), on a detector normal to the beam with pixels of side :math:`p` and the
ray's direction :math:`\hat{k}`, :math:`\vec{t} = (k_y, k_z)/k_x` (:math:`|\vec{t}| = \tan 2\theta`). The fit
carries the box by its covariance (:eq:`det-box-cov`, below).

So a cube of edge :math:`a` spreads every spot by :math:`a^2/12p^2` (0.39 px² for 100 µm on the Frelon) in every
direction on the detector, whatever its orientation, and by :math:`a^2\tan^2 2\theta/12p^2` more along the radius. A
chord has only the radial term, :math:`(L^2/12)(\tan 2\theta/p)^2`. Fitted to a box beam's spots, it puts the rest in
the point spread's core and in the chord: on the Frelon Si rotation (2θ of 4-19°) the core came out 1.18 pixels, the
chord 250-900 µm, the bandwidth fell to :math:`10^{-8}` and the convergences ran to zero, none converging, the
convergences ~300 standard errors from where the fit wanted them.

What a box beam's spots determine follows from their second moments. A source covariance :math:`\matr{C}` moves into
a spot's :math:`(s, f)` covariance as :math:`\matr{M}\matr{C}\matr{M}^{\mathsf{T}}` (:eq:`det-spot-move` is linear),
and for a cube, :math:`\matr{C} = (a^2/12)\matr{I}` whatever its orientation, on a detector normal to the beam at
distance :math:`D`, beside the bandwidth's radial variance (sd :math:`\sigma_\lambda` of
:math:`\delta\lambda/\lambda`):

.. math::
    :label: det-box-degenerate

    \Sigma_t = \frac{a^2}{12p^2}, \quad \Sigma_r = \frac{a^2}{12p^2\cos^2 2\theta}, \quad
    \Sigma_{r,\lambda} = \frac{4D^2\sigma_\lambda^2\tan^2\theta}{p^2\cos^4 2\theta}, \quad
    \frac{\Sigma_r - \Sigma_t}{\Sigma_{r,\lambda}} = \frac{a^2}{12D^2\sigma_\lambda^2}\left(1 - 6\theta^2 + 15\theta^4
    + O(\theta^6)\right).

**Proof:** ``tests/theory/test_detector.py::test_box_degenerate`` (:math:`\matr{M}` of :eq:`det-box` applied to
:math:`(a^2/12)\matr{I}`; the bandwidth's radial variance from :math:`r = D\tan 2\theta` and
:math:`\partial 2\theta/\partial\ln\lambda = 2\tan\theta`; the ratio's series).

The tangential term :math:`\Sigma_t` is the same for every spot: it adds to the core's :math:`\sigma^2` exactly, so the
spots' tangential widths measure :math:`\sigma^2 + a^2/12p^2` and not the two apart (on ID11's Frelon, 46.2 µm pixels,
an 80 or 120 µm cube in place of 100 µm moves :math:`\sigma^2` by -0.14 or +0.17 px²: a core of 0.82 pixel becomes
~0.90 or ~0.71). The radial excess :math:`\Sigma_r - \Sigma_t` has the bandwidth's dependence on θ to within the
factor :math:`1 - 6\theta^2`, ~16 % over 2θ ≤ 19°, on a signal of 0.04 px² at 2θ = 19° beside the bandwidth's 0.2
(183 mm, the Eiger's bandwidth): the size and the bandwidth trade there, and only the held bandwidth tells them apart.
A cube's orientation is not in :math:`\matr{C}` at all; only the fourth cumulant of :eq:`det-box` carries it. A chord
along a pencil beam has no tangential term (:math:`(L^2/12)(\tan 2\theta/p)^2`, radial, above): there the tangential
widths measure the core alone, which is why a focused beam smaller than the crystal calibrates the point spread and a
box beam does not.

What a box crystal's spots determine beside the point spread follows from the same projection, spot by spot. With the
rotation axis along :math:`z`, the crystal's covariance in the lab at omega is
:math:`\matr{C}' = \matr{R}_z(\omega)\matr{C}\matr{R}_z(\omega)^{\mathsf{T}}`, and on a detector normal to the beam
with its pixel axes along :math:`z` (vertical) and :math:`y`, a spot's covariance from it, rows :math:`(z, y)`, is

.. math::
    :label: det-box-determines

    \matr{\Sigma} = \frac{1}{p^2}\matr{M}_0\matr{C}'\matr{M}_0^{\mathsf{T}}, \quad
    \matr{M}_0 = \begin{pmatrix} -t_z & 0 & 1 \\ -t_y & 1 & 0 \end{pmatrix}, \qquad
    \frac{\partial\matr{\Sigma}}{\partial C_{zz}} = \frac{1}{p^2}\begin{pmatrix} 1 & 0 \\ 0 & 0 \end{pmatrix}, \quad
    \frac{\partial\matr{\Sigma}}{\partial h} = \frac{1}{p^2}\left[\begin{pmatrix} 0 & 0 \\ 0 & 1 \end{pmatrix}
    + \vec{t}\vec{t}^{\mathsf{T}}\right],

**Definition:** :math:`\vec{t} = (t_z, t_y)` as in :eq:`det-box` (rows :math:`(z, y)`), :math:`h = (C_{xx} + C_{yy})/2`
the horizontal block's mean variance (sample frame), :math:`\matr{M}_0` :eq:`det-spot-move` for this detector.

The vertical variance :math:`C_{zz}` adds :math:`1/p^2` to every spot's vertical variance and nothing else, at every
omega and every :math:`2\theta`: exactly what a point spread wider along the vertical pixel axis does
(:eq:`det-psf-slow` on the Frelon, whose slow axis is vertical), so to the data the two are one number. The
horizontal mean adds to the horizontal variance, the core's, and along the radius :math:`\vec{t}\vec{t}^{\mathsf{T}}`
as the bandwidth does (:eq:`det-box-degenerate`). The rest of :math:`\matr{C}` turns with omega: its horizontal
anisotropy :math:`(C_{xx} - C_{yy})/2` and :math:`C_{xy}` at :math:`2\omega`, its cross terms :math:`C_{xz}, C_{yz}` at
:math:`\omega`; with the core's two variances these six have a Jacobian of full rank over a rotation, and they are
determined.

**Proof:** ``tests/theory/test_detector.py::test_box_determines`` (:math:`\matr{\Sigma}` from :math:`\matr{M}_0` and
:math:`\matr{C}'`; its derivatives; the eight numbers' Jacobian over a rotation of rank 6 at :math:`\vec{t} = 0`,
null along :math:`(\sigma_s^2, C_{zz}/p^2)` and :math:`(\sigma_f^2, h/p^2)`, and of rank 7 for
:math:`\vec{t} \ne 0`, the vertical null exact; the six of rank 6). Tilts of the detector of a few mrad break the
vertical null by as little.

**Anri's rule:** a crystal in a box beam is held at the size given in its vertical variance and its horizontal mean
(a cube's, :math:`a^2/12` each), and the four numbers that turn with omega are fitted:

.. math::
    :label: det-box-cov

    \matr{C} = \frac{a^2}{12}\begin{pmatrix} 1 + u_1 & u_2 & u_3 \\ u_2 & 1 - u_1 & u_4 \\ u_3 & u_4 & 1 \end{pmatrix},
    \qquad
    \matr{\Sigma}_{(s, f, \omega)} \mathrel{+}= \matr{J}\matr{C}\matr{J}^{\mathsf{T}}, \quad
    \matr{J} = \frac{\partial(s, f, \omega)}{\partial\vec{x}}\Big|_{\vec{c}}.

**Definition:** the sample frame, :math:`z` the rotation axis; :math:`\vec{u} = 0` the cube; :math:`\matr{J}` the
Jacobian of the spot's centroid in its source's position (its omega row is zero in a parallel beam). It replaces the
chord's nodes in :eq:`det-fit`; the rest is unchanged. The point spread's core and its vertical width are then
conditional on the size: a crystal of horizontal size :math:`a_h` moves the horizontal core's variance by
:math:`(a^2 - a_h^2)/12p^2`, one of vertical size :math:`a_v` the vertical core's by :math:`(a^2 - a_v^2)/12p^2`; the
stage says so. **Proof:** ``tests/theory/test_detector.py::test_box_cov`` (the covariance of an affine image, the
ray's direction fixed: exact; :math:`C_{zz}` and :math:`h` the cube's for every :math:`\vec{u}`),
``test_box_cov_code`` (:func:`anri.fwd.render._peak_cov` adds :math:`\matr{J}\matr{C}\matr{J}^{\mathsf{T}}` with
:math:`\matr{J}` from :eq:`det-spot-move`).

**Code:** :func:`anri.calib.detector.box_cov`, ``anri.fwd.render._peak_cov`` (``pos_cov``).

A Gaussian of covariance :math:`\matr{C}` has the box's mean and covariance, not its fourth cumulant (:eq:`det-box`:
:math:`-a^4/120` along an edge to :math:`-a^4/360` along a body diagonal). After the core the spot's excess kurtosis
from the box is at most :math:`(a^4/120p^4)/(\sigma^2 + a^2/12p^2)^2 = 0.16` (100 µm, 46.2 µm pixels, a core of 0.82
pixel), the size of the misfit of the point spread's own form (the halo, the taper's spread) and not told from it.
The box's flat top took 64 sources per spot (4 Gauss-Legendre points per edge), each rendered with every component of
the point spread; the covariance is one.

The model holds while the beam's flat top holds the whole crystal: at every spot's omega, every corner within
:math:`(\mathrm{size} - \mathrm{fwhm})/2` of the beam's centre across it (the lab's :math:`y` and :math:`z` at the
spot's dty). The stage checks the fitted box and warns where it does not; a crystal cut by the slits is outside the
model. Without focusing optics, the convergence is the source's angular size seen from the sample: a source of tens of
µm at ~96 m, ~1 µrad or less. That moves a spot by < 0.2 µm on a detector 183 mm away (< 0.005 pixel of 46 µm)
and widens it in omega by < 1 % of the bandwidth's term, which no fit measures: the stage holds it at the optics
table's value, or at :math:`10^{-6}` rad without one (any value below ~5 µrad gives the same spots to 0.02 pixel).
Fitted as a logarithm, it would run to zero without converging. Absorption across the crystal is left out: 100 µm
of Si at 54 keV absorbs ~1 % (an attenuation length of ~1 cm).

**Proof:** ``tests/theory/test_detector.py::test_box_moments`` (the box's covariance and fourth cumulant, and
:math:`\matr{M}\matr{M}^{\mathsf{T}}`).

The fit is Fisher scoring: the Poisson information :math:`\sum_c \partial_p\lambda_c\,\partial_q\lambda_c /
\lambda_c` from one forward Jacobian of every window, a Levenberg-Marquardt damping of each block's diagonal, and each
spot's own parameters eliminated by the Schur complement (a spot's cells depend on the shared parameters and its own
only). The step is invariant to each parameter's scale, which matters here: a spot's intensity and offsets have
curvatures from :math:`10^3` to :math:`10^9`, and a quasi-Newton fit (L-BFGS) of a simulation stopped with the wing at an
infinite width, where its gradient vanishes.

The damping has a floor in each parameter's own scale :math:`s_p`. A parameter whose cells change little has a score
:math:`g \propto \epsilon` and an information :math:`D \propto \epsilon^2` (its Jacobian :math:`\epsilon` times a fixed
vector), so a damping of the diagonal alone, :math:`D(1 + \mu)`, steps by :math:`g / (D(1 + \mu)) \propto 1/\epsilon`:
without bound at any :math:`\mu`. A faint spot's log intensity is such a parameter: its cells change by
:math:`I_j` times its shape, so its score and its information go as :math:`I_j` and :math:`I_j^2` and its step as
:math:`1/I_j`. Each block is damped instead as

.. math::
    :label: det-damping

    \matr{D}' = \matr{D} + \mu\left(\operatorname{diag}\matr{D} + \operatorname{diag}(s_p^{-2})\right),

with :math:`s_p` 1 for a logarithm or the logit and a pixel for a shift across the detector. A parameter with no information then steps by at most :math:`|g|\,s_p^2 / \mu`, and
:math:`\matr{D}'` is positive definite for :math:`\mu > 0` (a damped step descends). The floor vanishes with
:math:`\mu`: the undamped step, a stationary point and the covariance (:math:`\mu = 0`) are unchanged, so it is not a
filter.

**Definition:** the fit's damping. **Code:** :func:`anri.calib.detector.fit_spots` (its ``_solve``); checked at level 3
(``tests/unit/calib/test_detector_response.py::TestSolve``).

Each cell's term of :eq:`det-fit` is summed as its half deviance, the same minimum less its saturated value, and the
fit stops at its Newton decrement:

.. math::
    :label: det-stop

    d_c = \lambda_c - n_c + n_c\log\frac{n_c}{\lambda_c} = n_c\left(x_c - \log(1 + x_c)\right),
    \quad x_c = \frac{\lambda_c - n_c}{n_c},
    \qquad
    \delta = \tfrac{1}{2}\,\vec{g}^{\mathsf{T}}\matr{F}^{-1}\vec{g},

with :math:`\vec{g}` the score and :math:`\matr{F}` the Fisher information of all parameters (spots' and shared), so
:math:`\delta` is the half deviance the undamped step would still gain on the quadratic model, and half that step's
squared length in standard errors (:math:`\tfrac12\Delta^{\mathsf{T}}\matr{F}\Delta` at :math:`\Delta =
\matr{F}^{-1}\vec{g}`). Written as :math:`\lambda - n + n\log n - n\log\lambda`, a cell of :math:`10^4`
photon-equivalent counts cancels terms of :math:`10^5` to a result of order 1, and in float32 the sum over
:math:`10^6` cells rounds by more than the :math:`10^{-3}` the fit stops at: a fit near its minimum then gains or loses
by its rounding alone, and stopped "not converged" (or after every iteration). So each cell takes the second form for
:math:`n_c > 0` and :math:`\lambda_c \ge n_c/2` (``log1p``, no cancellation), the first for :math:`\lambda_c < n_c/2`
(where :math:`1 + x_c` would cancel and the term is large), and :math:`\lambda_c - n_c - n_c\log\lambda_c` for
:math:`n_c \le 0` (photon-equivalent ADU below zero, :eq:`det-quasi`, the saturated term taken as 0); the cells are
summed on the host in float64. :math:`\delta` splits exactly into each spot's own parameters' part, the shared ones
held, and the shared parameters' with the spots' profiled out, :math:`\tfrac12\tilde{\vec{g}}^{\mathsf{T}}
\matr{S}^{-1}\tilde{\vec{g}}` (:eq:`det-sandwich`'s :math:`\matr{S}`, :math:`\tilde{\vec{g}}` the shared score less
:math:`\sum_j \matr{B}_j^{\mathsf{T}}\matr{D}_j^{-1}\vec{g}_{js}`); the result is the shared parameters, so that part
decides. The fit has converged when it is below :math:`10^{-3}` (every shared parameter's remaining step below 0.045
standard errors), whatever ended it: it stops when a step gains less than :math:`10^{-3}`, when the shared decrement
is below it, when no damped step gains (:math:`\mu > 10^8`) or after its iterations, and reports which (``gain``,
``decrement``, ``damping``, ``iterations``). A small gain alone is not a minimum: a heavily damped step gains little
far from one, and at the sum's rounding every damped step is refused. It reports both decrements, each shared
parameter's undamped step left in its standard errors, and the sum's rounding scale,
:math:`\epsilon_{32}\,(\sum_c s_c^2)^{1/2}`.

**Proof:** ``tests/theory/test_detector.py::test_deviance`` (the two forms equal; :math:`\delta` the quadratic model's
gain and half the step's squared length; its split over the spots' and the shared parameters), ``tests/theory/test_detector.py::test_deviance_code``.

**Code:** :func:`anri.calib.detector.fit_spots` (its ``_deviance``).

**Measured:** in float32, against mpmath at 30 digits over :math:`n` from :math:`10^{-2}` to :math:`10^6` and
:math:`\lambda/n` from :math:`10^{-3}` to :math:`10^3` and within :math:`10^{-6}` of 1, each cell's term errs by less
than :math:`1.3\,\epsilon_{32}\,s_c`,
:math:`s_c = |\lambda_c - n_c| + d_c` (plus :math:`|n_c\log\lambda_c|` for :math:`n_c \le 0`); the old form erred by
up to :math:`10^7\,\epsilon_{32}\,|\lambda_c - n_c|`
(``tests/theory/test_detector.py::test_deviance_code``).

The fit starts with each spot's own parameters alone, the shared ones held (their starts are rough, and a joint step from
there moves the shared ones to make up for the spots'); that warm start stops at a gain below 1 or after 30 steps, as
the joint fit moves every spot's parameters too.

**Code:** :func:`anri.calib.detector.fit_spots`; no level-2 check (a fit: tested at levels 3 and 4).

What the fit determines, and what it must be given. Three groups of terms blur a spot the same way:

- **The sensor's depth and the crystal's length along the beam** both spread a spot along its radius. On a detector
  normal to the beam, with an untruncated exponential depth of mean :math:`\ell` and a crystal of length :math:`t`:

  .. math::
      :label: det-sensor-length

      \sigma^2_{\text{sensor}} = \ell^2 \sin^2 2\theta, \qquad
      \sigma^2_{\text{length}} = \frac{t^2 \tan^2 2\theta}{12}, \qquad
      \frac{\sigma^2_{\text{sensor}}}{\sigma^2_{\text{length}}} = \frac{12\,\ell^2 \cos^2 2\theta}{t^2},

  **Proof:** ``tests/theory/test_detector.py::test_sensor_length`` (the ray meets the plane, :eq:`det-spot-move`;
  the exponential's variance; both along the radius).

  so the ratio is constant to order :math:`(2\theta)^2`, and the two cannot both be fitted. The sensor's kernel is
  given (its thickness from the detector's specification, its absorption length from tables at the energy) and the
  crystal's path length is fitted, as a function of omega.
- **An isotropic orientation spread of the crystal** (mosaic, or a wobble of the rotation axis) adds
  :math:`\sigma^2/\sin^2\eta = \sigma^2\cot^2\eta + \sigma^2` to the omega variance (:eq:`ps-omega`): the same as
  raising :math:`\sigma_z^2` and :math:`\sigma_y^2` by :math:`\sigma^2` each. Only the detector plane tells them apart,
  where it trades with the point spread's core. The calibrant is an undeformed crystal, so its spread is zero
  (an assumption the omega widths cannot test).
- **The point spread's core and the convergences** both blur a spot on the detector; most spots below the counter's
  linear range cross in a fraction of a frame, so their omega widths are hidden by the frame and their convergences
  show only in the plane. The slow spots' omega moments separate them (:eq:`det-split`), but the correlations stay
  high: on the four silicon rotations of :ref:`theory_detector_silicon` (Fisher information of the spots' second
  moments, the spots below 9.6e6 counts/s), core with :math:`\sigma_y` or :math:`\sigma_z` -0.74 to -0.92, bandwidth with
  :math:`\sigma_z` -0.81 to -0.89, condition number :math:`2 \times 10^2` to :math:`10^3`, every variance determined
  to a few percent by the counts. **Measured:** the matched spots of ma6512, ma7389 and ihma936 (54 and 72 keV).

  Where few slow spots remain below the counter's linear range, the trade is nearly flat: on ma6512 (one chord, see
  above) :math:`\sigma_y` went from 45 µrad (235 spots below 9.6e6 counts/s) to zero (174 below 3e6) and back to
  58 µrad (114 below 1e6), the core from 0.175 to 0.217 and 0.124 px, while :math:`\sigma_z`, the bandwidth and the
  wing moved by a few percent. **Measured.** The stage's ``one_convergence`` then fits one convergence for both
  directions. A ray from the point :math:`x` of a thin lens to the point :math:`y` of the sample, a distance
  :math:`z` downstream, meets it at the angle :math:`(y - x)/z`, so over a crystal larger than the beam the
  directions spread as the lens's illuminated aperture over :math:`z`, whether the sample is at the focus or not
  (only the spread at one point of the beam shrinks out of focus, and its mean direction then varies across the
  beam). A round lens (a 2D CRL) filled alike in both directions, by a beam wider than its aperture, gives
  :math:`\sigma_y = \sigma_z`. That holds for an unfocused beam onto the lens; a slit in front of it, a
  transfocator focusing upstream, or 1D lenses can break it, and it is the human's to say.

With those given, the rest is determined together. A spot's centroid :math:`\vec{c} = (s_c, f_c, \omega)` moves with
the log wavelength, the beam's direction :math:`(\beta_y, \beta_z)` and the source's place :math:`x` along a pencil
beam as :math:`\vec{u}_k = \partial\vec{c}/\partial\theta_k`, and its covariance is

.. math::
    :label: det-pencil-determines

    \matr{\Sigma}_j = \operatorname{diag}(\sigma_s^2, \sigma_f^2, 0) + \sigma_\lambda^2\,\vec{u}_{j\lambda}\vec{u}_{j\lambda}^{\mathsf{T}}
    + \sigma_y^2\,\vec{u}_{jy}\vec{u}_{jy}^{\mathsf{T}} + \sigma_z^2\,\vec{u}_{jz}\vec{u}_{jz}^{\mathsf{T}}
    + \frac{t^2}{12}\,\vec{u}_{jx}\vec{u}_{jx}^{\mathsf{T}},

**Proof:** ``tests/theory/test_detector.py::test_pencil_determines`` (one silicon crystal, 30 spots over a rotation, at
40 digits: :math:`\vec{u}` by the implicit function theorem from the peak's residual of :eq:`cal-rot-model`; the
six variances' columns of rank 6, five with one core),

linear in the six variances (the core's two, the bandwidth's, the convergences', the chord's), whose columns over a
rotation have full rank: the spots' second moments determine them jointly. The smallest singular value of the
scaled columns is :math:`5 \times 10^{-3}`, so they are determined weakly, as the correlations above say; the
stage reports how weakly on the data. A chord at several knots is local: each knot's spots determine it.

The core's mixture with the wing is shared by every spot, and the beam's terms are Gaussian, which add nothing to a
profile's cumulants above the second. Along any axis the mixture :math:`f\,N(0, w^2) + (1 - f)\,N(0, c^2)`, with
:math:`D = w^2 - c^2`, has

.. math::
    :label: det-mix-determines

    m_2 = c^2 + fD, \qquad \kappa_4 = 3f(1 - f)D^2, \qquad \kappa_6 = 15f(1 - f)(1 - 2f)D^3, \qquad
    \det\frac{\partial(m_2, \kappa_4, \kappa_6)}{\partial(c^2, D, f)} = -45f(1 - f)D^4,

**Proof:** ``tests/theory/test_detector.py::test_mixture_determines`` (the cumulants of a scale mixture of
Gaussians; a Gaussian convolved adds to :math:`m_2` only; the determinant),

so the second moments give :math:`m_2` (the core's place in :eq:`det-pencil-determines`) and the fourth and sixth
cumulants the wing and its fraction, unless the fraction is 0 or 1 or the wing is the core. A halo of computed shape
(:eq:`det-halo`) has its share alone free, which :math:`\kappa_4` gives. Not proved: the phosphor's spread by depth
(``blur``) and a taper's spread together with the rest.

**Anri's rule:** the detector stage fits the bandwidth, both convergences, the point spread (core, wing and its
fraction) and the crystal's path length along the beam at each omega (one convergence for both directions with
``one_convergence``, an assumption about the optics the human makes); it is given the sensor's kernel and takes the calibrant's orientation spread as
zero. It reports the correlations of its fitted parameters (from the Fisher information of :eq:`det-fit` at the optimum) beside
their values: a correlation near one means a systematic error in one term has moved the other. It reports too the
smallest eigenvalue of that correlation matrix and its eigenvector, the combination of parameters the data determine
least. Below :math:`10^{-6}` it says that combination is not determined (an exact null of an information summed from
float32 blocks shows at about :math:`10^{-7}`), and the parameters in it, their standard errors and the fit's
convergence are not to be quoted: a term must then be held, or the model changed, as :eq:`det-box-determines` did for
a box crystal. Below :math:`10^{-3}` (parameters correlated beyond 0.999) it says the combination is determined
weakly: the standard errors carry the correlation, but a systematic error in one of its parameters moves the others
by as much, which no standard error shows. A model's
parameters are freed only where a derivation shows the data determine them together (a numbered equation with its
proof, as :eq:`det-box-determines`), never because a residual is as large as an effect.

A shared term measured better elsewhere can be held instead (``hold``), at the parameter file's value: the bandwidth
and point spread fitted on another rotation at the same energy, or the convergence of an unfocused beam, the source's
few µrad, below what the spots resolve, set in the parameter file. **Anri's rule:** a held term is the human's, named in
the stage's options and in the parameter file's ``held``, with the fit its value came from, and its error is not in the others' standard errors. Near the optimum of the fit with every term
free, :math:`-\log L \approx \tfrac{1}{2}(\vec{\theta} - \hat{\vec{\theta}})^T \matr{\Sigma}^{-1} (\vec{\theta} -
\hat{\vec{\theta}})` (:math:`\matr{\Sigma}` its covariance, in the fit's parametrisation: the logs of the spreads); holding
the terms :math:`h` off their optimum by :math:`\vec{\delta}` moves the fitted ones :math:`f` by their regression on them:

.. math::
    :label: det-held

    \Delta\vec{\theta}_f = -\matr{\Lambda}_{ff}^{-1}\matr{\Lambda}_{fh}\,\vec{\delta}
    = \matr{\Sigma}_{fh}\matr{\Sigma}_{hh}^{-1}\,\vec{\delta},
    \qquad \matr{\Lambda} = \matr{\Sigma}^{-1}.

**Proof:** ``tests/theory/test_detector.py::test_held_shift`` (the quadratic's minimum over :math:`f` at fixed
:math:`h`, and the block inverse).

So where the data determine a held term, the same fit with it free is run beside it, and the two compared: a
correlation near one passes a held error on whole, scaled by the ratio of the standard errors.

Each spot's instantaneous peak rate is then predicted (:eq:`det-burst`) from the fit, with the frame's exposure
:math:`T` and its omega step :math:`\Delta\omega`, the rotation being at constant speed through the frame:

.. math::
    :label: det-rate

    n_j = \frac{C_j}{\sqrt{2\pi}\,\sigma_{t,j}}, \qquad \sigma_{t,j} = \sigma_{\omega,j}\,\frac{T}{\Delta\omega},

**Definition:** :math:`C_j` the counts of the spot's brightest pixel summed over its frames, in the fitted model;
:math:`\sigma_{\omega,j}` its omega spread from the fitted beam spreads (:func:`anri.fwd.render._peak_cov`). It
overstates the rate of a spot that moves across pixels while it crosses (its drift, :eq:`det-split`), never
understates it.

**Anri's rule:** the stage fits every spot, predicts :math:`n_j`, then fits again the spots with :math:`n_j` below
the detector's ``max_rate`` (its counter's linear range, :ref:`theory_detector_counting`; no default) and reports
both. The second is the result. A spot is never dropped for its fit's misfit or for what it measured, with one
exception: a spot whose model leaves its window dark (:math:`C_j \le 0`, the model at or below its background
everywhere, or not finite) has no prediction, :math:`n_j \le 0` saying nothing about its rate, and its data may be
among the brightest. It is left out of the second fit, and the stage logs how many were, and each one with its
fitted intensity and its brightest data pixel: there the rendered shape misses the window (a matched peak far from
its prediction, or a start's path length), and nothing bounds the intensity.

**Anri's rule:** ``max_rate`` is a continuous beam's. In the storage ring's 16- and 4-bunch filling modes a pixel counts
at most once per bunch (5.7 and 1.4 MHz at the ESRF) and the counting law changes; the uniform, 7/8+1 and hybrid modes
(bunches 2.84 ns apart within their trains) are quasi-continuous for the counter. The stage reads the mode from the
scan's master file and, where it is not quasi-continuous, or not recorded, refuses the detector's ``max_rate``: the
human gives the counter's linear range for that mode.

**Anri's rule:** the path length is fitted by default; the human may hold it at the crystal's given size instead
(``hold`` "length"). The fit is not convex in it, and a free length can stop in a worse optimum. **Measured:** on a
100 µm Si cube at 47.9 keV (221 spots, point spread and bandwidth held), the free single knot went to 978 µm with a
half deviance of 1.27e7; held at 100 µm, 7.08e6.

**Code:** :func:`anri.calib.detector.peak_rate`.

What is left out
----------------

- **Charge sharing between pixels** beyond the threshold at half the energy (:eq:`det-threshold` for fluorescence;
  :ref:`theory_detector_psf` for the cloud); the measured point spread stands for it.
- **The counter's response itself** (:eq:`det-count` is a model with an unknown :math:`\tau`, and the measured widening
  is not explained by it): spots above its linear range are not modelled.
- **The sensor kernel's mean shift** (:eq:`det-sensor-shift`), and the slices' shape beyond their first two moments.
- **The distortion's curvature** across a spot (first order in the map).
- **Splatting's extra variance** (:eq:`det-splat`).
- **The detector's efficiency** and gain versus angle and energy: in the relative scale.

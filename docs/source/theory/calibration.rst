.. _theory_calibration:

Calibrating the geometry
========================

The forward model and the indexer need the detector's distance, beam centre and tilts, and the wavelength. The
motors and the monochromator give a first guess, rarely good enough: a ring 0.05° off its prediction falls outside the
indexer's ring windows. Anri calibrates in two steps, as ImageD11's notebooks do [ImageD11]_: powder rings, from that
first guess to a geometry good enough to index; then the indexed scan's peaks, which separate the wavelength from the
distance and model where each peak scatters from. The parameters are ImageD11's [FABLEgeom]_ (:doc:`frames`).

Powder rings
------------

The data are a detector image: a dense powder image (e.g. a calibrant's), or a scan's sparse pixels summed over every
frame, whose spots fill the rings well enough. Each pixel above a threshold :math:`c` keeps the weight
:math:`w_p = I_p - c` and its distortion-corrected position, and its :math:`(2\theta_p, \eta_p)` is seen from the lab
origin (:eq:`dif-raytrace` inverted, :eq:`frm-eta`), as ImageD11 computes it: there is no parallax.

**Code:** :func:`anri.calib.rings.sum_frames`, :func:`anri.calib.rings.lit_pixels`,
:func:`anri.calib.rings.pixel_tth_eta`.

A phase's rings are its reflections' :math:`d^*` (:doc:`crystal`), those within ``merge`` of each other taken as one,
at :math:`2\theta_r = 2\arcsin(\lambda d^*_r / 2)` (:eq:`dif-bragg`) (``tests/theory/test_calibration.py::test_ring_ds_code``).

**Code:** :func:`anri.calib.rings.ring_ds`.

The residuals
^^^^^^^^^^^^^

Each pixel goes to the nearest ring within a tolerance :math:`t` (degrees of :math:`2\theta`), and to one of
:math:`n_\eta` sectors in :math:`\eta`. Rings closer than :math:`2\max t` to a neighbour are left out: their pixels
cannot be told apart, and each ring's profile pulls the other's mean. Each (ring, sector) :math:`(r, j)` gives one
residual, the weighted mean :math:`2\theta` of its pixels minus its ring's:

.. math::
    :label: cal-ring-residual

    \rho_{rj} = \frac{\sum_{p \in (r, j)} w_p\, 2\theta_p}{\sum_{p \in (r, j)} w_p} - 2\theta_r(\lambda).

**Definition:** the rings' residuals. ``assign`` and ``ring_offsets`` are checked against this rule, exactly, from
the pixels' angles (``tests/theory/test_calibration.py::test_ring_residual_code``).

**Code:** :func:`anri.calib.rings.assign`, :func:`anri.calib.rings.ring_offsets`.

**Anri's choice:** every sector counts once, as each peak of ImageD11's sector-by-sector peak search does, so a bright
spot does not outweigh the rest of its ring. The mean is over each pixel's exact :math:`2\theta`, so the arc's
curvature within a sector does not bias it. The weights :math:`w_p` are the pixels' counts: each is the ring's
intensity per unit :math:`(2\theta, \eta)` times the pixel's own :math:`(2\theta, \eta)` area, so the mean is the
profile's. An image holding the profile's value at each pixel's centre instead weights the outer side of a ring
more, as the pixels' :math:`(2\theta, \eta)` area grows with :math:`2\theta`, and biases the distance. Since a sector's mean is over the pixels within :math:`t`, the last
tolerance must still span a few pixels (one Eiger pixel at 150 mm is 0.03°,
``tests/theory/test_calibration.py::test_pixel_angle_quoted``).

The fit
^^^^^^^

The free parameters :math:`\vec{x}` (by default the distance, the beam centre and tilt_y, tilt_z) minimise
:math:`\sum \rho_{rj}^2` by Levenberg-Marquardt: the Gauss-Newton step from :math:`\matr{J}^T\matr{J}`, with
:math:`\matr{J} = \partial\vec{\rho} / \partial\vec{x}` from JAX's forward-mode differentiation [JAX2018]_, damped by
:math:`\mu\,\operatorname{diag}(\matr{J}^T\matr{J})`, :math:`\mu` raised tenfold until a step lowers the cost and
lowered after it. The pixels are re-assigned before every step, so each ring's window follows the ring. The fit runs in
rounds of decreasing tolerance; from the second, sectors further than ``clip`` robust standard deviations
(:math:`1.4826 = 1/\Phi^{-1}(3/4)` times the median absolute residual, ``tests/theory/test_calibration.py::test_mad_factor``) from their ring are left out (another phase, a spot on a ring's
tail). A round stops when every step is below a tenth of its parameter's error. The covariance of the free parameters
is :math:`(\matr{J}^T\matr{J})^{-1}\, \chi^2 / (N - n)`, with :math:`N` sectors and :math:`n` free parameters.
It reports the smallest eigenvalue of their correlation matrix and its eigenvector (as the detector stage does: a
combination below :math:`10^{-6}` is not determined, below :math:`10^{-3}` determined weakly,
:eq:`cal-rings-determine`).

**Code:** :func:`anri.calib.rings.fit_rings`, :func:`anri.calib.stages.stage_rings`.

**Anri's choice:** tilt_x turns the detector about the beam, after the other tilts (:eq:`frm-det`): every pixel keeps
its :math:`v_x` and :math:`v_y^2 + v_z^2`, so its :math:`2\theta`, and rings cannot fit it
(``tests/theory/test_calibration.py::test_tilt_x_moves_no_ring``, ``tests/theory/test_calibration.py::test_tilt_x_code``).
The wavelength stays as given. A ring of radius :math:`R` on an untilted detector at distance :math:`L` has
:math:`\tan 2\theta = R/L` and :math:`\sin\theta = \lambda d^*/2`. At the fit, the columns of the Jacobian for
:math:`\log L` and :math:`\log\lambda` are :math:`-\sin 2\theta\cos 2\theta` and :math:`-2\tan\theta`, in the ratio
:math:`\cos^2\theta\cos 2\theta = 1 - 3\theta^2 + O(\theta^4)`
(``tests/theory/test_calibration.py::test_rings_tie_distance_to_wavelength``): rings constrain the product
:math:`L\lambda`, separating the two only through :math:`\theta^2`, and the distance absorbs a wrong wavelength (1.8 %
in the calibration guide's phantom, +2 % in the distance). Both are left for the scan.

**What the rings determine.** At an untilted detector with the beam centre right, a pixel of a ring at
:math:`T = \tan 2\theta` in the direction :math:`\phi` from the centre (the fast axis along :math:`\cos\phi`) has

.. math::
    :label: cal-rings-determine

    \frac{\partial\,2\theta}{\partial(L, y_c, z_c, t_x, t_y, t_z)} = \cos^2 2\theta\,
    \Big(-\frac{T}{L},\ -\frac{p\cos\phi}{L},\ -\frac{p\sin\phi}{L},\ 0,\ -T^2\sin\phi,\ T^2\cos\phi\Big),

**Proof:** ``tests/theory/test_calibration.py::test_rings_determine`` (from :eq:`frm-det`, exactly; the
determinant below; the rank over sectors, exact in rationals),

with :math:`p` the pixel size. The distance is the rings' mean; each harmonic of :math:`\phi` holds a centre and a
tilt, which differ only by :math:`T^2`: over two rings their determinant is
:math:`(p/L)\cos^2 2\theta_1\cos^2 2\theta_2\,(T_2^2 - T_1^2)`. So the five free parameters are determined, rank 5,
by two rings or more at different :math:`2\theta`, and one ring leaves two combinations of centre and tilt
(rank 3; a tilted detector's ellipse breaks them by terms of the tilts' order). At small angles the rings' :math:`T^2` are all small and close (:math:`T^2 < 0.03` below
:math:`2\theta = 10°`), so a tilt :math:`\tau` is nearly a centre shift of :math:`L T^2 \tau / p` pixels: the rings
determine the tilts poorly at high energy, and the fit reports it (below).

Searching before fitting
^^^^^^^^^^^^^^^^^^^^^^^^

Assigning pixels to rings only works from a start within about one ring gap, and the motors' centre can be 100 pixels
off. So two searches come first, neither of which assigns rings.

**The centre.** About the true centre every ring is a circle (to the small ellipticity the tilts give it), so the
histogram :math:`H_k(\vec{c})` of the pixels' radii about a trial centre :math:`\vec{c}`, weighted by
:math:`\sqrt{w_p}`, is most peaked there, whatever the distance and the rings:

.. math::
    :label: cal-centre

    \hat{\vec{c}} = \arg\max_{\vec{c}} \sum_k H_k(\vec{c})^2.

**Definition:** Anri's centre search.

It is searched on grids of 8, 2 and 0.5 pixels (bins of half the grid step), each around the best of the last, the
first reaching ``max_shift`` pixels from the start.

**Code:** :func:`anri.calib.rings.find_centre`.

**The distance.** With the centre found, a pixel at :math:`2\theta_p` seen from the starting distance :math:`L_0`
is at :math:`u_p = \tan 2\theta_p` in units of :math:`L_0`; from a distance :math:`L`, ring :math:`r` falls at
:math:`u = \tan(2\theta_r)\,L/L_0`. Each trial :math:`L` scores the weight its ring windows catch, less what a flat
background of the same total would put in them:

.. math::
    :label: cal-distance

    s(L) = \sum_r \left[\sum_{p:\ u_p \in W_r(L)} \sqrt{w_p} \;-\; \bar{w}\, |W_r(L)| \right], \qquad
    W_r(L) = \frac{L}{L_0}\left[\tan(2\theta_r - t),\ \tan(2\theta_r + t)\right],

**Definition:** Anri's distance search, for an untilted detector.

over the rings whose windows lie within the pixels' range of :math:`u`, with :math:`\bar{w}` the summed
:math:`\sqrt{w_p}` per unit :math:`u` over that range. :math:`L/L_0` runs over ``span`` in logarithmic steps that move
the outermost ring by about a quarter of :math:`t`.

**Code:** :func:`anri.calib.rings.find_distance`.

**Anri's choice:** the square root of the intensity, in both searches, so that a few strong spots do not decide. Two
peaks of :math:`s(L)` of similar height mean the rings could be matched one ring off.

The scan's peaks
----------------

With the sample indexed (the fit stage's map, :doc:`likelihood`), each peak can be matched to an orientation and a
reflection, and the geometry fitted to the peaks' :math:`(s_c, f_c, \omega)`. The peaks are ImageD11's 2D peaks,
merged into one per 4D label and dty row: their intensity-weighted :math:`(s_c, f_c, \omega, \text{dty})`. Merging
within a row averages over the energy band (each frame of a rocking peak diffracts a different part of it) and keeps
each row's scattering origin.

**Code:** :func:`anri.io.imaged11.read_peaks`.

Matching, with parallax
^^^^^^^^^^^^^^^^^^^^^^^

In a scan the beam crosses a large grain at a different place in every row, so a peak's scattering origin, and with it
its :math:`\vec{g}`, depends on where along the beam it came from: the parallax a single-grain fit (ImageD11's
``makemap``, ``refine_em``) cannot model. The beam's centre line at the peak's dty and :math:`\omega` is sampled at
every voxel it crosses, :math:`\vec{v}_t` in the sample frame (:eq:`frm-stack` inverted). From each, the peak's
pixel gives :math:`\vec{k}_{\text{out}}` and so :math:`\vec{g}_t = \vec{k}_{\text{out}} - \vec{k}_{\text{in}}`
(:eq:`dif-laue`), and each orientation :math:`o` the voxel holds (occupancies above ``min_occ`` times the map's
largest) gives the peak's Miller indices :math:`\vec{h}_{to} = \text{UBI}_o\, \vec{g}_t`. The match is

.. math::
    :label: cal-match

    (\hat{t}, \hat{o}) = \arg\min_{t, o} \left|\vec{h}_{to} - \operatorname{round}(\vec{h}_{to})\right|,

**Definition:** Anri's matching of a peak to an orientation, a reflection and a point along the beam.

the reflection :math:`\operatorname{round}(\vec{h}_{\hat{t}\hat{o}})`, and the origin the occupancy-weighted mean of the
points along the line where :math:`\hat{o}` is held. Of each round's matches, those within its tolerance are kept, one
peak per (orientation, reflection, branch, dty row), the best matched; the branch is the one whose predicted
:math:`\omega` is nearer.

**Code:** :func:`anri.calib.fit.match`, :func:`anri.calib.fit.calibrate`.

The fit
^^^^^^^

Each kept peak gives three residuals, observed minus predicted (:func:`anri.fwd.peak.get_centroid`, the forward
model's own centroid, :doc:`diffraction`), in units of the round's robust standard deviations
:math:`\vec{\sigma} = 1.4826 \operatorname{MAD}` of each:

.. math::
    :label: cal-scan-residual

    \vec{\rho}_i = \frac{(s_c, f_c, \omega)_i - \vec{c}\left(s\,\text{UBI}_{o}\, \matr{R}(\vec{a}_o)^T,\ \vec{v}_i,
    \vec{h}_i;\ \vec{x}\right)}{\vec{\sigma}},

**Definition:** the scan's residuals.

with :math:`\vec{x}` the free geometry, :math:`s` the lattice scale, and :math:`\matr{R}(\vec{a}_o)` a small rotation
of orientation :math:`o` (a Rodrigues vector, refitted with the geometry). Peaks beyond ``clip`` :math:`\sigma` are
left out. The Gauss-Newton normal equations have a block per orientation, coupled only through :math:`\vec{x}`:
each orientation's rotation moves only its own peaks. Each orientation's :math:`3 \times 3` block is eliminated (a
Schur complement), leaving a system the size of :math:`\vec{x}`:

.. math::
    :label: cal-schur

    \matr{S} = \matr{H}_{xx} - \sum_o \matr{H}_{xo} \matr{H}_{oo}^{-1} \matr{H}_{ox}, \qquad
    \matr{S}\, \Delta\vec{x} = -\vec{b}_x + \sum_o \matr{H}_{xo} \matr{H}_{oo}^{-1} \vec{b}_o, \qquad
    \Delta\vec{a}_o = -\matr{H}_{oo}^{-1}\left(\vec{b}_o + \matr{H}_{ox} \Delta\vec{x}\right),

the same step as solving for everything together, damped as above (Levenberg-Marquardt: :math:`\mu` times the diagonal
of both blocks, and :math:`16\epsilon\operatorname{tr}\matr{H}_{oo}` added to each orientation's diagonal, the block's own
rounding (:math:`\epsilon` float64's), so that an orientation with too few peaks stays invertible without moving a
determined step).

**Proof:** ``tests/theory/test_calibration.py::test_schur_step``, ``tests/theory/test_calibration.py::test_schur_code``.

The covariance of the free parameters is :math:`\matr{S}^{-1}\, \chi^2 / (3N - n - 3G)`, with :math:`N` peaks and :math:`G` orientations.
The fit reports the smallest eigenvalue of their correlation matrix and its eigenvector, from :math:`\matr{S}` (a
combination below :math:`10^{-6}` is not determined, below :math:`10^{-3}` determined weakly).

**Code:** :func:`anri.calib.fit.fit_geometry`.

**What the scan separates.** Bragg's law and the Ewald condition depend on the wavelength and the lattice only through
:math:`\lambda / d`: scaling :math:`\vec{g}` and :math:`\vec{k}` together leaves :eq:`dif-ewald` unchanged. With
:math:`\vec{k}_{\text{in}} = \hat{k}/\lambda` and :math:`\vec{g} = \vec{G}/s` (lattice scale :math:`s`), the condition
times :math:`\lambda^2` is :math:`2t\,\hat{k}\cdot\vec{G} + t^2|\vec{G}|^2` with :math:`t = \lambda/s`, and the diffracted
direction is :math:`\hat{k} + t\vec{G}` (``tests/theory/test_calibration.py::test_wavelength_lattice_gauge``). So the
wavelength and the lattice scale cannot both be free: a calibrant (a certified lattice) frees the wavelength, any other
sample (a known energy) the lattice scale. The distance is no longer tied to the wavelength as it was by the rings: a
peak's :math:`\omega` fixes its :math:`\theta` through the Ewald condition, whatever the distance, and its radius on
the detector then fixes the distance.

**Where the scattering starts: a gauge.** A peak's :math:`\omega` solves the Ewald condition for :math:`\vec{g}`
(:eq:`dif-ewald`), which does not involve where the peak scatters from. Its pixel (:eq:`dif-raytrace`) depends on
the origin :math:`\vec{o}` and the detector's pixel (0, 0) at :math:`\vec{d}_0` only through :math:`\vec{d}_0 -
\vec{o}`, so moving both by one lab vector :math:`\vec{\delta}` leaves :math:`(s_c, f_c, \omega)` unchanged:

.. math::
    :label: cal-origin-gauge

    \vec{c}\left(\vec{o} + \vec{\delta};\ \vec{d}_0 + \vec{\delta}\right) = \vec{c}\left(\vec{o};\ \vec{d}_0\right).

**Proof:** ``tests/theory/test_calibration.py::test_origin_gauge``, ``tests/theory/test_calibration.py::test_origin_gauge_code``.

The distance and the beam centre move :math:`\vec{d}_0` along three independent directions (:eq:`frm-det`: :math:`L`
along the beam, :math:`z_{\text{center}}` and :math:`y_{\text{center}}` along the tilted detector's two pixel
axes), so any constant lab shift of every peak's origin is the same as a change of the distance
and centre, and no peak can tell them apart. Two such shifts are constant in the lab: one along the rotation axis
(a grain's height, ImageD11's ``t_z``) and one across the beam (y0, for a single rotation). Anri fixes both by the
beam: a pencil beam scatters only where it passes, so the origins lie on the beam's centre line, at its height, and
the beam centre is where the beam meets the detector. A geometry fixed this way transfers to every sample the same
beam crosses. ImageD11's single-grain fit puts the origin at the grain's centre instead, so its beam centre carries
that grain's height off the beam.

**Translation.** A shift :math:`\vec{t} = (t_x, t_y, 0)` of every origin in the sample frame turns with
:math:`\omega`, so it is not constant in the lab, and the peaks determine it:

.. math::
    :label: cal-translation

    \vec{v}_i \to \vec{v}_i + \vec{t},

**Definition:** the free translation ``t_x``, ``t_y`` of the origins (sample frame, as dty), off by default.

ImageD11's grain translation for a single rotation (``makemap``), for a calibrant held off the rotation axis. It is
the limit of a beam wider than the crystal, which scatters from all of it; a beam narrower than the crystal scatters
from the middle of its path through it, which :eq:`cal-match` gives from a map of the crystal's cross-section. In a
scan the voxels' positions come from dty, so a translation of the whole map is not left free there.

**Code:** :func:`anri.calib.fit.fit_geometry`, :func:`anri.calib.fit.calibrate`.

**Rounds.** Each round matches every peak again with the latest geometry and orientations, with its own tolerance, so
the tolerances can shrink from round to round. After the listed ones the last is repeated (at most ``extra_rounds``
times) while a round still moves a free parameter by more than its standard deviation; if it still does, the quoted
errors are too small, and the stage warns.

**Code:** :func:`anri.calib.fit.calibrate`, :func:`anri.calib.stages.stage_fit`.

**Anri's choice:** for calibrants and little-deformed samples only. Each peak goes to the orientation that predicts it
best at the current geometry, so where a voxel holds orientations closer together than the geometry's error (cells,
subgrains, orientations refined off the grid, :doc:`localsearch`), the matching absorbs part of that error and each round
closes only part of the gap: on the 316L phantom's cells the distance was still :math:`6 \times 10^{-4}` out after ten
rounds. The stage refuses a fit of refined orientations: index with ``--refine-to 0 --levels 0``.

The strain left
^^^^^^^^^^^^^^^

With the geometry fixed, each orientation with at least ``min_peaks`` peaks gets its lattice freed: six strains as well
as its rotation, :math:`\text{UBI} \to \text{UBI}\,\matr{R}(\vec{a})^T(\matr{I} + \matr{E})` with :math:`\matr{E}`
symmetric. Its strain from the reference lattice :math:`\matr{B}` (scaled by :math:`s`) is then read from
:math:`\matr{K} = \matr{B}\,\text{UBI} = \matr{U}^T(\matr{I} + \matr{E})`:

.. math::
    :label: cal-strain

    \matr{I} + \matr{E} = \left(\matr{K}^T\matr{K}\right)^{1/2}, \qquad
    \varepsilon_{\text{h}} = \tfrac{1}{3}\operatorname{tr}\matr{E}, \qquad
    \matr{E}_{\text{dev}} = \matr{E} - \varepsilon_{\text{h}}\matr{I},

in the sample frame: :math:`\matr{K}^T\matr{K} = (\matr{I} + \matr{E})^2` for any rotation, and :math:`\matr{I} +
\matr{E}` is its positive square root.

**Proof:** ``tests/theory/test_calibration.py::test_strain_from_ubi``, ``tests/theory/test_calibration.py::test_strain_code``,
``tests/theory/test_calibration.py::test_split_strain``, ``tests/theory/test_calibration.py::test_split_strain_code``.

On a strain-free calibrant a right geometry leaves only noise, as ImageD11's silicon notebook
estimates its precision. A deviatoric strain shared by every orientation (its peak-weighted mean) points to the tilts or
the centre; a hydrostatic one to the wavelength or the distance against the reference lattice. The ratio of
:math:`\chi^2` with free lattices to that without tells how much of the misfit the strains explain.

**Code:** :func:`anri.calib.fit.strain_left`, :func:`anri.calib.fit.lattice_strain`,
:func:`anri.calib.fit.split_strain`. ``strain_left`` is a fit (a lattice per grain, by least squares), so it has no
code check of its own; its parts, the strain and its split, are checked above.

A single rotation
-----------------

A calibrant or a sample turned once in the beam, with dty fixed: a single crystal in a focused beam (a silicon cube),
or many grains in a box beam (3DXRD), as ImageD11's TDXRD calibration notebook calibrates. The peaks are ImageD11's,
merged per 4D label (:func:`anri.io.imaged11.read_peaks`), corrected with the parameter file's distortion. The
strongest of each ring (a fraction of its peaks, by intensity) are indexed into grains (``ImageD11.indexing``); each
grain :math:`g` then has an orientation, at the reference lattice scaled by :math:`s`, and a translation
:math:`\vec{t}_g` in the sample frame: every peak of the grain scatters from its centre,

.. math::
    :label: cal-rot-model

    \vec{\rho}_i = \frac{(s_c, f_c, \omega)_i - \vec{c}\left(s\,\text{UBI}_{g}\, \matr{R}(\vec{a}_g)^T,\ \vec{t}_g,
    \vec{h}_i;\ \vec{x}\right)}{\vec{\sigma}},

**Definition:** the residuals of a single rotation (:eq:`cal-scan-residual` with the origin the grain's translation).

the limit of a beam wider than each grain (:eq:`cal-translation`). Each peak is matched to the grain and reflection
whose :math:`(h, k, l)` from it are nearest integers, as :eq:`cal-match` does along a beam.

**What a rotation separates.** A translation along the rotation axis :math:`\hat{a}` (sample frame) stays where it is
in the lab as :math:`\omega` turns, :math:`\matr{R}(\hat{a}, \omega)\,\delta\hat{a} = \delta\hat{a}`, so moving every
grain by :math:`\delta\hat{a}` is a constant lab shift of every origin: by :eq:`cal-origin-gauge` the same as moving
the detector, which no peak can tell. A translation across the axis turns with :math:`\omega` and is not:

.. math::
    :label: cal-rot-gauge

    \frac{\partial}{\partial\omega}\left[\matr{R}(\hat{a}, \omega)\,\delta\hat{a}\right] = 0, \qquad
    \frac{\partial}{\partial\omega}\left[\matr{R}(\hat{a}, \omega)\,\vec{d}\,\right] = \hat{a} \times
    \matr{R}(\hat{a}, \omega)\,\vec{d} \ne 0 \quad (\vec{d} \perp \hat{a},\ \vec{d} \ne 0).

**Proof:** ``tests/theory/test_calibration.py::test_rotation_gauge``, ``tests/theory/test_calibration.py::test_rotation_gauge_code``.

So each grain's position across the axis is determined, and so is each grain's height relative to the others, but
not their common height: it trades with the beam centre (and the distance, through the tilts).

**Anri's choice:** the grains' mean height along the axis is the beam's, :math:`\sum_g \vec{t}_g \cdot \hat{a} = 0`,
so the beam centre is where the beam meets the detector, as for a scan. If the illuminated grains' mean height is in
truth :math:`h` off the beam's centre line, the beam centre takes up :math:`h` (about :math:`h / p_z` pixels for a
detector across the beam), and a sample at the beam's height is then predicted :math:`h` off. One crystal in a beam
narrower than it (the silicon cube in a focused beam) scatters at the beam's height: its height is held at 0, and only
its position across the axis is free.

**Where the axis is.** dty moves the axis, and every origin with it, across the beam: with dty fixed, its offset
from y0 is a constant lab shift of every origin, which only the beam centre takes up (:eq:`cal-origin-gauge`), so
a single rotation cannot fix y0 either. Anri's choice puts the axis on the beam, at the scan's own dty reading
:math:`d`, unless the parameter file gives y0:

.. math::
    :label: cal-rot-y0

    y_0 = d \quad \text{(the parameter file's } y_0 \text{ where it gives one)}.

**Definition:** anri's gauge for a single rotation. It must be chosen, not left at 0: the gauge is exact for a
shift the beam centre can take up, but a stage's reading is often far from its zero. ID11's TDXRD ``diffty`` reads
14.3039 mm with the axis in the beam; with y0 = 0 every origin would be 14 mm off the beam, the start would match no
peak, and the beam centre would move some 310 pixels of 46.2 µm to take it up. At NSCOPE ``dty`` reads 0 and the two
choices agree. The rotation's file stores the y0 used as the ``dty`` stage's offset, which the detector stage reads.

**The fit.** Each grain's rotation and position across the axis (five numbers) are its own block, eliminated as in
:eq:`cal-schur`. The heights are coupled by the choice above, so they are free numbers of the shared system (one per
grain but the last, whose height is minus their sum), with the geometry. A calibrant frees the wavelength, any other
sample the lattice scale (:eq:`dif-ewald`, "What the scan separates" above); the goniometer's offsets stay
fixed unless asked for ("The goniometer's offsets", below).

**What a rotation determines.** With the geometry, the wavelength, the lattice scale and every grain's rotation and
translation free, the residuals' Jacobian :math:`\matr{J}` (its rank the data's, by the implicit function theorem:
each peak's :math:`(s_c, f_c, \omega)` and its Miller indices determine each other) has

.. math::
    :label: cal-rot-determines

    \operatorname{rank}\matr{J} = n - 2, \qquad \ker\matr{J} = \operatorname{span}\{(\delta\lambda, \delta s) \propto
    (\lambda, s),\ \ \delta t_{g,z} = \delta \text{ for every } g \text{ with } \delta\vec{d}_0 = \delta\hat{z}\},

**Proof:** ``tests/theory/test_calibration.py::test_rotation_determines`` (three silicon grains, 24 peaks, at 40
digits: the two vectors are null to :math:`10^{-35}`, the next singular value of the scaled columns
:math:`6 \times 10^{-2}`; the fit's parametrisation, and one crystal with its height held, of full rank),

the two gauges above (:eq:`dif-ewald`, :eq:`cal-origin-gauge`), each removed by Anri's choices (the wavelength or the
scale held; the heights' mean held). Nothing else is free of the data: tilt_x, which no ring sees, is determined
by the peaks' omegas. The weakest combination left is the distance against the wavelength (and the scale), which
only the omegas separate. On the Frelon's silicon rotation (ma6512) their correlation is -0.9993 (the correlation
matrix's smallest eigenvalue :math:`7 \times 10^{-4}`): each is known to :math:`1.6 \times 10^{-4}`, but a
systematic error of the omegas moves them together. **Measured.** The scan's fit (:eq:`cal-scan-residual`) frees a subset of these (the heights and the scale
held, the origins given), so with its origins at these grains' centres it is of full rank too; origins elsewhere
along the beam are not proved here. The fit reports its correlation matrix's smallest eigenvalue and eigenvector, as above.

**Code:** :func:`anri.calib.fit.match_grains`, :func:`anri.calib.fit.fit_grains`, :func:`anri.calib.stages.stage_rotation`.

**The goniometer's offsets.** Each stage of an instrument reads its motor plus an offset (:doc:`parameters`, "The
stages of an instrument"), and the scan's frame is built from them (:eq:`frm-reduce`). Which offsets a single rotation
determines follows from what each does to the peaks. A stage above ω moves or turns every grain with it: each grain's
own rotation and translation take it up. Below ω, with dty fixed, a translation moves every origin by one lab shift,
which the detector takes up (:eq:`cal-origin-gauge`); a turn about ω's own axis is ω's offset, which each grain's
rotation takes up; a turn about the beam turns the axis and the detector together about the beam, which the detector's
tilt_x takes up (ImageD11's chi: anri's lab has none, :eq:`par-lab`). The turn about the third direction,
:math:`\hat{a}_\omega \times \hat{x}_l` (the wedge: about :math:`\hat{y}_l` on ID11 and ID03), tilts the axis toward
the beam, which nothing else does. For one crystal its height held, the geometry with the wavelength free, and the
offsets :math:`(l_y, l_z, w_y, w_x, w_z)` of translations along y and z and rotations about y, x and z below ω, the
residuals' Jacobian has

.. math::
    :label: cal-rot-offsets

    \ker\matr{J} = \operatorname{span}\big\{(\delta l_y = 1,\ \delta\vec{x}_{\det}(\hat{y})),\ \
    (\delta l_z = 1,\ \delta\vec{x}_{\det}(\hat{z})),\ \ (\delta w_x = 1,\ \delta t_x = 1),\ \
    (\delta w_z = 1,\ \delta a_z = -\tfrac{1}{2},\ \delta\vec{t} = (t_y, -t_x, 0))\big\}

**Proof:** ``tests/theory/test_calibration.py::test_rotation_offsets`` (40 digits: the four vectors null to
:math:`10^{-35}`, the next singular value :math:`5 \times 10^{-2}`, the distance against the wavelength as without the
offsets; with the four held, of full rank),

with :math:`\delta\vec{x}_{\det}(\hat{e})` the distance and beam centre moved for a lab shift :math:`\hat{e}`
(:eq:`cal-origin-gauge`); the last is the crystal turned back about the axis (Rodrigues :math:`\vec{a}`) with its
centre :math:`\vec{t}`. So the wedge alone is determined: it moves each
peak's ω by :math:`\delta\omega = (g_z / g_y)\,\delta w_y`, about :math:`-\cot\eta\,\delta w_y` (:math:`\vec{g}` in the
lab), the same at every ω, where a grain's rotation gives a term that turns with ω. Spots near the axis (small
:math:`|\sin\eta|`) measure it most, and a wavelength error, :math:`\propto 1 / \sin\eta`, differs from it. **Measured:**
on the Frelon's silicon rotation (ma6512) the ω residuals of 424 peaks go as :math:`\cot\eta` with slope
:math:`-0.0060 \pm 0.0013°` (the :math:`1 / \sin\eta` term null), and a wedge of :math:`+0.006°` removes it; it trades
with the distance (60 µm, two standard errors, for :math:`-0.006°`).

**Anri's choice: which offsets are fitted.** Given ``offsets``, the fit frees, beside its own free set :math:`F` (the
geometry, the wavelength or the scale, and the heights, :eq:`cal-rot-gauge`), the offsets the data determine, and
holds the rest at their values. The offsets are taken in the stack's order from the floor up, and an offset is kept
if, with :math:`F` and the offsets kept so far, the reduced information (:eq:`cal-schur`) still determines every
combination:

.. math::
    :label: cal-offsets-select

    K \leftarrow K \cup \{c\} \quad \text{if} \quad \lambda_{\min}\big(\matr{C}_{F \cup K \cup \{c\}}\big) \ge
    \lambda_0, \qquad \matr{C} = \matr{D}^{-1}\matr{S}\matr{D}^{-1},\ \ \matr{D} =
    \operatorname{diag}(\matr{J}_x^T\matr{J}_x)^{1/2},

with :math:`\matr{S}` the Schur complement over :math:`F` and every offset at the start, :math:`\matr{J}_x` their
columns of the Jacobian before the grains are eliminated, and :math:`\lambda_0` the smallest eigenvalue anri calls
determined (:data:`anri.maths.utils.EIGEN_ZERO`). The scale is the information before the elimination, not
:math:`\matr{S}`'s own diagonal: an offset that only a grain's parameters take up (ω's, a stage above ω) has its
diagonal of :math:`\matr{S}` at the rounding of the elimination, which its own scaling would raise back to 1. A combination several stages make
(two tilts about one direction below ω) is so carried by the lowest of them. An offset is held if it is a gauge of
:math:`F`: the detector, the wavelength and the grains are fitted first, so tilt_x carries the turn about the beam and
the grains ω's offset. The gauges are exact symmetries of the model, the same at every value of the parameters, so the
choice made at the start holds for the fit. A determined offset may still be weak: the fit's correlation report shows
it beside :math:`F` (:eq:`cal-rot-determines`). A scan stepping dty would determine dty's offset too; a single rotation
keeps dty fixed. Each offset held is logged with what it trades with.

**Definition:** anri's choice: a selection, with no code check of its own; ``tests/unit/calib/test_calib.py::TestCalibrateGrains::test_offsets`` offers every offset of NSCOPE's stack and checks that the wedge alone is fitted and recovered, chi held as tilt_x's partner.

**Code:** :func:`anri.calib.fit.select_offsets`, :func:`anri.calib.fit.calibrate_grains`.

Remaking a calibration
----------------------

``python -m anri.calib pars`` writes a rings or calibration file as ImageD11 parameter files, and its ``pars.json``
names the file it came from. The indexer's histogram stage, given that ``pars.json``, records the file as its source,
so the provenance of a calibration runs back through the indexing and the rings to the dataset, and the commands that
remake it can be read off its chain.

**Code:** :func:`anri.calib.stages.write_pars`, :func:`anri.calib.stages.commands`.

What is left out
----------------

- **Wedge, chi and y0** stay as they were indexed unless the fit is given ``offsets`` (:eq:`cal-offsets-select`):
  then the wedge is fitted, chi and y0 held. A trend of the residuals against :math:`\omega` or dty points to them. For a single rotation y0 is part of the gauge (:eq:`cal-origin-gauge`): it moves only the beam centre, and
  is the scan's dty reading where the parameter file gives none (:eq:`cal-rot-y0`).
- **Detector distortion** is not fitted: the pixels and peaks are corrected by ImageD11's spatial correction first.
- **Parallax in the rings**: each pixel's :math:`2\theta` is seen from the lab origin. A large sample widens the
  rings, and the scan's fit, which models where each peak scatters from, then corrects what is left.
- **The map's layers**: the beam's centre line is sampled in one layer (a 2D map of columns).
- **Each peak's own precision**: one standard deviation per component and round for every peak, not a weight per
  peak from its intensity or width.
- **Deformed samples**: their geometry is refined with their strains, which this calibration does not do.

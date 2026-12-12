.. _theory_indexing:

Indexing as tomography
======================

The indexer finds, from the data alone, which orientations each voxel of a scanning 3DXRD map holds and how much of
each. This chapter sets up the model it fits; :doc:`search` chooses the orientations it may use, :doc:`likelihood`
fits it, :doc:`localsearch` refines the orientations off the grid and fits coarse to fine, and :doc:`populations` reads the result.

What a voxel is
---------------

At the scales that matter (voxels of 0.1-1 µm, rays tens to hundreds of µm long), a voxel's orientation distribution is
a small mixture of populations: dislocation cells, twin domains, martensite variants, each nearly constant with a small
spread. In copper strained by 3-4 % in tension, for example, nearly dislocation-free subgrains of 1-3 µm give sharp
peaks, misoriented by hundredths of a degree, on a diffuse cloud from the dislocation walls between them; the
subgrains resolved held at least 30 % of the volume [Jakobsen2006]_. Those sharp sub-spots were seen at an angular
resolution of 0.004° with a 14 µm beam; at ordinary resolution they blur into one smeared peak.

Anri therefore represents each voxel :math:`v` by occupancies :math:`f_{vq} \ge 0` of a list of orientations :math:`q`,
and fits every voxel independently of its neighbours' values.

**Anri's choice:** no coupling between voxels: no smoothness, total variation or basis-function prior on orientation.
Such priors suppress exactly the local variation Anri exists to measure, as averaging each voxel over the rays through
it does. What the data cannot resolve is reported as a mean and a spread (:doc:`populations`), not smoothed away.
The coarse-to-fine levels still couple voxels through the support and the start of the last level's fit; those
couplings are written out, as filters, in :doc:`localsearch`.

The linear model
----------------

A pencil beam at one (dty, omega) lights a line of voxels. The detector sums what they diffract. So the data are
linear in the sample's density over position and orientation [Hayashi2015]_ [Poulsen2004]_:

.. math::
    :label: idx-linear

    \mu_b = \sum_{v, q} A_{b, vq}\, f_{vq},

where :math:`\mu_b` is the expected intensity in a data bin :math:`b` and :math:`A_{b, vq}` is how much of a unit occupancy of
orientation :math:`q` in voxel :math:`v` lands in it. Fitting all voxels jointly is a tomography: one image never says which voxel
along the ray made which part of a peak; only consistency across rows (dty) and across omega places it.

**Cited:** [Hayashi2015]_ [Poulsen2004]_; :math:`A` is Anri's, below.

The histogram
-------------

Fitting at pixel level for every trial orientation would be too slow, so the sparse pixels are reduced once to a
histogram over rings, :math:`\eta`, omega and dty rows:

.. math::
    :label: idx-histogram

    H[r, e, o, k] = \sum_{\text{pixels in bin}} I_{\text{pixel}},

at the scale of the orientation grid: a row-summed "lit" histogram for the search, by default of 0.5° in :math:`\eta`
and 0.25° in omega, and for the fit bins a whole number of lit bins wide, by default 2 × 4 (1° × 1°). The
histogram stage's options set both (``--bins``, ``--fit-factor``; 360° must be a whole number of fit bins in
:math:`\eta`), and its file records them in its scan, which every later stage reads. Each pixel's :math:`(2\theta, \eta)` is computed from the lab origin (no
parallax), and the pixel goes to the nearest ring if within that ring's tolerance.

**Definition:** the histogram the indexer fits, in place of the pixels. Its bins: :math:`\eta` bin
:math:`\lfloor(\eta + 180°)/b_\eta\rfloor \bmod n_\eta`, omega bin :math:`\lfloor(\omega - \omega_0)/b_\omega\rfloor` on the scan
(``tests/theory/test_indexing.py::test_pixel_angles_code``, ``tests/theory/test_indexing.py::test_histogram_code``).

**Omega bins are whole frames.** A pixel's omega is its frame's centre, so a frame's light goes whole to the bin
holding its centre, while the model puts light in a bin by where in omega it falls (:eq:`idx-bilinear`). The two
agree only where each frame's omega lies within its bin. A frame that straddles a bin edge puts the light it recorded
beyond the edge in the wrong bin: with frames of 0.2° and bins of 0.25°, the frame over [0.4°, 0.6°) goes whole to the
bin [0.5°, 0.75°), half of its omega outside it. The histogram's omega bin is therefore made a whole number of
frames, from the width asked for, :math:`b`, and the frames' step :math:`h` (the cells they tile, :eq:`ps-edges`), with
the first bin starting at the first frame's start :math:`\omega_0` (the fit's bins keep the width asked, in whole bins); and with each frame's own range
:math:`[a_j, b_j)` (:eq:`ps-frame-range`) and bin :math:`o_j`, the light recorded beyond the bins' edges reaches at most

.. math::
    :label: idx-frames

    b_\omega = \max\big(1, \operatorname{round}(b/h)\big)\,h, \qquad
    d = \max_j \max\big(\omega_0 + o_j b_\omega - a_j,\; b_j - \omega_0 - (o_j + 1) b_\omega,\; 0\big).

Frames that tile the scan on the bins' grid (:math:`a_j = \omega_0 + jh`, :math:`b_j = a_j + h`) have :math:`d = 0`:
frame :math:`j`'s centre is in bin :math:`\lfloor (j + \tfrac{1}{2})/k \rfloor = \lfloor j/k \rfloor`, which spans frames
:math:`k\lfloor j/k\rfloor` to :math:`k\lfloor j/k\rfloor + k - 1`. An interlaced scan's second pass, shifted by
:math:`s` from the gaps it fills (ID11's ``finterlaced``, ``shift_pos``), has :math:`d = s`: 0.014° on frames of
0.2°, 7 % of a bin of one frame and 1.4 % of a fit bin of 1°. ImageD11's uniform bins (``obinedges``) record the
second pass's frames as filling the gaps exactly; anri uses each frame's recorded range where the scan has one.

**Definition:** which bin holds a frame's light; :math:`d` bounds the omega by which the histogram misplaces it, against
the model's bins. Proved by ``tests/theory/test_indexing.py::test_frame_bins`` (tiling frames, exactly) and checked
against the code by ``tests/theory/test_indexing.py::test_frame_bins_code`` (an interlaced scan, :math:`d = s`).

**Code:** :func:`anri.index.data.frame_bins`, :func:`anri.index.stages.stage_histogram` (its omega bins; it logs
:math:`d`).

**Code:** :func:`anri.index.data.pixel_angles`, :func:`anri.index.data.histogram`,
:func:`anri.index.data.histogram_pixels`.

**Ring tolerances** are measured from the data, not assumed: each ring's :math:`2\theta` profile is taken within half
the gap to its neighbours (for the end rings at most ``max_hw``), its background (the median of the
window's outer fifth) removed, and the tolerance is the distance from the ring's position to its centroid plus the
half-width that holds 95 % of its net intensity, plus half a profile bin (a bin's intensity may sit anywhere within it).
This sums everything that widens a ring: parallax (sample size over distance), strain, and detector distortion. The
rule is checked exactly, in rationals (``tests/theory/test_indexing.py::test_ring_widths_code``).

**Code:** :func:`anri.index.data.ring_profile`, :func:`anri.index.data.ring_widths`.

**Anri's choice:** a histogram loses the shape of each peak within a bin, and parallax. It keeps the information the
search and the occupancy fit need at the scale of a 1-3° orientation grid, and makes them cheap enough to run on every
voxel of a 3000 × 3000 map.

The system matrix
-----------------

For voxel :math:`v` at sample position :math:`\vec{v}_s` and orientation :math:`q`, every prediction :math:`j` (reflection and branch,
:doc:`diffraction`) gives an :math:`(\eta_j, \omega_j)` and a weight

.. math::
    :label: idx-weight

    w_j = L_j\, P_j\, |F_j|^2\; c_{r(j), e}\; T_{vj},

the Lorentz and polarisation factors (:eq:`int-lorentz`, :eq:`int-pol`), the structure factor scaled to a mean of 1,
the measured share :math:`c` of that ring's detector area in that :math:`\eta` bin (0 on module gaps, masked pixels and off the
detector; :func:`anri.index.data.detector_coverage`), and with absorption the transmission along the incoming and
diffracted paths (:eq:`int-absorption`). :math:`L_j` and :math:`P_j` are the physics; data simulated without one or
both (e.g. without a Lorentz factor) are fitted with them set to 1, by the histogram stage's ``--intensity``
(``polarisation``: :math:`L_j = 1`; ``none``: both), recorded in its file for the later stages. The prediction's
weight is shared:

- over the 2 × 2 nearest (:math:`\eta`, omega) bins, bilinearly (:eq:`idx-bilinear`);
- over dty rows by where the voxel is at that omega (:eq:`dif-dty`): either linearly between the two nearest rows,
  or, given the beam's width, by the beam profile integrated over the voxel's chord in each row
  (:eq:`int-profile`, the same function the renderer uses), each row weighted by its exposure.

With a beam profile a row :math:`k` takes :math:`(\Delta y / v^2)\, W((k - f_k)\Delta y, \omega - \psi)` (:eq:`int-chord`),
:math:`f_k` the voxel's fractional row from :eq:`dif-dty`, over the :math:`2\lceil(3\sigma + w/2 + v/\sqrt{2})/\Delta y\rceil + 1`
rows it can reach (``tests/theory/test_indexing.py::test_system_code``,
``tests/theory/test_indexing.py::test_rows_and_blocks_code``, ``tests/theory/test_indexing.py::test_predictions_code``).

**Code:** :func:`anri.index.occupancy.system`, :func:`anri.index.occupancy.beam_rows`,
:func:`anri.index.search.predictions`.

**Definition:** the weight of a point-like prediction; its factors are derived in :doc:`intensity` and :doc:`crystal`.

Evaluating :eq:`int-chord` for every (voxel, candidate, prediction, row) on every pass costs tens of operations
each. For one level of a fit it is a function of two variables only, the offset :math:`u` and the angle
:math:`\theta = \omega - \psi`, the voxel :math:`v`, the beam's :math:`\sigma` and :math:`w` being fixed. It is even in
:math:`u` (:eq:`int-even`) and depends on :math:`\theta` through :math:`|\cos\theta|` and :math:`|\sin\theta|`, so it
has period 90° and is symmetric about 45°: a table over :math:`u \in [-U, 0]` and :math:`\theta \in [0°, 45°]` holds
it, with :math:`U = (\lfloor n/2 \rfloor + \tfrac{1}{2})\Delta y` the furthest of the :math:`n` rows. Read bilinearly
at :math:`(-|u|, \theta')`, with :math:`\theta'` the angle folded into :math:`[0°, 45°]`, on a grid of steps
:math:`h_u` and :math:`h_\theta` (radians), the row weight is wrong by at most

.. math::
    :label: idx-chord-table

    \frac{\Delta y}{v^2}\left[\frac{h_u^2}{8}\,\sqrt{2}\,v\,P_2 + \frac{h_\theta^2}{8}\left(\frac{v^3}{\sqrt{2}}\,P_2
    + v^2 P_1\right)\right], \qquad
    P_1 = \int|p'| \le \min\!\left(\frac{2\varphi(0)}{\sigma}, \frac{2}{w}\right), \quad
    P_2 = \int|p''| \le \min\!\left(\frac{4\varphi(1)}{\sigma^2}, \frac{4\varphi(0)}{\sigma w}\right).

Linear interpolation over a step :math:`h` is wrong by :math:`\int_0^h G(x, t)\, f''(t)\, dt`, with :math:`G \ge 0` the
Green's function of :math:`-d^2/dx^2` on :math:`[0, h]`, whose integral :math:`x(h - x)/2` is at most :math:`h^2/8`.
The bilinear reading is linear in :math:`u` of linear in :math:`\theta`, and :math:`f - I_u I_\theta f = (f - I_u f) +
I_u (f - I_\theta f)`, with :math:`I_u` a convex combination, so the two directions' errors add. The weight is
:math:`W = \int p(u + \hat{n}(\theta)\cdot\vec{r})\, d^2r` over the voxel, :math:`\hat n` the across-beam direction
in the voxel's frame. So :math:`\partial_u^2 W` integrates :math:`p''` over the voxel, and :math:`\partial_\theta^2 W`
integrates :math:`p''\,(\hat n'\cdot\vec r)^2 - p'\,(\hat n\cdot\vec r)` (:math:`\hat n'' = -\hat n`), with
:math:`|\vec r| \le v/\sqrt 2`; and an integral over the voxel of a function of :math:`\hat n\cdot\vec r` is one along
the chord, at most :math:`h = v/\max(|\cos\theta|, |\sin\theta|) \le \sqrt 2\, v` times its integral over the line. The
flat top is a mean of Gaussians, so :math:`P_k` is at most the Gaussian's (:math:`\int|\varphi'| = 2\varphi(0)`,
:math:`\int|\varphi''| = 4\varphi(1)`, scaled by :math:`\sigma^{-k}`); and :math:`p' = [\varphi_\sigma(u + w/2) -
\varphi_\sigma(u - w/2)]/w`, which gives the bounds in :math:`w`.

**Proof:** ``tests/theory/test_indexing.py::test_chord_table_bound`` (the Green's function and its integral; the
bilinear split; the two second derivatives; the chord's maximum; the profile's integrals),
``tests/theory/test_indexing.py::test_chord_table_bound_code``, ``tests/theory/test_indexing.py::test_chord_lookup_code``.

**Code:** :func:`anri.geom.beam.chord_table`, :func:`anri.geom.beam.chord_lookup`,
:func:`anri.geom.beam.chord_table_error`, :func:`anri.index.occupancy.beam_table`.

**Anri's choice:** each of the table's two sizes is the smallest power of two in points that keeps its half of
:eq:`idx-chord-table` below :math:`5 \times 10^{-6}`, so the whole below :math:`10^{-5}`; the rows' weights sum to about 1, so this is :math:`10^{-5}` of a
prediction's weight, beside float32's rounding of the exact form (:math:`7 \times 10^{-7}` relative, :eq:`int-chord-mean`).
A table that would need more than :math:`2^{24}` entries (a beam much narrower than a voxel) is not built, and the
weight is evaluated exactly. The table is built once per level, the coarse levels' voxels and flat tops being
larger (:func:`anri.index.data.coarsen_scan`). The 2-row model (no beam profile) is unchanged.

Along each of :math:`\eta` and omega, a prediction at angle :math:`a`, in bins of width :math:`b` from :math:`a_0` (bin
:math:`i` centred on :math:`a_0 + (i + \tfrac{1}{2})b`), goes to bins :math:`\lfloor x \rfloor` and
:math:`\lfloor x \rfloor + 1` with weights

.. math::
    :label: idx-bilinear

    1 - t \quad\text{and}\quad t, \qquad x = \frac{a - a_0}{b} - \frac{1}{2}, \quad t = x - \lfloor x \rfloor,

which sum to 1 and whose weighted bin centre is :math:`a`: the prediction keeps its weight and its position.

**Proof:** ``tests/theory/test_indexing.py::test_bilinear_keeps_weight_and_position``,
``tests/theory/test_indexing.py::test_bilinear_code``.

**Code:** :func:`anri.index.data.eta_omega_corners`.

**Which bins the fit can explain.** With :math:`x = (\eta - a_0)/b_\eta - \tfrac12` and :math:`t = x - \lfloor x
\rfloor \in [0, 1)`, :eq:`idx-bilinear` gives bin :math:`\lfloor x \rfloor` the weight :math:`1 - t > 0` and bin
:math:`\lfloor x \rfloor + 1` the weight :math:`t`. Their centres :math:`c_e = a_0 + (e + \tfrac12)b_\eta` lie at
:math:`-t\,b_\eta` and :math:`(1 - t)\,b_\eta` from :math:`\eta`, and every other bin's at least :math:`b_\eta` away. So
a prediction at :math:`\eta` puts a positive weight into bin :math:`e` iff :math:`|c_e - \eta| < b_\eta`. Predictions
with :math:`|\sin\eta| \le \texttt{etacut}` are dropped (the search), so bin :math:`e` holds model intensity only if
the open window :math:`(c_e - b_\eta, c_e + b_\eta)` contains an :math:`\eta` with :math:`|\sin\eta| > \texttt{etacut}`.
Data in the other bins is intensity no occupancy can explain, and the likelihood and the pricing gap, which count every
bin, would charge it as a constant: the fit's data are the bins in reach, the others set to zero.

Let :math:`\theta(\eta)` be the angular distance from the nearer of :math:`\eta = 0` and :math:`180°` (from the
rotation axis), in :math:`[0, 90°]`, so that :math:`|\sin\eta| = \sin\theta(\eta)`, and :math:`\theta_e =
\theta(c_e)`. A distance to a set changes no faster than the point moves, so :math:`\theta \le \min(\theta_e +
b_\eta, 90°)` over the window; moving from :math:`c_e` away from the nearer axis point, :math:`\theta` grows as
:math:`\theta_e + u` until :math:`90°`. The window's :math:`\theta` therefore fill :math:`[\theta_e, \min(\theta_e +
b_\eta, 90°))` and possibly reach :math:`90°`, and :math:`\sin` is strictly increasing on :math:`[0, 90°]`. With
:math:`\alpha = \arcsin\,\texttt{etacut}` for :math:`0 \le \texttt{etacut} < 1`, bin :math:`e` is in reach iff

.. math::
    :label: idx-reachable

    \theta_e + b_\eta > \alpha, \qquad
    \theta_e = \min(|c_e|, 180° - |c_e|), \qquad
    \alpha = \arcsin\,\texttt{etacut},

and no bin is in reach for :math:`\texttt{etacut} \ge 1` (every bin, for :math:`\texttt{etacut} < 0`). The predictions
are float32: one whose :math:`\theta` is within rounding (:math:`\lesssim 10^{-5}°` for :math:`\texttt{etacut} \le
0.99`) below :math:`\alpha` can be kept, and reaches a bin with :math:`\theta_e + b_\eta` just under :math:`\alpha`
with a weight of the same order over :math:`b_\eta`. The code keeps such bins: it tests :math:`\theta_e + b_\eta >
\alpha - 10^{-3}°`. Zeroing them would drop data where the model is not exactly 0; keeping them charges the constant
on a sliver of at most :math:`10^{-3}°` in a bin. The filter and fit stages load the histogram with the search's
:math:`\texttt{etacut}`; the diagnostics read the data as recorded.

The per-row and per-ring intensity ratios (:func:`anri.index.stages.row_intensities`,
:func:`anri.index.diagnostics.ring_ratios`) use a stricter set: bins whose centre has :math:`|\sin c_e| >
\texttt{etacut}`. A bin in reach whose centre is inside the cut can also hold light from reflections just inside it,
which the model does not predict, and would bias the ratios up.

**Proof:** ``tests/theory/test_indexing.py::test_reachable_eta`` (the two reached bins' offsets and weights; the
reflection identities that make :math:`|\sin\eta| = \sin\theta(\eta)` with :math:`\theta` growing away from the axis);
``tests/theory/test_indexing.py::test_reachable_eta_code`` (the code against :eq:`idx-reachable` evaluated exactly).

**Code:** :func:`anri.index.data.reachable_eta`.

**Coverage at the prediction.** A point-like prediction's light lands where it is predicted, at :math:`(2\theta_j,
\eta_j)`, and is recorded only if that point is measured. Its expected measured share is :math:`m(2\theta_j, \eta_j)`,
with :math:`m = 1` on measured detector area and 0 elsewhere. :eq:`idx-weight` uses instead its bin's coverage
:math:`c`, the measured share of the (ring, :math:`\eta` bin)'s area (:func:`anri.index.data.detector_coverage`
samples each pixel 4 × 4 within the ring's :math:`2\theta` tolerance). The two agree only on average over where in the
bin the prediction falls:

.. math::
    :label: idx-coverage

    c = \frac{1}{|B|}\int_B m\, dA = \operatorname{E}_{\vec{x} \sim U(B)}\big[m(\vec{x})\big], \qquad
    \big|m(2\theta_j, \eta_j) - c\big| \le \max(c, 1 - c),

with :math:`B` the bin's area on the detector. For one orientation the prediction is at one place. On a bin half
covered, a spot on its measured half is predicted at half its light, and a spot on its masked half at half when none is
recorded. The fit then moves occupancy to make up a misfit of up to :math:`\max(c, 1 - c)` of the reflection's light.
The coverage is a shape assumption: light spread evenly over the bin. The misfit arises only on partly covered bins:
the edges of each gap's crossing of a ring, a bin or two at 0.5°, and wherever a gap runs along a ring. On an Ag2S scan
the horizontal module gaps did that over :math:`\eta = \pm(65`-86)°, where :math:`c` lay between 0 and 1 because the gap
covered part of the ring's :math:`2\theta` window, and a sharp prediction there is either measured or not.

**Proof:** ``tests/theory/test_indexing.py::test_coverage_at_prediction`` (the average over a bin cut by a gap's edge
across :math:`\eta` and along :math:`2\theta`; the misfit's bound for :math:`m \in \{0, 1\}`).

So each prediction is scaled by :math:`m` where it lands, on the ring's centre line, instead of by its bins' average.
The histogram stage records :math:`m` at 16 points per 0.5° :math:`\eta` bin, 0.031°, half a pixel at 900 pixels from
the beam, by tracing each point to the detector and, with a distortion, to the pixel whose corrected position it is
(``tests/theory/test_indexing.py::test_point_coverage_code``). Every bin is then predicted with the light that lands
on its measured pixels, up to the prediction's own width. Unmeasured cells need nothing more: they contribute nothing
to the likelihood, as :doc:`recording` requires of cells with no data. They are not censored, which would say "below
the cut".

**Code:** :func:`anri.index.data.point_coverage`, :func:`anri.index.data.coverage_at`.

**Fly and helical scans.** When dty moves during the rotation, the frames of one omega bin were taken up to half a step
away from their row's nominal dty. The real dty per (row, omega bin) is measured from the frames' own motor readings and
used in place of the nominal one: the mean over the bin's frames of their dty less the row's. Bins with more or fewer
frames than usual get their exposure, frames over the median bin's
(``tests/theory/test_indexing.py::test_dty_offsets_code``).

**Code:** :func:`anri.index.data.dty_offsets`.

The model is never stored. Each pass over the data recomputes :math:`A`'s entries for a block of voxels and accumulates
:math:`A f` (a segment sum) or :math:`A^T r` (a gather), so memory is set by the block size, not by voxels ×
orientations: blocks of the largest power of 2 of voxels whose entries, 32 bytes per corner, fit the budget
(``tests/theory/test_indexing.py::test_forward_backward_code``, ``tests/theory/test_indexing.py::test_rows_and_blocks_code``).

**Code:** :func:`anri.index.occupancy.forward`, :func:`anri.index.occupancy.backward`,
:func:`anri.index.occupancy.block_voxels`.

The voxel grid
--------------

The voxels are an :math:`N \times N` grid of the dty step, centred on the rotation axis and sized from :math:`y_0` and
the scanned range, as ImageD11 pads its reconstructions. The histogram stage fixes it, so a :math:`y_0` chosen later
moves no voxel. It can be widened on every side (``grid_pad``) for a sample reaching past the scanned range, whose outer
part would otherwise pile its intensity onto the grid's edge. With ``gridstep`` :math:`G`, the dty rows are summed in
groups of :math:`G` and the voxels are :math:`G` dty steps wide. With :math:`n` rows of step :math:`\Delta` from
:math:`y_{\text{first}}`, the axis :math:`s` rows from their middle, and a pad of :math:`g`, voxel :math:`(i, j)` is at

.. math::
    :label: idx-grid

    x = (i - \lfloor N/2 \rfloor)\Delta, \quad y = (\lfloor N/2 \rfloor - j)\Delta, \qquad
    N = n + p + 2\lceil g/\Delta \rceil, \quad p = \lceil 2|s| \rceil + 1\ (+1 \text{ if } n + p \text{ is even}),
    \quad s = \lfloor n/2 \rfloor - \frac{y_0 - y_{\text{first}}}{\Delta}.

**Definition:** ImageD11's reconstruction order and padding. **Proof:** ``tests/theory/test_indexing.py::test_grid_covers_the_scan``
(the grid reaches past both ends of the scan), ``tests/theory/test_indexing.py::test_grid_code``.

**Code:** :func:`anri.geom.scan.recon_positions`, :func:`anri.index.mask.voxel_grid`.

The rotation axis and the sample's drift
----------------------------------------

:math:`y_0` is the dty at which the rotation axis is in the beam: minus the ``dty`` stage's offset, a value of the
block (:doc:`parameters`), which changes whenever the beam or the axis moves (lenses moved in and out between
tomography and diffraction). Only a scan that steps dty measures it: in a single rotation it moves every origin by one
lab shift, which the beam centre takes up (:eq:`cal-origin-gauge`, :eq:`cal-offsets-select`), and a calibration from
an indexed map holds the map's. So it is measured here, from the scan's histogram, and nowhere else.

**Anri's rule.** A stage's :math:`y_0` is the number it is given; else minus the parameter file's offset on ``dty``;
else measured (:func:`anri.index.axis.measure`). ``y0="measure"`` measures it whatever the parameter file says. The
DataSet's is never read. The stage logs which applied and records it (``y0_source``), and ``python -m anri.calib
params`` writes a measured one into the block (``[gonio.offsets]``), so the datasets of one block share it.

**The pairs' mismatch.** Over a full turn every ray is measured twice, at (dty, :math:`\omega`) and at
(:math:`2y_0 -` dty, :math:`\omega + 180°`) through the reflections' Friedel mates (ring, :math:`180° - \eta`). On the
half-step grid :math:`y_0^{(j)} = y_{\text{first}} + j\Delta/2`, row :math:`k`'s mirror :math:`2y_0^{(j)} - y_k` is
row :math:`j - k` exactly, and the mismatch of the histogram's pairs, normalised by their own power, is

.. math::
    :label: idx-y0-mismatch

    D_j = \frac{\sum (A - P)^2}{\sum (A^2 + P^2)} = 1 - \frac{2\sum A P}{\sum (A^2 + P^2)} \in [0, 1],
    \qquad A = H_{r, e, o, k}, \quad P = H_{r, \bar{e}, o + h, j - k},

summed over the rings, the :math:`\eta` bins with :math:`|\sin\eta|` above the cut, the :math:`\omega` bins
:math:`o` with a mate :math:`h` bins (180°) later, and the rows :math:`k` whose mirror is a row; :math:`\bar{e}` is
the bin of :math:`180° - \eta`. It is 0 only where every pair agrees, and 1 where no pair overlaps (the bounds hold
because the histogram is not negative). **Proof:** ``tests/theory/test_indexing.py::test_y0_mismatch``,
``tests/theory/test_indexing.py::test_y0_mismatch_code``. **Code:** :func:`anri.index.axis.mismatch`.

**Coarse, then fine.** The pairs' row-by-row fit (:func:`anri.index.axis.friedel_shifts`) is a Gauss-Newton
fit started at a trial :math:`y_0`: its step is a sum of the pair's slope along dty times the mismatch, which has no
sign once the shift exceeds the profiles' correlation length along dty, where :math:`A` and the shifted :math:`P` no
longer overlap. **Measured:** on R260 (ihma953, ID03, 0.9 µm rows), :math:`D` has one minimum 2.25 µm wide at half
depth and is flat beyond about ±4 µm, and the fit started at the scan's middle returned 0.09 µm against 4.67 µm, with
no warning. So the fine fit starts at :math:`D`'s minimum on the half-step grid, within :math:`\Delta/4` of it, and
only from there gives :math:`y_0` between grid points and the drift.

**The sample's edges.** A point fixed in the sample traces :math:`y_0 + b\sin\omega + c\cos\omega` in the sinogram, and
so does the middle between the sample's edges (:func:`anri.index.axis.from_edges`). It needs the whole sample within
the scan, not a full turn: over half a turn it is the only measurement, and over a full turn a check of the pairs.
:func:`anri.index.axis.measure` gives both, takes the pairs' over a full turn, and logs a warning where the two disagree
by more than a row step, where :math:`D`'s minimum is at the end of the grid or shallow (above half its median), or
where the sample may reach past the scan.

**The drift.** With ``drift="pairs"`` (off by default, a full turn) the fit places row :math:`k` at its nominal dty
plus :math:`s_k\sin\omega + c_k\cos\omega`: the sample creeping against the rotation axis while the rows are measured
in turn. The pairs' mismatch row by row gives it, the part odd about the time row :math:`y_0` was measured
(:mod:`anri.index.axis`). The even part, and a constant shift of the whole map, are not seen by the pairs.

**Filter: the drift is smoothed over rows.** Each row's :math:`(s_k, c_k)` from the pairs is noisy (0.05 µm per row
at 0.2 µm steps on Renk_a of ihma936), and the fit reads each voxel's offset from its nearest row, which is exact only
for offsets that change little from row to row. The fit therefore gets a running mean over ``window`` rows (31),
each measured row weighted by the inverse of its variance, and rows without a measurement take the nearest smoothed
value (:func:`anri.index.axis.smooth`). It couples the rows' drift, not any voxel's orientation or strain. It removes
drift varying faster than about ``window`` rows: a real slip is spread over ``window`` rows, and near the scan's ends
the window holds fewer rows, so the mean leans towards the interior. The unfiltered per-row values are kept beside it
(``drift_s_row``, ``drift_c_row`` in the fit file), and :func:`anri.index.axis.roughness` checks the per-row values,
not the smoothed ones, for jumps.

What is left out
----------------

- **Parallax** in the histogram: a voxel off the axis puts its peaks at a slightly different :math:`2\theta` and :math:`\eta`
  than the axis would. The ring tolerance absorbs the :math:`2\theta` part; the :math:`\eta` part is below the 1° bins for
  samples small next to the detector distance.
- **Peak shape within a bin**, and strain: the histogram sees orientation only.
- **Coverage across a prediction's width** (:eq:`idx-coverage`): a prediction is scaled by the coverage at its centre,
  so a spot whose own width straddles a gap's edge is counted as wholly in or wholly out.
- **Reflections near the rotation axis**, :math:`|\sin\eta| \le` ``etacut`` (default 0.2): smeared over many omega bins
  (:ref:`theory_rotation_motion`), they are left out of the search and the fit.

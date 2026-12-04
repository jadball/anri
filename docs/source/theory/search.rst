.. _theory_search:

Which orientations to try
=========================

The occupancy fit (:doc:`likelihood`) needs a finite list of orientations. Anri covers the fundamental zone with a
grid, keeps the grid orientations whose predicted spots land on intensity, and then keeps those a global,
intensity-aware fit says are needed.

Grids over the fundamental zone
-------------------------------

Because of the Laue group (:eq:`cry-laue`), only one fundamental zone of orientation space needs covering.

**Cubic** (24 rotations): a regular grid of Rodrigues vectors :math:`\vec{r} = \tan(\theta/2)\,\hat{n}`, inside the cubic
fundamental zone :math:`|r_i| \le \tan(\pi/8)`, :math:`|r_1| + |r_2| + |r_3| \le 1` [Frank1988]_: a cube truncated by
eight planes, with corners at :math:`(\sqrt{2} - 1, \sqrt{2} - 1, 3 - 2\sqrt{2})` and their permutations and sign changes
([Rosca2014]_, section 4.4; ``tests/theory/test_search.py::test_cubic_zone_corners``). Rotations with Rodrigues
vectors :math:`\vec{r}_1, \vec{r}_2` are misoriented by :math:`w` with :math:`\tan^2(w/2) = (|\vec{r}_1 - \vec{r}_2|^2 +
|\vec{r}_1 \times \vec{r}_2|^2) / (1 + \vec{r}_1\cdot\vec{r}_2)^2`, so :math:`w = 2\arctan|\vec{r}|` from the identity, and
a step :math:`d\vec{r}` at :math:`\vec{r}` turns by at most :math:`2|d\vec{r}| / \sqrt{1 + |\vec{r}|^2}`: a grid regular in
:math:`\vec{r}` is coarsest, in angle, at the origin. The grid's step :math:`s` is that of neighbours there,
:math:`\tan(s/2)` apart, and the largest misorientation from any orientation to its nearest grid point is that of
half a cell diagonal there:

.. math::
    :label: srch-cubic-delta

    \Delta_{\max} = 2\arctan\left(\frac{\sqrt{3}}{2}\tan\frac{s}{2}\right)

for a grid step :math:`s`.

**Proof:** ``tests/theory/test_search.py::test_rodrigues_misorientation``,
``tests/theory/test_search.py::test_rodrigues_metric_largest_at_origin``,
``tests/theory/test_search.py::test_cubic_delta``, ``tests/theory/test_search.py::test_cubic_delta_code``. It is exact
for a cell centred on the origin (its centre is half a diagonal from every corner); that no other point of the zone
is farther from its nearest grid point follows from the metric only to first order in the cell's size.

**Code:** :func:`anri.crystal.orientation.orientation_grid`, :func:`anri.crystal.orientation.cubic_grid_misorientation`.

For cubic crystals it needs about half the orientations of a cubochoric grid for the same worst case.

**Other Laue groups**: the cubochoric grid of all rotations [Rosca2014]_, a regular grid in a cube of edge
:math:`\pi^{2/3}` mapped onto the homochoric ball, preserving volume (section 2.1 and appendix A there), and from the
ball to the quaternions by the homochoric vector :math:`\vec{h} = \hat{n}\,[\tfrac{3}{4}(\omega - \sin\omega)]^{1/3}`
([Rosca2014]_, section 3.3; [Rowenhorst2015]_, equation 13), so its points are spread evenly over orientation space.
On the pyramid of the cube where :math:`z` is the largest coordinate and :math:`|y| \le |x|`, with :math:`(X, Y, Z) =
(\pi/6)^{1/6}(x, y, z)`, :math:`t = \pi Y / 12X`, :math:`\beta = \pi^{5/6} / (2 \cdot 6^{1/6})` and
:math:`k = (3\pi/4)^{1/3}\, 2^{1/4} / \beta` (EMsoft's grouping of the paper's constants):

.. math::
    :label: srch-cubochoric

    T = \frac{k X}{\sqrt{\sqrt{2} - \cos t}} \left(\sqrt{2}\cos t - 1,\ \sqrt{2}\sin t\right), \qquad
    \vec{h} = \left(T\sqrt{1 - \frac{\pi |T|^2}{24 Z^2}},\ \sqrt{\frac{6}{\pi}}\, Z - \frac{\sqrt{\pi}\,|T|^2}{\sqrt{24}\, Z}\right),

the other pyramids by permuting the coordinates, and the angle from :math:`|\vec{h}|^3 = \tfrac{3}{4}(\omega - \sin\omega)`.

**Cited:** [Rosca2014]_. **Proof:** ``tests/theory/test_search.py::test_cubochoric_volume`` (its Jacobian determinant is
1, the cube's volume :math:`\pi^2` being the ball's, and a face of the cube goes onto the ball's surface),
``tests/theory/test_search.py::test_cubochoric_code``.

:math:`N = 131.97 / (s - 0.037)` points per semi-edge give a mean nearest-neighbour disorientation of about :math:`s`:
the fit of [SinghDeGraef2016]_ (equation 9), which holds for every rotation group (their table 3). The grid is reduced
to the fundamental zone around the identity, plus a shell half a step wide outside it (without the shell, points just
outside the zone leave gaps along its boundary, as their symmetric images are not grid points). The worst case is larger
than the mean spacing.

**Anri's choice:** measured for every Laue group from 1.5 to 12°, it is at most :math:`1.15\,s`, and Anri uses
:math:`1.2\,s`.

**Measured:** ``tests/theory/test_search.py::test_grid_delta_measured`` (random orientations within :math:`1.2\,s` of a grid
point, grid points within the zone's shell); the reduced grid holds :math:`1/|\text{group}|` of the whole grid's
points and its shell (``tests/theory/test_search.py::test_zone_sizes``). The same grid and fit are in orix's ``cubochoric_sampling`` [Johnstone2020]_.

**Code:** :func:`anri.crystal.orientation.cubochoric_quaternions`.

Completeness
------------

An orientation's completeness is the fraction of its predicted reflections that land on intensity [Lauridsen2001]_
[Schmidt2014]_. Anri measures it against a lit map: the row-summed (ring, :math:`\eta`, omega) histogram, thresholded at
``lit`` times its median non-empty bin. A prediction counts if any lit bin lies within its own tolerance box
(:math:`\pm\lceil t_\eta / b_\eta\rceil` bins in :math:`\eta`, periodic, :math:`\pm\lceil t_\omega / b_\omega\rceil` in omega, clipped to the
scan); a summed-area table makes each box a constant-time lookup, by
:math:`T[i_1, j_1] - T[i_0, j_1] - T[i_1, j_0] + T[i_0, j_0]` (``tests/theory/test_search.py::test_summed_area``,
``tests/theory/test_search.py::test_lit_table_code``, ``tests/theory/test_search.py::test_lit_map_code``,
``tests/theory/test_search.py::test_completeness_code``).

**Code:** :func:`anri.index.search.completeness`, :func:`anri.index.data.lit_table`, :func:`anri.index.search.lit_map`.

Predictions on bins less than half measured (:eq:`idx-weight`'s coverage :math:`c < 0.5`) are not counted: they could not
be lit. Nor are those with :math:`|\sin\eta| \le` ``etacut``.

Tolerances from the grid
------------------------

The truth is up to :math:`\Delta_{\max}` from its nearest grid point, so each prediction's box must hold the spot of any
orientation that close. From :eq:`dif-rotation-motion`, a rotation by :math:`\Delta` in any direction moves a reflection by
at most :math:`\Delta\sqrt{1 + \tan^2\theta/\sin^2\eta}` in :math:`\eta` and :math:`\Delta/|\sin\eta|` in omega. Anri uses the slightly
larger bounds

.. math::
    :label: srch-tolerance

    t_\eta = \frac{\Delta_{\max}}{\cos\theta}\left(1 + \tan\theta\,|\cot\eta|\right) + \frac{h_r}{\sin 2\theta\,\cos 2\theta},
    \qquad
    t_\omega = \frac{\Delta_{\max}}{\cos\theta\,|\sin\eta|} + \frac{\Delta\omega_{\text{frame}}}{2},

with the ring's measured half-width :math:`h_r` (:func:`anri.index.data.ring_widths`), taken as a displacement on the
detector across the ring (on a flat detector normal to the beam, :math:`R = L\tan 2\theta`, a width :math:`h_r` in
:math:`2\theta` is :math:`h_r / (\sin 2\theta\cos 2\theta)` along the ring), and half a frame. The largest moves are
:math:`\Delta` times the lengths of the coefficient vectors of :eq:`dif-rotation-motion` (Cauchy-Schwarz), and the
bounds exceed them: in :math:`\eta` their squares differ by :math:`(1 + \tan^2\theta)\, 2\tan\theta|\cot\eta| +
\tan^4\theta\cot^2\eta \ge 0`, in omega by the factor :math:`1/\cos\theta \ge 1`. Peak widths are not added: a broad
peak lights a broad region of the lit map.

**Proof:** ``tests/theory/test_search.py::test_tolerance_bounds``,
``tests/theory/test_search.py::test_ring_width_on_detector``, ``tests/theory/test_search.py::test_tolerance_code``.
The bounds are first order in :math:`\Delta`.

**Measured:** against the exact Ewald solution (random orientations, :math:`|\sin\eta| > 0.3`), the largest spot
movement reached 0.999 of the bound and never exceeded it (``tests/theory/test_search.py::test_tolerance_measured``).

**Code:** :func:`anri.index.search.match_tolerances`, :func:`anri.index.search.predict`.

Choosing the grid step
----------------------

A coarser grid has larger tolerances, so a wrong orientation is more likely to look complete by chance. Most grid
orientations are wrong, so the median completeness over a random sample of the grid is its *chance completeness*. Anri
takes the coarsest step (3, 2.5, 2, 1.5, 1°) whose chance completeness is at most ``max_chance`` (0.5).

**Code:** :func:`anri.index.search.choose_grid`, :func:`anri.index.search.grid_chance`. With a sample as large as the grid, ``grid_chance``
is exactly the median of :func:`anri.index.search.completeness_of` over the whole grid
(``tests/theory/test_search.py::test_grid_chance_code``).

**Anri's choice:** the threshold is set by the data's own background of chance matches, not by a fixed completeness,
since a crowded lit map (many grains, broad peaks) raises every orientation's completeness.

From completeness to the fit
----------------------------

Completeness ignores intensity, so a decoy whose spots all fall on other grains' peaks can be complete. The search
therefore only removes the hopeless: every grid orientation above chance completeness goes on to a global orientation
fit, which keeps those that measurably improve the likelihood of the row-summed data (:ref:`theory_global_fit`).

How much completeness can remove depends on the sample, and the data say which case they are. With a single crystal or
a few large grains, most bins hold no light and chance completeness is low: completeness removes most of the grid.
With many small, untextured grains, summed over the rows, light falls nearly everywhere, and any orientation's spots
land on it: on z45 of Ni_ST_B (raw frames, 1° grid) the median, the 99th percentile and the maximum completeness were
all 1.00. No rule for "lit" changes that; completeness carries no information there. When no orientation is above
chance, every orientation goes to the global fit, and the likelihood ratio chooses alone; the log says so, and how
many (the fit's cost grows with the grid: 19.5 million orientations for P-1 at 1°).

**Code:** :func:`anri.index.search.prune`, :func:`anri.index.stages.stage_filter`.

What is left out
----------------

- **Orientations off the grid** are represented by their neighbours on it: a single orientation between grid points
  shares its occupancy among them. The fit stage refines them (:doc:`localsearch`), and :doc:`populations` merges them back.
- **Strain** in the search: predictions use the reference lattice.

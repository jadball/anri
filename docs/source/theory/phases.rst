.. _theory_phases:

Phase maps without orientations
===============================

The indexer explains the data by orientations of one phase. Where it leaves light unexplained, the light may come from
grains it missed or from another phase whose lines fall in or near its rings. This chapter maps how much of each phase
every voxel holds without any orientation, as X-ray diffraction computed tomography does for powders, so that the
indexer's maps can be checked against it phase by phase.

A powder's rings are smooth in :math:`\eta` and constant in omega, and each 2θ channel of its sinogram is a Radon
transform. A polycrystal's are not: a grain lights a ring only at the omegas where its reflections cross the Ewald
sphere. What survives is a sum over a whole turn, below, which is the same for every orientation.

Where a reflection crosses the Ewald sphere
-------------------------------------------

Take the beam along :math:`x` and the rotation axis along :math:`z` (no wedge or chi), with wave-vectors in units of
:math:`1/\lambda`. A reflection diffracting at :math:`(2\theta, \eta)` has :math:`\vec{k}_{\text{out}} = (\cos 2\theta,
-\sin 2\theta\sin\eta, \sin 2\theta\cos\eta)` (:eq:`frm-eta`) and :math:`\vec{g} = \vec{k}_{\text{out}} -
\vec{k}_{\text{in}}`, with :math:`|\vec{g}| = 2\sin\theta`, so

.. math::
    :label: ph-gz

    \frac{g_z}{|\vec{g}|} = \cos\theta\,\cos\eta.

Rotation about :math:`z` keeps :math:`g_z`, so a reflection of a crystal with :math:`u = g_z/|\vec{g}|` diffracts at the
:math:`\eta` with :math:`\cos\eta = u/\cos\theta`: twice per turn, at :math:`\pm\eta`, if :math:`|u| < \cos\theta`
(the two omegas of :eq:`dif-omega`), and never if :math:`|u| > \cos\theta`, a blind cone of half-angle :math:`\theta`
about the axis.

**Proof:** ``tests/theory/test_phases.py::test_gz`` (:math:`g_z/|\vec{g}|` from :math:`\vec{k}_{\text{out}}`, and
:eq:`dif-omega`'s condition :math:`|\delta/R| \le 1` is :math:`u^2 \le \cos^2\theta`).

For a crystal of uniformly random orientation, :math:`u` is uniform on :math:`[-1, 1]` (Archimedes' hat-box theorem), so
a reflection's passages per turn have the density in :math:`\eta`

.. math::
    :label: ph-passages

    p(\eta) = \tfrac{1}{2}\cos\theta\,|\sin\eta|, \qquad \int_{-\pi}^{\pi} p(\eta)\,\mathrm{d}\eta = 2\cos\theta:

two passages, unless the reflection is in the blind cone (probability :math:`1 - \cos\theta`, at most 0.5 % for
:math:`2\theta \le 11°`). Few reflections cross near the axis, which is why a stationary powder ring is uniform in
:math:`\eta` although each crossing there is long (:math:`L\,p` is constant, :eq:`int-lorentz`).

**Proof:** ``tests/theory/test_phases.py::test_passages`` (the change of variables from :math:`u` to :math:`\eta`, and
:math:`L\,p` constant).

The sum over a turn
-------------------

By :eq:`int-amp`, one passage of a reflection of ring :math:`r` from a voxel holding a density :math:`\rho` of a phase
records :math:`\rho\,|F_r|^2 L P\, w T`. Dividing each pixel by its :math:`L P` (:eq:`int-lorentz`, :eq:`int-pol`, at
the pixel's own :math:`2\theta, \eta`) and summing a ring over :math:`\eta` and a whole turn gives

.. math::
    :label: ph-turn

    \sum_{\text{turn}} \sum_{\eta} \frac{I}{L P} = 2\, n_r\, \rho\, |F_r|^2\, \overline{w T},

with :math:`n_r` the ring's reflections (Friedel mates counted apart, as :func:`anri.crystal.structure.reflections`
lists them) and :math:`\overline{wT}` the mean of beam weight and transmission over the passages. It depends on the
orientation only through reflections in the blind cone, and holds for any mixture of orientations in the voxel, since
it is linear in :math:`\rho`.

**Proof:** ``tests/theory/test_phases.py::test_turn_sum`` (a crystal's passages summed, at symbolic orientation).

Half a turn holds exactly half of it. :eq:`dif-omega-harmonic` for :math:`-\vec{g}` is that of :math:`\vec{g}` with
:math:`\delta \to -\delta` (beam across the axis, no wedge or chi: :math:`\delta = -|\vec{g}|^2/2`, and :math:`\alpha,
\beta` change sign with :math:`\vec{g}`), and :math:`R\sin(\omega + \pi + \phi) = -R\sin(\omega + \phi)`: the Friedel
mate crosses at :math:`\vec{g}`'s two omegas plus 180°. A ring holds both mates (the same :math:`d`), with the same
:math:`|F|^2` by Friedel's law, so any 180° of omega records one of each pair's two crossings at each of
:math:`\vec{g}`'s: :math:`n_r\,\rho\,|F_r|^2\,\overline{wT}`. The model below takes the scan's range as it is
(:math:`n_o b_o / 360°` of :eq:`ph-turn`), so a scan of 180° or 360° is fitted alike; other ranges are refused.
**Proof:** ``tests/theory/test_phases.py::test_half_turn``.

A passage on a module gap or a masked pixel is lost. Over random orientations a reflection's passages fall with the
density :eq:`ph-passages`, so the expected share of ring :math:`r` recorded is

.. math::
    :label: ph-coverage

    \bar{c}_r = \frac{\int c_r(\eta)\,|\sin\eta|\,\mathrm{d}\eta}{\int |\sin\eta|\,\mathrm{d}\eta},

:math:`c_r(\eta)` the ring's measured share at :math:`\eta` (:func:`anri.index.data.detector_coverage`), taken at the
:math:`\eta` bins' centres. A single grain's own share differs from it; the difference averages to zero over
orientations.

**Proof:** ``tests/theory/test_phases.py::test_coverage`` (the expectation, with :eq:`ph-passages`),
``tests/theory/test_phases.py::test_mean_coverage_code``.

**Code:** :func:`anri.index.phases.mean_coverage`.

The phase sinogram
------------------

The pixels are binned into windows in :math:`2\theta`, omega bins and dty rows, summed over :math:`\eta`, each divided
by its :math:`L P`:

.. math::
    :label: ph-sinogram

    S[w, o, k] = \sum_{\text{pixels in } (w, o, k)} \frac{I_{\text{pixel}}}{L P}.

A window is a ring of one of the phases, within its tolerance in :math:`2\theta`; windows that overlap, of one phase
or of several, are merged into one interval. Like the indexer's histogram (:eq:`idx-histogram`), with one :math:`\eta`
bin of 360°; but a pixel goes to the interval holding its :math:`2\theta`, not to the nearest ring, since merged
windows differ in width. :math:`L P` is taken at the pixel's direction from the lab origin, with the rotation axis
tilted by wedge and chi (:func:`anri.diffract.factors.lorentz_polarisation`).

**Definition:** the data the phase map is fitted to (``tests/theory/test_phases.py::test_phase_sinogram_code``).

**Code:** :func:`anri.index.phases.windows`, :func:`anri.index.phases.bin_pixels`, :func:`anri.index.phases.sinogram`.

The model
---------

With :eq:`ph-turn`, a voxel holding densities :math:`\rho_P` of phases :math:`P` puts, over a turn, :math:`\sum_P
\rho_P M_{Pw}` into window :math:`w`, where

.. math::
    :label: ph-template

    M_{Pw} = \sum_{r \in P,\ r \to w} \frac{2\, n_r\, |F_r|^2\, \bar{c}_r}{v_P^2},

the sum over phase :math:`P`'s rings in window :math:`w`, :math:`|F_r|^2` in electrons squared per cell
(:func:`anri.crystal.structure.structure_factors`, the same for every reflection of a ring of a cubic phase; their mean
otherwise) and :math:`v_P` the cell's volume: the kinematic diffracting power per unit volume of crystal is
proportional to :math:`|F|^2/v^2` (:math:`Q` of :eq:`int-ext-q`, [BeckerCoppens1974]_ equation 5, whose other factors,
:math:`\lambda^3` and the field's :math:`K`, are common to all phases or in :math:`P`). So :math:`\rho_P` is a volume, on a scale common to all phases, and
:math:`\rho_P/\sum_Q\rho_Q` a volume fraction.

**Definition:** the phases' patterns, from their structures (``tests/theory/test_phases.py::test_templates_code``).

**Code:** :func:`anri.index.phases.templates`.

The model spreads each voxel's turn evenly over the omega bins:

.. math::
    :label: ph-model

    \mu[w, o, k] = \frac{b_o}{360°}\, x_{ko} \sum_v a_{ok}(v) \sum_P \rho_{Pv} M_{Pw},

:math:`b_o` the omega bin's width, :math:`x_{ko}` its exposure (frames, relative to a full bin), and :math:`a_{ok}(v)`
voxel :math:`v`'s share of row :math:`k` at that omega, linear between the two nearest rows as in the indexer
(:eq:`dif-dty`, :func:`anri.index.mask.backproject`). :math:`\rho` is fitted by MLEM, accelerated by SQUAREM, with
the indexer's stopping rule (:doc:`likelihood`). Only the sample's voxels are fitted, those of a mask as the indexer's fit takes (:doc:`populations`); the
others hold no volume, so no light is put in the air around the sample.

**Definition:** the model fitted, its one approximation below (``tests/theory/test_phases.py::test_project_code``:
:func:`~anri.index.phases.backproject` is :func:`~anri.index.phases.project`'s adjoint).

**Code:** :func:`anri.index.phases.project`, :func:`anri.index.phases.backproject`, :func:`anri.index.phases.fit`.

**Anri's choice:** spreading the turn evenly is the one approximation. A grain's light is not even in omega: it comes
in spikes at its passages. For one voxel alone this costs nothing: the Poisson maximum likelihood of a single scale is
the total data over the total model, :math:`\hat\rho = \sum_b S_b / \sum_b A_b`, and with the rows' shares summing to
1 at every omega that is :eq:`ph-turn`'s sum over :math:`M`, exactly:

.. math::
    :label: ph-single

    \hat\rho\, \sum_P M_{Pw} \big|_{\text{one phase}} = \sum_{o, k} S[w, o, k] \quad\text{for one voxel, one phase.}

**Proof:** ``tests/theory/test_phases.py::test_single_voxel``.

With many voxels, the spikes are light the even model puts at other omegas: each voxel's departure from its mean
sums to zero over the turn, and back-projects as streaks through other voxels. In a window holding only phase
:math:`P`'s lines, only voxels of :math:`P` make them. A rough size, not a bound: a voxel's ring is lit at
:math:`N \approx 2\sum_r n_r` passages per turn (128 for the first six rings of an fcc phase), each in about one
omega bin, so the streaks through a voxel carry a share of order :math:`1/\sqrt{N}` of its neighbours' light, and
fall with the number of voxels of that phase along the rays through it. A minor phase in windows of its own is the
favourable case; the main phase in a shared window the least.

**Anri's choice:** the bins are weighted sums of photons (monitor-normalised, divided by :math:`L P`), not counts. The
Poisson likelihood is then a quasi-likelihood: its maximum is a consistent estimate, but its deviance is not a
:math:`\chi^2` and the stopping rule's tolerance is relative (:doc:`likelihood`).

**Anri's choice:** no absorption. Absorption scales a voxel's light by its paths in and out, nearly the same for all
rings at small :math:`2\theta`, so volume fractions :math:`\rho_P/\sum_Q\rho_Q` are free of it to first order in the
paths' difference, while each :math:`\rho_P` alone is biased low towards the sample's middle.

What is left out
----------------

- Absorption (above): the densities, not the fractions.
- Parallax: a voxel's rings are taken at the lab origin's :math:`2\theta`; windows must be wider than the sample's
  size over the distance.
- The thresholded data: a fine-grained phase whose rings are smooth and faint may lie below the segmentation cut
  everywhere and be invisible in the sparse pixels; its absence here is not evidence.
- Saturated pixels, taken at their recorded value.
- Lines of two phases in one window are separated only through the phases' other windows: a coherent precipitate whose
  lines all fall on the matrix's (e.g. the fundamental lines of γ″ on nickel's) is told apart by its own
  (superlattice) lines alone.
- Strain and texture move or reweight nothing in :eq:`ph-turn`, but a strain that moves a ring out of its window loses
  that light.

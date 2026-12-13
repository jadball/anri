.. _theory_parameters:

Parameters
==========

Everything a result depends on, besides the data, is a parameter: the options of each stage, the instrument's stack
and the calibration of each stage of it, the beam, each detector, and the phases. This page says how a parameter is
written, how the files that hold them are combined, and which combinations of them no measurement can separate.

The stages read a scan's geometry from an anri parameter file ("A scan's geometry", below), or still from ImageD11's
parameter files (:mod:`anri.io.imaged11`), which this page replaces: ``python -m anri.io import`` converts them.

A quantity
----------

**Everything is TOML**, and every value that has a unit says it. A quantity is written as its value and unit, and
optionally its standard uncertainty and where it came from:

.. code-block:: toml

    distance = { value = 148784.06, unit = "um", su = 1.5, source = "fitted" }
    tilts = { value = [-1.43e-3, -1.50e-3, 3.94e-3], unit = "rad", source = "fitted" }
    bandwidth = { value = 3e-4, unit = "1", source = "measured" }   # relative FWHM of the wavelength

Its value in anri's units (:doc:`conventions`) is

.. math::
    :label: par-quantity

    x = v\, s_u, \qquad \sigma_x = \sigma_v\, s_u,

with :math:`v` the value written, :math:`\sigma_v` its ``su`` and :math:`s_u` the size of the unit :math:`u` in anri's
units (degrees and micrometres; a pixel is a pixel; a dimensionless quantity has ``unit = "1"``).

**Definition:** a quantity.

- **su** is the standard uncertainty: one standard deviation, in the value's unit. (Crystallographers have called it
  the esd, the estimated standard deviation.) None means unknown, not zero.
- **source** is one of ``"set"`` (given by a person), ``"nominal"`` (a design value, e.g. a lens's), ``"measured"``
  (measured outside anri: say how in a comment), ``"fitted"`` (by an anri stage: the group names it, below) or
  ``"imported"`` (from an ImageD11 file).
- **Units of angles.** Every angle that a motor turns (the goniometer's stages and their offsets) is in degrees, the
  unit of anri's public functions. The detector's tilts may be given in radians, as ImageD11 and FABLE give them, and
  small spreads (divergence, orientation spreads) are in radians. Whatever the convention, the unit is written.

**Energy or wavelength.** The beam's wavelength may be given as an energy (``unit = "keV"``), converted by

.. math::
    :label: par-energy

    \lambda = \frac{hc}{E}, \qquad hc = 12.398419843320026\ \text{keV Å},

with :math:`h`, :math:`c` and the elementary charge exact by the SI's definition (2019), so :math:`hc` is exact; the
number is its value in float64.

**Definition:** the SI's constants. **Proof:** ``tests/theory/test_parameters.py::test_hc`` (the float64 value of
the exact :math:`hc`).

Quantities fitted together
--------------------------

A fit returns a covariance of the quantities it freed. It is written as their standard uncertainties and their
correlation matrix :math:`\matr{C}`, so that no number is stored twice:

.. math::
    :label: par-cov

    \matr{\Sigma} = \matr{D}\,\matr{C}\,\matr{D}, \qquad \matr{D} = \operatorname{diag}(\sigma_1, \dots, \sigma_n).

**Definition:** the covariance of a group.

From a fit's covariance the written numbers are

.. math::
    :label: par-corr

    \sigma_i = \sqrt{\Sigma_{ii}}, \qquad C_{ik} = \frac{\Sigma_{ik} + \Sigma_{ki}}{2\,\sigma_i\sigma_k}\ (i \ne k),
    \qquad C_{ii} = 1,

which satisfy :eq:`par-cov` for a symmetric :math:`\matr{\Sigma}`. A computed covariance is symmetric only to its
rounding (an inverse, a product of matrices), and the quotient leaves the diagonal a few ulps from 1: the written
correlation is exactly symmetric, with an exact unit diagonal, as a correlation is.

**Proof:** ``tests/theory/test_parameters.py::test_correlation``, ``tests/theory/test_parameters.py::test_correlation_code``.

**Code:** :func:`anri.io.params.correlation`.

A change of units scales each quantity by a positive factor, :math:`\vec{x}' = \matr{S}\vec{x}` with :math:`\matr{S}`
diagonal: then :math:`\vec{\sigma}' = \matr{S}\vec{\sigma}` and :math:`\matr{C}` is unchanged. An energy given for a
wavelength is not linear: to first order :math:`\sigma_\lambda = \lambda\,\sigma_E / E`, and since
:math:`d\lambda/dE < 0` the wavelength's row and column of :math:`\matr{C}` change sign:

.. math::
    :label: par-cov-units

    \matr{\Sigma}' = \matr{J}\matr{\Sigma}\matr{J}^T, \qquad \matr{J} = \operatorname{diag}(j_1, \dots, j_n)
    \quad\Longrightarrow\quad
    \sigma'_i = |j_i|\,\sigma_i, \qquad C'_{ik} = \operatorname{sgn}(j_i)\operatorname{sgn}(j_k)\,C_{ik}.

**Proof:** ``tests/theory/test_parameters.py::test_cov_units``.

The quantities of one fit within one tier (below, "Files and tiers") are a **group**: they are written together, in
one table, with their correlation, the stage file that fitted them, its groups in other tiers, and what it held fixed:

.. code-block:: text

    [detector.eiger.pose]
    group = { fitted = "si_0103_calib.h5", id = "4f1c...", partners = ["beam.wavelength"],
              held = { "detector.eiger.pose.tilts[0]" = "4f1c...", "detector.eiger.sensor.thickness" = { value = 750.0, unit = "um", source = "nominal" } } }
    distance = { value = 148784.06, unit = "um", su = 1.5, source = "fitted" }
    centre = { value = [1121.071, 1065.974], unit = "px", su = [0.01, 0.01], source = "fitted" }
    tilts = { value = [-1.43e-3, -1.50e-3, 3.94e-3], unit = "rad", su = [0.0, 2e-5, 2e-5], source = "fitted" }
    correlation = [...]  # over distance, the centre's two numbers and tilts[1], tilts[2]

(A record is one line in the file; it is broken here to be read.) A record ``params`` writes also names its
``quantities``, so other quantities of the same table, set beside it by hand (a block's own ``dty`` beside the
day's wedge), are not taken for its members; a record without them has every quantity of its table. The correlation is over the group's free numbers, in
the order they are written (a list's in its order).

- ``partners`` names, by full name, the quantities the same fit wrote in groups of other tiers.
- ``held`` names, by full name, what the fit kept fixed, each with where its value came from: the ``id`` of the fit
  that made it, or, for a value no fit made, the value itself (``value``, ``unit``, ``source``). A held number of the
  group's own list (``detector.eiger.pose.tilts[0]``) has the group's own id, and its ``su`` is 0; a quantity held
  whole has none.

**Anri's rule:** a group goes together. Its members are the quantities its file wrote beside it. A file that
overrides some quantities of a group set by a file below it, but not all, is refused: a value is only as good as the
values it was fitted with. Groups of different quantities share a table: a later file may add quantities and groups
to a table that holds one (the calibration's wavelength and the detector fit's bandwidth both in ``[beam]``). A table
holding several is merged as a list of records, each naming its ``quantities`` and holding its own ``correlation``:

.. code-block:: toml

    [beam]
    group = [{ fitted = "al_rotation.h5", id = "4f1c...", quantities = ["wavelength"], ... },
             { fitted = "al_detector.h5", id = "9a07...", quantities = ["bandwidth"], ... }]

(:func:`anri.io.params.groups` reads either form).

**What a calibration writes** (``python -m anri.calib params``): each group it freed, into the file of that group's
tier (below, "Files and tiers"). A fitted group is what one fit freed within one tier, so a fit reaching several tiers
writes several groups with the same ``fitted`` and ``id``, each naming the others as its partners:

- a ring, scan or rotation fit: the detector's pose (distance, centre and tilts, whole) to the setup, and the
  wavelength, when it was free, to the beam. The calibration file holds its fitted geometry as these tables
  (``geometry/beam`` and ``geometry/detector/<name>``, :func:`anri.calib.stages.write_geometry`), the rotation axis's
  tilt in its goniometer, as in a parameter file: never as ImageD11's parameters;
- a fit of the beam's spreads and the detector's response (``python -m anri.calib detector``): the bandwidth to the
  beam, the convergence to the optics, and the point spread (``psf``) to the detector at that energy, each unless
  held (``--hold``). It holds the sensor, and the wavelength of the rotation it was given; it reads that rotation's
  wavelength and pose from its parameter file, which must hold the rotation's (written from it by ``params``; refused
  otherwise). The pose is not recorded as held: the fit frees each spot's position on the detector, so the pose
  reaches the values it writes only through the spots' predicted widths, which a change of pose scales by its
  relative size (a distance 7 µm apart at 149 mm: :math:`5 \times 10^{-5}`), far below their errors. The values are
  the beam's, the lens's and the detector's, so another setup (a second lens, another detector at the same energy)
  may hold them with its own pose; the detector stage's file names the rotation in its provenance. The wavelength
  stays held: a bandwidth or a point spread belongs to its energy. The crystal's own path length is never written:
  it is the sample's.

A rotation or scan fit's pose was fitted with the axis at y0 (:doc:`calibration`, :eq:`cal-origin-gauge`,
:eq:`cal-rot-y0`), so the pose and the wavelength record the offsets of the translations below the scanned rotation
(the ``dty`` stage's, :math:`-y_0`) as held: where the calibration's parameter file gives none, or another (y0 the
scan's reading, or the indexer's), ``params`` writes the one used in the file it is given (source ``set``). They are
the pose's reference, not a check: a chain with other offsets there moves the pose with the beam (below), logged.

**The beam moves; the goniometer and the detector do not.** Focusing optics put in or taken out (lenses for
diffraction, none for tomography) move the beam across the hall, so each block measures its own y0
(:doc:`indexing`, "The rotation axis and the sample's drift"). In the beam's frame (the lab), every part fixed in the
hall moves the other way, together. For the goniometer that is a change of the offsets of its translations below the
scanned rotation: with the rotations' coordinates unchanged, a change :math:`\Delta_k` of translation :math:`k`'s offset
is, by :eq:`frm-carry`, the translation :math:`T(\Delta_k \hat{d}_k)` in front of the whole stack, so every point of the
sample moves by

.. math::
    :label: par-beam-move

    \vec{\delta} = \sum_{k} \Delta_k\, \hat{d}_k = \vec{t}_L(\vec{o}) - \vec{t}_L(\vec{o}_{\text{ref}}),
    \qquad \hat{d}_k = \matr{R}_1 \cdots \matr{R}_{k-1}\, \hat{a}_k,

over the translations :math:`k` below the scanned stage, with :math:`\vec{o}_{\text{ref}}` the offsets the pose was
fitted at and :math:`\vec{o}` the chain's (:math:`\vec{t}_L` of :eq:`frm-reduce`; for the tilted-axis stack,
:eq:`frm-stack`, :math:`\vec{\delta} = -(y_0 - y_{0,\text{ref}})\,\hat{y}_l`). The detector, fixed in the hall with
the goniometer, moves by the same :math:`\vec{\delta}`: its pixel (0, 0) goes to :math:`\vec{d}_0 + \vec{\delta}`, its
steps along slow and fast unchanged, and its distance and beam centre are those of :eq:`par-det-basis` for the moved
pixel (0, 0), its tilts unchanged. Every predicted peak is then where it was relative to the sample
(:eq:`cal-origin-gauge`), so the pose fitted at one y0 serves another exactly. About :math:`\Delta / p` pixels of beam
centre for a move :math:`\Delta` across the beam: 0.013 pixel per µm on 75 µm pixels.

**Definition:** the pose of a moved beam. **Proof:** ``tests/theory/test_parameters.py::test_beam_move`` (a change of a
translation's offset below the scanned stage moves every point by :math:`\Delta_k\hat{d}_k`, for a stack of rotations
and translations below, the scanned stage and a stage above, any axes and pivots; the moved pixel (0, 0) moves every
pixel by :math:`\vec{\delta}`), ``tests/theory/test_parameters.py::test_beam_move_code``.

**Code:** :func:`anri.geom.instrument.beam_shift`, :func:`anri.geom.detector.translate`,
:func:`anri.io.params.load_geometry`.

It assumes that the beam moved parallel to itself, that the goniometer and the detector did not move (a remounted
goniometer, or a detector moved, needs a new calibration), and that the offsets record the whole move: y0 sees only
the beam's move along :math:`\hat{d}`, not its height, which a single rotation cannot fix either (:doc:`calibration`,
"What a rotation separates"). A change of an offset of a rotation, of a stage above the scanned one, or of a translation
below a rotation (its direction :math:`\hat{d}_k` turns with that rotation's reading, which a parameter file does not
hold) is not taken for the beam's: the chain is refused unless accepted, as for any held value. Without an instrument (a powder image's rings)
nothing places the sample by its stages, and the pose is read as written. The pose follows the offsets of the parameter files:
a y0 given to a stage as an option, or measured by the index fit, moves it once ``params`` has written it into the
block (:doc:`indexing`); until then the histogram bins with the pose as fitted, :math:`\Delta / p` pixels off.

The correlations between groups (the wavelength's with the distance, strong in a ring fit; the core's with the
convergence) are not written: each group names its calibration file, which keeps the whole covariance. A tier's file
is never overwritten: a calibration writes a new variant of it, based on the file that held the group before (the
file it replaces, :math:`\mathcal{T}` below, and so its other quantities), and a block chooses a variant through its
base list. ``params`` also writes the file it is given, based on the calibration's parameter file and the new
variants, to use at once. A free lattice scale is a new CIF (``[phases]``), written beside the file.

**Code:** :func:`anri.calib.stages.write_params`. On the command line one quantity of a
group may be overridden; the group's correlation is then dropped, and the stage logs it.

Files and tiers
---------------

A parameter file is TOML: one table per stage's options (``[histogram]``, ``[fit]``, ...: :mod:`anri.io.params`), the
phases (``[phases]``: :mod:`anri.io.phases`), and the experiment: ``[gonio]`` (the instrument and the offset of each
stage), ``[beam]``, ``[detector.<name>]`` and ``[optics.<name>]``. Values that hold for many scans are written once,
in a file of their own, and a file names the files it builds on:

.. code-block:: toml

    # z45_block3.toml
    base = ["id11.toml", "nscope.toml", "eiger.toml", "al_crl.toml", "al_crl_43kev.toml"]

    [gonio.offsets]
    dty = { value = -12.3, unit = "um", source = "fitted" }     # the offset is -y0: y0 = 12.3 um, this block only

A file's values are those of its files in order: its bases' files, each base resolved the same way first, then its
own. A file reached twice (two bases building on one file) is read once, where it is first reached:

.. math::
    :label: par-merge

    \mathcal{P}(F) = \mathcal{T}(G_1) \oplus \cdots \oplus \mathcal{T}(G_m),
    \qquad
    (G_1, \dots, G_m) = \mathcal{L}(F) = \mathcal{L}(B_1) \cup \cdots \cup \mathcal{L}(B_n) \cup (F),
    \qquad
    (\mathcal{A} \oplus \mathcal{B})(q) = \begin{cases} \mathcal{B}(q) & q \in \mathcal{B} \\
    \mathcal{A}(q) & \text{otherwise}, \end{cases}

with :math:`\mathcal{T}(G)` the quantities written in :math:`G`, :math:`B_1 \dots B_n` the bases of :math:`F`,
:math:`q` a quantity's full name (``detector.eiger.pose.distance``), and :math:`\cup` of two lists the first followed
by those of the second not in it, in order. Without a file reached twice, :math:`\mathcal{P}(F) = \mathcal{P}(B_1)
\oplus \cdots \oplus \mathcal{P}(B_n) \oplus \mathcal{T}(F)`, since :math:`\oplus` is associative. A stage takes the
defaults, then :math:`\mathcal{P}` of its parameter file, then the command line: the order the stage options already
follow.

**Definition:** a file's parameters. **Proof:** ``tests/theory/test_parameters.py::test_merge_code``.

**Code:** :func:`anri.io.params.load`, :func:`anri.io.params.read`.

- Paths are relative to the file that names them. A file that is its own base, through any chain, is refused.
- A quantity set by two files of a chain is allowed (the later wins), and the stage logs it, so that an accidental
  override shows.
- A file is read once so that a variant may build on a file its block also names (``params`` writes such files:
  above): read again, it would set its values a second time, over any file between.
- A stage records every value it used, and the file each came from, in its provenance; ``show --params`` writes them
  back as one file that remakes the result.
- **Alternatives are variants.** Two values of a quantity that are not yet decided between (two calibrations, a range
  explored) are two files, and each run says which it used.

**Tiers.** Every quantity has one tier, set by what it is shared across, and is written in a file of that tier:

.. list-table::
    :header-rows: 1
    :widths: 22 30 48

    * - Tier
      - Example file
      - Quantities
    * - station
      - ``beamline/nscope.toml``
      - ``[gonio]``'s instrument and roles
    * - detector, any energy
      - ``detector/eiger_<serial>.toml``
      - shape, pixel size, o-matrix, mask, distortion, the sensor's thickness, ``max_rate``
    * - detector at E
      - ``detector/eiger_<serial>_54keV.toml``
      - its thresholds, the sensor's absorption length at E, the point spread (``psf``)
    * - beam at E
      - ``beam/54keV.toml``
      - wavelength, bandwidth, polarisation
    * - optics at E, per lens
      - ``optics/al_crl_54keV.toml``
      - ``[optics.<name>]``: the lens's description, its number of lenses, the convergence, the focus
    * - setup: a detector's position and a beam path
      - ``setups/al_crl_54keV.toml``
      - the detector's pose (distance, tilts, centre)
    * - block
      - ``blocks/<sample>_<block>.toml``
      - its bases, ``[gonio.offsets]`` (y0, wedge); the beam's ``profile``, ``size`` and ``fwhm``, measured per
        experiment

The tier is read from the quantity's name (:func:`anri.io.params.tier`), never from the file. A beamline scientist
may keep the files of the first tiers for what rarely changes and copy them into an experiment; every file lives in
the experiment. The sample's own quantities, such as the detector fit's path length through the crystal, are never
written to a parameter file. The pose is one group of the setup: a single rotation fits the distance and tilts with
the centre, so they are not shared between setups until a joint fit frees them together ("Several detectors", below);
two setups' distances and tilts agreeing within their errors is a check worth making.

**Partners and held values.** A value is only as good as the values it was fitted with, and once the groups of one
fit sit in files of different tiers, a block may combine them with others. Let :math:`\iota(q)` be the id of the group
holding the quantity :math:`q` in :math:`\mathcal{P}(F)` (none for a value no fit made). Two groups :math:`g` and
:math:`k` are **consistent**, :math:`g \sim k`, if they come from one fit or one was fitted holding a value of the
other:

.. math::
    :label: par-partners

    g \sim k \iff \iota_g = \iota_k \ \lor\ \exists q \in k: h_g(q) = \iota_k \ \lor\ \exists q \in g: h_k(q) = \iota_g,

with :math:`h_g(q)` the id that :math:`g` records for a value :math:`q` it held. :math:`\mathcal{P}(F)` is accepted
if every group :math:`g` in it satisfies both

- **partners:** each partner :math:`q` of :math:`g` that :math:`\mathcal{P}(F)` holds is in a group :math:`k` with
  :math:`g \sim k`. A partner absent from the chain is allowed: the other lens's optics, in a block measured with
  this one;
- **held:** each value :math:`g` held is in :math:`\mathcal{P}(F)` and from where it was: in a group of the id
  :math:`h_g(q)`, or, held as a value, not fitted and equal to it (its value and unit).

Otherwise the loader refuses the chain, naming both (``optics.al_crl.convergence was fitted with beam.bandwidth from
fit X; this chain has it from fit Y``).

**A stage checks what it holds.** A stage that fits quantities from a starting file (``rings``, ``rotation`` and the
scan fit: the detector's pose, and the wavelength when it is free) loads that file with those quantities, the set
:math:`R`, left out of both conditions above: a partner or a held value in :math:`R` is not checked, every other one
is. The stage replaces them, and what it writes records what it held (``params`` loads the file it writes, so the
result is checked whole). A start that pairs one setup's fitted wavelength with the motors' pose for another setup
is then accepted by the fit that replaces that pose, and by nothing else: as a block it is refused. This extends "a fitted group is replaced whole or not at all" from one file to
the whole chain: recalibrating anything flags every value fitted with it, rather than mixing them silently. The
alternative in :eq:`par-partners` is what lets one value serve several setups: the Si setup's pose, fitted holding the
Al rotation's wavelength, is consistent with that wavelength, whose own partner is the Al setup's pose.

A mismatch may be accepted, by naming a quantity of the group it concerns in ``accept = [...]``, a key beside
``base`` (its lists of every file in the chain together). An accepted mismatch is logged, and kept in the merged file
that every stage stores in its provenance.

**Definition:** the consistency of a chain, and of a stage's start (:math:`R`). **Proof:**
``tests/theory/test_parameters.py::test_partners_code``.

**Code:** :func:`anri.io.params.load`, :func:`anri.io.params.check_groups`.

**The optics are chromatic.** A lens's focal length goes as :math:`E^2` (``agents/id11.md``, "Optics"), so the
wavelengths in the bandwidth focus at different distances, and the spread of directions at the sample depends on the
bandwidth: part of the correlation between the two that a detector fit finds is the optics, not only the fit failing to
separate them. The tiers stand: the convergence is what the lens delivers at that energy and bandwidth, and its group
records the bandwidth it was fitted with (as a partner, or held).

**A worked example: two lenses at one energy.** One Si cube rotated behind the Al CRLs, then behind the Si lenses,
at 54 keV:

1. Before the data: the station, the detector, the detector at 54 keV (its threshold), the beam (the nominal
   wavelength) and both optics (the lenses' descriptions), all set or nominal.
2. The Al rotation (``rotation``, then ``params``): the wavelength to the beam, the pose to the Al setup.
3. The Si rotation, the wavelength held (``--free`` without it), from a start of the motors' pose and the Al
   rotation's wavelength (accepted by the stages that refit the pose: "A stage checks what it holds"): the pose to the
   Si setup, holding the Al rotation's wavelength.
4. The Al detector fit: the bandwidth to the beam, the convergence to the Al optics, the point spread to the
   detector at 54 keV: one fit id, each the others' partners, the rotation's wavelength held (its pose read, not
   held: "What a calibration writes").
5. The Si detector fit with ``--hold psf,bandwidth``: the convergence to the Si optics, holding the Al fit's.
6. Each block: its base list (station, detector, detector at 54 keV, beam, one optics, one setup) and its y0.

Every value then comes from exactly one fit, and the order of steps 4 and 5 is a choice: the better counted rotation
first. A joint fit of both rotations would remove it ("Several detectors", below).

**Anri's rule:** the parameters of a scan are chosen, never inferred. Motor positions are not trusted between scans
(few are absolutely encoded or driven in closed loop), so no stage decides from a time or a positioner which
calibration holds for a scan: the parameter file says it.

The stages of an instrument
---------------------------

Each stage of an instrument (:doc:`frames`, "Instruments") has a name: its motor's, or for a stage without a motor
the ``name`` its instrument file gives it (e.g. ``tilt_x``). Its coordinate is its reading plus its offset,
:math:`q = m + o` (the :math:`-m_0` of :eq:`frm-stage`), and a parameter file gives the offsets by stage name
(``[gonio.offsets]``).

A technique names the **roles** it needs: a scanning 3DXRD scan needs ``omega``, the rotation it turns, and ``dty``,
the translation it steps between rows, below ``omega``; a box-beam scan needs ``omega`` only. A scan says which stage
plays each role, as ImageD11's ``omegamotor`` and ``dtymotor`` do. The parameter file says it, with the instrument, in ``[gonio]``:

.. code-block:: toml

    # nscope.toml: a station, written once
    [gonio]
    instrument = "ESRF_ID11_NSCOPE"   # a built-in instrument, or the path of an instrument file
    omega = "rot"           # the stage the scan turns
    dty = "dty"             # the stage it steps across the beam

The instrument file and ``[gonio]`` hold different things. The instrument file describes the machine: its stages,
their axes and pivots, and its motors' units, for every experiment on it, with nothing fitted. ``[gonio]`` describes
one scan on it: which instrument it is, which stage plays each role, and the offsets (``[gonio.offsets]``), which are
calibrated and change from block to block.

- ``instrument`` is a key of :data:`anri.geom.instrument.INSTRUMENTS` (``ESRF_ID11_NSCOPE``, ``ESRF_ID11_TDXRD``, ``ESRF_ID03``), or else
  the path of an instrument file, relative to the parameter file that names it.
- ``instrument``, ``omega`` and ``dty`` are the options of those names of every stage that takes them
  (:func:`anri.io.params.stage_table`): the command line wins over them, and giving one in ``[gonio]`` and in a
  stage's table is refused. A stage refuses to run without them: they are never inferred.

y0, the dty at which the ``omega`` axis is in the
beam, is **minus** the offset of the ``dty`` stage: the stage's coordinate is :math:`\text{dty} - y_0`, so its offset
is :math:`o = -y_0`, and y0 = 12.3 µm is written ``dty = { value = -12.3, unit = "um" }``. There is no separate y0 key:
one way to give it. It changes whenever the beam or the rotation axis moves (a lens moved in and out, a stage moved),
so it is written per block.

An importer gives another program's rotation axis as ``[gonio.axis]`` (its direction, and where it passes the beam);
:func:`anri.io.params.gonio_offsets` writes it as ``[gonio.offsets]`` of an instrument's stages, by
:eq:`frm-axis-tilt`: the angle of the tilt below ``omega`` that holds the direction, the offset on ``dty``, and the
turn of the sample (:eq:`par-roll-stack`) on ``omega``.

Several detectors
-----------------

Detectors are named tables, ``[detector.<name>]``, each with its own shape, pixels, o-matrix, mask, distortion,
sensor and point spread, and its own pose (distance, beam centre, tilts: the group a calibration fits). The beam,
its energy included, is one table, ``[beam]``, shared by every detector: one calibration's energy holds for all of
them.

- **A calibration writes what it freed**, by tier. One that fits the energy with one detector writes the energy to
  the beam and that detector's pose to the setup, as partners. Recalibrating another detector, or the same one after
  it moved, holds the energy and writes only that detector's pose (``held`` records the energy's fit).
- **A scan says which detector recorded it**, or which ones if several recorded at once, and a stage takes the named
  detector's table. With one detector the name may be left out.
- **Fitting one energy to several detectors at once** is a joint fit, not a matter of files: the energy is shared
  and each pose is its own, so the normal matrix has a block per detector coupled only through :math:`\lambda`, and
  is solved by eliminating the poses (a Schur complement). It is not built: the energy is fitted with one detector and
  held for the others. Several rotations at one energy (two lenses, two setups) are the same problem: the wavelength,
  distance and tilts, or the bandwidth and point spread, shared; the centre, or the convergence and path length, per
  rotation. Until it is built, the shared values are fitted on one rotation and held for the others (the worked
  example above). Two detectors at different distances do not separate :math:`\lambda` from the distances by
  themselves: each ring's :math:`\tan 2\theta` gives :math:`\lambda / d` against its detector's distance (``Powder
  rings`` in :doc:`calibration`), so the joint fit gains only where the poses are otherwise known.
- **Importers** name the detector they make: DCT's parameters may hold several (one table each), a PONI file or an
  ImageD11 file one (the name is given). ImageD11 knows one detector, so an export writes one file per detector.

A scan's geometry
-----------------

A stage's geometry file (its ``parfile``) is an anri parameter file (``.toml``) or ImageD11's (``pars.json`` or a
``.par``). From an anri file the geometry is its experiment tables, and nothing else:

- the wavelength, from ``[beam]``;
- the detector's table: its pose, pixel size and o-matrix, its distortion (``spatial``) and its mask (``mask``); with
  several detectors the stage is told which (an anri file of one detector needs no name);
- the offset of every stage of the instrument, from ``[gonio.offsets]``, in degrees for a rotation and micrometres for
  a translation; a stage the instrument does not have is refused. The ``dty`` stage's offset is :math:`-y_0`.

**The parameter file is the record.** Nothing of a scan's geometry comes from a DataSet then: not its distortion
files, its mask, nor its y0. A DataSet is rewritten as an analysis goes on, and a result should not change with it.
A file that gives no offset on ``dty`` has no y0 yet: the index fit measures it from the scan, or takes it as an
option (``y0``, a number or ``"measure"``; :doc:`indexing`, "The rotation axis and the sample's drift"). ImageD11's files are converted as below (:eq:`par-imaged11`), their wedge and chi
into the instrument's offsets, with the DataSet's distortion files, mask and y0: there the DataSet is the record.

A parameter file that has a ``[beam]`` or ``[detector]`` table is the ``parfile`` of every stage that takes one
(:func:`anri.io.params.stage_table`), and a stage file stores the merged file it read (the attribute ``geometry_file`` of its
``provenance``), so that the geometry a result used is in the result.

**Code:** :func:`anri.io.params.load_geometry`, :func:`anri.io.params.scan_gonio`, :func:`anri.io.params.lab_pars`.

The beam and the detector's response
------------------------------------

What the instrument does to a spot, besides where it puts it, is written in the experiment tables too, never in a
stage's defaults:

.. code-block:: toml

    [beam]
    wavelength = { value = 0.17712, unit = "angstrom", source = "fitted" }
    bandwidth = { value = 3e-4, unit = "1", source = "measured" }               # FWHM of d(lambda) / lambda
    profile = "gaussian"                                                        # a focused beam; "box": slits (DCT)
    fwhm = { value = 0.5, unit = "um", source = "measured" }                    # the profile's Gaussian blur
    polarisation = { value = 0.99, unit = "1", source = "nominal" }             # degree of horizontal polarisation

    [optics.al_crl]                                                             # the lens in the beam
    convergence = { value = [8e-5, 8e-5], unit = "rad", source = "nominal" }    # sd of the beam's direction (h, v)

    [detector.eiger]
    shape = [2162, 2068]
    threshold = { value = 27.0, unit = "keV", source = "imported" }             # the counting threshold
    max_rate = { value = 9.6e6, unit = "1/s", source = "nominal" }               # the counter's linear range

    [detector.eiger.sensor]
    thickness = { value = 750.0, unit = "um", source = "nominal" }
    absorption = { value = 111.0, unit = "um", source = "nominal" }             # absorption length at the energy

    [detector.eiger.psf]                                                        # the point spread
    core = { value = 0.29, unit = "px" }
    wing = { value = 1.28, unit = "px" }
    fraction = { value = 0.32, unit = "1" }

**Definition:** the beam's spreads and the detector's response.

- ``bandwidth`` is the FWHM of :math:`\Delta\lambda/\lambda`, the monochromator's. ``convergence`` is the standard
  deviation of the incoming beam's direction along :math:`\hat{e}_h` and :math:`\hat{e}_v` (:doc:`frames`, "The beam
  frame"), set by the focusing optics (:doc:`peak_shape`), or without optics by the source's size seen from the
  sample. It is the optics', so it is written in the lens's table, ``[optics.<name>]``, and a chain holds one: the
  block's base list says which lens was in. A chain with two optics tables is refused, and so is a ``convergence`` in
  ``[beam]`` (where it was written before), with a message saying where it goes: one way to give it, and no fallback.
  A beam without optics (slits, or the bare source) is described by an optics table too (``[optics.slits]``).
- ``profile`` is the beam's shape at the sample: ``"gaussian"``, a focused beam scanned across the sample in rows of
  dty, or ``"box"``, a flat top of ``size`` (horizontal, vertical) cut by slits, lighting the sample in one rotation
  (DCT, 3DXRD). ``fwhm`` is the FWHM of the profile's Gaussian blur: across dty, the whole of a focused beam, or the
  edges of a box. One key means one thing for both.
- ``polarisation`` is the beam's degree of linear polarisation in the horizontal plane (the plane normal to
  :math:`\hat{z}_l`, below): 1 for a beam polarised wholly horizontally, 0 for an unpolarised one, as the
  polarisation factor takes it (:eq:`int-pol`). An undulator's beam is close to 1, not exactly 1.
- ``threshold`` is a photon-counting detector's counting threshold: a photon depositing less energy in a pixel is not
  counted there. ``upper_threshold``, where the detector also counts below a second threshold (an Eiger2 in
  difference mode), is that one. Set at the beamline per experiment, usually half the photon energy; against the
  sensor's fluorescence lines it decides the point spread's wing (AGENTS.md, "The instrument"), so it is recorded
  with it. ``python -m anri.io import`` reads them from a Bliss master file (Lima's ``camera_settings``).
- ``shape`` is the detector's (slow, fast) pixels. ``sensor`` is its ``thickness`` and its ``absorption`` length
  at the beam's energy: a spot is smeared outward along its ray by where its photons stop. The two are of different
  tiers (above), so they are two quantities; a ``sensor`` written as one quantity of both, as before, is refused.
  ``psf`` is its point spread: a Gaussian core of sd ``core`` pixels and, with ``wing`` and ``fraction`` (both or
  neither), a wider Gaussian of sd ``wing`` holding that fraction of the counts. With ``core_slow`` the core is wider
  along the slow pixel axis (:eq:`det-psf-slow`): ``core`` is its sd along the fast axis, ``core_slow`` along the slow
  (a CCD's charge spreads more easily one way); without it the core is round. ``python -m anri.calib detector`` fits ``psf`` with the beam's ``bandwidth`` and the optics'
  ``convergence`` (:func:`anri.calib.stages.stage_detector`), and ``python -m anri.calib params`` writes them into
  their tiers' files. Given ``--hold``, it holds some of them (``psf``, ``bandwidth``, ``convergence``) at the
  parameter file's values, which its groups record as held, with the fit each came from.
- ``taper`` is a fibre-optic taper's spread across the field (:eq:`det-taper`), the detector's whatever the energy:
  ``centre`` (slow, fast raw pixels, its axis), ``radius`` (pixels, the length :math:`\rho` is counted in),
  ``widths`` (the sds of its Gaussians, pixels) and ``alpha`` (the shares on the axis), ``beta`` and ``gamma`` (one
  per width). All six or none.
  Measured on a grid image, not fitted: the detector stage holds it, each spot's shares at its pixel, and fits the
  screen's point spread (``psf``). The simulator does not draw it yet and refuses a file that gives one.
- ``max_rate`` is the counter's linear range, counts per second in one pixel (unit ``"1/s"``): the instantaneous rate
  above which a spot loses counts and widens (:ref:`theory_detector_counting`), e.g. the maximum count rate its maker
  specifies, 9.6e6 for an EIGER2 CdTe's 75 µm pixel [DECTRIS2025]_. The detector stage fits only the spots predicted
  below it.
- ``max_value`` is an integrating detector's linear range, ADU in one pixel and frame (unit ``"ADU"``), e.g. below
  its converter's largest value (65535 for 16 bits) by the amount where its response leaves linear: a measurement, or
  the maker's figure. The detector stage censors cells at or above it and fits only the spots predicted below it
  (:ref:`theory_detector_integrating`).
- ``shutter_delay`` is how long a shutter in front of the beam takes to open and close after the detector's gate
  (unit ``"s"`` or ``"ms"``), for a detector that integrates behind one (the Frelon): each frame's recorded omega range
  moves on by it at the frame's speed (:eq:`ps-shutter`). Absent: the light reaches the sample while the gate is open
  (a photon counter gated electronically, the Eiger, with the beam left on). Measured on an interlaced scan only.
- **None is assumed.** A stage that needs one of these takes it from its parameter file, or from its option of the
  same meaning (the command line wins, as for every option), and refuses to run without it, naming the key. They
  differ between experiments and are not settled for ID11 (AGENTS.md, "The instrument"): a default would be a guess
  that no result records as one. ImageD11's files hold none of them, so with those the options give them.
- **What depends on the energy** goes with the energy: the sensor's absorption length, and the point spread's wing
  (the detector's thresholds against its fluorescence lines): the detector-at-E tier (above).

**Code:** :func:`anri.io.params.response`, :func:`anri.io.params.given`.

**Several optics in one experiment.** The optics set the convergence and the beam's profile, and changing them may
move the beam on the detector and change the energy, so each lens has its optics file and each beam path its setup
(the pose calibrated with it), and a block names the ones it was measured with:

.. code-block:: toml

    # optics/al_crl_54keV.toml                      # optics/si_lens_54keV.toml
    [optics.al_crl]                                 [optics.si_lens]
    lenses = 173                                    convergence = { value = [8e-5, 7e-5], ... }
    convergence = { value = [6e-5, 6e-5], ... }

    # blocks/z12_block3.toml
    base = ["../beamline/tdxrd.toml", "../detector/eiger.toml", "../detector/eiger_54keV.toml", "../beam/54keV.toml",
            "../optics/al_crl_54keV.toml", "../setups/al_crl_54keV.toml"]
    [beam]
    fwhm = { value = 2.0, unit = "um", source = "measured" }
    [gonio.offsets]
    diffty = { value = -12.3, unit = "um", source = "fitted" }

No stage decides which optics a scan used (Anri's rule, above): its block's file says it.

What no measurement separates
-----------------------------

Some sets of parameters change every prediction in the same way: the data cannot tell them apart. Each is fixed by a
convention, and a fit never frees all of one set (it refuses with the set's name). The exact ones:

.. list-table::
    :header-rows: 1
    :widths: 22 44 34

    * - Set
      - What trades with what
      - Fixed by
    * - A rigid motion of everything
      - The beam, the goniometer and every detector moved together (below, :eq:`par-roll`)
      - The lab: :eq:`par-lab`
    * - The origins' shift
      - A constant lab shift of every scattering origin, and the distance and beam centre (:eq:`cal-origin-gauge`);
        for a single rotation, y0 and the beam centre
      - The origins on the beam
    * - Wavelength and lattice
      - Their ratio only (:doc:`calibration`, "What the scan separates")
      - Free one only: the wavelength on a calibrant, the lattice scale on any other sample
    * - Stages above ω
      - Their motion, and the sample's orientations and positions (:eq:`frm-gauge`), with ω's own offset
      - Applied from their readings, never fitted
    * - Pivots, in one scan
      - A pivot below ω, and the distance, y0 and the voxels' heights (:eq:`frm-pivot`)
      - Given, never fitted

And some quantities that the data determine only weakly, or not at all from some measurements: the detector's
tilt_x from rings (:doc:`calibration`, "Powder rings"), the distance against the wavelength from rings (through
:math:`\theta^2` only, same section), and the roll of dty against the rotation axis (below).

The lab and the beam
^^^^^^^^^^^^^^^^^^^^

Moving the beam, the goniometer, every detector and the sample by one rigid motion changes no prediction: every
distance and angle between them is kept. Of its six degrees of freedom, the lab frame (:doc:`frames`) fixes all six:

.. math::
    :label: par-lab

    \hat{k} = \hat{x}_l, \qquad
    \text{the beam through the origin}, \qquad
    \text{the origin on the } \omega \text{ axis}, \qquad
    \hat{a}_\omega - (\hat{a}_\omega \cdot \hat{x}_l)\,\hat{x}_l = r\,\hat{n}_0, \quad r > 0,

two rotations and two translations across the beam by the first two, the translation along it by the third, and the
rotation about it by the fourth: the ω axis's part across the beam lies along :math:`\hat{n}_0`, the instrument's own
ω axis with every stage at zero (its instrument file's), which is across the beam. On ID11 and ID03
:math:`\hat{n}_0 = \hat{z}_l`, so the axis lies in the plane of the beam and :math:`\hat{z}_l`, and
:math:`\hat{a}_\omega \cdot \hat{y}_l = 0`; a left-handed motor has :math:`\hat{n}_0 = -\hat{z}_l`; a goniometer whose
axis is horizontal (ESRF's old ID06) has :math:`\hat{n}_0 = \hat{y}_l`, and :math:`\hat{z}_l` stays up.

**Definition:** the lab frame, fixed by the beam and the ω axis.

**So a beam that moves is a change of the others.** The data see only where the beam is relative to the rest. A beam
moved across itself (a lens moved in and out) is, in the lab of :eq:`par-lab`, a change of y0 and of each detector's
beam centre; a beam turned is a change of the axis's tilts and of each detector's tilts and centre. Anri does not model
the beam's pose: a block whose beam moved gets its own y0 and beam centres, in a file that overrides only those.

**The rotation about the beam.** Let :math:`\matr{Q} = \matr{R}_x(\alpha)` turn the whole experiment about the beam.
It keeps the beam, :math:`\matr{Q}\hat{k} = \hat{k}`, and turns a detector into the same detector with its tilt_x
changed, since :eq:`frm-det` applies :math:`\matr{R}_x` last, about the beam:

.. math::
    :label: par-roll

    \matr{Q}\,\vec{v}_{\text{det}}(s, f;\ t_x) = \vec{v}_{\text{det}}(s, f;\ t_x + \alpha),

so a peak's ω (:eq:`dif-ewald`, which involves :math:`\vec{g}` only through :math:`|\hat{k}/\lambda + \vec{g}|`) and
its pixel (:eq:`dif-raytrace`, the meeting of a ray and a plane, which a rotation of both keeps) are unchanged when the
goniometer and the detector turn by :math:`\matr{Q}` together.

**Proof:** ``tests/theory/test_parameters.py::test_roll``.

On the ID11 and ID03 stacks (:doc:`frames`, "Instruments") the stages below ω are dty (along :math:`\hat{y}_l`), a
tilt :math:`w` about :math:`\hat{y}_l` and a tilt :math:`c` about :math:`\hat{x}_l`. Turned by :math:`\matr{Q}`, the
stack is the same stack with no tilt about :math:`\hat{x}_l`, a turn of the sample about the ω axis, and dty along
:math:`\matr{Q}\hat{y}_l`:

.. math::
    :label: par-roll-stack

    \matr{Q}\left(\text{dty}\,\hat{y}_l + \matr{R}_y(w)\matr{R}_x(c)\matr{R}_z(\omega)\,\vec{v}\right)
    = \text{dty}\,\matr{Q}\hat{y}_l + \matr{R}_y(w')\,\matr{R}_z(\omega)\,\matr{R}_z(\phi)\,\vec{v},
    \qquad
    \tan\alpha = -\frac{\tan c}{\cos w}, \qquad \sin w' = \sin w \cos c,

for some :math:`\phi`: the turn :math:`\matr{R}_z(\phi)` is a constant motion of the sample frame, absorbed by the
sample's orientations and positions (:eq:`frm-gauge`).

**Proof:** ``tests/theory/test_parameters.py::test_roll_stack`` (:math:`\matr{Q}\matr{R}_y(w)\matr{R}_x(c)` maps
:math:`\hat{z}` to :math:`\matr{R}_y(w')\hat{z}`, so :math:`\matr{R}_y(w')^T\matr{Q}\matr{R}_y(w)\matr{R}_x(c)` is a
proper rotation that keeps :math:`\hat{z}`, a turn about it).

**Anri's choice:** the goniometer's tilt about :math:`\hat{x}_l` is zero, by :eq:`par-lab`, and is never fitted. On
the ID11 and ID03 stacks it is the stage without a motor between the tilt about :math:`\hat{y}_l` and ω.

**A horizontal axis.** :eq:`par-roll` holds for any :math:`\alpha`, so the rotation about the beam can bring the
axis's part across the beam onto any direction across it: :eq:`par-lab` chooses :math:`\hat{n}_0`. For an axis along
:math:`\hat{y}_l` the stack's tilts are about :math:`\hat{z}_l` (towards the beam) and :math:`\hat{x}_l`, and the tilt
about :math:`\hat{x}_l` is again the one fixed at zero; neither the detector's tilt_x nor a tilt of the stack takes a
90° value, and :math:`\hat{z}_l` stays up, so the polarisation plane (below) is right. ImageD11 has no
:math:`\hat{n}_0`: its axis is :math:`\hat{z}` at zero, and a horizontal axis is written either as chi = 90° or by
turning the detector's tilt_x by 90° (the detector's o-matrix) and calling the lab's horizontal axis z. Both are the
same geometry turned about the beam (:eq:`par-roll`), and both import to the same anri parameters
(:eq:`par-imaged11-chi`, with the instrument's :math:`\hat{n}_0`).

What :math:`\matr{Q}` leaves behind is not a gauge: it is real geometry that the data barely see.

- **The roll of dty.** With the tilt about :math:`\hat{x}_l` at zero, dty runs along :math:`\matr{Q}\hat{y}_l`, not
  :math:`\hat{y}_l`: the angle between dty and the plane normal to the axis. Anri takes dty along :math:`\hat{y}_l`
  (its instrument files say so), which is wrong by
  :math:`\text{dty}\,(\matr{Q}\hat{y}_l - \hat{y}_l) = \text{dty}\,(0,\ \cos\alpha - 1,\ \sin\alpha)`: the lit layer
  (:eq:`frm-layer`) tilts about the beam by :math:`\alpha`. For :math:`\alpha = 1` mrad and dty = 500 µm, the origins
  are 0.5 µm off vertically (a spot moves by about as much, 0.007 pixels of 75 µm), and 0.25 nm horizontally.
- **The beam's own frame.** Polarisation, divergence and the beam's profile are defined along
  :math:`\hat{e}_h, \hat{e}_v` (:doc:`frames`, "The beam frame"), fixed by :math:`\hat{z}_l`, so they do not turn with
  :math:`\matr{Q}`. Turning them by :math:`\alpha` changes the polarisation factor (:eq:`int-pol`) at the rate

  .. math::
      :label: par-roll-pol

      \frac{\partial P}{\partial \alpha} = -2p\,(\hat{k}_{\text{out}} \cdot \hat{e}_h)(\hat{k}_{\text{out}} \cdot
      \hat{e}_v), \qquad \left|\frac{\partial P}{\partial \alpha}\right| \le p \sin^2 2\theta,

  **Proof:** ``tests/theory/test_parameters.py::test_roll_polarisation``.

  at most :math:`1.2 \times 10^{-4}` for :math:`\alpha = 1` mrad at :math:`2\theta = 20°`: far below counting noise.

So the polarisation plane is taken as the plane normal to :math:`\hat{z}_l`, which :eq:`par-lab` fixes by the ω axis,
and the roll of dty as zero. Both are assumptions, and these are their sizes.

ImageD11's parameters
---------------------

ImageD11's ``.par`` files are read and written by a conversion only, never by a stage: ``import`` makes an anri
parameter file from one, ``export`` writes one from an anri parameter file, for ImageD11's own tools.

**Anri's rule:** an ImageD11 file's lengths have no unit, and the conversion is told it. Its distance and pixel sizes
scale together (a ray's direction depends only on their ratios), so ImageD11 never needs one, and nothing in the file
says which it is. Anri does: a ray leaves a voxel whose size, dty and attenuation length are in micrometres
(:doc:`conventions`). So ``import`` and ``export`` take the length unit as a required argument, with no default, and
never work it out from a value's size (a pixel of 0.9 is as likely µm as mm). Where the import is also given an anri
detector file, whose pixel size states its unit, the two must agree, or it refuses. dty and y0 are in the unit of the
dty motor, which the instrument file states.

The quantities, with :math:`s_\ell` the size of the length unit given, in micrometres:

.. math::
    :label: par-imaged11

    L = s_\ell\,\text{distance}, \qquad (p_y, p_z) = s_\ell\,(\text{y\_size}, \text{z\_size}), \qquad
    (y_c, z_c) = (\text{y\_center}, \text{z\_center}), \qquad (t_x, t_y, t_z) = (\text{tilt\_x}, \text{tilt\_y},
    \text{tilt\_z}),
    \\
    \matr{O} = \begin{pmatrix} o_{11} & o_{12} \\ o_{21} & o_{22} \end{pmatrix}, \qquad
    \lambda = \text{wavelength}, \qquad
    w = -\text{wedge}, \qquad c = \text{chi},

with the beam centre in pixels, the tilts in radians, :math:`\lambda` in the unit of the cells it will be used with
(Å unless the import is told otherwise: ImageD11's cells, as every CIF, are in Å), and :math:`w`, :math:`c` in degrees, the tilts of the ω axis about :math:`\hat{y}_l` and :math:`\hat{x}_l` of
:eq:`frm-stack`: ImageD11's wedge turns the other way (:doc:`frames`).

**Definition:** ImageD11's parameters in anri's. ``tests/reference/test_imaged11.py`` checks the stack against
ImageD11's own (``test_omega_solns_id11_chi_wedge``).

**Chi.** Anri's lab has no tilt of the axis about the beam (:eq:`par-lab`), so an ImageD11 chi is turned away by
:eq:`par-roll-stack`: the tilt about :math:`\hat{y}_l` becomes :math:`w'`, the detector's tilt_x gains
:math:`\alpha`, and the tilt about :math:`\hat{x}_l` is zero,

.. math::
    :label: par-imaged11-chi

    \sin w' = \sin w \cos c, \qquad \tan\alpha = -\frac{\tan c}{\cos w}, \qquad t_x' = t_x + \alpha,

with the sample turned by the :math:`\phi` of :eq:`par-roll-stack`: a grain map made with ImageD11's chi is turned by
it too. It is exact but for the roll of dty and the polarisation plane (above), which ImageD11 does not model either.

**Proof:** ``tests/theory/test_parameters.py::test_roll_stack`` (the identity), and
``tests/theory/test_parameters.py::test_imaged11_round_trip``, ``tests/theory/test_parameters.py::test_imaged11_code``.

**Code:** :func:`anri.io.imaged11.import_pars`, :func:`anri.io.imaged11.export_pars`.

The commands are ``python -m anri.io import`` and ``python -m anri.io export``. ``import`` takes a ``pars.json`` or a
``.par``, the length unit, the detector's name and the instrument with its roles, and writes the experiment's tables:
``[gonio]`` with the offsets of :eq:`par-imaged11-chi` (:func:`anri.io.params.gonio_offsets`), ``[beam]``, the detector,
and ``[phases]`` from the ``pars.json``'s ``.par`` files. Given a DataSet, it also writes the DataSet's distortion
files, mask and detector shape into the detector's table and its y0 as the ``dty`` stage's offset; a pyFAI corner file
needs its :math:`o` (below), stated. ``export`` writes the geometry back as a ``.par`` with ImageD11's wedge from the
offsets' ω axis (:func:`anri.io.imaged11.axis_wedge`).

**Code:** :func:`anri.io.imaged11.import_files`, :func:`anri.io.imaged11.export_file`.

- **The detector** is named by the import (``[detector.<name>]``), and **the rotation axis** is the instrument's
  :math:`\hat{n}_0` (:eq:`par-lab`): ImageD11's axis is :math:`\hat{z}` at zero, so with :math:`\hat{n}_0 \ne
  \hat{z}_l` the whole geometry is first turned about the beam by the angle from :math:`\hat{z}_l` to
  :math:`\hat{n}_0` (:eq:`par-roll`; the detector's tilt_x takes it), which brings a horizontal axis written by
  turning the detector onto anri's. An axis pointing the opposite way across the beam from :math:`\hat{n}_0` is
  refused: it is a different instrument, or a left-handed motor not said so.
- **Left out on import:** ``t_x``, ``t_y``, ``t_z`` (a grain's position, where a calibrant sat: :eq:`cal-translation`,
  not the instrument's; anri's calibration holds them at zero for a ring fit, as ImageD11's ``silicon_calib``
  notebook does, and fits them per grain), the fit's settings (``*_vary``, ``fit_tolerance``, ``no_bins``, ``min_bin_prob``,
  ``weight_hist_intensities``) and the cell (phases are CIFs). ``omegasign`` other than 1 is refused.
- **Export** writes the inverse: lengths divided by :math:`s_\ell`, wedge :math:`= -w`, chi :math:`= 0`, ``t_x``,
  ``t_y``, ``t_z`` :math:`= 0` and ``omegasign`` :math:`= 1`. Exporting an import gives the file back when its chi is
  zero; otherwise its chi is in the detector's tilt_x and the wedge, the same geometry. Importing an export gives the
  anri parameters back exactly.

Other programs' geometry
------------------------

DCT and pyFAI place a detector by vectors: a point and the directions of its pixel axes in their own lab. Each
import turns their lab into anri's (:eq:`par-lab`), then reads anri's detector parameters off the vectors.

A detector placed by vectors
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

By :eq:`frm-det`, a pixel's steps along slow and fast, and pixel (0, 0), are

.. math::
    :label: par-det-basis

    \vec{S}_s = p_z \matr{R}\,(0, o_{21}, o_{11})^T, \qquad \vec{S}_f = p_y \matr{R}\,(0, o_{22}, o_{12})^T, \qquad
    \vec{d}_0 = L\hat{x}_l - z_c\vec{S}_s - y_c\vec{S}_f, \qquad
    \matr{R}\hat{x}_l = -\det\matr{O}\;\hat{S}_s \times \hat{S}_f,

with :math:`\matr{R} = \matr{R}_x(t_x)\matr{R}_y(t_y)\matr{R}_z(t_z)`. So :math:`p_z`, :math:`p_y` are the steps'
lengths; for each of the eight o-matrices, :math:`\matr{R}` is the rotation taking :math:`\hat{x}_l`,
:math:`(0, o_{21}, o_{11})`, :math:`(0, o_{22}, o_{12})` to :math:`-\det\matr{O}\,\hat{S}_s \times \hat{S}_f`,
:math:`\hat{S}_s`, :math:`\hat{S}_f`; the tilts are :math:`t_y = \arcsin R_{13}`, :math:`t_z = \operatorname{atan2}
(-R_{12}, R_{11})`, :math:`t_x = \operatorname{atan2}(-R_{23}, R_{33})` (for :math:`|t_y| < 90°`); and
:math:`(z_c, y_c, L)` solves the linear system :math:`z_c\vec{S}_s + y_c\vec{S}_f - L\hat{x}_l = -\vec{d}_0`.
Of the eight o-matrices, which all fit, the one whose :math:`\matr{R}` turns least (largest trace) is taken: the
others are the same detector with its pixel axes renamed and tilted by 90° or 180°. Steps that are not orthogonal
(a shear, which :eq:`frm-det` cannot hold) are refused unless the shear moves no pixel by more than a given fraction
of a pixel; then each step is turned by half the excess angle, in their plane.

**Proof:** ``tests/theory/test_parameters.py::test_det_basis``, ``tests/theory/test_parameters.py::test_det_basis_code``.

**Code:** :func:`anri.geom.detector.detector_from_basis`.

Another program's lab
^^^^^^^^^^^^^^^^^^^^^

A program whose beam runs along :math:`\hat{b}` through the point :math:`\vec{p}`, with its rotation axis along
:math:`\hat{a}` through :math:`\vec{r}` (all in its frame), is turned into anri's lab by

.. math::
    :label: par-lab-import

    \vec{v}_l = \matr{M}(\vec{v} - \vec{c}), \qquad
    \matr{M} = \begin{pmatrix} \hat{x}_l^T \\ (\hat{n}_0 \times \hat{x}_l)^T \\ \hat{n}_0^T \end{pmatrix}^T
    \begin{pmatrix} \hat{b}^T \\ (\hat{e} \times \hat{b})^T \\ \hat{e}^T \end{pmatrix}, \qquad
    \hat{e} = \frac{\hat{a} - (\hat{a} \cdot \hat{b})\hat{b}}{|\hat{a} - (\hat{a} \cdot \hat{b})\hat{b}|},

with :math:`\vec{c}` the point of the beam nearest the axis. :math:`\matr{M}` is a proper rotation taking
:math:`\hat{b}` to :math:`\hat{x}_l` and :math:`\hat{e}` to :math:`\hat{n}_0`: the conditions of :eq:`par-lab`. If
the beam misses the axis, the axis passes at :math:`\delta\,(\hat{n}_0 \times \hat{x}_l)` from the origin, with
:math:`\delta = (\hat{n}_0 \times \hat{x}_l) \cdot \matr{M}(\vec{r} - \vec{c})`: the import reports it (it is minus
the y0 of a dty along that direction, :ref:`theory_parameters`'s stages). An axis along the beam is refused.

**Proof:** ``tests/theory/test_parameters.py::test_lab_import``, ``tests/theory/test_parameters.py::test_lab_import_code``.

**Code:** :func:`anri.geom.gonio.lab_rotation`.

DCT
^^^

DCT's parameters (``parameters.mat``, or its HDF5 copy) hold ``labgeo``: the beam ``beamdir`` through DCT's origin,
the axis ``rotdir`` through ``rotpos``, and the length unit ``labunit`` (mm); and ``detgeo``, one entry per detector:
the pixel sizes ``pixelsizeu``, ``pixelsizev``, the unit vectors ``detdiru``, ``detdirv`` along the image's columns
(u) and rows (v), and the reference pixel ``(detrefu, detrefv)`` (1-based) at ``detrefpos``. A pixel
:math:`(u, v)` is at :math:`\vec{d}_{\text{ref}} + (u - u_{\text{ref}})p_u\hat{d}_u + (v - v_{\text{ref}})p_v\hat{d}_v`
(DCT's ``gtGeoDet2Lab``), and u runs along the fast axis, so anri's pixel :math:`(s, f)` is
:math:`(u, v) = (f + 1, s + 1)`:

.. math::
    :label: par-dct

    \vec{S}_s = s_\ell\,p_v\hat{d}_v, \qquad \vec{S}_f = s_\ell\,p_u\hat{d}_u, \qquad
    \vec{d}_0 = s_\ell\left(\vec{d}_{\text{ref}} + (1 - u_{\text{ref}})p_u\hat{d}_u
    + (1 - v_{\text{ref}})p_v\hat{d}_v\right), \qquad \lambda = \frac{hc}{E},

in DCT's frame, then turned into anri's lab by :eq:`par-lab-import` and read by :eq:`par-det-basis`; :math:`E` is
``acq.energy`` (keV) and :math:`s_\ell` the size of ``labunit`` in µm. DCT's beam passes through its origin. DCT's own
export to ImageD11 (``geometry_from_dct``) makes the same choice of pixels (y_center = :math:`u_{\text{ref}} - 1`).

**Definition:** DCT's detector geometry, from its source (``gtGeoDet2Lab``, ``gtGeoDetDefaultParameters``).
**Proof:** ``tests/theory/test_parameters.py::test_dct_code``.

**Code:** :func:`anri.io.dct.read_parameters`.

pyFAI
^^^^^

A PONI file gives, in metres, the distance :math:`L`, the point of normal incidence :math:`(\text{poni}_1,
\text{poni}_2)`, the pixel sizes :math:`p_1` (slow) and :math:`p_2` (fast), three rotations in radians and an
orientation (1 to 4; 3 if not given). pyFAI's pixel :math:`(d_1, d_2)` (raw slow, fast) is at

.. math::
    :label: par-pyfai

    \vec{t} = \matr{R}_3\matr{R}_2\matr{R}_1
    \begin{pmatrix} (d_1' + \tfrac12)p_1 - \text{poni}_1 \\ (d_2' + \tfrac12)p_2 - \text{poni}_2 \\ L \end{pmatrix},
    \qquad \vec{v}_l = (t_3, -t_2, t_1),
    \\
    \matr{R}_1 = \begin{pmatrix} 1 & 0 & 0 \\ 0 & \cos r_1 & \sin r_1 \\ 0 & -\sin r_1 & \cos r_1 \end{pmatrix},
    \quad
    \matr{R}_2 = \begin{pmatrix} \cos r_2 & 0 & -\sin r_2 \\ 0 & 1 & 0 \\ \sin r_2 & 0 & \cos r_2 \end{pmatrix},
    \quad
    \matr{R}_3 = \begin{pmatrix} \cos r_3 & -\sin r_3 & 0 \\ \sin r_3 & \cos r_3 & 0 \\ 0 & 0 & 1 \end{pmatrix},

with :math:`d_i' = N_i - 1 - d_i` along an axis that the orientation flips (1: both, 2: slow, 4: fast, 3: neither)
and :math:`d_i' = d_i` otherwise. pyFAI's :math:`t_3` is along the beam and :math:`t_1` up; :math:`\vec{v}_l` maps
them to anri's lab (beam through the sample, so the lab is pyFAI's turned, :eq:`par-lab` with
:math:`\hat{n}_0 = \hat{z}_l`: pyFAI has no rotation axis, and powder rings do not see it). The detector is then
read by :eq:`par-det-basis` (untilted, orientation 3: :math:`(z_c, y_c) = (\text{poni}_1/p_1 - \frac12,
\text{poni}_2/p_2 - \frac12)`, the pixel whose centre is the point of normal incidence), and :math:`\lambda` from
metres to Å.

**Definition:** pyFAI's geometry, from its source (``pyFAI.geometry.core``, ``pyFAI.detectors``).
**Proof:** ``tests/theory/test_parameters.py::test_pyfai_code``.
``tests/reference/test_pyfai.py`` checks the import against pyFAI's own pixel positions and its own export to
ImageD11.

**Code:** :func:`anri.io.pyfai.read_poni`.

Distortion files
^^^^^^^^^^^^^^^^

A detector's table names its distortion file, and says what kind it is; the file is never copied into the TOML:

.. code-block:: toml

    [detector.eiger.spatial]
    kind = "nexus"              # "nexus", "edf" or "spline"
    file = "newSpatial.h5"      # for "edf": file = ["e2dx.edf", "e2dy.edf"], dx along fast, dy along slow
    centre_offset = 0.0         # "nexus" only: where an undistorted pixel d's corners centre, less d, in pixels
    orientation = 3             # "nexus" only, optional: pyFAI's orientation of the file (par-pyfai-oriented)

The path is relative to the TOML file that names it. Each kind is read into anri's maps (:eq:`det-spatial`): raw
pixel :math:`(s, f)` is at :math:`(s + \Delta s, f + \Delta f)` on the ideal detector, zero where undistorted, with
the beam centre in the same pixels (:eq:`frm-det`).

- **edf**: two images, :math:`\Delta f` and :math:`\Delta s`, read as they are: ImageD11's ``e2dx``, ``e2dy``. Or
  maps one larger each way, :math:`(n_s + 1) \times (n_f + 1)`, of the pixels' corners: :math:`C_s(i, j)` and
  :math:`C_f(i, j)` displace the corner at :math:`(i, j)`, in coordinates where pixel :math:`d` spans
  :math:`[d, d + 1]` (Fit2D's and pyFAI's). ID11 writes a taper detector's spline so (``frelon36_spline_*_dx.edf``,
  2049 × 2049 for the 2048 × 2048 Frelon), beside a NexusDetector file of the same corners. The detector's shape
  tells the two apart: a map of the detector's shape is of pixels, one larger each way of corners.
- **nexus**: pyFAI's NexusDetector file (HDF5), each pixel's four corners :math:`\vec{c}_k` in metres (:math:`z`,
  then :math:`t_1`, :math:`t_2` of :eq:`par-pyfai`), with the pixel sizes :math:`p_1`, :math:`p_2`.
- **spline**: Fit2D's spatial distortion file: two bicubic B-splines, :math:`D_X` (along fast) and :math:`D_Y` (along
  slow), of Fit2D's pixel coordinates :math:`(x, y)` = (fast, slow), in which pixel :math:`d` spans
  :math:`[d, d + 1]`; a pixel's corrected position is its centre plus the splines there.

.. math::
    :label: par-spatial

    \text{nexus:}\quad \Delta s = \frac{\bar{c}_1}{p_1} - o - s, \quad \Delta f = \frac{\bar{c}_2}{p_2} - o - f;
    \qquad
    \text{spline:}\quad \Delta s = D_Y(f + \tfrac12, s + \tfrac12), \quad \Delta f = D_X(f + \tfrac12, s + \tfrac12),
    \qquad
    \text{edf corners:}\quad \Delta s = \tfrac14 \textstyle\sum_{i \in \{s, s+1\}, j \in \{f, f+1\}} C_s(i, j),
    \quad \Delta f = \tfrac14 \textstyle\sum_{i, j} C_f(i, j),

with :math:`\bar{c}` the mean of a pixel's corners and :math:`o` the file's ``centre_offset``: :math:`\frac12` in
pyFAI's convention (an undistorted pixel :math:`d` has corners at :math:`dp` and :math:`(d + 1)p`), 0 in the files
that put pixel centres at the integers (below). A spline's centre :math:`d + \frac12` plus its displacement is, less
the constant :math:`\frac12`, anri's position: pyFAI evaluates it there (``Detector.calc_cartesian_positions``).
The corners' maps are the nexus form with :math:`\vec{c}_k = (i_k + C(i_k, j_k)) p`, :math:`o = \frac12`: the mean of
the four corners is the pixel's centre :math:`d + \frac12` plus the mean of their displacements.

**Definition:** the distortion files' maps, from pyFAI's and Fit2D's conventions. **Proof:**
``tests/theory/test_parameters.py::test_half_pixel``, ``tests/theory/test_parameters.py::test_corner_maps``,
``tests/theory/test_parameters.py::test_spatial_code``.

**Code:** :func:`anri.io.spatial.read`, :func:`anri.io.imaged11.read_spatial` (a DataSet's files),
:func:`anri.io.pyfai.read_poni` (a PONI file's pointer).

**The half pixel is in the file.** Nothing in a corner file says where its pixel centres are, and ID11 has files of
both kinds. J. Kieffer's grid fit of the Eiger2 CdTe 4M (``Eiger2CdTe_4M_ID11.h5``) follows pyFAI: the last pixel,
(2161, 2067), has its corners at 2161.22 and 2162.22 pixels along slow and 2067.21 and 2068.21 along fast, pixel
edges plus a distortion of about 0.2 (:math:`o = \frac12`). J. Wright's module fit (the EigerPowderSpatial notebooks,
Zenodo 10.5281/zenodo.6344000) moves each module of 512 × 513 pixels rigidly, in coordinates whose pixel centres are
the integers (the peaks' centres of mass), and writes the corners of ``newSpatial.h5`` at that motion of :math:`s \pm
\frac12`, :math:`f \pm \frac12`: their mean is the moved centre (:math:`o = 0`). ID11's datasets use files of this
second kind. The same notebooks write ``e2dx.edf`` and ``e2dy.edf`` as the moved centre less :math:`(s, f)`: anri's
maps, with no half pixel.

So :math:`o` is stated with the pointer, with no default, and never worked out from the file, as the length unit of
ImageD11's files is not. It is cross-checked: :math:`\bar{c}/p - d` averages near :math:`o` over the detector (a fit's
distortion is a fraction of a pixel on average). The file holds only the sum :math:`o + \overline{\Delta}` of the
offset and the mean displacement, so the check is decisive only where that premise holds: a file whose mean is within
a quarter of a pixel of the other convention's :math:`o` (:math:`\frac12 - o`), and not of the stated one, is refused
(the error the check is for: a file of the other kind). A mean within a quarter of a pixel of neither is a distortion
of several pixels on average, a taper detector's, which cannot tell the two apart: the stated :math:`o` stands. ID11's
Frelon 36 corners (``frelon36_spline_20240604_full.h5``, from its spline, :math:`o = \frac12`) are displaced by -3.04
pixels along slow and +1.30 along fast on average, up to 29 pixels at the edges. There the stated :math:`o` only moves
the fitted beam centre by half a pixel, which a calibration with the same map absorbs. A
distortion map and a beam centre are one group: a centre is used only with the map it was fitted with. Mixing two
readings of one file shifts every pixel by :math:`(\frac12, \frac12)`, as a beam centre wrong by half a pixel: at
75 µm pixels and :math:`L = 150` mm, :math:`2.5 \times 10^{-4}` rad in a ray's direction, more than the strains
measured.

**What the other programs read.**

- ImageD11 reads every corner file with :math:`o = 0` (``get_e2dx_from_h5``): right for ID11's files, half a pixel
  large for pyFAI's. :func:`anri.io.imaged11.read_spatial`, which reads a DataSet's files as ImageD11 does, reads
  ``detectorh5`` the same way, without the cross-check: a centre ImageD11 fitted with such a file is consistent with
  it either way. ImageD11 finds the detector in ``entry_0000/pyFAI`` by a name it knows (its Eiger's or Pilatus's)
  and fails on any other; anri reads that entry's one group with pixel corners, whatever its name (pyFAI's
  ``Detector`` for the Frelon 36, whose file holds a second entry of the same corners), the names choosing only
  among several. The Frelon 36 file is in pyFAI's convention: so read, its maps are those of its EDF corners plus
  half a pixel, to :math:`1.3 \times 10^{-4}` pixels.
- ImageD11 looks an EDF map up at the rounded pixel, :math:`(\mathrm{round}(s), \mathrm{round}(f))`
  (``detector_spatial``), whatever its shape: a map of corners gives each pixel its first corner's displacement, not
  the mean of its four, wrong by about half the map's gradient along each axis summed: on the Frelon 36 maps,
  0.008 pixels rms, up to 0.10.
- ImageD11 evaluates a spline at :math:`(f, s)`, not :math:`(f + \frac12, s + \frac12)` (``make_pixel_lut``), so its
  maps are the spline half a pixel off: wrong by about :math:`\frac12` times the distortion's gradient, a small
  fraction of a pixel for a smooth spline. :func:`anri.io.imaged11.read_spatial` reads splines by
  :eq:`par-spatial`, as pyFAI and Fit2D do. (ImageD11 also takes the spline's slow size from its x range, which is
  wrong for a detector that is not square.)
- pyFAI reads every corner file with :math:`o = \frac12`, so a PONI fitted with a file of :math:`o = 0` has its
  point of normal incidence half a pixel low to match. Where pyFAI puts pixel :math:`d`, :math:`\bar{c}/p`, anri
  puts it at :math:`\bar{c}/p - o`, so the import of a PONI file naming a corner file is told the file's :math:`o`,
  which it writes in the pointer, and takes the beam centre :math:`\text{poni}/p - o` (for an untilted detector;
  generally :eq:`par-pyfai` with :math:`d' + o` for :math:`d' + \frac12`): every pixel is where pyFAI puts it, and
  the map's cross-check holds. A spline, or no distortion, is :math:`o = \frac12`.

**Distortion, then the flip.** In anri the order is fixed: a distortion map belongs to the raw pixels, as the sensor
reads them out (:eq:`det-spatial`), and the o-matrix of :eq:`frm-det` acts on the corrected position. pyFAI keeps a
detector file in its own oriented frame: the corner array's index is pyFAI's :math:`d' = \varphi(d)` and its
coordinates are along :math:`d'`, with :math:`\varphi_i(x) = N_i - 1 - x` along an axis the orientation flips and
:math:`\varphi_i(x) = x` otherwise. So a file's map :math:`m(d') = \bar{c}(d')/p - o - d'`, read as for orientation 3,
belongs to raw pixel :math:`\varphi(d')`, and along a flipped axis its sign is reversed:

.. math::
    :label: par-pyfai-oriented

    \Delta_i(d) = \sigma_i\, m_i(\varphi(d)), \qquad \sigma_i = -1 \text{ along a flipped axis}, \ +1 \text{ otherwise},

since raw pixel :math:`d`, displaced to :math:`d + \Delta(d)`, is at :math:`\varphi(d + \Delta(d)) + o =
d' - \sigma\Delta(d) + o` along :math:`d'`: :eq:`par-pyfai` evaluated at the displaced raw pixel. The orientation that
applies is the PONI file's ``Detector_config`` one where it gives one (pyFAI's ``NexusDetector`` takes it over the
file's), else the file's; the pointer records it (``orientation``), and a nexus file of a flipped orientation is read
only with it: ImageD11, which knows no orientation, misreads such a file (below), and its reader refuses one.

**Definition:** pyFAI's detector files, from its source (``NexusDetector.load``, ``Detector.calc_cartesian_positions``).
**Measured:** pyFAI 2026.9 on a 6 x 8 detector with random displacements up to 0.4 pixel, in each orientation, its
corners written as files by h5py in the four ways a file could be indexed and placed (raw or flipped index, raw or
flipped coordinates): only the flipped index with flipped coordinates puts every pixel where :eq:`par-pyfai` at the
displaced raw pixel does (2θ to 1e-8°, χ to 4e-7°, float32 corners) in orientations 1, 2 and 4; in orientation 3 all
four are the same file. Corners given to pyFAI's ``set_pixel_corners`` in raw order are taken as already oriented,
so a map made for raw pixel 1 of 4 lands on raw pixel 2.
**Proof:** ``tests/theory/test_parameters.py::test_pyfai_oriented``, ``tests/theory/test_parameters.py::test_pyfai_write_code``;
``tests/reference/test_pyfai.py`` checks it against pyFAI in each orientation.

**Code:** :func:`anri.io.spatial.read` (a pointer's ``orientation``), :func:`anri.io.pyfai.read_poni`,
:func:`anri.io.pyfai.write_poni`.

That is how pyFAI places a file's pixel *centres* (``calc_pos_zyx``, ``center_array``: its calibration and its
integration without pixel splitting). Its pixel *corners* (``corner_array``: its integration with pixel splitting,
``bbox`` and ``full``) are read at the array's own index :math:`d` for a non-contiguous detector, whatever the
orientation. In orientations 1, 2 and 4 the two differ unless the array is symmetric under :math:`\varphi`: raw pixel
:math:`d`'s centre comes from index :math:`\varphi(d)`, its corners from index :math:`d`, so split pixels are
integrated mirrored along each flipped axis. In orientation 3 both read index :math:`d`. So a flipped detector is
held in orientation 3 **in raw order**: index :math:`d` holds raw pixel :math:`d`, its coordinates along a flipped axis
are :math:`\varphi(d + \Delta(d)) + o`, falling by one a pixel, its corners at :math:`\varphi(d + \Delta(d)) + \{0, 1\}`
in pyFAI's corner order (A, B, C, D turning the same way in pyFAI's coordinates whatever the flips: pyFAI's split
pixels place a polygon turning the other way less well, up to 1.2e-2° against 6e-4° in the cake below). The flips are then read off the file, as the axes along which its coordinates run backwards, and

.. math::
    :label: par-pyfai-raw

    \Delta_i(d) = \sigma_i\left(\bar{c}_i(d)/p_i - o - \varphi_i(d)\right) \qquad \text{(orientation 3, raw order)}.

pyFAI's own ``get_pixel_corners`` of a detector in orientation 1, 2 or 4 is in raw order with backwards coordinates,
so a corner file pyFAI saves from one keeps its orientation and has its corners right and its centres mirrored (its
geometry moves by the mirror: a 15 cm, 1000 x 1100 pixel detector by 0.15 rad in 2θ in orientations 1 and 2). anri
reads a file of orientation 1, 2 or 4 as pyFAI places its centres, as pyFAI's calibration did.

**Definition:** the layout, from pyFAI's source (``Detector.calc_cartesian_positions``, ``Geometry.corner_array``).
**Measured:** pyFAI 2026.9 on a 3 x 4 detector, a file in each orientation and each layout: ``calc_pos_zyx(corners=False)`` puts raw pixel :math:`d` at index
:math:`\varphi(d)`'s centre, ``calc_pos_zyx(corners=True)`` and ``corner_array`` at index :math:`d`'s, in every
orientation; the two agree in orientation 3 only. On a 1000 x 1100 pixel detector with a 2 pixel distortion, an
anri-written file of orientation 2 or 4 put Si rings up to 0.2° off in a ``full``-split cake, and empty sectors, while
the unsplit cake had them at their Bragg angles to 4e-4°; the same detector in orientation 3, raw order, gives both
within 6e-4° for all eight o-matrices. On ID03's Eiger2 CdTe 4M (2162 x 2068, o-matrix (-1, 0, 0, -1)), a file of
orientation 2 put pixel corners up to 0.51° in 2θ from pyFAI's centres, and the bcc (110) ring of a ``full``-split
integration at 7.70°, 0.80° wide, against 7.3245°, 0.011° wide, unsplit.
**Proof:** ``tests/theory/test_parameters.py::test_pyfai_oriented`` (the corners' mean, and the map, of the raw-order
file), ``tests/theory/test_parameters.py::test_pyfai_write_code``; ``tests/reference/test_pyfai.py`` checks a written
file's corners against its centres in pyFAI, in each orientation.

**Code:** :func:`anri.io.spatial.corner_flips`, :func:`anri.io.spatial.read`, :func:`anri.io.pyfai.read_poni`,
:func:`anri.io.pyfai.write_poni`.

Writing a PONI file
^^^^^^^^^^^^^^^^^^^

The inverse of :eq:`par-pyfai`, with the distortion as a detector file in pyFAI's frame (:eq:`par-pyfai-oriented`).
Given anri's pixel steps :math:`\vec{s}`, :math:`\vec{f}` and the centre :math:`\vec{O}` of pixel (0, 0) in the lab
(:eq:`frm-det`, micrometres), :math:`\matr{M}` the map :math:`\vec{t} \mapsto \vec{v}_l` of :eq:`par-pyfai`, and
for an orientation its flips :math:`\sigma_i` and :math:`k_i = N_i - 1` where :math:`\sigma_i = -1` (else 0),
:eq:`par-pyfai` puts every pixel where anri does when

.. math::
    :label: par-pyfai-write

    \matr{R}\hat{e}_1 = \frac{\sigma_1 \matr{M}^T\vec{s}}{10^6 p_1}, \quad
    \matr{R}\hat{e}_2 = \frac{\sigma_2 \matr{M}^T\vec{f}}{10^6 p_2}, \quad
    \matr{R}\hat{e}_3 = \matr{R}\hat{e}_1 \times \matr{R}\hat{e}_2, \qquad
    \vec{u} = \frac{\matr{R}^T\matr{M}^T\vec{O}}{10^6}, \quad
    \text{poni}_i = (k_i + \tfrac12)p_i - u_i, \quad L = u_3,
    \\
    \sin r_2 = R_{31}, \quad \tan r_1 = -R_{32}/R_{33}, \quad \tan r_3 = R_{21}/R_{11} \quad (\cos r_2 > 0),

the angles because :math:`\matr{R}_3\matr{R}_2\matr{R}_1` has :math:`R_{31} = \sin r_2`, :math:`(R_{32}, R_{33}) =
\cos r_2 (-\sin r_1, \cos r_1)` and :math:`(R_{21}, R_{11}) = \cos r_2 (\sin r_3, \cos r_3)`. Flipping both axes
leaves :math:`\matr{R}\hat{e}_3` alone and flipping one reverses it, so of the four orientations two give
:math:`L > 0`, a half turn about the normal apart; the one that turns least (the larger trace of :math:`\matr{R}`) is
written, as :eq:`par-det-basis` chooses. An o-matrix of (-1, 0, 0, -1) (the ID11 and ID03 Eigers) is orientation 2:
pyFAI's orientation 3 is anri's (1, 0, 0, -1). The steps are orthogonal (:eq:`frm-det`), so :math:`\matr{R}` is a
rotation. A distortion map is written as pyFAI's corners, at :math:`o = \frac12`, in **orientation 3, raw order**
(:eq:`par-pyfai-raw`), the only layout whose centres and corners pyFAI places alike: index :math:`d` holds raw
pixel :math:`d`, its corners at :math:`\varphi(d + \Delta(d)) + \{0, 1\}` along each axis in pyFAI's corner order,
:math:`\varphi` flipping the axes the chosen orientation flips, in metres, float32 (pyFAI's bilinear interpolation takes nothing
else: about :math:`10^{-4}` pixel at the far edge of a 16 cm detector), with :math:`\matr{R}` and the poni of the
chosen orientation; the PONI file names that file and gives orientation 3. Without a distortion the detector is a
generic one in the chosen orientation, whose corners pyFAI computes itself.

**Proof:** ``tests/theory/test_parameters.py::test_pyfai_write`` (the identity: :eq:`par-pyfai` at the written values
is anri's pixel, for any rotation and each orientation), ``tests/theory/test_parameters.py::test_pyfai_write_code``
(a PONI file read and written again, in each orientation, with and without a distortion file: the same geometry,
the corners of the raw-order file, and read back, the same maps and every pixel where :eq:`par-pyfai` puts it).

**Code:** :func:`anri.io.pyfai.write_poni`.

.. _par-mask:

Masks
^^^^^

A detector's table names its mask, an image of the detector's shape that fabio reads (EDF, CBF, ...), non-zero where a
pixel is masked, as ImageD11's segmenter reads it:

.. code-block:: toml

    [detector.eiger]
    mask = { file = "mask.edf", sha256 = "9c1e..." }     # or mask = "mask.edf"

The path is relative to the TOML file that names it, and the file is never copied into the TOML. A stage's own
``detector_mask`` option wins over it.

**Files by content.** A distortion file or a mask is recorded by its content as well as its path: its SHA-256
(``sha256``, a list for ``edf``'s two files, in the order of ``file``). A file that gives one is checked when it is
read, and a different file at that path is refused; one that gives none has it computed then. A stage needs every
file its geometry names; a parameter file read away from its data (to look at it) keeps the hashes it gives. Either
way the merged
parameter file that every stage stores (``geometry_file`` in its ``provenance``) holds the hash of each file it used,
as phases' and instruments' files are recorded. ``python -m anri.io import`` writes them.

**Code:** :func:`anri.io.params.check_files`.

What is left out
----------------

- **The beam's pose** is not a parameter (above): a beam that moves is a new y0 and new beam centres.
- **Uncertainties are recorded, not used**: no stage yet propagates them, or uses them as a prior.
- **The roll of dty** against the rotation axis is taken as zero, and the polarisation plane as normal to
  :math:`\hat{z}_l` (above).
- **A lens's convergence** is written as a value in its ``[optics.<name>]`` table; working it out from the lens's
  description is left for later.
- **The beam's profile and width** (``profile``, ``size``, ``fwhm``) depend on the lens, and on any overfocusing,
  but stay in ``[beam]``: they are measured per experiment, and written in the block (or a file it names).
- **Joint fits** of several rotations (shared values once, the rest per rotation) are not built: shared values are
  fitted on one rotation and held for the others ("Several detectors").


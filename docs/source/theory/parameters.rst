.. _theory_parameters:

Parameters
==========

Everything a result depends on, besides the data, is a parameter: the options of each stage, the instrument's stack
and the calibration of each stage of it, the beam, each detector, and the phases. This page says how a parameter is
written, how the files that hold them are combined, and which combinations of them no measurement can separate.

The code that reads and writes these files is not built yet: for now the stages read ImageD11's parameter files
(:mod:`anri.io.imaged11`), which this page replaces. ImageD11's files will be read and written by a conversion only.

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

The quantities of one fit are a **group**: they are written together, in one table, with their correlation, the
stage file that fitted them, and what it held fixed:

.. code-block:: toml

    [detector.eiger.pose]
    group = { fitted = "si_0103_calib.h5", id = "4f1c...", held = ["beam.wavelength", "detector.eiger.pose.tilts"] }
    distance = { value = 148784.06, unit = "um", su = 1.5, source = "fitted" }
    centre = { value = [1121.071, 1065.974], unit = "px", su = [0.01, 0.01], source = "fitted" }
    correlation = [[1.0, 0.31, -0.12], [0.31, 1.0, 0.05], [-0.12, 0.05, 1.0]]  # distance, centre's two numbers

**Anri's rule:** a group goes together. A file that overrides some quantities of a group set by a file below it, but
not all, is refused: a value is only as good as the values it was fitted with. On the command line one quantity of a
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

A file's values are those of its bases, in order, then its own; each base is resolved the same way first:

.. math::
    :label: par-merge

    \mathcal{P}(F) = \mathcal{P}(B_1) \oplus \cdots \oplus \mathcal{P}(B_n) \oplus \mathcal{T}(F),
    \qquad
    (\mathcal{A} \oplus \mathcal{B})(q) = \begin{cases} \mathcal{B}(q) & q \in \mathcal{B} \\
    \mathcal{A}(q) & \text{otherwise}, \end{cases}

with :math:`\mathcal{T}(F)` the quantities written in :math:`F`, :math:`B_1 \dots B_n` its bases and :math:`q` a
quantity's full name (``detector.eiger.pose.distance``). A stage takes the defaults, then :math:`\mathcal{P}` of its
parameter file, then the command line: the order the stage options already follow.

**Definition:** a file's parameters.

- Paths are relative to the file that names them. A file that is its own base, through any chain, is refused.
- A quantity set by two files of a chain is allowed (the later wins), and the stage logs it, so that an accidental
  override shows.
- A stage records every value it used, and the file each came from, in its provenance; ``show --params`` writes them
  back as one file that remakes the result.
- **Tiers.** A beamline scientist may keep files for what rarely changes and copy them into an experiment: the
  beamline, a station (its instrument), a detector (shape, pixels, mask, distortion, sensor, point spread), the
  optics (a lens's description; at each energy, its number of lenses, its convergence and the measured focus). An
  experiment adds what its calibrations fit, and each block what changes from block to block (y0, the beam centre
  after the lenses moved). Every file lives in the experiment.
- **Alternatives are variants.** Two values of a quantity that are not yet decided between (two calibrations, a range
  explored) are two files, and each run says which it used.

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
plays each role, as ImageD11's ``omegamotor`` and ``dtymotor`` do. y0, the dty at which the ``omega`` axis is in the
beam, is **minus** the offset of the ``dty`` stage: the stage's coordinate is :math:`\text{dty} - y_0`, so its offset
is :math:`o = -y_0`, and y0 = 12.3 µm is written ``dty = { value = -12.3, unit = "um" }``. There is no separate y0 key:
one way to give it. It changes whenever the beam or the rotation axis moves (a lens moved in and out, a stage moved),
so it is written per block.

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
    \hat{a}_\omega \cdot \hat{y}_l = 0,

two rotations and two translations across the beam by the first two, the translation along it by the third, and the
rotation about it by the fourth: the ω axis lies in the plane of the beam and :math:`\hat{z}_l`, so that
:math:`\hat{z}_l` is the axis's direction across the beam.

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

So the polarisation plane is taken as the plane normal to :math:`\hat{z}_l`, the ω axis's direction across the beam,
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

with the beam centre in pixels, the tilts in radians, :math:`\lambda` in Å (the unit of ImageD11's cells, as of every
CIF), and :math:`w`, :math:`c` in degrees, the tilts of the ω axis about :math:`\hat{y}_l` and :math:`\hat{x}_l` of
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
``tests/theory/test_parameters.py::test_imaged11_round_trip``.

- **Left out on import:** ``t_x``, ``t_y``, ``t_z`` (a grain's position, where a calibrant sat: :eq:`cal-translation`,
  not the instrument's), the fit's settings (``*_vary``, ``fit_tolerance``, ``no_bins``, ``min_bin_prob``,
  ``weight_hist_intensities``) and the cell (phases are CIFs). ``omegasign`` other than 1 is refused.
- **Export** writes the inverse: lengths divided by :math:`s_\ell`, wedge :math:`= -w`, chi :math:`= 0`, ``t_x``,
  ``t_y``, ``t_z`` :math:`= 0` and ``omegasign`` :math:`= 1`. Exporting an import gives the file back when its chi is
  zero; otherwise its chi is in the detector's tilt_x and the wedge, the same geometry. Importing an export gives the
  anri parameters back exactly.

What is left out
----------------

- **The beam's pose** is not a parameter (above): a beam that moves is a new y0 and new beam centres.
- **Uncertainties are recorded, not used**: no stage yet propagates them, or uses them as a prior.
- **The roll of dty** against the rotation axis is taken as zero, and the polarisation plane as normal to
  :math:`\hat{z}_l` (above).
- **A lens's convergence** is written as a value; working it out from the lens's description is left for later.

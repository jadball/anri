.. _theory_frames:

Reference frames
================

A reflection is described in five frames on its way from the crystal to a pixel. This page defines each and the
transform from one to the next, in the order a forward model applies them:

.. figure:: figures/frames_chain.svg
    :width: 100%
    :alt: Miller indices to crystal Cartesian by B, to sample by U, to lab by the goniometer, to detector pixels by a
          ray trace.

    The chain of frames. Each arrow is one transform below.

Anri follows the FABLE geometry [FABLEgeom]_ (H.F. Poulsen, S. Schmidt, J. Wright, H.O. Sørensen, J. Oddershede and
A. Alpers, version 1.0.8, 2009), as ImageD11 [ImageD11]_ implements it. Where Anri differs, this page says so. The
FABLE document, which also covers Euler angles, strain and symmetry, is included as
:download:`Fable_Geometry_version_1.0.8.pdf <../tutorials/Fable_Geometry_version_1.0.8.pdf>`. All rotations are
right-handed and active: :math:`\matr{R}\vec{v}` turns the vector :math:`\vec{v}`. The tutorials
:doc:`../tutorials/crystallography`, :doc:`../tutorials/goniometer_geometry` and :doc:`../tutorials/detector_geometry`
compute each transform below with Anri's functions and check it.

**Code:** :func:`anri.maths.rotation.rot_x`, :func:`anri.maths.rotation.rot_y`, :func:`anri.maths.rotation.rot_z`.

``tests/theory/test_frames.py::test_rotations_right_handed`` proves them proper rotations whose derivative at zero is
:math:`[\hat{e}]_\times`, so they turn vectors right-handedly; ``tests/theory/test_frames.py::test_rotations_code``
checks the functions against them.

Miller indices
--------------

A reflection is labelled by integer Miller indices :math:`\vec{h} = (h, k, l)`. Its reciprocal-lattice vector is

.. math::
    :label: frm-hkl

    \vec{g} = h\,\vec{a}^* + k\,\vec{b}^* + l\,\vec{c}^*,
    \qquad \vec{a}_i \cdot \vec{a}^*_j = \delta_{ij},
    \qquad |\vec{g}| = d^* = \frac{1}{d_{hkl}},

with :math:`\vec{a}_i = (\vec{a}, \vec{b}, \vec{c})` the real-space and :math:`\vec{a}^*_j` the reciprocal basis
vectors. There is no factor of :math:`2\pi` (:doc:`conventions`). The lattice parameters
:math:`(a, b, c, \alpha, \beta, \gamma)` and :math:`(a^*, b^*, c^*, \alpha^*, \beta^*, \gamma^*)` follow from each other
through the metric tensors :math:`\matr{G} = [\vec{a}_i \cdot \vec{a}_j]` and :math:`\matr{G}^* = \matr{G}^{-1}`: with the
:math:`\vec{a}_i` as the rows of a matrix :math:`\matr{A}`, the :math:`\vec{a}^*_j` are the rows of :math:`\matr{A}^{-T}`.

**Definition:** the reciprocal basis, and :math:`d^*`. **Proof:** ``tests/theory/test_frames.py::test_reciprocal_metric``
(:math:`\matr{G}^* = \matr{G}^{-1}`), ``tests/theory/test_frames.py::test_metric_code``. The cell's volume is
:math:`V = \sqrt{\det\matr{G}}` (``tests/theory/test_frames.py::test_volume``).

**Code:** :func:`anri.crystal.lattice.lpars_to_mt`, :func:`anri.crystal.lattice.mt_to_rmt`,
:func:`anri.crystal.lattice.rmt_to_mt`, :func:`anri.crystal.lattice.mt_to_lpars`,
:func:`anri.crystal.lattice.metric_to_volume`.

Crystal Cartesian frame
-----------------------

The crystal Cartesian frame :math:`(\hat{x}_c, \hat{y}_c, \hat{z}_c)` is fixed to the reciprocal lattice:
:math:`\hat{x}_c` along :math:`\vec{a}^*`, :math:`\hat{y}_c` in the plane of :math:`\vec{a}^*` and :math:`\vec{b}^*`,
and :math:`\hat{z}_c` perpendicular to that plane. In it, a reflection is :math:`\vec{g}_c = \matr{B}\vec{h}`, with the
:math:`\matr{B}` matrix [BusingLevy1967]_ (equation 3; FABLE equation 2.7):

.. math::
    :label: frm-B

    \matr{B} =
    \begin{bmatrix}
    a^* & b^* \cos\gamma^* & c^* \cos\beta^* \\
    0 & b^* \sin\gamma^* & -c^* \sin\beta^* \cos\alpha \\
    0 & 0 & 1/c
    \end{bmatrix},
    \qquad
    \vec{g}_c = \matr{B}\, \vec{h}.

The columns of :math:`\matr{B}` are :math:`\vec{a}^*`, :math:`\vec{b}^*`, :math:`\vec{c}^*` in the crystal frame, and
:math:`\matr{B}^T\matr{B} = \matr{G}^*`. (FABLE writes the last element as :math:`c^* \sin\beta^* \sin\alpha`, which
equals :math:`1/c`.)

**Cited:** [BusingLevy1967]_. **Proof:** ``tests/theory/test_frames.py::test_B_matrix`` (:math:`\matr{B}^T\matr{B} =
\matr{G}^*` for any lattice, and FABLE's last element is :math:`1/c`), ``tests/theory/test_frames.py::test_B_code``.

**Code:** :func:`anri.crystal.lattice.lpars_rlpars_to_B`, :func:`anri.crystal.lattice.lpars_to_B`,
:func:`anri.crystal.structure.B_matrix`, :func:`anri.crystal.lattice.B_to_rmt`.

.. figure:: figures/frames_crystal.svg
    :width: 75%
    :alt: The reciprocal basis vectors of a triclinic cell, and the crystal Cartesian axes: x along a-star, y in the
          plane of a-star and b-star, z perpendicular to both.

    The crystal Cartesian frame of a triclinic reciprocal cell, and :math:`\vec{g}_c` for :math:`\vec{h} = (1, 1, 1)`.

Sample frame
------------

The orientation :math:`\matr{U}`, a proper rotation, takes the crystal Cartesian frame to the sample frame
:math:`(\hat{x}_s, \hat{y}_s, \hat{z}_s)`, so a reflection's vector in the sample frame is

.. math::
    :label: frm-g

    \vec{g}_s = \matr{U}\matr{B}\, \vec{h} = \text{UBI}^{-1}\, \vec{h}.

A strained crystal has its own :math:`\matr{U}\matr{B}`, no longer :math:`\matr{U}` times the reference
:math:`\matr{B}`, so Anri carries the UBI, :math:`(\matr{U}\matr{B})^{-1}`, which holds orientation and strain together.
The rows of the UBI are the real-space lattice vectors :math:`\vec{a}`, :math:`\vec{b}`, :math:`\vec{c}` in the sample
frame, since :math:`h_i = \vec{a}_i \cdot \vec{g}`, and :math:`\text{UBI}\,\text{UBI}^T = (\matr{B}^T\matr{B})^{-1} =
\matr{G}` whatever :math:`\matr{U}`.

**Definition:** the orientation. **Proof:** ``tests/theory/test_frames.py::test_ubi``,
``tests/theory/test_frames.py::test_ubi_code``.

**Code:** :func:`anri.crystal.lattice.U_B_to_UBI`, :func:`anri.crystal.lattice.UBI_to_mt`,
:func:`anri.maths.utils.inv3`.

Two conventions to know when comparing with other software:

- **U or its inverse.** The texture community often writes an orientation as :math:`\matr{g} = \matr{U}^{-1}`, the
  passive rotation from the sample frame to the crystal frame (FABLE section 3). Anri, like ImageD11, stores
  :math:`\matr{U}`.
- **The sample frame is the turntable's.** FABLE allows a further matrix :math:`\matr{S}` between the frame fixed to the
  ω turntable and a frame fixed to the sample (rolling, transverse and normal directions of a sheet, say). In Anri
  :math:`\matr{S} = \matr{I}`: the sample frame turns with ω, and is the lab frame in the stack's zero configuration
  (ω = 0, no tilts, dty at :math:`y_0`). Stages above ω are FABLE's :math:`\matr{S}`, and a scan cannot see them
  (:eq:`frm-gauge`).

Symmetrically equivalent orientations :math:`\matr{U}\matr{S}_k` give the same reflections (:doc:`crystal`).

Lab frame and the goniometer
----------------------------

The lab frame :math:`(\hat{x}_l, \hat{y}_l, \hat{z}_l)` has :math:`\hat{x}_l` along the beam, :math:`\hat{z}_l` up,
along the untilted ω axis, and :math:`\hat{y}_l` completing a right-handed set: to the left, looking downstream. Its
origin is where the ω axis crosses the beam (FABLE section 2: the beam is the reference beam of infinitesimal size).
With the axis tilted, :math:`\hat{z}_l` is the ω axis's direction across the beam, so that the axis has no tilt about
the beam: no measurement can tell a rotation of everything about the beam (:eq:`par-lab`, :eq:`par-roll`).

.. figure:: figures/frames_lab.svg
    :width: 100%
    :alt: The lab frame with the beam along x, the sample frame turned by omega about z, the dty translation along y,
          and a diffracted ray at two-theta and eta reaching the detector.

    Lab and sample frames, the dty translation, and a diffracted ray.

The sample sits on a stack of stages, numbered from the floor (stage 1) up to the sample (stage :math:`n`). Each stage
moves everything above it, and is one of two kinds. Both are defined in the lab frame with every stage at zero (the
*zero configuration*):

- a **rotation** by :math:`q` about a unit axis :math:`\hat{a}` through a pivot :math:`\vec{p}`;
- a **translation** by :math:`q` along a unit direction :math:`\hat{a}`.

A stage moves a point :math:`\vec{v}` to

.. math::
    :label: frm-stage

    M(q)\,\vec{v} = \vec{p} + \matr{R}(\hat{a}, q)\,(\vec{v} - \vec{p})
    \quad \text{(rotation)}, \qquad
    M(q)\,\vec{v} = \vec{v} + q\,\hat{a}
    \quad \text{(translation)},

with :math:`\matr{R}(\hat{a}, q) = \matr{I} + \sin q\,[\hat{a}]_\times + (1 - \cos q)\,[\hat{a}]_\times^2` the
right-handed rotation about :math:`\hat{a}`. The stage's coordinate is its motor's reading less the reading at the zero
configuration, :math:`q = m - m_0`. A motor that turns left-handedly is a rotation about :math:`-\hat{a}`, since
:math:`\matr{R}(-\hat{a}, q) = \matr{R}(\hat{a}, -q)`: an axis carries the sign, and a stage has no other.

**Definition:** a stage. **Proof:** ``tests/theory/test_frames.py::test_stage`` (on the lab axes :math:`\matr{R}` is
:math:`\matr{R}_x`, :math:`\matr{R}_y`, :math:`\matr{R}_z`; about any unit axis it is a proper rotation; a negated axis
is a negated angle; :math:`M(-q)` undoes :math:`M(q)`).

A point :math:`\vec{v}_s` in the sample frame is in the lab at

.. math::
    :label: frm-gonio

    \vec{v}_{\text{lab}} = M_1(q_1)\, M_2(q_2) \cdots M_n(q_n)\, \vec{v}_s,

and a direction (a reflection :math:`\vec{g}_s`, a wave-vector) is turned by the rotations alone,
:math:`\vec{g}_{\text{lab}} = \matr{R}_1 \matr{R}_2 \cdots \matr{R}_n\, \vec{g}_s`, with :math:`\matr{R}_k =
\matr{I}` for a translation. The inverse is :math:`\vec{v}_s = M_n(-q_n) \cdots M_1(-q_1)\, \vec{v}_{\text{lab}}`. The
sample frame is the lab frame in the zero configuration.

**Definition:** the goniometer stack. **Proof:** ``tests/theory/test_frames.py::test_gonio_code`` (the code
against it, for a stack with pivots and translations).

**Code:** :func:`anri.geom.gonio.stack_motion`, :func:`anri.geom.gonio.stack_to_lab`,
:func:`anri.geom.gonio.stack_to_sample`.

**Why a product.** Each stage is defined in the zero configuration, but turns about its axis where the stages below
have carried it. A rigid motion :math:`G` (:math:`\vec{v} \mapsto \matr{R}_G \vec{v} + \vec{t}`) carries a stage to the
same stage about the carried axis, through the carried pivot:

.. math::
    :label: frm-carry

    G\, M(\hat{a}, \vec{p}, q)\, G^{-1} = M(\matr{R}_G\hat{a},\ G\vec{p},\ q)
    \quad \text{(rotation)}, \qquad
    G\, M(\hat{a}, q)\, G^{-1} = M(\matr{R}_G\hat{a},\ q)
    \quad \text{(translation)}.

**Proof:** ``tests/theory/test_frames.py::test_stage_carried`` (for any rotation :math:`\matr{R}_G`, translation
:math:`\vec{t}`, axis and pivot).

Move the motors from the floor up. Once stages 1 to :math:`k - 1` have moved, by
:math:`G_{k-1} = M_1 \cdots M_{k-1}`, stage :math:`k` moves the lab by :math:`G_{k-1} M_k G_{k-1}^{-1}`
(:eq:`frm-carry`). After :math:`G_{k-1}` that is :math:`G_{k-1} M_k G_{k-1}^{-1} G_{k-1} = G_{k-1} M_k`, so by
induction the whole stack is :eq:`frm-gonio`, whatever its length. So:

- **Stages compose.** A stage is added anywhere in the list with its axis and pivot in the zero configuration, and
  the stages below carry them. No pivot is updated by hand when a lower motor moves: a tilt above a vertical
  translation turns about a pivot that rises with the translation.
- **The order of moving does not matter**, only the readings: :eq:`frm-gonio` depends on the :math:`q_k` alone.
- **Translations commute.** Two translations next to each other can swap, and parallel ones add: a second vertical
  translation below the first is a second motor on the same coordinate.

A motor may move during a frame (ω always, dty in some scans). The stack is then evaluated along the motion, as every
frame integrates over it.

**A scan.** A scan turns one rotation stage :math:`s` (ω in a rotation scan, a tilt in a rocking scan) and steps one
translation stage :math:`d` below it between rows (dty), while every other stage holds its reading. Let :math:`s` have
axis :math:`\hat{a}` and pivot :math:`\vec{p}`, take any rotation :math:`\matr{P}` with :math:`\matr{P}\hat{z} =
\hat{a}`, and let :math:`d` have direction :math:`\hat{a}_d` and zero offset :math:`y_0`, so that its coordinate is
:math:`\text{dty} - y_0`. Then a point of the sample frame is in the lab at

.. math::
    :label: frm-reduce

    \vec{v}_{\text{lab}} = \text{dty}\,\hat{d} + \matr{R}_L \matr{R}_z(q_s) \big(\matr{R}_A \vec{v}_s + \vec{t}_A\big)
    + \vec{t}_L,
    \qquad
    \hat{d} = \matr{R}_1 \cdots \matr{R}_{d-1}\, \hat{a}_d,

with two constant rigid motions, :math:`L = M_1 \cdots M_{s-1}\, T(\vec{p})\, \matr{P}` below the scanned stage and
:math:`A = \matr{R}_z(o_s)\, \matr{P}^T T(-\vec{p})\, M_{s+1} \cdots M_n` above it (:math:`T(\vec{p})` the
translation by :math:`\vec{p}`), each evaluated with the dty reading at zero (:math:`q_d = -y_0`), and
:math:`q_s` the scanned stage's reading, its offset :math:`o_s` in :math:`A`: the stage's coordinate is
:math:`q_s + o_s`, and :math:`\matr{R}_z(q_s + o_s) = \matr{R}_z(q_s)\matr{R}_z(o_s)`. A direction is turned by
:math:`\matr{R}_L \matr{R}_z(q_s) \matr{R}_A`. It follows from two steps. The dty stage moves to the front:
:math:`M_d(q_d) = T((\text{dty} - y_0)\hat{a}_d) = T(\text{dty}\,\hat{a}_d)\, M_d(-y_0)`, and by :eq:`frm-carry` the
stages below carry the translation to :math:`T(\text{dty}\,\hat{d})` in front of them. The scanned stage is
:math:`M_s = T(\vec{p})\, \matr{R}(\hat{a}, q_s)\, T(-\vec{p})` with :math:`\matr{R}(\hat{a}, q_s) = \matr{P}
\matr{R}_z(q_s) \matr{P}^T`, as :math:`\matr{P}[\hat{z}]_\times \matr{P}^T = [\matr{P}\hat{z}]_\times` for a proper
rotation. Another choice of :math:`\matr{P}` is :math:`\matr{P}\matr{R}_z(\phi)`, and :math:`\matr{R}_z(\phi)` commutes
with :math:`\matr{R}_z(q_s)`, so :math:`L` and :math:`A` change but the product does not.

**Definition:** :math:`L`, :math:`A` and :math:`\hat{d}`. **Proof:** ``tests/theory/test_frames.py::test_reduce`` (for
stages below, between and above of any rigid motion, and any axis and pivot of the scanned stage),
``tests/theory/test_frames.py::test_reduce_code``.

**Code:** :func:`anri.geom.gonio.scan_frame` (:math:`L`, :math:`\hat{d}` and :math:`A` from a stack),
:func:`anri.geom.gonio.scan_to_lab`, :func:`anri.geom.gonio.scan_to_sample`.

So whatever the stack, a scan has the shape of the tilted-axis stack below: a fixed motion of the sample frame
(:math:`A`), a turn about :math:`\hat{z}` (the frame of the turntable's top, in which the scanned axis is
:math:`\hat{z}`), a fixed tilt and offset (:math:`L`), and dty along a fixed direction. Every computation along a scan
(solving for ω, the dty that lights a voxel, the paths through the sample) is written in that shape once, and the
stack enters only through :math:`L`, :math:`\hat{d}` and :math:`A`. A stage that does not move during a scan but does
between its steps (ω in a topotomography scan, which scans a tilt at each ω) changes :math:`A` or :math:`L` from step to
step.

**The tilted-axis stack** has four stages, from the floor up: dty, a translation along :math:`\hat{y}_l` with zero
offset :math:`y_0`; wedge, a rotation about :math:`\hat{y}_l`; chi, a rotation about :math:`\hat{x}_l`; and ω, a
rotation about :math:`\hat{z}_l`, all with their pivots at the origin. By :eq:`frm-gonio`,

.. math::
    :label: frm-stack

    \vec{v}_{\text{lab}} = (0,\ \text{dty} - y_0,\ 0) + \matr{W} \matr{C} \matr{R}(\omega)\, \vec{v}_s,

with :math:`\matr{W}`, :math:`\matr{C}`, :math:`\matr{R}` right-handed rotations by wedge, chi and ω, and
:math:`y_0` the dty at which the rotation axis crosses the beam. A direction is not translated:
:math:`\vec{g}_{\text{lab}} = \matr{W}\matr{C}\matr{R}(\omega)\,\vec{g}_s`. The inverse is
:math:`\vec{v}_s = \matr{R}^T\matr{C}^T\matr{W}^T (\vec{v}_{\text{lab}} - (0, \text{dty} - y_0, 0))`. It is
:eq:`frm-reduce` with ω scanned, :math:`\matr{P} = \matr{I}`, :math:`\matr{R}_L = \matr{W}\matr{C}`,
:math:`\vec{t}_L = -y_0\hat{y}_l`, :math:`\hat{d} = \hat{y}_l` and :math:`A` the identity (no offset of ω).

**Proof:** ``tests/theory/test_frames.py::test_stack_reduces`` (:eq:`frm-gonio` with these four stages, and its
:eq:`frm-reduce`), ``tests/theory/test_frames.py::test_stack_inverse``; the instruments' frames against it,
``tests/theory/test_frames.py::test_instruments_code``.

Anri has no default stack: a scan's frame comes from its instrument (below), chosen for each scan and never inferred.
The tilted-axis stack is the shape every ID11 and ID03 instrument reduces to in a scanning 3DXRD scan, and the one
ImageD11's parameter files describe (:doc:`parameters`).

.. figure:: figures/frames_gonio.svg
    :width: 100%
    :alt: The goniometer stack, exploded: the floor with dty along y, the wedge stage rotating about y, the chi stage
          rotating about x, and the omega turntable rotating about z with the sample on it, each with an arrow showing
          its positive sense.

    The goniometer stack, exploded, with the positive sense of each rotation. :math:`\matr{R}(\omega)` acts first, so
    chi and wedge tilt the ω axis.

ω is positive anticlockwise seen from above, as FABLE's equation 2.1. Where Anri differs from FABLE, ImageD11 and DCT:

- **Tilts below ω.** FABLE's general goniometer puts its extra rotations above ω (:math:`\Gamma = \Omega X \Theta`, its
  equation 2.2): ω turns the tilted stages. In the tilted-axis stack, and on the ID11 and ID03 instruments, the tilts sit below ω and tilt its axis.
  :eq:`frm-gonio` allows stages on either side; those above ω are a constant motion of the sample frame
  (:eq:`frm-gauge`).
- **Wedge's sign.** ImageD11 signs wedge the other way; Anri's wedge is a positive rotation about :math:`y`, so
  ImageD11's wedge is a stage about :math:`-\hat{y}_l`.
- **Translations.** FABLE has none. Anri's dty moves the whole stack along :math:`\hat{y}_l`, so a scanning 3DXRD
  pencil beam lights each voxel at the dty of :eq:`dif-dty`.
- **DCT.** DCT's diffractometer (``gtGeoDiffractometerTensor`` in the DCT code) is :eq:`frm-gonio` with, from the floor
  up, a base tilt, ω, two sample tilts and three sample translations, each rotation with its own pivot. It has no dty.
  It defines its sample frame as the lab frame in a reference configuration (usually the first scan's), not the zero
  configuration: the two differ by the constant motion of the reference configuration, as in :eq:`frm-gauge`. Its
  topotomography code raises every pivot by difftz by hand (``origin_basetilt``); by :eq:`frm-carry` with
  :math:`G = T(\text{difftz}\,\hat{z}_l)`, that is the same stack with a translation by difftz along :math:`\hat{z}_l`
  below it and its inverse above it, a relabelling of the sample's heights (:eq:`frm-gauge`). Its definitions are read
  as instruments by :func:`anri.io.dct.instrument`.

**Instruments.** An instrument is a stack with its motors: for each stage, from the floor up, its kind, axis, pivot
and motor (its name and unit in the data files), or no motor. A stage is named by its motor, or, without one, by a
``name`` of its own (e.g. ``tilt_x``): parameter files give each stage's offset by its name, and a scan says which
stages play the roles its technique needs (``omega`` and ``dty`` for scanning 3DXRD, :doc:`parameters`).
A reading is converted to degrees or micrometres when it is read, and a stage with no motor reads zero. Its coordinate
is the reading plus a calibration offset (the :math:`-m_0` of :eq:`frm-stage`), one per stage. An instrument does not
say which motors a scan moves: the scan does, by naming the stages that play its technique's roles. A scanning 3DXRD
scan turns one rotation (ω) through each frame and moves one translation below it across the beam (dty; its offset is
:math:`-y_0`): stepped between rows, or moved slowly while ω spins (an f2scan), so that each frame integrates over its
own range of both readings. One frame of :eq:`frm-reduce` serves the whole scan either way, as both readings enter it
point by point, dty linearly along :math:`\hat{d}`, which ω does not turn. A box-beam or DCT scan has no dty. A scan
that moves another stage between its steps (a tilt in topotomography or a rocking curve, at each ω) has one frame per
step, with that stage's reading among the coordinates. The ID11 stations, from the floor up (all motors right-handed; translations along :math:`\hat{x}_l`, :math:`\hat{y}_l`,
:math:`\hat{z}_l` as named; pivots at the origin):

- **NSCOPE:** dty (y, µm), a tilt about y and one about x (no motors), rot (ω, about z), px, py, pz (µm, not always
  present), ntx, nty, ntz (mm).
- **TDXRD:** difftz (z, mm), diffty (dty, y, mm), diffry (about y), a tilt about x (no motor), diffrz (ω, about z),
  samry (about y), samrx (about x), samtx, samty, samtz (mm).
- **ID03:** difftz (z, mm), diffty (dty, y, mm), mu (about :math:`-\hat{y}_l`), a tilt about x (no motor), omega
  (ω, about z), then a Symetrie hexapod by its real axes: shexatx, shexaty, shexatz (mm) below shexarz, shexary,
  shexarx (about z, y, x), as its pose maps a point to :math:`\vec{t} + \matr{R}\vec{v}` with :math:`\matr{R} =
  \matr{R}_z\matr{R}_y\matr{R}_x`. Its Bliss pseudomotors (ux,
  uy, uz, chi, phi) are not used: chi and phi turn about a fixed centre :math:`\vec{c}` of the hexapod's frame,
  whatever the translations, and ux, uy, uz move along the lab's axes at any tilt (both confirmed by the beamline).
  No pose :math:`\vec{t} = \vec{c} + \matr{R}\vec{s}(\vec{u})` that is a function of the readings does both, as
  :math:`\partial\vec{t}/\partial\vec{u} = \matr{I}` would force :math:`\matr{R} = \matr{I}`: the pose depends on
  the order of the moves, and only the real axes give it.

For a scanning 3DXRD scan (ω and dty: rot and dty on NSCOPE, diffrz and diffty on TDXRD, omega and diffty on ID03),
with every other motor at zero, each is :eq:`frm-stack`: the stages that read zero are the identity, and those
left are the tilted-axis stack's, with :math:`-y_0` on dty and the offsets of the tilts below ω about :math:`\pm\hat{y}_l`
and :math:`\pm\hat{x}_l` at wedge and chi, each signed by its axis, as :math:`\matr{R}(-\hat{a}, q) = \matr{R}(\hat{a},
-q)` (ID03's mu holds minus wedge). Old files name their ω and dty motors (ImageD11's ``omegamotor`` and
``dtymotor``), which identify the instrument.

**Definition:** the ID11 and ID03 instruments (``anri/geom/instruments``). **Proof:**
``tests/theory/test_frames.py::test_instruments`` (each reduces to :eq:`frm-stack`),
``tests/theory/test_frames.py::test_instruments_code``.

**Code:** :func:`anri.geom.instrument.load`, :func:`anri.geom.instrument.readings` (by stage name),
:func:`anri.geom.instrument.stack`, :func:`anri.geom.instrument.frame` (:eq:`frm-reduce` for the stages playing
ω and dty, from coordinates, readings plus offsets, by stage name), :func:`anri.geom.instrument.gonio_frame` (a scan's
frame from its instrument, roles and offsets, with :math:`-y_0` on dty).

**An axis as offsets.** Another program gives the ω axis as a direction :math:`\hat{n}` in anri's lab
(:eq:`par-lab-import`), with every stage at zero, and the dty at which it crosses the beam. On a stack whose stages
other than one tilt :math:`t` below ω read zero, with :math:`t` about :math:`\hat{a}_t` and ω about
:math:`\hat{a}_\omega` (both at zero, pivots at the origin), the tilt's coordinate is the angle about
:math:`\hat{a}_t` from :math:`\hat{a}_\omega` to :math:`\hat{n}`,

.. math::
    :label: frm-axis-tilt

    q_t = \operatorname{atan2}\big(\hat{a}_t \cdot (\vec{u} \times \vec{w}),\ \vec{u} \cdot \vec{w}\big),
    \qquad
    \vec{u} = \hat{a}_\omega - (\hat{a}_t \cdot \hat{a}_\omega)\hat{a}_t, \quad
    \vec{w} = \hat{n} - (\hat{a}_t \cdot \hat{n})\hat{a}_t,

which reaches :math:`\hat{n}` only if :math:`\hat{a}_t \cdot \hat{n} = \hat{a}_t \cdot \hat{a}_\omega`
(otherwise refused: the tilt about :math:`\hat{x}_l` is zero, :eq:`par-lab`, so on ID11 :math:`\hat{n}` must lie in
the plane of :math:`\hat{x}_l` and :math:`\hat{z}_l`). A dty stage along :math:`\hat{a}_d` below every rotation, where ω's axis passes
at :math:`\delta\,\hat{e}` from the lab's origin at a dty reading of zero (:math:`\hat{e} = \hat{n}_0 \times \hat{x}_l`, :eq:`par-lab-import`)
has the offset :math:`o_d = \delta\, \hat{a}_d \cdot \hat{e}`, which is :math:`-y_0` (:doc:`parameters`, "The stages
of an instrument"). Where the tilt is not named, it is the one rotation below ω about :math:`\pm(\hat{a}_\omega
\times \hat{x}_l)` (the wedge: about :math:`\hat{y}_l` on ID11 and ID03); none, or more than one, is refused.

**Proof:** ``tests/theory/test_frames.py::test_axis_tilt``, ``tests/theory/test_frames.py::test_axis_tilt_code``.

**Code:** :func:`anri.geom.instrument.axis_offsets`.

**The beam frame.** For a beam along :math:`\hat{k}` (not vertical, possibly tilted from :math:`\hat{x}_l`), the
directions across it are horizontal, :math:`\hat{e}_h = \hat{z} \times \hat{k} / |\hat{z} \times \hat{k}|`, and
vertical, :math:`\hat{e}_v = \hat{k} \times \hat{e}_h`. For a beam along :math:`x` they are :math:`\hat{y}_l` and
:math:`\hat{z}_l`. Divergence, polarisation and the beam's profile are defined along these, so they follow the beam
wherever it points. They are orthonormal and right-handed, :math:`\hat{e}_h \times \hat{e}_v = \hat{k}` (proof:
``tests/theory/test_frames.py::test_beam_frame``, ``tests/theory/test_frames.py::test_beam_frame_code``).

**Code:** :func:`anri.geom.beam.beam_basis`.

What one scan determines of the stack
-------------------------------------

**Pivots.** A rotation about a pivot is the rotation about the origin, then a constant translation across its axis:

.. math::
    :label: frm-pivot

    M(\hat{a}, \vec{p}, q)\,\vec{v} = \matr{R}(\hat{a}, q)\,\vec{v} + \big(\matr{I} - \matr{R}(\hat{a}, q)\big)\,\vec{p},
    \qquad
    \hat{a} \cdot \big(\matr{I} - \matr{R}(\hat{a}, q)\big)\,\vec{p} = 0.

**Proof:** ``tests/theory/test_frames.py::test_pivot``.

In a scan a tilt below ω (wedge, chi) does not move, so its pivot only translates the ω axis, by a constant. For a beam
along :math:`\hat{x}_l`, a constant translation splits into parts along :math:`\hat{x}_l`, along :math:`\hat{y}_l` and
along the ω axis, and each trades exactly with a number that is fitted or chosen anyway: along the beam with the
detector's distance (the same ray is lit, and every spot moves as if the detector had moved the other way), along
:math:`\hat{y}_l` with :math:`y_0` (it is a change of dty), and along the axis with the heights of the voxels (ω does
not turn a shift along its own axis). **One scan cannot measure a pivot**, so an instrument's pivots are given, never
fitted. With chi at zero, a pivot of the wedge (a rotation about :math:`\hat{y}_l`) moves the axis along the beam and
along itself only (:math:`\hat{a} \cdot (\matr{I} - \matr{R})\vec{p} = 0`), so it does not change :math:`y_0`.
Pivots matter between scans at different tilts, which :eq:`frm-gonio` relates through the motors' readings, and in a
scan that moves a tilt (a rocking scan of the wedge, as in topotomography): there the translation
:math:`(\matr{I} - \matr{R})\vec{p}` changes from frame to frame, and the data can measure the pivot.

**Stages above ω.** Stages above ω (sample tilts and translations) do not move during a scan. Their product :math:`A`,
:math:`\vec{v} \mapsto \matr{R}_A \vec{v} + \vec{t}_A`, is one constant rigid motion, and a grain of orientation
:math:`\matr{U}` at :math:`\vec{x}` on a stack with :math:`A` is seen exactly as

.. math::
    :label: frm-gauge

    \matr{U}_t = \matr{R}_A \matr{U}, \qquad \vec{x}_t = \matr{R}_A \vec{x} + \vec{t}_A

on the same stack without :math:`A`: every reflection has the same lab direction and every voxel the same lab
position. A zero offset :math:`o` of ω is a rotation by :math:`-o` about :math:`\hat{z}_l` added to :math:`A`.

**Proof:** ``tests/theory/test_frames.py::test_gauge_above_omega``.

So a scan determines its grains in the frame of the top of the turntable (:math:`A = \matr{I}`), never :math:`A`
itself: **stages above ω are applied from their motors' readings, never fitted.** :math:`\matr{R}_A` is FABLE's
:math:`\matr{S}`. :math:`A^{-1}` takes a map into the frame fixed to the specimen, and two scans at different sample
tilts are related by :math:`A_2 A_1^{-1}`; there the pivots of the stages above ω enter.

**The layer a scan lights.** A pencil beam along :math:`\hat{k}` through the lab origin, stepped across the sample along
:math:`\hat{d}` (:eq:`frm-reduce`), lights the plane through the origin with normal :math:`\hat{\nu} = \hat{k} \times
\hat{d} / |\hat{k} \times \hat{d}|`, whatever dty: :math:`\hat{\nu}_l = \hat{z}_l` for a beam along :math:`\hat{x}_l`
and dty along :math:`\hat{y}_l`. Write :math:`\vec{u} = \matr{R}_A\vec{v}_s + \vec{t}_A` for a point in the frame of
the turntable's top, :math:`\vec{n} = \matr{R}_L^T\hat{\nu}` for the plane's normal seen from it and :math:`c =
\hat{\nu} \cdot \vec{t}_L`, and suppose :math:`n_z \ne 0` (the scanned axis is not in the plane). The point's height
above the plane at :math:`q_s` is, by :eq:`frm-reduce`,

.. math::
    :label: frm-layer

    \hat{\nu} \cdot \vec{v}_{\text{lab}} = \big(\matr{R}_z(q_s)^T \vec{n}\big) \cdot \vec{u} + c,
    \qquad
    \hat{\nu} \cdot \vec{v}_{\text{lab}} = \big(\matr{R}_z(q_s)^T \vec{n}\big) \cdot (w_x, w_y, 0)
    \ \text{ for } \ \vec{u} = (w_x, w_y, h), \ h = -c / n_z,
    \qquad
    \big| \hat{\nu} \cdot \vec{v}_{\text{lab}} \big| \le |\vec{w}| \sin\tau,

with :math:`\cos\tau = n_z` the angle :math:`\tau` between the scanned axis and the plane's normal (wedge and chi for
the tilted-axis stack). The *layer* of a scan is the plane :math:`u_z = h` of the turntable's top, through the point where
the scanned axis crosses the lit plane, and a 2D reconstruction puts its voxels there, at :math:`\vec{w}` in the plane.

- **With the axis normal to the lit plane** (:math:`\tau = 0`), the layer is lit at every :math:`q_s`: a scan is
  exactly 2D, whatever the stages above the scanned one. In the sample frame the layer is the plane
  :math:`(\matr{R}_A^T\hat{z}) \cdot \vec{v}_s = h - \hat{z} \cdot \vec{t}_A`, tilted by the stages above.
- **With a tilted axis** the lit plane turns about the crossing point as :math:`q_s` turns, and a voxel of the layer at
  :math:`|\vec{w}|` from the axis is lit up to :math:`|\vec{w}|\sin\tau` above or below it: a 2D reconstruction puts
  that light in the layer. This is the only approximation of a layer; it vanishes at the axis.

**Proof:** ``tests/theory/test_frames.py::test_layer``.

A reconstruction is done in the frame of the turntable's top, which is what a scan determines (:eq:`frm-gauge`), and
mapped to the sample frame by :math:`A^{-1}` from the motors' readings: a voxel at :math:`\vec{u}` is at
:math:`\vec{v}_s = \matr{R}_A^T(\vec{u} - \vec{t}_A)`, a grain of orientation :math:`\matr{U}_t` has :math:`\matr{U} =
\matr{R}_A^T\matr{U}_t`. Layers then stack in the sample frame, whichever motor moved between them:

.. math::
    :label: frm-layer-stack

    T(\Delta\hat{a}) \text{ below every stage:} \quad h \to h - \Delta\, \frac{\hat{\nu} \cdot \hat{a}}{n_z},
    \qquad
    T(\Delta\hat{a}) \text{ above every stage:} \quad \vec{t}_A \to \vec{t}_A + \Delta\,\matr{R}_A \hat{a},

so a translation at the floor (difftz, :math:`\hat{a} = \hat{z}_l`) moves the layer along the scanned axis, by
:math:`\Delta / \cos\tau` (straight up in the lab when :math:`\hat{\nu} = \hat{z}_l` and :math:`\tau = 0`), and one at
the top (samtz) moves the sample by :math:`\Delta\hat{a}` in its own frame: the next layer is the plane of the same
:math:`h`, its sample points those of the last moved by :math:`-\Delta\hat{a}`. With no stage tilted the two are one
vertical stack; with the sample tilted (samrx, samry), a samtz stack steps along the tilted sample axis, and its
layers' columns are sheared in the lab, not in the sample frame.

**Proof:** ``tests/theory/test_frames.py::test_layer_stack``.

Angles of a diffracted ray
--------------------------

The scattering angle :math:`2\theta` is between :math:`\vec{k}_{\text{in}}` and :math:`\vec{k}_{\text{out}}`. The
azimuth :math:`\eta` goes round the beam, from vertical:

.. math::
    :label: frm-eta

    \eta = \operatorname{atan2}\left(-\hat{k}_{\text{out}} \cdot \hat{e}_h,\ \hat{k}_{\text{out}} \cdot \hat{e}_v\right),

so for a beam along :math:`x`, :math:`\eta = \operatorname{atan2}(-k_y, k_z)`: :math:`\eta = 0` is straight up (12
o'clock on the detector, looking downstream), :math:`\eta = 90°` is at 3 o'clock (towards :math:`-y`) and
:math:`\pm 180°` is straight down. That is FABLE's :math:`\eta`: positive clockwise looking downstream, zero upwards.
Conversely :math:`\hat{k}_{\text{out}} = (\cos 2\theta,\ -\sin 2\theta \sin\eta,\ \sin 2\theta \cos\eta)` for a beam
along :math:`x` (FABLE equation 2.16), the case of :eq:`dif-kout` for a beam along :math:`x`, which inverts this for
any beam.

**Definition:** FABLE's :math:`\eta`. **Proof:** ``tests/theory/test_diffraction.py::test_kout`` (the inverse),
``tests/theory/test_frames.py::test_eta_code``.

**Code:** :func:`anri.diffract.scatter.k_out_to_tth_eta`, :func:`anri.diffract.scatter.tth_eta_to_k_out`.

Scans and paths
---------------

A scan is a sequence of frames. Over a frame, from :math:`t_0` to :math:`t_1`, each stage's coordinate moves
linearly, :math:`q_k(t)` (most hold still), and the sample is carried by the stack along the path

.. math::
    :label: frm-path

    G(t) = M_1(q_1(t))\, M_2(q_2(t)) \cdots M_n(q_n(t)), \qquad
    \matr{R}(t) = \matr{R}_1(q_1(t)) \cdots \matr{R}_n(q_n(t))

(:eq:`frm-gonio`). Which stages move is the scan's, not the instrument's: a scanning 3DXRD scan turns ω through each
frame and steps dty between rows (or moves it slowly through them); a box-beam or DCT scan turns ω alone; a
topotomography scan rocks a tilt through each frame and steps ω between rocks; a raster scan steps translations and
turns nothing; a general path turns several rotations at once.

**Definition:** a scan's path.

A reflection :math:`\vec{g}_s` of the sample frame is at :math:`\vec{g}(t) = \matr{R}(t)\vec{g}_s` in the lab, and
diffracts when it meets the Ewald sphere, :math:`|\vec{k}_{\text{in}} + \vec{g}(t)| = |\vec{k}_{\text{in}}|`, that is
when

.. math::
    :label: frm-path-ewald

    f(t) = 2\,\vec{k}_{\text{in}} \cdot \matr{R}(t)\vec{g}_s + |\vec{g}_s|^2 = 0;
    \qquad
    f = \alpha\cos q + \beta\sin q + \gamma \quad \text{for one rotation},

the second for the one rotation of :eq:`frm-reduce`, with :math:`\vec{u} = \matr{R}_L^T\vec{k}_{\text{in}}`, :math:`\vec{w} = \matr{R}_A\vec{g}_s`,
:math:`\alpha = 2\,\vec{u} \cdot (\matr{I} - \hat{z}\hat{z}^T)\vec{w}`, :math:`\beta = 2\,\vec{u} \cdot (\hat{z}
\times \vec{w})` and :math:`\gamma = 2\,(\vec{u} \cdot \hat{z})(\hat{z} \cdot \vec{w}) + |\vec{g}_s|^2`. Translations
do not enter: they move where a voxel is lit, not when its reflections diffract. With one rotation the crossings are
the closed-form solutions of a sinusoid (the kernels of :mod:`anri.geom.gonio`); with several, :math:`f` is a sum of
products of sinusoids in :math:`t`, solved for :math:`t` in each frame by a root search; with none, :math:`f` is
constant over the frame and no reflection is swept: a static exposure, lit only within the Ewald sphere's width
(bandwidth and divergence, :doc:`peak_shape`), whose intensity is not a rotation integral.

**Proof:** ``tests/theory/test_frames.py::test_path_ewald``.

The path turns the lab at the angular velocity :math:`\vec{\omega}(t)`, :math:`\dot{\matr{R}}\matr{R}^T =
[\vec{\omega}]_\times`, which sums each moving stage's rate about its axis as the stages below carry it:

.. math::
    :label: frm-path-omega

    \vec{\omega}(t) = \sum_k \dot{q}_k\, \matr{R}_1 \cdots \matr{R}_{k-1}\, \hat{a}_k
    \quad \text{(rotations only)},

since :math:`\dot{\matr{R}}_k = \dot{q}_k [\hat{a}_k]_\times \matr{R}_k` and :math:`\matr{Q}[\hat{a}]_\times\matr{Q}^T =
[\matr{Q}\hat{a}]_\times` for a proper rotation :math:`\matr{Q}`.

**Proof:** ``tests/theory/test_frames.py::test_path_omega``.

**The Lorentz factor of a path.** A reflection crossing at :math:`t^*` lights for
:math:`\int \delta(|\vec{k}_{\text{in}} + \vec{g}(t)| - k)\,dt = 2k/|\dot{f}(t^*)|`, with :math:`k =
|\vec{k}_{\text{in}}|`, since :math:`|\vec{k}_{\text{in}} + \vec{g}| = \sqrt{k^2 + f}` has the rate
:math:`\dot{f}/2k` at the crossing. There :math:`\vec{g} = \vec{k}_{\text{out}} - \vec{k}_{\text{in}}` and
:math:`\dot{f} = 2\,\vec{k}_{\text{in}} \cdot (\vec{\omega} \times \vec{g}) = 2\,\vec{\omega} \cdot
(\vec{k}_{\text{out}} \times \vec{k}_{\text{in}})`, so

.. math::
    :label: frm-path-lorentz

    \int \delta\big(|\vec{k}_{\text{in}} + \vec{g}(t)| - k\big)\,dt
    = \frac{1}{k\,\left|\vec{\omega} \cdot (\hat{k}_{\text{in}} \times \hat{k}_{\text{out}})\right|},

the Lorentz factor :eq:`int-lorentz` with the scanned axis :math:`\hat{n}` replaced by the path's angular velocity
(per unit of :math:`t`), and the constant :math:`1/k`. For one rotation at unit rate, :math:`\vec{\omega} =
\matr{R}_L\hat{z} = \hat{n}`, and it is :eq:`int-lorentz` over :math:`k`. A path whose angular velocity lies in the
plane of :math:`\hat{k}_{\text{in}}` and :math:`\hat{k}_{\text{out}}` does not sweep that reflection through the
sphere at all.

**Proof:** ``tests/theory/test_frames.py::test_path_lorentz``.

**Code:** the one-rotation case only (:mod:`anri.geom.gonio`, :func:`anri.diffract.factors.lorentz`). Paths with
several rotations, and static frames, are not in the code yet.

Detector frame
--------------

A detector image is an array of pixels indexed (slow, fast): fast is the index that changes fastest in memory. Four
numbers :math:`o_{11}, o_{12}, o_{21}, o_{22}` say how that array sits on the detector, as in FABLE's section on the
detector orientation:

.. math::
    :label: frm-omatrix

    \begin{pmatrix} z_{\text{det}} \\ y_{\text{det}} \end{pmatrix}
    = \begin{pmatrix} o_{11} & o_{12} \\ o_{21} & o_{22} \end{pmatrix}
    \begin{pmatrix} s \\ f \end{pmatrix},

where :math:`(y_{\text{det}}, z_{\text{det}})` are FABLE's detector coordinates: seen from the sample, looking
downstream, :math:`y_{\text{det}}` along :math:`\hat{y}_l` (left) and :math:`z_{\text{det}}` along :math:`\hat{z}_l`
(up), for an untilted detector. With the identity, slow runs up and fast to the left, and pixel (0, 0) is at the lower
right. The other seven choices (sign changes and a transpose) flip or transpose the image; FABLE tabulates them.

**Definition:** the detector's orientation. **Proof:** ``tests/theory/test_frames.py::test_omatrix_code``.

**Code:** :func:`anri.geom.detector.detector_orientation_matrix`.

.. figure:: figures/frames_detector.svg
    :width: 85%
    :alt: The detector seen from the sample looking downstream: lab y to the left, z up, the beam centre, a
          Debye-Scherrer ring, eta measured clockwise from up, and the raw slow and fast pixel axes for the identity
          orientation matrix.

    The detector seen from the sample, looking downstream, with the identity :math:`o`-matrix.

A pixel :math:`(s, f)` is then in the lab at

.. math::
    :label: frm-det

    \vec{v}_{\text{lab}} = \begin{pmatrix} L \\ 0 \\ 0 \end{pmatrix}
    + \matr{R}_x \matr{R}_y \matr{R}_z
    \begin{pmatrix} 0 \\ y' \\ z' \end{pmatrix},
    \qquad
    \begin{pmatrix} z' \\ y' \end{pmatrix}
    = \begin{pmatrix} o_{11} & o_{12} \\ o_{21} & o_{22} \end{pmatrix}
    \begin{pmatrix} p_z\,(s - z_{\text{center}}) \\ p_y\,(f - y_{\text{center}}) \end{pmatrix},

with the pixel sizes :math:`p_y`, :math:`p_z`, the beam centre :math:`(z_{\text{center}}, y_{\text{center}})` in raw
(slow, fast) pixels, the tilts of the detector about the lab axes :math:`\matr{R}_x`, :math:`\matr{R}_y`,
:math:`\matr{R}_z` (right-handed, applied in that order: FABLE equation 2.5) and the distance :math:`L` from the
rotation axis to where the beam meets the detector. These are ImageD11's parameters, and FABLE's "detector tilts I"
(its equations 2.6 and 2.17), in which the beam centre is given in the tilted detector's pixels. Anri does not use
FABLE's "detector tilts II", which gives the origin in the lab frame instead; its equation 2.27 converts between them.
The code builds it as :math:`\matr{R}_x\matr{R}_y\matr{R}_z\,\matr{P}\,\matr{O}\,\operatorname{diag}(p_z, p_y, 1)\,(s -
z_{\text{center}}, f - y_{\text{center}}, 0)^T + (L, 0, 0)^T`, with :math:`\matr{P}` the permutation taking
:math:`(z', y', 0)` to :math:`(0, y', z')`; the detector tilts are in radians.

**Definition:** ImageD11's detector parameters. **Proof:** ``tests/theory/test_frames.py::test_detector_factors`` (the
code's product is this equation), ``tests/theory/test_frames.py::test_detector_code``.

**Code:** :func:`anri.geom.detector.detector_transforms`, :func:`anri.geom.detector.detector_rotation_matrix`,
:func:`anri.geom.detector.det_to_lab`, :func:`anri.geom.detector.lab_to_det`.

For the ray trace, the transform is reduced to three vectors in the lab: pixel (0, 0) and one-pixel steps along slow
and fast, the derivatives of :eq:`frm-det` in :math:`s` and :math:`f` (constant, the detector being a plane). A diffracted ray is then intersected with the detector plane by :eq:`dif-raytrace`.

**Code:** :func:`anri.geom.detector.detector_basis_vectors_lab`, :func:`anri.geom.detector.raytrace_to_det`.

Representations of a rotation
-----------------------------

Besides matrices, Anri writes a rotation by :math:`\theta` about the unit axis :math:`\hat{n}` as a unit quaternion
:math:`q = (w, \vec{v}) = (\cos\tfrac{\theta}{2}, \sin\tfrac{\theta}{2}\,\hat{n})` (either sign: Anri keeps
:math:`w \ge 0`) or a Rodrigues vector :math:`\vec{r} = \tan\tfrac{\theta}{2}\,\hat{n} = \vec{v}/w`:

.. math::
    :label: frm-quat

    \matr{R}(q) = (w^2 - |\vec{v}|^2)\matr{I} + 2\vec{v}\vec{v}^T + 2w[\vec{v}]_\times, \qquad
    \matr{R}(\vec{r}) = \matr{I} + \frac{2}{1 + |\vec{r}|^2}\left([\vec{r}]_\times + [\vec{r}]_\times^2\right),

and the rotation :math:`b` followed by :math:`a` is the Hamilton product,
:math:`ab = (a_w b_w - \vec{a}_v \cdot \vec{b}_v,\ a_w \vec{b}_v + b_w \vec{a}_v + \vec{a}_v \times \vec{b}_v)`, with
:math:`\matr{R}(ab) = \matr{R}(a)\matr{R}(b)`. Back from a matrix: :math:`\vec{r} = 2\vec{a}\,/\,(1 +
\operatorname{tr}\matr{R})` with :math:`[\vec{a}]_\times = (\matr{R} - \matr{R}^T)/2`, and :math:`q` by Shepperd's method (as
:func:`anri.maths.rotation.mat_to_quat` cites it): :math:`4w^2 = 1 + \operatorname{tr}\matr{R}`, :math:`4v_i^2 = 1 + 2R_{ii} - \operatorname{tr}\matr{R}`, the largest
of the four taken as the root and the others from the sums and differences of the off-diagonal pairs.

**Definition:** the representations of [Rowenhorst2015]_. **Proof:** ``tests/theory/test_frames.py::test_quaternion``
(:math:`\matr{R}(q)` is :eq:`ps-rotation`'s exponential, Rodrigues' formula; :math:`\matr{R}(\vec{r})` the same rotation;
the product's matrix the matrices' product; the inverses recover :math:`\vec{r}` and :math:`q`),
``tests/theory/test_frames.py::test_quaternion_code``.

**Code:** :func:`anri.maths.rotation.quat_to_mat`, :func:`anri.maths.rotation.rod_to_mat`,
:func:`anri.maths.rotation.quat_mul`, :func:`anri.maths.rotation.mat_to_rod`, :func:`anri.maths.rotation.mat_to_quat`.

Checked against FABLE's test case
---------------------------------

FABLE's document ends its geometry chapter with a test case: a 69.533 keV beam, an fcc grain (space group 225,
:math:`a = 4.05` Å) with a given :math:`\matr{U}`, diffracting from sample position :math:`(-0.0602, 0.215, 0)` mm onto
a tilted detector. Anri's equations (:eq:`frm-g`, :eq:`dif-omega`, :eq:`frm-eta`, :eq:`frm-det` and
:eq:`dif-raytrace`) reproduce its answer for :math:`\vec{h} = (-2, -2, 2)`:

.. list-table::
    :header-rows: 1
    :widths: 28 24 24 24

    * - Quantity
      - Anri, :math:`hc` = 12.39842
      - Anri, :math:`hc` = 12.398
      - FABLE
    * - :math:`\omega`
      - 79.79351°
      - 79.79368°
      - 79.79368°
    * - :math:`\theta`
      - 4.37346°
      - 4.37332°
      - 4.37331°
    * - :math:`\eta`
      - 62.19095°
      - 62.19095°
      - 62.19096°
    * - pixel :math:`(y_{\text{det}}, z_{\text{det}})`
      - (418.4, 698.4)
      - (418.4, 698.4)
      - (418, 698)

The differences of about :math:`2 \times 10^{-4}` degrees in ω and θ come from the wavelength: Anri converts energy to
wavelength with :math:`hc = 12.39842` keV Å (CODATA), FABLE with 12.398 (the value its θ implies). With FABLE's
:math:`hc`, ω and θ agree within one unit of the table's last printed digit. The :math:`10^{-5}` degrees left in η is the rounding
of FABLE's :math:`\matr{U}`, printed to six digits and orthogonal only to about :math:`10^{-6}`. FABLE gives the pixel
as whole pixels.

``tests/reference/test_tables.py::TestFableCase`` runs this case, with FABLE's :math:`hc`, through
:func:`anri.fwd.peak.get_centroid` in CI.

What is left out
----------------

- **FABLE's other chapters**: Euler angles, strain tensors and their conversion to stress, and fundamental zones of
  Euler space. Anri handles orientations as matrices, quaternions and Rodrigues vectors (:mod:`anri.maths.rotation`),
  and symmetry by its Laue group (:doc:`crystal`).
- **Detector distortion**: the measured pixel positions are corrected by ImageD11's spatial correction before Anri sees
  them.

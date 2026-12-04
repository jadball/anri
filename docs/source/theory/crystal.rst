.. _theory_crystal:

The crystal
===========

This chapter turns a crystal structure (a CIF) into the list of reflections Anri predicts and their structure
factors.

.. _theory_phases_defined:

Phases
------

A phase is a name and a CIF. The CIF is the single source of everything Anri knows about the crystal: its lattice
parameters, its space group and setting, and its atoms, occupancies and displacements, which give the structure
factors (:eq:`cry-F`) and the attenuation. Every stage reads the phases from one table, name to file
(``[phases]`` in a parameter file, :mod:`anri.io.phases`), and records each file's text and hash in its provenance, so a
result says which crystal it was computed for even after the file has changed.

- **The lattice is the CIF's.** It is the reference every strain is measured from, so it is one recorded value, not
  something a stage or a parameter file overrides. A different reference (e.g. a refined lattice from a calibration)
  is a new CIF, written by Anri with only the cell changed (:func:`anri.io.phases.write_cif`).
- **The space group must be in the setting its number has in the tables Anri uses** (Dans Diffraction's, which list
  International Tables A's standard settings). Anri takes from a space group two things: its rotation parts, for the
  Laue group (:eq:`cry-laue`), and its systematic absences. A CIF whose operations give other rotation parts or other
  absences than its number's (e.g. P2₁/n beside P2₁/c, both 14, or a rhombohedral cell of R-3m, 166) is refused with
  the difference named: transform it to the standard setting first. Another origin choice is accepted: it changes
  neither (:eq:`cry-origin`).
- **Without a CIF**, an ImageD11 ``.par`` file gives the lattice and space-group number alone. Then every
  :math:`|F|^2 = 1`, there is no attenuation, and the setting is assumed to be the number's; Anri warns. With no table
  at all, the phases are those ImageD11's ``pars.json`` names.

Moving the origin to :math:`\vec{p}` turns an operation :math:`(\matr{R}, \vec{t})` into
:math:`(\matr{R}, \vec{t} + (\matr{R} - \matr{I})\vec{p})`, since
:math:`\vec{x} - \vec{p} \to \matr{R}\vec{x} + \vec{t} - \vec{p} = \matr{R}(\vec{x} - \vec{p}) + \vec{t} + (\matr{R} - \matr{I})\vec{p}`.
For a reflection with :math:`\matr{R}^T\vec{h} = \vec{h}`, the only kind an absence concerns (below),

.. math::
    :label: cry-origin

    \vec{h} \cdot \left(\vec{t} + (\matr{R} - \matr{I})\vec{p}\right) = \vec{h} \cdot \vec{t} + (\matr{R}^T\vec{h} - \vec{h}) \cdot \vec{p} = \vec{h} \cdot \vec{t},

so the absences do not depend on the origin, and the rotation parts do not change at all.

**Proof:** ``tests/theory/test_crystal.py::test_origin_shift``.

The check compares the rotation parts as sets of integer matrices, and the absences on every :math:`\vec{h}` with
:math:`|h_i| \le 12`: a space group's translations have denominators 2, 3, 4 or 6, so :math:`\vec{h} \cdot \vec{t}`
modulo 1 repeats with period 12 in each index along any direction with entries up to 2.

**Code:** :func:`anri.crystal.structure.check_setting`.

Lattice and orientation
-----------------------

A crystal enters as its lattice parameters, which give the :math:`\matr{B}` matrix (:eq:`frm-B`), and its orientation
:math:`\matr{U}`; together, as the UBI, they put a reflection :math:`\vec{h}` at :math:`\vec{g}_s` in the sample frame
(:eq:`frm-g`). Both are defined in :doc:`frames`.

Reflections and rings
---------------------

Every :math:`\vec{h}` with :math:`d^* = |\matr{B}\vec{h}| \le d^*_{\max}` is listed, capped at :math:`2/\lambda`
(:math:`2\theta = 180°`, by :eq:`dif-bragg`). The search over :math:`\vec{h}` is bounded by

.. math::
    :label: cry-bound

    |h_i| = |\vec{a}_i \cdot \vec{g}| \le |\vec{a}_i|\, d^*_{\max},

Cauchy-Schwarz, with :math:`|\vec{a}_i|` the lengths :math:`a, b, c` of the direct axes.

**Proof:** ``tests/theory/test_crystal.py::test_index_bound``, ``tests/theory/test_crystal.py::test_reflections_code``.

The space group's systematic absences are removed: :math:`\vec{h}` is absent if some operation
:math:`(\matr{R}, \vec{t})` of the space group has :math:`\vec{h}\matr{R} = \vec{h}` and :math:`\vec{h} \cdot \vec{t}`
not an integer, since then :math:`F(\vec{h}) = e^{2\pi i\, \vec{h} \cdot \vec{t}} F(\vec{h}) = 0`. That covers lattice
centring, screw axes and glide planes. Reflections absent for other reasons (atoms on special positions) stay, and their
structure factor is zero: in Fd-3m, 222 is allowed by the space group and zero only for the diamond structure. The
transformation :math:`\vec{h} \cdot (\matr{R}\vec{x} + \vec{t}) = (\matr{R}^T\vec{h}) \cdot \vec{x} + \vec{h} \cdot \vec{t}` is
proved in ``tests/theory/test_crystal.py::test_hkl_transform``; ``tests/theory/test_crystal.py::test_allowed_code``
checks the absences of Fm-3m, Im-3m and Fd-3m.

**Code:** :func:`anri.crystal.structure.reflections`, :func:`anri.crystal.lattice.allowed_hkls`.

Reflections closer in :math:`d^*` than a tolerance (default :math:`10^{-4}` Å⁻¹) form one ring: rings the data cannot
separate should be merged, not split. A ring starts at the smallest :math:`d^*` not yet in one and takes every
reflection within the tolerance of it, so rings never chain into one another
(``tests/theory/test_crystal.py::test_rings_code``).

**Code:** :func:`anri.crystal.structure.rings`, :func:`anri.index.data.ring_table`.

Laue group
----------

Two orientations :math:`\matr{U}` and :math:`\matr{U}\matr{S}` give the same reflections when :math:`\matr{S}` is a proper rotation of the
crystal's Laue group: the point group's rotations, plus its improper operations times the inversion (Friedel's law
makes every diffraction pattern centrosymmetric). In the Cartesian crystal frame, a space-group operation :math:`\matr{R}` on
fractional coordinates acts on reflections as :math:`\vec{h} \to \matr{R}^T\vec{h}`, so

.. math::
    :label: cry-laue

    \matr{S} = \matr{B}\, \matr{R}^T \matr{B}^{-1}, \qquad \matr{R} \to \matr{R} \det \matr{R}.

:math:`\matr{S}\matr{B}\vec{h} = \matr{B}(\matr{R}^T\vec{h})` is another reflection, and :math:`\matr{S}` is a rotation:
:math:`\matr{S}^T\matr{S} = \matr{B}^{-T}\matr{R}\matr{G}^*\matr{R}^T\matr{B}^{-1}`, the identity because a symmetry
operation keeps the metric, :math:`\matr{R}\matr{G}^*\matr{R}^T = \matr{G}^*`, and :math:`\det(\matr{R}\det\matr{R}) = 1`.
That gives 24 rotations for m-3m, 12 for m-3 and 6/mmm, 8 for 4/mmm, 6 for 6/m and -3m, 4 for 4/m and mmm, 3 for -3,
2 for 2/m and 1 for -1.

**Proof:** ``tests/theory/test_crystal.py::test_laue`` (the metric kept by every operation of each Laue class, on its
lattice with free parameters, and the counts), ``tests/theory/test_crystal.py::test_laue_code``.

**Code:** :func:`anri.crystal.orientation.laue_rotations`.

Misorientations and averages of orientations are always taken over these (:doc:`populations`).

Structure factors
-----------------

The intensity of a reflection is proportional to :math:`|F(\vec{h})|^2`,

.. math::
    :label: cry-F

    F(\vec{h}) = \sum_{\text{atoms } a} o_a \left(f_a(s) + f'_a + i f''_a\right)
    e^{-B_a s^2}\, e^{2\pi i\, \vec{h} \cdot \vec{x}_a}, \qquad s = \frac{\sin\theta}{\lambda} = \frac{d^*}{2},

with occupancy :math:`o_a`, atomic form factor :math:`f_a`, anomalous dispersion :math:`f'_a, f''_a` at this wavelength,
isotropic displacement :math:`B_a = 8\pi^2 U_{\text{iso}}` and fractional position :math:`\vec{x}_a`. Anri does not
compute it itself: Dans Diffraction [DansDiffraction]_ reads the CIF and evaluates it. Without displacement parameters
in the CIF there is no Debye-Waller fall-off with :math:`s`, and Anri warns.

**Definition:** the kinematic structure factor, as Dans Diffraction [DansDiffraction]_ evaluates it; Anri has no code
of its own to check against it, beyond what the sum's algebra fixes whatever the form factors: for silicon, zero
where the diamond lattice's sum vanishes, and equal at equal :math:`d^*` and equal sums.
**Proof:** ``tests/theory/test_crystal.py::test_structure_factor_s`` (:math:`s = d^*/2`),
``tests/theory/test_crystal.py::test_diamond_sum``, ``tests/theory/test_crystal.py::test_structure_factors_code``.

**Code:** :func:`anri.crystal.structure.structure_factors`.

The indexer scales :math:`|F|^2` to a mean of 1 over the rings used, so occupancies come out in units of the data.

Attenuation
-----------

A ray loses intensity as :math:`e^{-\mu L}` along a path :math:`L` in the sample. The linear attenuation coefficient
:math:`\mu` comes from the structure's composition and density and each element's total mass attenuation (photoelectric,
Compton and Rayleigh), from Dans Diffraction's tables, which reproduce NIST XCOM [XCOM]_ (iron at 50 keV: 1.958 cm²/g).
Anri returns it per micrometre, the unit of sample positions. It is a table, with no equation of Anri's to check:
``tests/reference/test_tables.py::TestAttenuation`` compares it with NIST XCOM.

**Code:** :func:`anri.crystal.structure.attenuation`.

Where it is used: :ref:`theory_absorption`.

What is left out
----------------

- **Extinction.** Primary and secondary extinction weaken strong reflections of perfect crystals. Intensities are
  kinematic unless a phase is given extinction parameters (:ref:`theory_extinction`).
- **Anisotropic displacement.** Only isotropic displacement parameters enter.
- **Strain in the reflection list.** Reflections and rings come from the reference lattice; a strained voxel still
  diffracts at its own :math:`\text{UBI}^{-1}\vec{h}`, but the list of which :math:`\vec{h}` exist does not change.

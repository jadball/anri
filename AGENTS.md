# AGENTS.md

Ground rules for AI coding agents working on Anri. See `README.md` for what Anri is and how to install it.

## Physics: ask, don't assume

Never make assumptions about the grain maps Anri will see. They can come from phantoms, simulations or experiments, and may be:

- not locally smooth (sharp boundaries, twins, large intragranular gradients)
- multi-phase
- not constant in density

**If a method depends on an assumption about the physics, ask the maintainer before relying on it.**

### Microstructures, and why there are no smoothness priors

Anri targets everything from perfect crystals to heavily deformed metals. At the scales that matter (voxels of 0.1-1 µm, rays tens to hundreds of µm long):

- **Annealed grains and single crystals:** orientation constant to below the instrument resolution, with sharp boundaries.
- **Annealing twins** (Σ3 in 316L, Cu, Ni): sharp planar boundaries (60° about ⟨111⟩), and constant domains from ~100 nm to tens of µm.
- **Deformed FCC/BCC metals:** lattice curvature is carried by dislocations, which pattern into cells and walls. Orientation is piecewise nearly constant: cells of 0.5-2 µm, walls with 0.1-10° misorientation, accumulating like a random walk. Their peaks are smeared, curved arcs, often with a single local maximum (see below); separate sharp sub-spots (Jakobsen et al., Science 2006) appear only where a few cells dominate the illuminated volume.
- **Additively manufactured metals** (e.g. L-PBF 316L): melt pools, then columnar grains, then solidification cells of 0.3-1 µm with dislocation walls and ≲0.5° misorientations, plus degrees of drift along a column and large cell-scale residual stresses.
- **Lath martensite, bainite, Ti α laths:** a few discrete variants per voxel, related by an orientation relationship, each with 1-2° spread; sometimes two phases.
- **Deformation and nano-twins:** lamellae much thinner than a voxel, so a voxel holds two orientations with a volume fraction.
- **Genuinely smooth fields** (elastic bending, undulose extinction, elastic strain away from defects): the exception, not the rule.

Consequences for models:

- **A voxel's orientation distribution is a small mixture of populations** (cells, domains, variants), each nearly constant with a small intrinsic spread. Represent it with multiple map entries per voxel, each with its own density (volume fraction) and, where needed, its own spread.
- **No coupling between voxels:** no smoothness, interpolation, total variation or basis-function priors on orientation or strain, no constraints between neighbours (compatibility, no dislocations, equilibrium), no truncated spectra. They suppress exactly the local variation Anri exists to measure, as ImageD11's path averaging does. Couplings that remain in the code are written out as filters on the theory pages (the indexer's coarse-to-fine levels: `docs/source/theory/localsearch.rst`); don't add new ones.
- **Report what the data cannot resolve:** populations closer than the instrument resolution cannot be separated, so report a mean and a spread rather than inventing structure.
- **Test on realistic phantoms:** with orientation spread along the rays (cell structures, twins, AM-like hierarchies), not uniform grains or linear gradients on a voxel grid. A uniform orientation per voxel turns a gradient into an unphysical ladder of sub-peaks.

### What a peak is, and what it measures

Sub-grain orientation shifts are the main thing Anri's refinement is after. They show in the data like this:

- **A peak is a histogram along the ray, not one voxel's spot.** At one (dty, ω), the detector sums every orientation the beam lights along the ray, each voxel's populations weighted by density, projected into that reflection.
- **Orientation moves intensity along the ring; strain moves it across.** A rotation keeps |g|, so orientation variation spreads a peak along the Debye-Scherrer ring: an arc curved in η, also spread over frames in ω. Strain moves intensity in 2θ (`docs/source/theory/conventions.rst` for its sign).
- **So sub-grain variation gives smeared, banana-shaped peaks, often with a single local maximum.** Many cells with small, accumulating misorientations along a ray blur together. Separated sub-spots are the exception, not the rule.
- **Each reflection sees only part of a rotation.** A rotation about g is invisible to that reflection. A dominant rotation axis (bending, a geometrically necessary boundary) gives long, thin bananas along axis × g, different for each reflection, and almost none where g is parallel to the axis.
- **How a rotation moves a peak**, in ω, η and 2θ, and how a spread widens it: `docs/source/theory/diffraction.rst` (how a small rotation moves a peak) and `peak_shape.rst`. Peaks near the rotation axis (small |sin η|) are smeared most, which is why the indexer has `--etacut`.
- **Spreads range from instrument-limited (< 0.01°) to ~10°.** Methods must work across that whole range: at large spreads, use exact rotations, not small-angle approximations.
- **No single image says which voxel made which part of a banana.** Only consistency across rows (dty) and across reflections at other ω places it. Refinement is a tomography of these per-ray orientation histograms.

Consequences for methods:

- **The shape of a peak carries the information,** not its maximum: a centroid keeps one number per banana, the pixels keep its profile. That is why Anri fits at pixel level.
- **Don't assume separated sub-spots, and don't mode-seek** on a peak's maximum: with one maximum, the answer is wherever the arc's intensity sits, voxel by voxel.
- **Measure misfit in rotation space,** not in Cartesian g or detector pixels over large arcs: arcs are curved. For one voxel and reflection, a pixel is consistent with a line of rotations (all those taking h to that pixel's direction).
- **Spreads are anisotropic:** use a full 3 × 3 covariance in rotation, not one width.
- **Phantoms must render real bananas:** where a phantom's orientation varies continuously along the rays, check that its peaks are continuous arcs, not a ladder of sub-peaks spaced by the voxel grid's orientation steps, before using it to judge a method. Separate maxima from real structure (twins, cells misoriented beyond the instrument's resolution) are expected and fine. Path averaging (each voxel taking its rays' average) is the failure to test for: shifts shrunk towards the grain mean.

### The ID11 beamline (ESRF)

Most data come from scanning 3DXRD at ID11. What is known about its optics, so it need not be asked again; what the
data files record is at the end of this section.

- **Layout** (ID11's Confluence page "Equipment", distances from the source): primary slits 26.8-27.3 m, a fixed
  0.6 × 0.6 mm aperture at 28.6 m, the Laue-Laue monochromator 29.5-30.4 m, the IVT transfocator 30.7-32.2 m, slit 3
  at 37.6 m, the EH1 diffractometer at 42 m, slit 6 at 48 m, the IAT CRL at 94 ± 0.5 m, the EH3 (3DXRD, TDXRD)
  diffractometer at 95.8 m and NSCOPE at 99 m. Slit 2's largest aperture, 600 µm, fills most of the transfocator's
  centre; the transfocator's acceptance is not much larger.
- **Source** (EBS, in-vacuum undulator u22; maintainer, from ESRF's official figures): standard deviations 30.4 µm (h)
  × 5.11 µm (v); divergences 6 µrad (h) × 5 µrad (v) on the 3rd harmonic, 6 × 4.5 µrad on the 5th. After the
  monochromator the apparent source is roughly twice as large or more (measured on ID11). The older "60 µm × 20 µm"
  is a FWHM-scale figure, not a standard deviation.
- **Monochromator:** a horizontally deflecting, fixed-exit, bent Laue-Laue Si(111) double-crystal monochromator
  (Baruzzo et al., "Laue-Laue monochromator for ID11 beamline at ESRF", MEDSI 2008). At commissioning: crystals 2.5 mm
  thick, asymmetric cut 12.5°, designed for dE/E ~1e-3; the first crystal bent so every ray of the fan meets its planes
  at the same angle (calibrated on the shift of the Sn edge across the fan), the second matched to it by its rocking
  curve. The bend is set up in this (Rowland) geometry routinely, not only at commissioning (maintainer). Current crystals (ESRF's modelling page "Laue bent crystal reflectivities", version 2, December 2026, table 1): Si(111), source distance p ~32 m, asymmetry χ = 12°, thickness 2.5 mm (marked uncertain there, but confirmed by the maintainer), about the upgrade the page models (p = 31.6 m, χ = 12.5°, 2.5 mm). At the Rowland radius (R = p / cos(χ ± θ_B), ~32-33 m) the dispersion after the crystal (energy tied to position) is smallest. The page's wave-optics bandwidth of the pair is computed for the upgrade geometry, not the current one (its Figure 9, read off a log axis): ~0.08% at 40 keV, ~0.10% at 54 and ~0.12-0.13% at 72 keV. With about the same cut and thickness it is a close guide, not a calculation for the current monochromator; the measured values below agree with it within the reading. In 2011 the crystals were of variable thickness, the bandwidth 1e-3 to 10e-3 depending on the energy and
  the section in the beam (Vaughan et al., 2011, J. Synchrotron Rad. 18, 125–133); the current ones are 2.5 mm. Bandwidth below.
- **Horizontal dispersion:** the monochromator widens the beam horizontally: focused at 94 m by the transfocator,
  horizontal spots were ~300 µm where the source alone gives ~120 µm (Vaughan et al., 2011, "broadened by dispersion
  from the horizontal geometry of the monochromator"). If that widening carries wavelength (a bent Laue crystal
  reflects different wavelengths at different depths, which exit at different lateral positions), the wavelength
  varies across the focused beam horizontally. The Rowland bend minimises that (above), but how much is left at the
  focus is not derived or measured yet: derive it before relying on it, and before assuming it away (it would act as a strain gradient across the beam).
- **Transfocator (tfoh1, the in-vacuum IVT; Vaughan et al., 2011):** nine water-cooled cartridges with 1, 2, 4, 8, 16
  and 32 Be lenses and 32 and 64 Al lenses; lens radius 200 µm, aperture 1 mm (0.85 mm physical for Be). One Be lens
  has f = 0.296 E² m (E in keV); one Al lens focuses as 1.568 Be lenses. It was ~31.5 m from the source in 2011. The
  Bliss masterfiles log each cartridge in or out (`instrument/tfoh1ctrl`: L1-L8 and P0); which cartridge each name is
  has not been confirmed (presumably L1-L6 the Be cartridges in order, L7 and L8 the Al ones). It does not change the
  bandwidth (below). It is also used in front of the Si lenses. The focusing optics after it are one of these, never both (only the transfocator may be added before either):

- **Si planar nanolenses:** two 1D chips, one focusing horizontally, one vertically, each with ten rows of lenses
  (Snigirev et al., Proc. SPIE 6705, 670506, 2007: physical aperture 50 µm for every row). ID11's
  Confluence page "Silicon CRL" lists the rows; each focuses at ~100 mm at its design energy, and f moves as E²:

  | Row | Design energy | f | Lenses | Length | Aperture |
  |---|---|---|---|---|---|
  | 1 | 10 keV | 106.6 mm | 12 | 620 µm | 23.38 µm |
  | 2 | 15 keV | 103.5 mm | 28 | 1436 µm | 27.58 µm |
  | 3 | 20 keV | 99.3 mm | 52 | 2660 µm | 30.63 µm |
  | 4 | 25 keV | 101.0 mm | 80 | 4088 µm | 33.71 µm |
  | 5 | 30 keV | 100.5 mm | 116 | 5924 µm | 35.69 µm |
  | 6 | 35 keV | 99.2 mm | 160 | 8168 µm | 36.78 µm |
  | 7 | 40 keV | 99.7 mm | 208 | 10616 µm | 37.3 µm |
  | 8 | 45 keV | 99.5 mm | 264 | 13472 µm | 38.06 µm |
  | 9 | 50 keV | 100.1 mm | 324 | 16532 µm | 38.15 µm |
  | 10 | 55 keV | 100.1 mm | 392 | 20000 µm | 37.84 µm |

  f = R / (2 N δ) gives the same apex radius, R ≈ 12.5 µm, for every row. The "aperture" column is an effective
  aperture from a lens calculator, not the physical one (50 µm). The two chips sit at different distances, so in
  general they use different rows: their convergences differ. The beamline script `siguess(energy)` suggests rows
  and distances: e.g. at 43.44 keV horizontal row 8 at 92.65 mm with vertical row 6 at 152.87 mm. `shnee` moves both
  chips along the beam and `axmo` (mounted on it) the vertical one only, both positive away from the sample; their
  absolute values mean nothing. The row in use is not recorded. The beamline's `lenscalc.py` (`siguess`) places them:
  f = R / (2 N δ) + L/6 for a row of N lenses and length L = 20 mm × N/392 (R = 12.5 µm), image distance from the
  source at 99 m, `shnee` = that distance less L/2 for the horizontal row, `axmo` = the same for the vertical row less
  `shnee`. Differences of recorded positions are more reliable than the positions, so match the pair: ma6512's Si
  rotation (54 keV, `shnee` 137.695, `axmo` 39.65) fits horizontal row 8 and vertical row 7 to 1.3 mm and 0.01 mm.
  The human gives the rows when known.
- **Al CRL boxes:** two 2D boxes of fixed lens counts, used one at a time or together: **102 lenses, 173 lenses, or
  both (275)**. Not a number chosen per energy: these three are the only choices. Lenses of apex radius R = 30 µm,
  10 µm between apexes; 96 m from a source of 60 µm (h) × 20 µm (v). Each set is designed to focus at ~50 cm at one
  energy (below; IMT RAS X-ray optics calculator, CRL page, screenshots from the maintainer; its "effective aperture"
  is that tool's own definition, not the Gaussian width of the transmitted beam). At another energy f moves as E²
  (ID11's Confluence page "Aluminium CRL", f = R / (2 N δ) with xraylib's δ: 173 lenses 0.466 m at 54 keV, 275
  lenses 0.522 m at 72 keV, 102 lenses 0.501 m at 43 keV). The lenses are in when `aly` is 0 (out at -7.5), `alz` at 0.
  `alx` is a motor position, not the distance: its offset depends on which boxes are in and where on the rail.
  Measured at the focus (commissioning, April 2025; beam 0.5 µm h × 0.3 µm v): 173 lenses at 54.06 keV and 275 at
  71.48 keV both at `alx` 487.323, 102 at 43.59 keV at 523.02. The 173 box also has a back position on the rail,
  175 mm further. So the focus is at `alx` ≈ (the commissioning value) + (the change of f with energy), and the
  sample sits `alx` minus that past the focus: e.g. ma6512 (54 keV, 494.9) ~9 mm past it, ihma936 (54 keV, 487.0)
  at it, ma7389 (72 keV, 495; the transfocator then enlarging the beam to 2 µm) at the CRL's own focus. Measured
  acceptance of the 173 box at 54 keV: about 0.1 × 0.1 mm, as the lenses' absorption alone gives. Their physical
  aperture is not recorded; it does not matter at these energies (the absorption already confines the beam).

  | Lenses | Design energy | f (thin) | f (thick) | Image distance | Effective aperture | Lens length |
  |---|---|---|---|---|---|---|
  | 102 | 43 keV | 50.43 cm | 50.45 cm | 50.72 cm | 118 µm | 1.02 mm |
  | 173 | 56 keV | 50.46 cm | 50.49 cm | 50.75 cm | 115 µm | 1.73 mm |
  | 275 (both) | 70 keV | 49.61 cm | 49.66 cm | 49.92 cm | 105 µm | 2.75 mm |

- **Lens and slit motors cannot be trusted precisely:** a lens can be remounted or a motor reset, so a position in
  the masterfiles (`alx`, `shnee`, `axmo`, the Si lens translations) gives at most a rough distance. Use the optics'
  design (lens counts, focal lengths) and say what was assumed.
- **Box beam:** no focusing lenses; on TDXRD slit 7 defines the beam and slit 8 is set a little wider; on NSCOPE
  slit 9 defines it. A sample can be ~1 mm wide.
- **Stations:** NSCOPE and TDXRD. TDXRD has a bigger rotation stage with ~1 µm radial runout, comparable to the voxel size: the sample moves across the beam by up to ~1 µm, periodically in omega. That shifts voxels between dty rows (a position error); it does not widen peaks in omega, which only rotations do.
- **Measured resolution** (`anri/sandbox/indexer/peak_widths.py` on undeformed Si crystals, Al CRLs, 0.05° frames, both stations): peak cores are narrower than one frame at every η, ~0.05° near η = 0 (~0.15 mrad vertical convergence). Bright peaks also have weak tails over 5-9 frames, most likely thermal diffuse scattering (they are not fitted as extra populations). So measured omega widths beyond this are the sample's.
- **Overfocusing:** the transfocator is sometimes set to overfocus, sending a divergent beam into the lenses. This enlarges the beam at the sample, by an amount chosen per experiment. E.g. the Si cube calibration of ma7389: Al CRLs focused to 0.5 µm FWHM at the focus, then transfocated upstream to ~2 µm FWHM.
- **Bandwidth:** with the bend matched, the bandwidth is the same for every ray, not tied to its direction, and set by the crystals' thickness, cut and bend: a fixed angular passband Δθ, giving Δλ/λ = Δθ / tan θ_mono, which grows in proportion to the energy. Measured with the joint fit of the omega moments of slow-crossing Si spots (`det-split`), FWHM: 1.24e-3 at 72 keV (ma7389), 1.27e-3 at 72 keV (ihma936), 0.93e-3 at 54 keV (ihma936), 0.72e-3 at 54 keV (ma6512); that is Δθ ≈ 34 µrad for the first three and 26 µrad for ma6512 (another beamtime). ma6512 (June 2025) is unexplained by anything recorded: its detector settings, scan and undulator match ihma936 at 54 keV, and neither the detector nor the crystal can narrow omega widths (`det-split`; a crystal's imperfections only add). The monochromator was not changed (maintainer), but its second crystal is rocked to set the energy precisely, so the two crystals can sit slightly off each other: the pair then passes only the overlap of their passbands, a narrower bandwidth with a proportional loss of flux (about a quarter of a passband's width would take 0.93e-3 to 0.72e-3). That is the leading explanation, not yet checked (the second crystal's angle is not in the masterfiles; it may be logged elsewhere). ma7389 had the transfocator in and ihma936 not, and their bandwidths agree, as the matched bend predicts. The paper's rocking curve at 44.3 keV is ~30 µrad FWHM. The simulator's default, 2e-3, is not reproduced by any of these; nor by the wave-optics calculation for the upgrade geometry, whose cut and thickness are about the current ones (above); it is probably an older or a nominal figure. With the bend matched, the unfocused beam should carry the same bandwidth; if it measures wider, the bend is not matched across the fan, and only the focused beam's narrow part of the fan escapes the mismatch. The earlier "at most ~3e-4" from `python -m anri.calib detector` was wrong: that fit leaves each spot's tangential width free, so its shared core is a radial residual, and the rate-widened strong low-2θ spots (see the Eiger's rate response below) inflated the core until the high-2θ spots had no room left for the bandwidth. Measure it per experiment (it depends on the crystal section and the energy); don't assume one value.
- **Detector:** Eiger2 CdTe 4M (E-08-0144), 750 µm sensor; absorption length 111 µm at 43.6 keV, 199 µm at 54, 328 µm at 65.3, 431 µm at 72.2 (xraylib: `module load jupyter-slurm`). A thick sensor smears each spot outward along its ray by where its photons stop (the renderer's `geom["sensor"]`).
- **Eiger settings** (read from the camera in December 2026 and believed unchanged before; only the thresholds and the difference mode are logged in the Bliss files): count-rate correction, flat-field correction, virtual-pixel correction, pixel mask and retrigger all on; auto-summation on by default, but the scans turn it off for frames shorter than 5 ms (so at the usual 2 ms each frame is one readout, and the count-rate correction is per frame); difference mode off, so only the lower threshold counts (the second threshold, ~1.4 × the photon energy, is set but unused); BSLZ4 compression, dynamic pixel depth. The lower threshold is half the photon energy in every scan so far: 21.5-21.8 keV at 43.5 keV, 27.1 at 54, 36 at 72. Fluorescence absorbed in a neighbouring pixel is counted only if its line is above the threshold (Cd Kα 23.2, Kβ 26.1, K edge 26.7; Te Kα 27.5, Kβ 31.0, K edge 31.8 keV): both Cd and Te at 43.5 keV, Te only at 54, none at 72. So the point spread is a charge-sharing core plus a fluorescence wing of ~1.1-1.5 px whose weight depends on energy and threshold: ~28% of a spot's counts at 43.6 keV, small at 72 keV. One Gaussian cannot be it (the renderer's `geom["psf_mix"]`); measure it per energy and threshold with `python -m anri.calib detector`, on spots inside the counter's linear range (below). The core of ~0.2-0.3 px fitted so far was inflated by rate-widened spots: tangential widths of weak spots at 72 keV allow ~0.1 px. A wrong point spread is not harmless: the sandbox refiner absorbed the missing wing as voxel-to-voxel strain.
- **The Eiger's rate response is nonlinear, and it is the instantaneous rate that matters.** The count-rate correction is applied per frame as if the rate were constant over the frame. A spot that crosses its Bragg condition in a fraction of a frame (a perfect crystal, |sin η| not small, 0.05° frames of 2 ms) delivers its photons in ~0.1-0.3 ms, so its instantaneous rate per pixel is many times the frame average. Above an onset of order 10⁷ counts/s per pixel, instantaneous (uncertain by a factor of a few: it depends on the predicted crossing time) bright spots lose counts and widen isotropically, by up to +0.6 px² in variance on Si 111 at 72 keV. DECTRIS specify a maximum count rate of 1.7e9 photons/s/mm², 9.6e6 per pixel (EIGER2 X CdTe 4M technical specifications v1.9.0; the same for the Si sensor), which matches the onset. In the 43.5 keV attenuation series (id112611) the brightest pixel of the strongest spots falls as the flux rises. The counter cannot do that: retrigger (on by default, and in all these scans) makes it non-paralysable (EIGER2 user manual v2.0.0, section 3.2.4), so its count only levels off. The loss must come before the counter, in the front end or the sensor. Measured on Si cubes at 43.5, 54 and 72 keV (ma6512, ma7389, ihma936, id112611): the effect follows the instantaneous flux, not detector position, 2θ or the frame-averaged rate (spots spread over several frames stay sharp at ~10 Mcps sustained); it has no memory over 1-10 s; it is the same in 7/8+1 and 28×12+1 fill modes. Its mechanism (front-end saturation at extreme local rates, space charge or polarisation in the CdTe) is not settled; no single dead time fits both the losses and the widening. Consequences: never read the point spread or the bandwidth off spots above the onset; check a calibration spot's predicted instantaneous rate first; expect strong low-order reflections of large undeformed grains to be affected in real data too.
- **Fill mode** (Bliss masterfiles, `instrument/machine/filling_mode`): uniform (992 bunches), 7/8+1 and 28×12+1 hybrid are quasi-continuous for the counter (bunches 2.84 ns apart within the trains); 16- and 4-bunch modes would cap a pixel at one count per bunch (5.7 and 1.4 MHz) and change the counting law.
- **Beam profile:** Gaussian across dty, its width measured per experiment (always, for scanning), the same way for the Al CRLs and the Si lenses (ID11's Confluence page "04 - Align Si lenses (NSCOPE)"): a gold grain on the edge of a W/Au cross wire (5 µm W wire coated with Au, aligned on the rotation axis) is the probe, an Eiger ROI around one of its diffraction spots (`eiger:roi_counters:roiN_sum`) the counter, and at fixed ω (rot = 0) `dscan py` gives the horizontal profile (without the piezo, usually a fly scan of dty, more accurate than `nty`), `dscan pz` (`ntz`) the vertical one; its FWHM is the beam size. It is the beam convolved with the grain (size not recorded), so slightly larger than the beam. The focusing macros are Hartmann tests built on the same scans (beamline file `nc_bliss.py`, function `raytrace`): slit 9 is closed to a small gap (`s9hg`/`s9vg`: 0.025 mm for the Si macros, 0.05 mm for the Al ones) and set at its offset −gap/2, 0 and +gap/2 (`s9ho`/`s9vo`, relative to where it was; restored afterwards), with one profile scan at each (`dscan` of py, px or pz over ±rng, 40 points, or a `dfscan`, a fly `fscan`, of dty). Each profile's centre is the weighted mean above half maximum (`jcen4`), and a line through the three centres against the slit offset gives the slope. Si (`nchoriz_py`, `nchoriz_px` at rot = 90, `nchoriz_dty`, `ncvert`; counter `mca:Au_det0`, Au fluorescence, by default): slit 9 is upstream of the Si lenses, and the printed correction is the centre difference / 25 µm × `shnee` (× (`shnee` + `axmo`) vertically). Al (`alhoriz_py`, `alhoriz_px`, `alhoriz_dty`, `alvert`; counter `eiger:roi_counters:roi3_sum`): slit 9 is downstream of the Al CRLs, between them and the focus, and the suggested `alx` shift is 0.4 × the slope (µm per mm; 0.2 for `alvert`), 0.4 being, in the code's comment, "about 400 mm to slits ?": empirical. The camera does not track the spot. ma6512 (masterfile `WAuCross/WAuCross_si_lens_align`, 17 June 2025): the only Hartmann run is `nchoriz_dty` for the Si lenses (scans 28-30, counter an Eiger ROI on an Au grain): centre slope −9.2 µm per mm of `s9ho`, then `umvr(shnee, -1.274)`, so the sample had been 1.27 mm past the horizontal Si focus (`shnee` ≈ the lens-to-sample distance), and positive `s9ho` and positive dty point the same way in the lab if that correction was right. The Al CRLs had no Hartmann run: they were walked by hand in `alx` (487.42, 492.42, 497.42, then 494.92 for the rotations), with dty profiles at each, and left off focus on purpose for a ~0.8 µm beam. Slit 9 was 0.15 × 0.15 mm for the Al rotations and 0.05 × 0.05 mm (the Si lenses' aperture) for the Si ones. The measured size also places the sample against the focus: the size squared is the focus size squared plus (convergence × distance from the focus) squared. ma6512's 0.772 µm FWHM (horizontal, Al CRLs) gives ~4 mm from the focus with the predicted 66 µrad, not the ~9 mm `alx` gives: unresolved. Which side of the focus it is on, the size cannot say: the Hartmann test (above: beam centre against slit offset; for a slit at distance a after a lens focusing at v, the slope is −Δ/(v − a) with Δ the distance past the focus, so zero at the focus and of opposite signs before and after it; a slit upstream of the lens gives −Δ/v) can, once the signs of the motors are known. The dty step is usually set to the beam FWHM, sometimes a little over- or undersampled (the indexer assumes FWHM = dty step).
- **Frames integrate through motion, always.** Omega rotates continuously, so every frame integrates over its whole omega step. In some scans dty also moves slowly during the rotation, so a frame integrates through dty too; each frame has its own dty reading (the indexer bins frames by it). A model must integrate each frame over its omega range, and over its dty range where dty moves: never treat a frame as one omega or one dty.
- **Intensities:** normalised frame by frame to a monitor counter when the indexer's `--monitor` is given (as ImageD11's `DataSet.set_monitor`). Ignore extinction; absorption along the incoming and diffracted paths can matter.
- **The sparse data are thresholded:** segmentation keeps only pixels above a cut, so the faint parts of a peak (the ends of a banana, its tails) can be missing. Treat pixels below the cut as censored, not as zero, and don't fit only the bright core.

Consequences:

- **Convergence at the sample** is at most about effective aperture / f: ~0.2 mrad (0.012°) for the Al CRLs, ~0.4-0.5 mrad for the Si lenses, whatever comes in upstream. It also widens spots across the ring: σ ~ 8e-5 rad (Al CRLs) at 180 mm is ~0.2 px, so the detector stage needs it (`[beam] convergence`); the ma7389 Si cube gave ~5e-5 rad.
- **What widens a peak in omega and η** (convergence, bandwidth, orientation spread, axis wobble) and which reflections measure which: `docs/source/theory/peak_shape.rst` (`ps-omega`) and `refiner.rst` (the instrument's omega kernel). Near η = 0 and 180° every term but the horizontal convergence is magnified; an undeformed single crystal (e.g. a Si cube) separates instrument from sample.
- **What the data files record:** the Bliss masterfiles hold the transfocator's cartridges (`instrument/tfoh1ctrl`;
  e.g. ma7389 L4 and L7 in, id112611 L3 and L4, ma6512 and ihma936 at 54 and 72 keV none), which focusing optics
  were in (`instrument/positioners/aly` close to 0: the Al CRLs; ma6512, ma7389 and ihma936 at 54 keV), the slits
  (`s7`-`s9`: s8 a few metres upstream of the Al CRLs, normally wide open; s9 between the Al and Si lens positions,
  so it does not cut the beam into the Al CRLs), the fill mode
  (`instrument/machine/filling_mode`) and the Eiger's thresholds and difference mode. Not recorded: which Al CRL boxes or Si lens rows
  were used, the monochromator's crystal section and bend, the beam size, and the Eiger's other settings:
  ask the maintainer, or measure them (bandwidth and convergence from a Si rotation, `det-split`).

## Use JAX

Anri code should use JAX wherever possible: `jit`, `vmap`, `lax.map`/`scan`, sharding.
Don't give up on JAX and wrap work in Python multiprocessing or threading instead.
Keep functions differentiable where it is reasonable to do so.

## Think it through mathematically first

**This comes before everything else here.** Before building or running anything to answer a question about a
method (does it converge, what do the data determine, why does a result drift), work out what the mathematics says:

- linearise around the solution and count the unknowns against the independent measurements;
- look for null spaces and degeneracies: the rank of the Jacobian or of the Fisher information, Fourier-slice
  arguments for anything measured along rays, gauge freedoms (a parameter of the geometry trading with one of the
  sample);
- estimate the sizes of the effects (counting noise, parallax, sin θ factors) before measuring them.

Write the derivation down with its assumptions, and tell the maintainer what it predicts. Then use runs to check
those predictions, never to discover by trial what could have been derived. Building first and thinking later
wastes the maintainer's time.

Example of what this rule prevents: whether single-axis scanning 3DXRD determines every strain component in every
voxel took a day of runs, when a Fourier-slice argument answers it in minutes (`docs/source/theory/limits.rst`). The
first version of that argument applied the real-space Nye tensor to the reciprocal deformation and passed its own
tests, because the tests assumed what they proved. A derivation is only as good as its proof from definitions.

### The theory pages are the specification

**Hard rule: all code follows the maths in `docs/source/theory/`.** Those pages are the single source of truth for
Anri's maths and physics models: the frames and conventions, the forward model, the detector, the threshold, the
moments of recorded light, what the data determine, the indexer and the refiner. This file holds no formulas: look
them up there. Where code and the pages disagree, the code is wrong, or the page is changed first, with its proof.

- Every numbered equation has a status line: **Proof:** (a sympy test in `tests/theory/`), **Definition:**,
  **Cited:** or **Measured:** (`tests/theory/test_pages.py` checks). A proof either reduces an identity to zero or
  checks that the anri function named in the **Code:** line agrees with the proved expression in float64.
- **Anri's rule:** paragraphs are requirements. New code meets them; code that breaks one is a bug, not a choice.
- New maths goes on the pages first, with its proof, before the code that uses it. A derivation that lives only in
  a sandbox README or a commit message does not exist.
- **Proofs stand alone.** A proof derives its equation from the definitions on the pages (anri's frames, the UBI,
  the physics), never by checking a formula against an assumed form of itself. A code check compares the anri
  function with the proved expression, computed independently.
- **No implicit filtering.** Priors or constraints coupling voxels, truncated spectra, smoothing and iterations stopped
  early are filters. Avoid them where possible; where one is used it is a **Filter** paragraph on the pages (what it
  removes, its bias), it is never a default, and the unfiltered result is reported beside it.

### Tests: each computation checked once, at its level

The tests follow the verification split of scientific computing. Put each check at its level, once; before writing
one, look for it at the other levels.

1. **The maths is right** (`tests/theory/`): sympy proofs that derive each numbered equation from the definitions on
   the pages. Prove identities symbolically (reduce to zero, exact ranks, exact integrals); numbers only where no
   identity can be stated, and then evaluated exactly (30 digits, rationals), never sampled on a grid or fitted.
2. **The code matches the maths** (the `*_code` checks in `tests/theory/`): the function on a page's **Code:** line
   against the proved expression, computed independently, at a few points, in float64 (float32 where the function
   is). The tolerance is derived from rounding, in the test: ulps times the condition of that value, from its own
   terms (`tests/theory/common.py::tol`, `agree`). Exact results (integers, bins, sums of small rationals) are
   checked exactly. A fixed number (`rtol=1e-12`) is not a tolerance, and widening one until the test passes hides
   a bug: find the term that rounds.
3. **The code works as software** (`tests/unit/`): compiling and recompiles, shapes and dtypes (float32 stays
   float32 under x64), batching and sharding agreeing with one call, two code paths or options agreeing, stages,
   provenance and files, error handling, and regressions a proof cannot see. Not maths: a unit test that checks a
   formula, a round trip or a limit numerically is level 2 in disguise and belongs in `tests/theory`.
4. **The methods work** (validation): a fit recovers the truth from a phantom or a simulation (the stage and
   end-to-end tests in `tests/unit`). Not a substitute for any of the above.

Beside the levels, **`tests/reference/`** checks that Anri agrees with older software and published sources on the
basics: ImageD11, Dans_Diffraction, FABLE's worked example, NIST XCOM, Becker and Coppens' tables. Their tolerances are
the sources' own accuracy (digits given, a fit's stated error). They are evidence of conventions, not proofs.

- **Every Code-line function has a level-2 check**, named on the page's **Proof:** line. A function that is a fit,
  an estimator or a sampled statistic has none; say so on the page and test it at levels 3 and 4.
- **New maths, new check**: a page equation gets its proof and, if code computes it, its `_code` check in the same
  change. An approximation the code makes (a switch to a simpler form, a quadrature) goes on the page with its
  bound, proved or **Measured:**.
- **A failing check is a finding**, not a tolerance to raise: report it, and fix the code or the page.
- **Run tests one process per file** (`pytest tests/theory/test_x.py`). One process over the whole suite compiles
  over a thousand programs and can exceed Linux's limit on memory mappings; that is known, not to be "fixed" in
  `conftest.py`.

## Reason through code before running it

The maintainer often runs code on a GPU machine you cannot reach. A broken or slow run costs their time, so **reason
through the code first**: read every line on the hot path and predict what it costs. Don't write, run and patch in a
loop. When you hand code over, say what you checked and what you could not.

JAX is slow in two ways, and both leave the GPU idle:

- **Recompiling.** Every new array shape, or new static argument, compiles again (single-threaded, seconds to minutes
  for a big function). On a path that runs many times, every shape must be fixed: pad to fixed sizes or buckets,
  never slice to a data-dependent length (`x[:n]`, boolean masks, `nonzero`) outside `jit`, and never slice with a
  Python integer outside `jit` in a loop (each value is a new static slice); pass the index into the jitted function.
  Lengths that change between calls (e.g. after re-linearising) must be bucketed.
- **Waiting on the host.** Many small calls from a Python loop, or a transfer back to the host (`float()`,
  `np.asarray`, `.item()`) in the loop, serialise the GPU. Do each pass as a few large jitted calls, and bring back
  one number, or one compact array per large block.

Before handing code over: count, from the code, the compiles and host syncs per pass and per run, and check them on
a small case (`JAX_LOG_COMPILES=1` lists every compile). Check the property the maintainer asked for with the code's
own output (e.g. the grid size printed by `--check`).

## Scale

Anri must scale from a laptop to a cluster.

- **Largest experimental datasets so far:** 3k × 3k voxels and 5 billion peaks. Design for this.
- **GPU:** sometimes available, not always. Code must run on CPU-only machines.
- **Memory:** we don't always have lots of RAM. Avoid holding everything in memory at once. Prefer chunking and batching, and streaming where needed.
- **Laptop target:** ImageD11 can analyse a small(ish) S3DXRD dataset (400 × 400 px) on a laptop with < 64 GB RAM. Anri should match that.
- **Big problems:** we have a SLURM cluster with multiple GPUs. JAX multi-device and multi-host (`jax.distributed`, sharding) is the preferred route there.

### Multi-host friendly, one code path

Write sharded code so that one process is just the case N = 1 of N processes: the same code runs on a laptop and across nodes, with no second path. Multi-host support itself is not built yet, but new code should not make it harder:

- **Global mesh, local I/O.** Build meshes over `jax.devices()` (all processes' devices), as `anri.utils.mesh()` does. Read and write only what this process holds.
- **Load in blocks, not whole.** Build sharded inputs from the blocks each device holds (`jax.make_array_from_callback`, reading from HDF5), rather than loading everything on the host and sharding it.
- **No host gathers of sharded arrays.** `np.asarray`, `float()` or slicing on a sharded result needs every shard on this host. Read big results through `x.addressable_shards`; reduce small ones on device first.
- **One writer.** Process 0 writes the stage file, its provenance and the log (`jax.process_index() == 0`, always true on one process).
- **Launching stays outside anri.** No scheduler code in the library: a stage is a command, started by `srun`, `mpirun` or a workflow system, and `jax.distributed.initialize()` reads the cluster from the environment.

## Shared machines: be a good neighbour

Development happens on shared machines (e.g. an ESRF node with one L40S GPU and other users) and sometimes on a laptop.
**Running out of memory can force a full machine restart.**

- **Estimate first.** Before running anything, estimate peak host-RAM and GPU-memory footprint from the array shapes and dtypes. Start with a small problem, measure, then scale up.
- **Check usage.** Look at what others are using (`free -g`, `nvidia-smi`) before a big run.
- **Don't let JAX take the whole GPU.** Call `anri.utils.setup()` at the top of scripts. It sets `XLA_PYTHON_CLIENT_PREALLOCATE=false` so JAX doesn't grab 75% of the GPU at start-up. Set `XLA_PYTHON_CLIENT_MEM_FRACTION` too if needed.
- **Don't hog the CPU.** Don't use every core: pin CPU runs with `taskset` (e.g. `taskset -c 0-15`).
- **Clean up.** Don't leave long-running or idle processes holding memory.

## Running jobs: small, timed, visible

The maintainer is often watching. A machine that sits idle while they wait is a failure.

- **Test small first.** Use a cut-down case (one dty row, a few hundred voxels) that compiles and runs in seconds, so you understand the answer quickly. Go to full size only once the small case is understood.
- **Estimate the run time before you start**, and say what it is. Count XLA compile time: it is single-threaded and often longer than the run.
- **Always set a timeout** a little above your estimate (e.g. `timeout 120 python ...`), so a hung or still-compiling job dies instead of blocking for 30 minutes.
- **Log, don't tail.** Write timestamped progress to a log file. Don't pipe output through `tail` or `grep` that buffers it until the end. Watch the log and report each step as it starts and finishes.
- **Watch the machine.** If CPU or GPU use is near zero, or one core is busy, find out why (usually compiling) and fix it. Don't just wait.

## Keep it simple (no "Claudish" code)

No bloated frameworks, layers of abstraction or complicated APIs that the maintainer can't follow.
Earlier AI-written attempts were removed for exactly this reason: they were hard to understand, and slow.

- Prefer small, plain functions in the style of the existing `anri/` modules.
- Keep code functional: pure functions on arrays, no OOP. The classes in `anri.crystal` are an existing exception and may be refactored to match.
- Build incrementally and explain design choices.
- Check in before adding new abstractions or API surface.
- Going slower with better understanding beats a fast, opaque result.

## One way to do each thing

Each computation exists once. Before writing one, look for it in the lower layers and extend that instead of copying
it. The layers, each importing only from those above it:

1. `anri.utils`: JAX setup and devices.
2. `anri.maths`: pure maths. `rotation` holds all rotation algebra; `utils` holds small numerical helpers.
3. `anri.geom`: frames (goniometer, detector, beam, scan grids).
4. `anri.diffract`: scattering (Ewald, 2θ/η, Lorentz and polarisation).
5. `anri.crystal`: lattices, symmetry, structure factors, and orientations *with* crystal symmetry.
6. Methods: `anri.fwd`, `anri.index`.

Modules are the public API, used by their full path (`anri.geom.gonio.sample_to_lab`). A package's `__init__`
imports its modules and lists them in `__all__`, and re-exports nothing else. Names private to a module start with an
underscore.

`anri.io` and `anri.phantom` sit at the edges. When unifying copies, prove the outputs unchanged with a before/after
comparison, and explain every difference that remains.

## Methods: stages, diagnostics, plots

A method is driven three ways: from the command line when the numbers are known, from Jupyter to choose them by
looking at the data, and from workflow systems such as Ewoks and its Orange canvas. Ewoks is not built yet, but keep it
possible. All three share three layers inside anri; a front-end only adds its own controls.

- **Stages**: steps worth re-running on their own with other options. Each is a plain function: input file paths and
  keyword options in, one HDF5 file written, its path returned. Inputs and outputs are JSON-serialisable (paths,
  numbers, strings), and big arrays stay on disk. The command line has one subcommand per stage, plus `run` and `show`.
- **Split stages at decision points**: a parameter chosen by looking at a stage's output belongs to a later stage. For
  example, y0 is read off the histogram's sinogram, so it is an option of the fit, not of the histogram.
- **Diagnostics**: pure functions that return the numbers behind each decision (curves, histograms, maps), from stage
  files or arrays. No plotting and no widgets.
- **Plots**: optional matplotlib functions `plot_x(fig, diag) -> update(**params)`. Each draws once and returns a
  closure that redraws for new parameter values. Jupyter binds ipywidgets to `update`; an Orange widget would bind Qt
  controls to the same function. No plotting classes.
- **Progress**: library code never prints. It reports through a `log` callable and, in iterative steps, a
  `callback(iteration, state, ...)`.
- **Notebooks**: they call the same stages, diagnostics and plots, and write the same files as the command line. They
  never copy library maths or command-line glue.
- **Agents**: the skill in `anri/skill/anri` (the open Agent Skills format) tells agents that *run* anri the order of
  work, which diagnostic chooses each option, and what to check before believing a result. It covers `anri.index`,
  `anri.calib`, `anri.simulate`/`anri.fwd` and `anri.phantom`. When you change a stage's options, a diagnostic or a
  plot, update the skill too: `tests/unit/test_skill.py` checks that every command, option, function and link it
  names exists. This file (AGENTS.md) is for agents changing anri's code; the skill is for agents using it.

### Provenance

The worst outcome is a good result on disk that nobody knows how to make again.

- Every stage file has a `provenance` group. Its attributes hold the stage, a unique id, the source file and that
  file's id (checked when read, so a remade upstream file is refused), the anri version, git commit and dirty flag, the
  date, the working directory and the command. Three subgroups hold attributes too: `options` (as given; None
  omitted), `resolved` (worked out from the data) and `results` (a summary). The dataset `provenance/log` holds every
  message the stage logged, timed from its start: a stage wraps the `log` it is given with
  `anri.io.provenance.recorder` and stores the list with `write_log` before it returns, so the file holds the same
  log whatever ran it (command line, notebook, workflow system). Log per iteration where the numbers are on the host
  already; never add a host sync to log.
- Use plain HDF5 attributes. Not NeXus: community NeXus definitions for these processes are being worked out, so
  don't pre-empt them. Not TOML sidecars either: one copy of the provenance, in the file it describes. `show` prints
  the chain for humans (`--log` adds each stage's log).
- Variants (the same stage with other options) are separate files (`--out`), each pointing back to its source. Never
  overwrite a source in place.

## Installing software

**Never install anything without asking the maintainer first:** no `pip`, `conda`/`mamba`, `npm` or downloaded binaries, not even into a temporary folder.
Packages are how malware gets in. Use what is already installed, or ask.

## Git

- **Never push without asking the maintainer first.** Committing locally is fine.
- Keep commits small and focused, one topic each.
- Don't commit notebook metadata churn (kernel name, Python version, widget state) or files written by running the docs notebooks.

## CI and compatibility

CI (`.github/workflows/main.yml`) tests Python 3.9 and 3.14 on Ubuntu for pushes and PRs. Release tags (`v*.*.*`) also test Linux, Windows and macOS (Intel and ARM). It runs `ruff check .` and `ty check .` with the **latest** ruff and ty, and has no GPU. Each job times out after 65 minutes, its test step after 60; the JAX compile cache is saved even when the tests fail or run out of time. The docs deploy from `main` only when every check passes.

- **Python 3.9+.** No `match`, `zip(..., strict=True)`, parenthesised context managers, or `X | Y` types evaluated at runtime (fine in annotations with `from __future__ import annotations`).
- **Old JAX and NumPy.** Python 3.9 gets JAX 0.4.30 and NumPy 1.26. So:
  - no `np.trapezoid` (NumPy 2+);
  - `jax.shard_map` needs a fallback to `jax.experimental.shard_map`;
  - check that any newer JAX API exists in 0.4.30 before using it.
- **Cross-platform.** Avoid Linux-only calls (e.g. `os.sched_getaffinity`). Use `os.path`/`tempfile` for paths, not hard-coded `/tmp`.
- **Lint the whole repo.** Run `ruff check .` from the repo root, not just `anri tests`: root files like `conftest.py` are checked too. Local ruff/ty may lag the versions CI installs.
- **Don't start JAX at import time.** No module-level `jnp` arrays or computations; use Python or NumPy constants. Starting the backend on import stops `anri.utils.setup()` from working.
- **Keep tests small.** They run on CPU-only runners, so keep each test to seconds and modest memory. Don't pad small problems up to production batch sizes.
- **PRs that touch `anri/**` must update `CHANGELOG.md`** (`pr_checks.yml`).
- **Testing on Python 3.9 locally:** build a throwaway env the way CI does: a conda-forge `python=3.9` env, then `unidep install -p <env> ".[dev]"`.

## Development

- Lint and format with `ruff`, type-check with `ty`, test with `pytest`, one file per process (`tests/theory`,
  `tests/unit`, `tests/reference`: see "Tests" above). All code outside `anri/sandbox` must pass.
- Cite papers in the style of `CONTRIBUTING.md` ("Citing papers"). Never cite a paper, page or DOI you have not checked: ask
  the maintainer for the PDF.
- Hooks in `.githooks/` catch CI failures early: pre-commit runs `ruff check .`; pre-push builds the docs with `sphinx-build -W` (notebooks not executed, ~30 s). Enable them once per clone with `git config core.hooksPath .githooks`.
- **Docstrings are reStructuredText: never write a bare `|x|`.** reStructuredText reads `|...|` as a substitution
  reference, and the docs build (`sphinx-build -W`) fails on it, but only in the deploy job on `main`, after
  the merge: PR CI does not build the docs. Write absolute values and norms as literals (``` ``|F|^2`` ```,
  ``` ``-|u|`` ```) or in words ("the absolute value of x", `abs(x)`); in the theory pages, inside `:math:`. This has
  broken the deploy more than once. If sphinx-build is not installed (so the pre-push hook cannot run), at least
  parse the docstrings you changed with docutils and look for "substitution" in its messages.
- If `ty` can't find the environment (e.g. `VIRTUAL_ENV` points at a conda env), run `env -u VIRTUAL_ENV ty check --python <env>/bin/python`.
- Shared test data lives in `tests/data/`. Docs notebooks load it by relative path, e.g. `../../../tests/data/cif/Si.cif`.
- `anri/sandbox` is unstable and gitignored.

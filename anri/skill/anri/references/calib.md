# Calibrating the geometry

`python -m anri.calib` calibrates the detector and beam geometry in two steps, as ImageD11's notebooks do: powder
rings from the motors' first guess, close enough to index; then the indexed scan, which separates the wavelength from
the distance and models each peak's parallax. Option defaults are in `python -m anri.calib <stage> -h`. The manual's
guide "How to calibrate the geometry" runs the whole chain with a plot for each choice.

```
python -m anri.io import <pars.json> --length-unit um --detector eiger --instrument ESRF_ID11_NSCOPE --omega rot \
    --dty dty --dataset <..._dataset.h5> --out start.toml                   # once: ImageD11's start, if that is all there is
python -m anri.calib rings <..._dataset.h5 | image> --parfile start.toml    # -> <sample>_<dataset>_rings.h5
python -m anri.calib params <..._rings.h5> rings.toml                       # the fitted pose and its tiers' files
python -m anri.index histogram <analysisroot> <sample> <dataset> --parfile rings.toml \
    --instrument ESRF_ID11_NSCOPE --omega rot --dty dty
python -m anri.index search <..._histogram.h5>
python -m anri.index filter <..._search.h5>
python -m anri.index fit <..._filter.h5> --refine-to 0 --levels 0          # the grid's orientations
python -m anri.calib fit <..._fit.h5>                                      # -> <...>_calib.h5
python -m anri.calib params <..._calib.h5> calib.toml                     # the calibrated parameter file
python -m anri.calib pars <..._calib.h5> <folder>                          # ImageD11's files, for ImageD11 only
python -m anri.calib show <any stage file> --log
python -m anri.calib show calib.toml                                       # the fits behind a parameter file
```

A single rotation (a calibrant crystal in a focused beam, or a box beam's grains; the scope of ImageD11's TDXRD
calibration notebook) is calibrated without the indexer's chain, from the rings' parameter file:

```
python -m anri.calib rotation <..._dataset.h5> --parfile rings.toml [--exclude saturated.npy] [--no-heights]
python -m anri.calib params <..._rotation.h5> calib.toml
```

It indexes the strongest peaks of each ring with ImageD11 (`--frac`, `--ds-max`, `--ds-tol`, `--gen-rings`,
`--score-rings`, `--index-tols`, `--index-fracs`, `--cosine-tol`, `--max-grains`, as the notebook's cells), then fits
each grain's rotation and centre with the geometry. `--heights` (the default) frees the grains' heights with their
mean at the beam's (a box beam); `--no-heights` holds them at 0, for one crystal in a beam narrower than it (a Si
cube in a focused beam). `--exclude` leaves out ImageD11 2D peaks given by index, e.g. those with a saturated pixel.
Adding `offsets` to `--free` offers every stage offset of the instrument: the fit frees those the data determine
(`cal-offsets-select`; a single rotation determines only the wedge, the axis tilted toward the beam) and holds the
rest, each logged with what it trades with (chi with the detector's tilt_x, omega's offset with the grains, dty with
the beam centre). Suspect a wedge when the omega residuals go as cot(eta), worst for spots near the rotation axis.
Its checks are the scan fit's (the log, the residuals, the strain left, below).

Then, per experiment (the beam's spreads change with it), on an undeformed crystal's single rotation calibrated
first: `python -m anri.calib detector <..._rotation.h5> --parfile block.toml --size 100` (-> `<...>_detector.h5`;
`block.toml` must hold that rotation's fitted pose and wavelength, i.e. be based on its `params` output, on the
rotation's goniometer: refused otherwise) fits the beam's bandwidth and convergence, the detector's point spread (a core, a wing and its fraction) and the
crystal's path length along the beam at each omega (any shape) to every isolated spot in windows of the raw frames. It is given the sensor (the
detector's `sensor`: absorption length and thickness, needed: the fit cannot tell it from the crystal's length) and
the counter's linear range (the detector's `max_rate`, or `--max-rate`), and takes the crystal's orientation spread as
zero. It fits all spots, then again those whose predicted instantaneous peak rate is below `max_rate`: the second is
the result. A spot whose first-fit model leaves its window dark has no prediction and is left out (the log and
`n_no_rate` count them, each logged with its intensity and brightest data pixel): many such spots mean the start's
path length or geometry misses those windows. If the free path length runs far from the crystal's size (and the
half deviance is worse than with it held), refit with `--hold length`. In a 16- or 4-bunch fill mode (or one the
master file does not record) the stage refuses the detector's `max_rate`: ask the human for the counter's linear
range in that mode and give it as `--max-rate`. `python -m anri.calib params <..._detector.h5> <out.toml>` writes the bandwidth to the beam, the
convergence to the lens's `[optics.<name>]` and the point spread to the detector's `psf`, each into its tier's file.
`--hold psf,bandwidth` (any of `psf`, `bandwidth`, `convergence`, `shape` in a box beam: the crystal's covariance a cube's, and `length` otherwise: the crystal's path length held at `--size`) holds those at the parameter file's values and fits
the rest: the way to share them between two lenses at one energy (below).

An integrating detector with a taper (ID11's Frelon) differs from the Eiger route in its data, not its stages: its
frames are ADU, with a per-pixel offset (an offset map, or the scan's dark, subtracted when segmenting: ask the human
which); its distortion files may be corner maps one larger each way than the detector (read as each pixel's
corners' mean); an interlaced fly scan's frames are read over their own omega ranges, from the scan's
`<motor>_trig` and `_delta` counters; and a box beam's single rotation fits the grains' heights (`--heights`). Run
the rotation twice (the second from the first's parameter file: its indexing at the better geometry), and the
detector stage with `--likelihood quasi`. In a box beam, give the block's `[beam] profile = "box"` and `size` (the
slits that cut it: on TDXRD slit 7's gaps `s7hg`, `s7vg` in the scan's positioners, slit 8 a little wider; ask the
human which defined it): the crystal is then wholly lit, one source with a covariance in place of the path length
(`det-box-cov`), the convergence held. Only its four numbers that turn with omega are fitted: its vertical variance
trades exactly with the slow core (`core_slow`) and its horizontal mean with the core (`det-box-determines`), so both
are held at a cube's of edge `--size`, and the cores are only as good as the size. Ask the human for the crystal's
measured size (height and width), and report the cores as conditional on them.
To calibrate a point spread, prefer a focused beam smaller than the crystal. Check the log's line on how far the
crystal reaches against the beam's flat top: a crystal cut by the slits is outside the model. Without `profile = "box"`, a box beam's spots are wider across the
beam than a chord can make them, and the fit cannot converge.

## Parameter files by tier

Every quantity has one tier (theory page "Parameters", "Files and tiers"; `anri.io.params.tier`): the station, the
detector, the detector at an energy (thresholds, the sensor's absorption length, `psf`), the beam at an energy
(wavelength, bandwidth), the optics at an energy, one per lens (`[optics.<name>]`: its convergence), the setup (the
detector's pose, per beam path) and the block (`[gonio.offsets]`, the beam's `fwhm`). A block's file names one file of
each as its `base`, and exactly one optics table: the lens that was in (ask the human; never infer it from motors).
`python -m anri.calib params` writes each fitted group into a new variant of its tier's file, next to the one it
replaces and based on it, and `<out.toml>` on the calibration's parameter file and the variants, to use at once.
Point the blocks at the variants by hand. Each group records its partners (the same fit's groups in other tiers) and
what it held, with the fit each came from: a chain whose groups were not fitted together, or with a value held from
a fit it no longer has, is refused, naming both. Accept a mismatch only after asking the human, with `accept =
["<quantity>"]` in the block (logged and recorded). A stage that fits the pose (`rings`, `rotation`, `fit`), and the
wavelength when free, does not check those against the chain (theory page "Parameters", "A stage checks what it
holds"): a second lens's start, the motors' pose with the first lens's fitted wavelength, loads for them without
`accept`, and is refused as a block. The `detector` fit holds its rotation's wavelength, not its pose, so another
setup at that energy holds its bandwidth and point spread with its own pose. Keep each tier in its own file (the
beam's wavelength apart from the pose): a variant is based on the whole file its group came from, so a start holding
several tiers brings them all into every chain that names the variant (another station's goniometer, a nominal
pose). `python -m anri.calib show <file.toml>` prints the fits behind a chain and what each held. A rotation's or scan fit's pose holds the `dty` offset (-y0) it was fitted at, and
`<out.toml>` gets that offset when the calibration's parameter file had none. It is the pose's reference, not a
check: a block with another y0 (the lenses moved the beam; the goniometer and detector did not) loads with the pose
moved with the beam, every pixel by the change of the offsets below the scanned rotation along their axes (theory
page "Parameters", `par-beam-move`), logged as "the beam moved by". Ask the human if the goniometer or the detector
moved instead: then the pose needs a new calibration. An index fit whose y0 was measured (`--y0 measure`, or no
offset on `dty` in its parameter file) is written the same way (`python -m anri.calib params <..._fit.h5>
<out.toml>`): minus that y0 as the block's `dty` offset, `source = "measured"`, its error as `su`. Each group
`params` writes names its `quantities`, so the day's wedge can be copied into a block beside the block's own `dty`
and `rot` (or kept in a file of its own, named in the block's `base`). Files from before the tiers are refused with a message: a `convergence` in `[beam]` (it is
the optics'), a `sensor` as one quantity (write `[detector.<name>.sensor]` with `thickness` and `absorption`), and
groups whose `held` is a list (run `params` again).

Two lenses at one energy (one Si cube rotated behind each), in order:

1. Before the data: the station, the detector, the detector at the energy (threshold, sensor), the beam (nominal
   wavelength) and both optics files.
2. The better lens's rotation (`rotation`, then `params`): the wavelength to the beam, the pose to its setup.
3. The other's, from its motors' pose and the beam's variant of step 2, with the wavelength held (`--free
   distance,y_center,z_center,tilt_y,tilt_z`): its pose to its setup.
4. The better counted rotation's `detector` fit, then `params`: bandwidth, its convergence and the point spread.
5. The other's `detector` fit with `--hold psf,bandwidth`, then `params`: its convergence only.
6. Each block: its bases (station, detector, detector at the energy, beam, one optics, one setup) and its y0.

## Before you run it

1. **Ask the human** whether the sample is a calibrant (a certified lattice: index it with a CIF of that lattice,
   `anri.io.phases.write_cif`; the reference is always the phase's CIF; never the test data's `Si.cif`, whose
   5.4437 angstrom is not a certified lattice, to fit a wavelength) and what the
   energy was. A calibrant frees the wavelength (the `--free` default); any other sample frees `lattice`, its scale,
   instead: the two cannot both be free. Ask also for the detector's distortion files and mask, if the DataSet does
   not name them.
2. **Know the scope.** The scan fit is for calibrants and little-deformed samples. Where a voxel holds orientations
   closer together than the geometry's error (cells, subgrains), matching absorbs part of that error and the rounds
   converge slowly; the stage warns. A deformed sample's geometry is refined with its strains, not here.
3. **Wedge, chi and y0 stay fixed.** They are the histogram stage's goniometer: its instrument with ImageD11's
   wedge and chi as offsets, recorded in the file and written back as a wedge (chi 0, in the detector's tilt_x).
   y0 is the indexing fit's; choose it there ([index](index.md)).
4. **Index with the grid's orientations.** Fit with `--refine-to 0 --levels 0`. The calibration refuses refined
   orientations (the fit's defaults): a fraction of a degree apart, they let each round's matching absorb part of
   the geometry's error.

## Choices

| Stage | Option | Look at | Function (`anri.calib.diagnostics`; plot in `anri.calib.plots`) |
|---|---|---|---|
| rings | `--max-shift`, `--no-search` | the centre search: one bright spot that the finer grids close in on; a centre further than `--max-shift` from the start is not searched | `read_rings`; `plot_centre_search` |
| rings | `--span` | the distance search's score: one clear peak. Two of similar height mean the rings could be matched one ring off: narrow `--span` around the right one | `read_rings`; `plot_distance_search` |
| rings | `--tols`, `--free` | each (ring, η sector)'s offset from its ring before and after: every ring flat at zero after the fit. A sine in η, the same for every ring, is the centre; one growing with 2θ, a tilt; a constant growing with 2θ, the distance. Keep `--tols` a few pixels wide (one Eiger pixel at 150 mm is 0.03°); rings closer than twice the widest to a neighbour are left out. tilt_x moves no ring, and the wavelength cannot be told from the distance by rings: leave both for `fit` | `read_rings`; `plot_ring_offsets` |
| rings | `--scans`, `--threshold` | a scan's spots fill its rings well enough summed over every frame; fewer scans for speed | |
| rings | `--merge` | reflections closer in d* than this are one ring; rings the data cannot separate are merged, not split | |
| rings, fit, rotation | the result | the log's line on the correlation matrix's smallest eigenvalue (the `cov` dataset's attrs `eigen`, `eigen_names`, `eigen_vector`, `determined`, `weak`): below 1e-6 the combination it names is not determined (one ring: a centre and a tilt, `cal-rings-determine`; hold one or add rings); below 1e-3 it is weak, correlated beyond 0.999 (at high energy the rings' centre and tilts, `cal-rings-determine`; a single rotation's distance and wavelength, `cal-rot-determines`): the errors stand, but say which parameters move together | |
| detector | `--size`, `--knots` | the crystal: ask the human its rough size along the beam (e.g. 100 for a 100 um Si cube), only the start of its path length; any shape. The path length is fitted at `--knots` omegas over the scan (25: 15 degrees on a full turn; 1: one length at every omega, a crystal of circular section about the axis or any crystal's mean chord, the robust choice when the knots scatter beyond what the crystal allows); check its standard errors (the fit group's length_se attribute): a knot with few spots near it is poorly determined | the log |
| detector | `--max-rate` | the counter's linear range, counts / s per pixel: the detector's `max_rate` (9.6e6 for an EIGER2 CdTe 75 um pixel, its maker's maximum count rate, for a quasi-continuous fill mode; in another, or one not recorded, the stage needs it given: ask the human). Spots above it lose counts and widen; the plot's histogram of predicted rates shows how many are left | `detector_profile`; `plot_detector_profile` |
| detector | `--hold` | what was fitted on another rotation at the same energy and is shared: `psf,bandwidth` for a second lens (step 5 above); the held values are the parameter file's, so check `show` on it first. Never hold the convergence of another lens. `length` holds the path length at `--size`: when the free one runs far from the crystal's size with a worse half deviance | `python -m anri.calib show <file.toml>`; the log's half deviance and length |
| detector | `--one-convergence` | one convergence for both directions (ky = kz). Use it when the fit's ky slides towards zero while the core grows, or ky and the core move by many standard errors between rate cuts (few slow spots left), and only if the human confirms a round lens (2D CRL) filled alike in both directions by an unfocused beam: ask, a slit before the lens, a transfocator focusing upstream or 1D lenses break it | the log: ky, core across cuts |
| detector | `--likelihood quasi`, `--variance A B`, `--max-value` | an integrating detector (phosphor, taper and CCD: a Frelon) records ADU, not counts: ask which kind it is. `--variance` is the detector's photon transfer, V = A mu + B (A ADU, B ADU^2: the read noise's variance, less A times any dark level left in the frames; ask whether they are dark-subtracted), measured from data and held, never refitted to the fit's residuals (that takes up the model's misfit): A from flat fields at several levels (the detector's own, by its serial number), B from the background between spots in the rotation's frames (`det-adu-flat`). The point spread needs a start in the parameter file (`[detector.<name>.psf]` core, wing, fraction; ask the human, e.g. a core of ~1 pixel for a phosphor), or the stage refuses: the photon counter's 0.15 pixel stalls. A sensor above a K edge of its elements (a P43 phosphor above Gd's 50.2 keV; CdTe above Cd's 26.7 keV) has a K-fluorescence halo: ask the beamline for the sensor's `fluorescence_*` lines (energy, yield, absorption length, edge) and give `[detector.<name>.psf]` core and `halo` (its share, ~0.3) instead of wing and fraction; the halo's shape is then computed (`det-halo`; a photon counter's lines by its `threshold`), and the log gives the mixture's error. A phosphor's light also spreads by depth: `blur` in the same table starts its sd at the incident face (`det-blur`), fitted. A fibre-optic taper (a Frelon's) spreads more light the further from its axis (`det-taper`): if the detector table gives `[detector.<name>.taper]` (measured on a grid image, not fitted), the stage holds it, logs the fitted spots' shares, and the point spread it fits is the screen's. A CCD's core can be wider along one pixel axis: `core_slow` in `[detector.<name>.psf]` starts its sd along the slow axis (`det-psf-slow`), fitted; suspect it when the spots' slow-axis variance exceeds the fast's by the same amount at every eta and brightness. A K-fluorescence halo's share fitted far above its prediction (~0.3) is a sign of an optical wing the model lacks. Suspect one when the misfit of a calibrant's spots grows with their distance from the middle of the detector; ask the beamline for a grid image. With a box beam, `--hold shape` holds the crystal's covariance at a cube's. On an interlaced scan with a shuttered detector (the Frelon), spots split 50/50 between a forward frame and the next return frame with twice a single frame's light, and spots lost where the record overlaps, mean a shutter delay: give `shutter_delay` in the detector's table (`ps-shutter`; ~10 ms on ID11's Frelon in 2025; ask). `--max-value` (or the detector's `max_value`, ADU) is the linear range per cell, below the converter's ceiling (65535 for 16 bits): ask | `detector_profile`; `plot_detector_profile` |
| detector | `--frames`, `--pixels`, `--slow-frames`, `--slow-pixels`, `--max-spots`, `--etacut`, `--edge` | `--etacut` leaves out spots with abs(sin eta) at or below it (near the rotation axis their predicted omega errs most: check the worst-fitted spots' eta, e.g. 0.12). `--edge` (degrees) leaves out spots crossing in one frame that are predicted within it of an edge of a frame's exposed range, or in a gap between ranges: on a scan whose frames leave gaps (an interlaced scan, a shutter's delay) a sharp crystal's spot crossing there records only its omega profile's far tail, which the model lacks, and its intensity runs away (a spot's fitted intensity many orders above the others', the shared parameters stuck at their start, `stop` damping). Check the spots' fitted intensities; the log gives how many it leaves out (e.g. 0.01 for 0.2° frames). The windows: wide enough for the wing (about 4 wing sd either side) and, for slow spots near the rotation axis, their whole crossing; a few hundred spots. Check the radial profile: data above the model a pixel or two out is a wing the model lacks | `detector_profile`; `plot_detector_profile` |
| detector | the result | before believing it: the fit converged (`fit` attrs: `converged` is the shared parameters' Newton `decrement` below 1e-3, whatever `stop` ended it; if not, the log names the parameters with the largest step left, in standard errors: a step of many standard errors left means the model misfits, ask the human before believing it), the correlations (`fit/correlation`) are not near one and the correlation matrix's smallest eigenvalue (`fit` attrs `eigen`, its parameters `eigen_names` and `eigen_vector`; `determined`) is at least 1e-6 (below it the log names the combination the data do not determine: its parameters, their errors and the convergence mean nothing; hold one, or ask the human; below 1e-3, `weak`, the combination is correlated beyond 0.999: its errors stand, but a systematic error in one parameter moves the others), the robust standard errors (`_se_robust`) not far above the model-based ones (well above: noise or a misfit the model lacks; for an integrating detector they are the result's), and `fit_all` and `fit` agree where the rate does not matter (the bandwidth); a bandwidth far from the experiment's expected (at ID11 ~1.25e-3 FWHM at 72 keV, ~0.9e-3 at 54 keV) is worth asking the human about (the monochromator's second crystal may be detuned) | `detector_profile` |
| fit | `--min-occ` | the histogram of the fit file's occupancies over the largest: the occupied orientations stand apart from a floor of near-zero candidates. Put the cut in the gap; each voxel should keep nearly all its occupancy | `read_occupancy`, `occupancy_kept`; `plot_min_occ` |
| fit | `--tols` | each peak's distance of (h, k, l) from integers at the starting geometry: real matches pile up near 0 above a floor of chance matches. The first tolerance takes in the whole pile and little of the floor. No pile: the geometry is too far off, the lattice is wrong, or the peaks are not this scan's | `match_distances` on `anri.calib.stages.load_inputs`; `plot_match` |
| fit | `--extra-rounds` | the log's line per round of how far each parameter moved, in its error bars. A `WARNING` that the last round still moved one by more than 1 sigma: the errors quoted are too small | |
| fit | `--row-step` | on a CPU, every Nth dty row (e.g. 10): matching costs in proportion to the peaks | |
| fit | `--min-peaks`, `--clip`, `--n-iter` | the strain left and the residuals (below) | `read_calib`, `residual_trends`, `strain_left` |

## Before you believe a calibration

5. **Read its log** (`python -m anri.calib show <file> --log`). From round to round the matched peaks should grow or
   stay, and the standard deviations in sc, fc and ω fall to the peaks' own precision. `last_round_moved_sigma` in
   the results must be below 1.
6. **Residuals** (`anri.calib.diagnostics.residual_trends` on `anri.calib.diagnostics.read_calib`; `plot_residuals`,
   `plot_residual_hists`). Each matched peak's observed minus predicted (sc, fc, ω), in standard deviations, against
   ω, the azimuth about the fitted beam centre and dty: with the right geometry the medians are flat at zero.
   - a sinusoid against azimuth: the centre or the tilts; with them free, a higher-order pattern is detector
     distortion (check the distortion files);
   - a trend against ω: something fixed here that turns with the sample (wedge, chi, a wobble of the axis);
   - a trend against dty: y0, or large grains the map places wrongly;
   - heavy tails: wrong matches or overlapping peaks (a lower `--clip`, tighter `--tols`).

   The distances from integers again at the calibrated geometry (`anri.calib.diagnostics.match_distances` with the
   calibration's "ubi" and "pars") should pile up much tighter than at the start.
7. **Strain left** (`anri.calib.diagnostics.strain_left`; `plot_strain_left`; `strain_left_hydrostatic`,
   `strain_left_deviatoric_max` in the results): each orientation with at least `--min-peaks` peaks, its lattice
   freed with the geometry fixed. On a strain-free calibrant a right geometry leaves only noise: a deviatoric strain
   shared by every orientation points to the tilts or the centre, a hydrostatic one to the wavelength or distance
   against the reference lattice (absorbed by the scale when `lattice` is free). `chi2 x` in the log near 1 means the
   geometry explains the peaks as well as free lattices do. On an undeformed Si cube the calibration left 0.2e-5
   hydrostatic and at most 2e-5 deviatoric. On a sample that is not strain-free, the strain left is the sample's plus
   the calibration's error.
8. **Check it on a phantom** when the claim matters: the guide renders one with a first guess far from its true
   geometry ([phantom](phantom.md)).

## Report

The calib file, the commands that remake it from the dataset (`anri.calib.stages.commands`), the parameter file
written from it (`python -m anri.calib params`, `anri.calib.stages.write_params`: the detector's pose, and the
wavelength if free, as fitted groups with their su, correlation, partners and held values, each in a new variant of
its tier's file; a free lattice scale as the phase's CIF at the calibrated lattice beside it, in `[phases]`), the
variant files written and which blocks should name them, the free parameters with their
errors, the residual and strain-left checks above, and any `WARNING` in the log. Index with it as `--parfile`: the
histogram links the calibration as its source. Then index again with it: the map was made with the old geometry.
`python -m anri.calib pars` writes ImageD11's `pars.json` and `.par` files for ImageD11's own tools; anri's stages do
not read them.

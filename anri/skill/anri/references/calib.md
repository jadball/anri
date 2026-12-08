# Calibrating the geometry

`python -m anri.calib` calibrates the detector and beam geometry in two steps, as ImageD11's notebooks do: powder
rings from the motors' first guess, close enough to index; then the indexed scan, which separates the wavelength from
the distance and models each peak's parallax. Option defaults are in `python -m anri.calib <stage> -h`. The manual's
guide "How to calibrate the geometry" runs the whole chain with a plot for each choice.

```
python -m anri.io import <pars.json> --length-unit um --detector eiger --instrument ESRF_ID11_NSCOPE --omega rot \
    --dty dty --dataset <..._dataset.h5> --out start.toml                   # once: ImageD11's start, if that is all there is
python -m anri.calib rings <..._dataset.h5 | image> --parfile start.toml    # -> <sample>_<dataset>_rings.h5
python -m anri.calib params <..._rings.h5> rings.toml                       # the fitted pose, on start.toml as its base
python -m anri.index histogram <analysisroot> <sample> <dataset> --parfile rings.toml \
    --instrument ESRF_ID11_NSCOPE --omega rot --dty dty
python -m anri.index search <..._histogram.h5>
python -m anri.index filter <..._search.h5>
python -m anri.index fit <..._filter.h5> --refine-to 0 --levels 0          # the grid's orientations
python -m anri.calib fit <..._fit.h5>                                      # -> <...>_calib.h5
python -m anri.calib params <..._calib.h5> calib.toml                     # the calibrated parameter file
python -m anri.calib pars <..._calib.h5> <folder>                          # ImageD11's files, for ImageD11 only
python -m anri.calib show <any stage file> --log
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
Its checks are the scan fit's (the log, the residuals, the strain left, below).

Separately, once per detector and energy: `python -m anri.calib detector <..._dataset.h5> --parfile block.toml`
(-> `<sample>_<dataset>_detector.h5`) fits the detector's point spread, a core and a wing, to isolated spots in the raw
frames, around the beam's bandwidth and convergence and the sensor (`[beam]` and the detector's `sensor` in the
parameter file, or `--bandwidth`, `--convergence`, `--sensor LENGTH THICKNESS`: never assumed). `python -m anri.calib
params <..._detector.h5> <psf.toml>` writes the result as the detector's `psf`, a group on the parameter file, which
the renderer reads. It needs the geometry only roughly (each spot's radial direction and 2theta).

## Before you run it

1. **Ask the human** whether the sample is a calibrant (a certified lattice: index it with a CIF of that lattice,
   `anri.io.phases.write_cif`; the reference is always the phase's CIF) and what the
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
| detector | `--sensor`, `--bandwidth` | the instrument: ask the human for the energy, the detector (sensor material and thickness) and the monochromator. CdTe 750 um: absorption length 111 um at 43.6 keV, 328 um at 65.3, 431 um at 72.2. The bandwidth (no default) depends on the monochromator's crystal section and the energy: at ID11 ~1.25e-3 FWHM at 72 keV, 0.7-0.9e-3 at 54 keV, from the omega moments of Si rotations (`det-split`); ask the human for the experiment's value. A high-2theta half whose core collapses to 0 means a known term is too wide | |
| detector | `--convergence` | the focusing optics: ask the human (Al CRLs ~8e-5 rad, Si nanolenses ~1.5e-4, both H and V; overfocusing upstream can change it). A tilted beam moves spots across the ring by ~0.2 px at 180 mm, radially at eta = +-90 deg for the horizontal, at 0 and 180 deg for the vertical | |
| detector | `--voxel`, `--thickness` | the source volume: its width across the beam (the dty step of a scan; the focused beam's width for one rotation) and its length along it (a crystal's path through the beam: a 100 um cube rotating, 112 um on average). A length along the beam is a radial box of about thickness x tan(2theta), lighter-tailed than a Gaussian: left out, it biases the core up and the wing down. Ask the human for the crystal's size | |
| detector | `--no-free-radial` | an undeformed crystal (e.g. a Si wafer piece): each spot only the instrument's radial width. Otherwise (the default) each spot its own radial spread, and only a tail heavier than a Gaussian is the detector's | |
| detector | `--min-counts`, `--max-spots`, `--window` | the radial profile: the wing shows as data above the one Gaussian 1-4 px out; a window of about 4 wing sd either side; a few hundred spots | `detector_profile`; `plot_detector_profile` |
| detector | `--split-tth` | the fits below and above it (the profile plot's title, and `low_*`, `high_*` in the results): a detector's response is the same in pixels on every ring. A wing that grows with 2theta is the sample's (strain spread, thermal diffuse scattering), not the detector's | `detector_profile`; `plot_detector_profile` |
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
wavelength if free, as fitted groups with their su and correlation, on the start's parameter file as its base; a free
lattice scale as the phase's CIF at the calibrated lattice beside it, in `[phases]`), the free parameters with their
errors, the residual and strain-left checks above, and any `WARNING` in the log. Index with it as `--parfile`: the
histogram links the calibration as its source. Then index again with it: the map was made with the old geometry.
`python -m anri.calib pars` writes ImageD11's `pars.json` and `.par` files for ImageD11's own tools; anri's stages do
not read them.

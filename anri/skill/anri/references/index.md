# The indexer, stage by stage

Each section names a stage's options, the numbers that choose them, and what the stage writes. Option defaults are
in `python -m anri.index <stage> -h`; this file does not repeat them. The guide "How to choose the indexing
parameters" in the manual runs the same diagnostics with plots, and explains each at length.

The diagnostics (`anri.index.diagnostics`) take arrays from a histogram file:

```python
import anri.index as ix

d = ix.stages.load_histogram("<sample>_<dataset>_histogram.h5")
# d["H"] the data as recorded [ring, eta, omega, row] (flat), d["H_lit"] the lit histogram (rows summed),
# d["n_rings"], d["scan"], d["rings"], d["geom"], d["prov"] (its provenance)
# load_histogram(path, etacut) gives the fit's data instead: the eta bins no prediction can reach zeroed
```

The plots (`anri.index.plots`) draw them: `update = plot_x(fig, diag)` draws once, and `update(**values)` redraws
for other option values. Save the figure with `fig.savefig` and look at it.

## 1. histogram: `--phases`, `--phase`, `--rings`, `--tth-tol`, `--monitor`, `--monitor-average`, `--gridstep`, `--saturation`, `--detector-mask`, `--pol-factor`, `--intensity`, `--bins`, `--fit-factor`, `--data`, `--bg-knot`, `--workers`

The one pass over the whole dataset: every pixel binned into the lit histogram and the fit's histogram. Re-run it
after changing the rings.

| Choice | Look at | Function |
|---|---|---|
| which rings, how wide | the 2θ profile and the (2θ, η) cake: rings that touch or overlap, intensity between rings (another phase), a ring that wobbles with η (the geometry is off: fix the calibration, do not widen `--tth-tol`) | `ring_profile_cake`, `ring_windows`; `plot_rings` |
| `--rings` as a list, `--ring-merge` | the table `plot_rings` returns lists every ring shown, used or not, with multiplicity, `\|F\|^2` and gap: for low symmetry pick strong rings well apart (`--rings 9,10,11`); merge rings the data cannot separate | `ring_windows(cake, [9, 10, 11])`; `plot_rings` |
| `--detector-mask` | the measured share of each ring per η bin: dips are module gaps and the mask, 0 is off the detector | `rings/coverage` in the histogram file; `plot_coverage` |
| `--monitor` | intensity per dty row: steps from one row to the next are flux changes between the rows' scans | `row_profile`; `plot_rows` |
| `--monitor-average` | does the counter follow the flux frame by frame? Correlate it, within a scan, with the detector's own diffuse scatter (raw data: `background/profile_frames` in the histogram file). If not (an electrically noisy counter, or one that drops to 0 while the detector still sees beam), use `scan`: each scan's mean, bad scans interpolated, logged scan by scan. A filter: report it | ask the human; the log's monitor lines |
| `--gridstep` | the number of voxels the fit can afford: rows summed in groups make voxels larger and the fit much cheaper | the log's `memory:` line |
| `--saturation` | the detector's saturation count; saturated bins become lower bounds in the fit | ask the human |
| `--phases`, `--phase` | each phase's CIF: its lattice, space group, structure factors and the attenuation the fit's absorption uses; `--phase` the one indexed (default: the first). A CIF in a non-standard setting is refused: transform it | ask the human for the phases and their CIFs |
| `--pol-factor` | the beam's degree of horizontal polarisation, in the predicted intensities (default the parameter file's `[beam] polarisation`; never assumed) | ask the human: near 1 for an undulator, 0 for a lab source |
| `--intensity` | the predicted intensities' factors besides \|F\|²: `lorentz_polarisation` for real data; `polarisation` or `none` only for data simulated without them (a flat profile in \|sin η\| where the Lorentz factor would make it rise towards the rotation axis) | ask the human how simulated data were made |
| `--data` | `sparse` (the segmented pixels) or `raw` (the raw frames from the DataSet's master file: exact counts, nothing cut, and the background measured from the frames). Raw needs the raw data on disk and reads every frame (minutes, `--workers` processes), then fits each frame's background on every JAX device (on CPU, `--n-cpu` devices: give it the job's cores; about a minute per million frames on 4 cores). Reading is CPU work and the fit is device work, so one job with a GPU and many cores (`--workers` near the cores) does both; the later stages fit with its background as a known offset and no censoring (`--censor` is ignored) | ask the human |
| `--bg-knot` | raw: how far apart (deg 2θ) the background profile's splines are; the log says if the rings leave a knot interval without data (use fewer rings or a smaller knot), and `H_flank` is the background from the rings' flanks, to compare with `H_bg` | the log's background lines |
| `--bins`, `--fit-factor` | the lit bins (default 0.5 0.25 deg) and the fit's bins as multiples of them (default 2 4: 1 x 1 deg). Keep the defaults unless the orientation grid or the data's sampling calls for others (e.g. simulated data binned 2 x 1 deg); every later stage reads them from the file. The omega bin is made whole frames (the nearest to the width asked; the log says so, and how far the frames reach beyond their bins: an interlaced scan's shift) | ask the human |

Six to eight rings are usually enough; more help small grains and lower symmetry, and each ring costs time in every
later stage. `--grid-pad` widens the voxel grid for a sample reaching past the scanned range. The grid is fixed here
for every later stage.

Writes `H`, `H_lit`, `H_saturated` (if any), and the groups `rings`, `scan`, `geometry`, `grid`; from raw frames also
`H_bg`, `H_lit_bg`, `H_flank` and the group `background`.

## 2. search: `--lit`, `--lit-alpha`, `--etacut`, `--grid`, `--max-chance`

Scores every orientation of a grid over the fundamental zone by its completeness: the share of its predicted spots
that land on lit bins.

| Choice | Look at | Function |
|---|---|---|
| `--lit` | lit area against the intensity it holds as the cut rises: put the cut near the elbow, where the area falls fast and the intensity slowly | `lit_curve`; `plot_lit` |
| `--lit-alpha` | raw histograms only (`--lit` is then unused): a bin is lit when a count as high has less than this probability under its background alone (default 1e-3) | ask the human |
| `--etacut` | intensity per η: reflections near η = 0 and 180° smear in ω by 1/\|sin η\| and are left out | `eta_profile`; `plot_etacut` |
| `--grid`, `--max-chance` | chance completeness (the median over the grid, where most orientations are wrong) per grid step; then the deviance per step, flat where the data stop telling finer grids apart | `grid_chances`, `grid_deviances`; `plot_grid`, `plot_grid_deviances` |

The search's log reports the grid step chosen, its worst case from the truth, and the chance completeness. Writes
`U_grid` and `completeness`; `results` holds `chance_completeness` and `completeness_halfway`.

## 3. filter: `--min-comp`, `--min-lr`, `--keep`, `--censor`, `--rtol`, `--max-iter`

Chooses the orientations for the fit. It fits one occupancy per orientation above `--min-comp` to
the row-summed data and keeps those whose likelihood ratio is above `--min-lr` (25 is about 5σ).

| Choice | Look at | Function |
|---|---|---|
| `--min-comp` | the completeness of every grid orientation (the search file's): real ones well above the chance level | `plot_completeness` |
| `--min-lr`, `--keep` | likelihood ratio against the misorientation to the nearest stronger orientation: a grain is one strong point far from anything stronger, with a halo of weak grid neighbours | `nearest_stronger`; `plot_likelihood` |
| `--censor` | default measured: 3 pixels per spot x the smallest recorded pixel (logged). Ask the human for the segmentation's `pixels_in_spot` if not ImageD11's default 3, and give that x the logged pixel. Never raise it to where model and data disagree (e.g. a fit's lit curve): orientations whose spots fall in empty bins below it cost nothing | `anri.index.occupancy.censor_level` |

The global orientation fit runs until the deviance still to fall is at most `--rtol` of the deviance (default 1e-6,
relative so it means the same on every dataset), at most `--max-iter` SQUAREM iterations (default 1000; also the
fit stage's refinement rounds, the same fit). The fit stage takes its own `--rtol` and `--max-iter`. Its last log line says "converged in
N iterations" or "NOT converged", a filter:
orientations nearly as good as the grains they borrow light from fade only slowly (theory page, likelihood:
boundary modes). Raise it, never lower it.

`anri.index.orientations.select_by_likelihood` redoes the choice for other cuts without fitting again: the file keeps every
ratio. Writes `kept`, `U`, `completeness`, and for likelihood pruning `fitted` and `likelihood_ratio`.

## 4. fit: `--y0`, `--mask`, `--pad`, `--cand`, `--rtol`, `--max-iter`, `--price-rounds`, `--price-eps`, `--refine-to`, `--levels`, `--min-share`, `--per-voxel`, `--beam`, `--mu`, `--censor`, `--block-gb`

Fits each voxel's occupancy of orientations by MLEM, every voxel jointly, coarse to fine in orientation and space:

1. The filter's orientations are refined on the row-summed data, without tomography, to a worst case of
   `--refine-to` (27 children a third of the step apart per round, kept by the filter's `--min-lr` and `--keep`). A
   coarser orientation puts its spots in the wrong 1° bins: on half-sample scans that starved the voxels near the axis
   and made streaks, and even on full scans left a checkerboard.
2. Level 0: each voxel's `--cand` best orientations among all of them, on voxels about R × the worst case wide (R
   the mask's radius: an orientation error e moves a voxel's predicted row by up to R e).
3. Each of `--levels` more: orientations subdivided by 3 and voxels down to the dty step. A voxel's orientations
   holding at least `--min-share` of it (at most `--per-voxel`) pass their 27 children to the finer voxels of its
   3 × 3 neighbourhood, each started at its parent's occupancy / 27; a thin twin lamella keeps its own.

| Choice | Look at | Function |
|---|---|---|
| `--y0` | in micrometres, as every length in anri (a TDXRD DataSet's diffty, in mm, is converted on reading). A number; or by default the parameter file's offset on dty (minus it), else measured; `measure` measures whatever the file says (the lenses move between tomography and diffraction, so measure each block's). Measured over a full turn from the Friedel pairs (each reflection at dty, ω, η is seen again at 2 y0 − dty, ω + 180°, 180° − η): the least mismatch on the half-step grid finds it from any start, the pairs' shifts refine it; otherwise, and as the cross-check, the sinogram's middle between the sample's edges at every ω (needs the whole sample in the scan). The fit logs which y0 it used and the measurement's warnings (pairs and edges a step apart, the least mismatch at the grid's end, a shallow minimum); `python -m anri.calib params <fit.h5> <out.toml>` writes a measured y0 into the block's `[gonio.offsets]`. Check it on a back-projection at that y0 (a wrong y0 blurs the edge and doubles grain boundaries; it uses the histogram's sinogram at the frames' ω step, and joins a full turn's two halves, so a half-sample scan reconstructs whole; give it the drift's offsets) | `anri.index.axis.measure`, `anri.index.axis.mismatch`, `anri.index.axis.from_edges`, `anri.index.axis.resolve`, `back_projection`; `plot_axis`, `plot_drift` |
| `--drift` | over a full turn, `pairs` follows the sample's drift against the rotation axis, measured per dty row from the same Friedel pairs (the part odd about the time row y0 was measured) and smoothed over 31 rows for the fit (per-row noise would make the rows' sensitivities wrong). The fit's log gives its range, its row-to-row change against its noise (~1 is smooth) and the rows where it jumps (a slip shows at its time and at the mirrored row's); the fit file keeps it (`drift_s`, `drift_c`, `drift_err`). Use it when the second populations make wide bands along every boundary at fine voxels | `anri.index.axis.measure`, `anri.index.axis.roughness`; `plot_drift` |
| `--mask`, `--pad` | `disc` fits the voxels the scan sees from every direction (over a full turn, out to the scan's farther end: a half-sample scan's whole sample); `auto` the sample's support in the projections; or a mask file (`anri.index.mask.save_mask`, `draw_mask`, or Otsu on `back_projection` with `threshold_mask`). A sample a little larger than the disc piles onto its edge without `--pad`; a sample larger than the scan must stay in the mask, corner and all (histogram `--grid-pad` to make room), or its light goes to the voxels inside. The fit logs how many fitted voxels are seen from only some directions (`seen`) | `back_projection`; `plot_mask` |
| `--rtol`, `--max-iter` | each level's log line "converged in N iterations" or "NOT converged", with the deviance still to fall and its share of the deviance. `--max-iter` (default 1000) caps each level and each refit after pricing, a guard on cost: a level that stops at the cap first is a filter (raise `--max-iter`, never lower it to regularise). Each iteration of a level costs about as much as the whole global orientation fit. `--rtol` (default 1e-6, provisional) is the estimated deviance still to fall, relative to the deviance (theory page, likelihood: what a tolerance means); also the deviance's fall per iteration of the last level. A filter from before `--rtol` (an absolute tolerance) is refused: run the filter again | `convergence_recorder` (a callback for `stage_fit`); `plot_convergence` |
| `--price-rounds`, `--price-eps` | the log's last "pricing:" line: "certificate holds" means the map is the maximum likelihood over every orientation of the last level, whatever the levels did (to `--price-eps`: no orientation outside the candidates could lower the deviance by more than 2 x it per photon); otherwise how many voxels still have an orientation outside their candidates that would raise it, and how many ran out of slots (raise `--cand`) or rounds (raise `--price-rounds`) | the log; `anri.index.occupancy.price` |
| `--cand` | each voxel's sorted occupancy shares: the last candidates should hold little; and at each later level the log's share of the coarse voxel's occupancy left out (each kept orientation takes 27 slots): raise `--cand` if many voxels lose over 5%; likewise the share not subdivided: raise `--per-voxel` (broad, deformed grains) | `candidate_shares` |
| `--refine-to`, `--levels` | the log: each refinement round's orientations kept, each level's voxel size and worst case, and a warning when the last level's orientations still move a voxel at the radius by more than a dty step (add a level). Defaults: 1° grid, refined to 0.29°, one level to 0.096°. Finer orientations come from `--levels`, not a smaller `--refine-to`: refined globally, a grain's near-duplicate orientations crowd each voxel's `--cand` best (on Renk_a of ihma936, 0.1 deg made the deviance 62% worse, 256 candidates covering 67 distinct parents) | the log |
| `--beam` | the beam's FWHM across dty, when wider than the dty step (e.g. overfocused); the log says whether the rows' weights are read from a table (within 1e-5) or exactly | ask the human |

`--refine-to 0 --levels 0` fits the filter's grid orientations as they are, on the dty step: the map
`python -m anri.calib fit` needs (it refuses refined orientations). Time grows with voxels × candidates × reflections
× iterations, per level; the coarse first level is cheap. More iterations sharpen thin features. Absorption is
modelled when the histogram's phase had a CIF or the fit gets `--mu`; the log says which.

Writes `f` and `cand` (occupancies and orientation indices per voxel), `U` (the last level's orientations), `comp`,
`pos`, `mask`, `seen` (each voxel's fraction of directions in a scanned row), and per dty row `row_data`, `row_model` and `row_ratio`; `support` with `--mask auto`; and with
`save_model=True` (from Python) the fitted histogram `model`. `ring_ratios` compares fitted and measured intensity per
ring, `plot_row_ratios` draws both, and `plot_residual` draws data, model and residual ring by ring: compact positive
spots are intensity no kept orientation explains (a missed grain, or another phase), negative ones are predicted where
there is nothing.

## 5. populations: `--occupied`, `--min-frac`

Groups each voxel's occupied candidates into populations (within `anri.index.populations.radius` of the most
occupied one: a 1° histogram bin, or 1.8 × the fitted orientations' spacing if coarser; logged), each
with a fraction, mean orientation, spread and completeness.

| Choice | Look at |
|---|---|
| `--occupied` | the histogram of total occupancy in the mask: the sample well apart from the air; put the cut in the gap |
| `--min-frac` | second populations: real at boundaries and lamellae, a weak scatter everywhere is the floor; put the cut above it |

Both are cheap to redo: `anri.index.populations.select_populations` recomputes the choice from the file. Writes `frac`,
`U_pop`, `spread` (deg, an upper bound), `n`, `comp_pop`, `occupied`, `present`; beside it `<stem>_entries.npz`
(every population as map entries, which `python -m anri.simulate` renders) and, with ImageD11, `<stem>_tmap.h5` (a
TensorMap of the main population, with `.xdmf` for ParaView). Both carry `seen`: below 1, a voxel's result rests on
part of the turn (reflections at the other directions never recorded for it).

## powder (an export, not a stage of the indexer)

`python -m anri.index powder <analysisroot> <sample> <dataset>` sums every frame into a powder pattern
(`_powder.h5` and a `.xye`), e.g. to identify phases or refine a structure elsewhere.

## lattice: each phase's lattice, before indexing

Literature CIFs are approximate (alloying, temperature): a lattice a few parts per thousand out moves the rings by
more than their width. Before indexing, fit every phase's lattice to the powder pattern and index with the CIFs it
writes:

```
python -m anri.index powder <analysisroot> <sample> <dataset> --instrument ESRF_ID11_NSCOPE --omega rot --dty dty
                                                                  # -> <sample>_<dataset>_powder.h5
python -m anri.index lattice <sample>_<dataset>_powder.h5         # -> ..._powder_lattice.h5, ..._powder_lattice_<phase>.cif
```

The phases are those the powder stage read. Each phase's metric within its space group, its line widths, a free
area per line and a background are fitted by least squares (theory page: lattice): a scale grid, widths coarse to
fine, then all free. The log ends with the `[phases]` table of the CIFs it wrote: check the fit, then use it.

| Choice | Look at |
|---|---|
| `--select` | the phases to fit (default all the powder stage recorded); a phase is refused if its lines in range do not determine its lattice (a hexagonal phase needs lines with and without l) |
| `--tth-min`, `--tth-max` | the pattern (`plot_lattice`): leave out a low-angle region of air or beam-stop scatter |
| `--scale-range` | the log's "best scale is at the grid's edge": widen it |
| `--width` | the lines' standard deviation (deg 2theta), as a start; the start also uses 8, 4 and 2 times it |

Before believing it: read it with `anri.index.diagnostics.lattice_fit` and draw it with `plot_lattice`. The misfit
over the esd should be noise; a line with a strain far from zero (several esds) is a reflection-dependent mean
strain, a departure from the space group's metric, or another phase's line under it. The lattice is the phase's
mean in this sample (its mean elastic strain included, not the stress-free one), and only as well known as the
calibration's wavelength and distance: ratios (c/a, one phase to another) are better known than the scale.

## phases: a map of each phase without orientations (a check, not a stage of the indexer)

`python -m anri.index phases <analysisroot> <sample> <dataset> --instrument ESRF_ID11_NSCOPE --omega rot --dty dty --phases
Ni=Ni.cif,Ni3Nb=Ni3Nb.cif`
maps each phase's volume per voxel from its rings summed over eta and the turn, with no orientation (theory page:
phases). Use it when the fit leaves light unexplained, to tell grains the indexer missed from another phase.

| Choice | Look at |
|---|---|
| `--phases` | every phase that may be in the sample, name to CIF, the main one first: its rings set the windows' widths (`--tth-tol` to fix them). A phase without a CIF (a `.par`) has `\|F\|^2 = 1`: its volume is not on the others' scale |
| `--tth-max` | `--check` logs every window and the rings it holds: a window shared by two phases is split only through their other windows |
| `--mask` | the sample's mask, as the fit's: without one, air voxels take light the model leaves out and their fractions are noise |

Before believing it: it needs a full turn; a phase whose lines all fall on another's (a coherent precipitate's
fundamentals) is told apart only by its own lines; a fine-grained phase below the segmentation cut is invisible in
the sparse data; absorption biases each volume low towards the middle, not the fractions. Read it with
`anri.index.diagnostics.phase_maps` (give the fit file to set the indexer's occupancy beside the main phase) and
draw it with `plot_phases`: where the main phase's volume exceeds the indexed occupancy, and where a window's light
is left out (`unexplained`), the indexer missed something.

## Reading a stage file

```python
import h5py

from anri.io.provenance import read_provenance

prov = read_provenance("<file>.h5")  # stage, id, source, options, resolved, results, log, ...
with h5py.File("<file>.h5", "r") as h:
    f = h["f"][()]  # any dataset named above
```

Every option of a stage is its function's (`anri.index.stages.stage_fit` and so on): the command line is made from the signature,
so `-h` shows each option's help and default, and `None` is given as `none` (e.g. `--price-rounds none`). Options
can also come from a TOML parameter file, one table per stage (`[histogram]`, `[search]`, `[filter]`, `[fit]`,
`[populations]`, `[powder]`, `[lattice]`), given with `--params run.toml`; the command line wins over the file, and the file
over the defaults. A parameter file may build on others (`base = ["id11.toml", "eiger.toml"]`, merged in order,
later wins; `anri.io.params.load`): the log names every value a later file overrides, so check it. A stage file
records every option's value and its source (`default`, `file`, `command line` or `call`) and the merged parameter
file, with where each value came from; `python -m anri.index show <file>` prints them.

`python -m anri.index show --params <file>` (or `anri.index.stages.run_parameters(path)`) prints the parameter file
that remakes a file and every stage before it, one table per stage, for `python -m anri.index run --params`. Prefer
it to `anri.index.stages.run_command(path)`, the equivalent `run` command line: options with one name in two stages
(censor, rtol, max_iter: filter and fit) take one value on a command line, the later stage's.

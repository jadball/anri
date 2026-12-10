# Simulating a dataset, and the forward model

`python -m anri.simulate` renders a map into a scanning-3DXRD or box-beam (DCT, 3DXRD) dataset, as ImageD11 files that ImageD11 and
`python -m anri.index` read. It is the command line over `anri.fwd`. Option defaults are in
`python -m anri.simulate <stage> -h`. The manual's guides "How to simulate a scanning-3DXRD dataset" and "How to
compare measured frames with a map's forward model" run the same diagnostics with plots.

```
python -m anri.simulate prepare <map> <pars> --instrument ESRF_ID11_NSCOPE --omega rot --dty dty   # -> <map name>_prepare.h5
python -m anri.simulate render <..._prepare.h5> [--rows a:b]    # -> ..._render.h5 (or _render_<a>-<b>.h5)
python -m anri.simulate assemble <..._prepare.h5> <analysisroot> <sample> <dataset>
python -m anri.simulate run <map> <pars> <analysisroot> <sample> <dataset> --instrument ESRF_ID11_NSCOPE --omega rot --dty dty
python -m anri.simulate show <any stage file> --log
```

The map is an ImageD11 TensorMap (every phase in it; each needs a space group) or the `_entries.npz` the indexer's
populations stage writes, so an indexed map can be rendered back and compared with its data. A grain map (one UBI per
grain, e.g. from DCT) is an `.npz` of its label volume: `np.savez(path, **anri.fwd.render.grain_entries(labels,
grain_ubi, step), voxel_size=step, lattice=..., space_group=..., phase=...)`, 4 bytes a voxel ("labels", "origin",
"grain_ubi"); a TensorMap whose grains each have one UBI is read as one too, but its whole UBI map is read to check
that. It assumes no orientation spread and one strain per grain, so use it only where that holds. Render it with
`--splat`, and a box beam's rotation with `--frames-per-call` (e.g. 100).
`<pars>` is an anri parameter file (`.toml`; `python -m anri.io import` converts ImageD11's files). Every option is the stage
function's; `--params <file.toml>` gives them too, as with the indexer: its `[gonio]` instrument and roles, its
`[phases]`, the file itself as `<pars>` if it has `[beam]` or `[detector]`, and each stage's table (`[prepare]`,
`[render]`, `[assemble]`); the command line wins over it. The beam and the detector are never assumed: prepare takes
`[beam]`'s `bandwidth`, `profile`, `size` and `fwhm`, the lens's `[optics.<name>]` `convergence` and the detector's
`shape`, `psf` and `sensor` (`thickness`, `absorption`)
from the parameter file (theory page "Parameters", "The beam and the detector's response"), or the options below,
and refuses to run without one it needs. An ImageD11 file holds none of them: give the options.

## Choices

| Stage | Option | Look at | Function (`anri.simulate.diagnostics`; plot in `anri.simulate.plots`) |
|---|---|---|---|
| prepare | `--convergence`, `--bandwidth`, `--beam-fwhm` | the beamline's optics (`[optics.<name>]`, `[beam]`): ask the human (see [physics](physics.md)). Convergence: Al CRLs ~8e-5 rad, Si nanolenses ~1.5e-4, both H and V; no focusing optics, the source's size seen from the sample (~6e-7, 2e-7 rad at ID11). The bandwidth depends on the monochromator's crystal section and the energy (at ID11 ~1.25e-3 FWHM at 72 keV, 0.7-0.9e-3 at 54 keV): ask the human for the experiment's value (no anri stage fits it yet; the omega moments of a Si rotation determine it, `det-split`); don't use the nominal 2e-3. The beam's FWHM across dty: measured per experiment | |
| prepare | `--psf`, `--psf-wing`, `--sensor` | the detector: a photon-counting CdTe is a sharp core plus a wing of ~1 px (fluorescence counted when the lower threshold, about half the photon energy, is below the Cd / Te K lines), and a thick sensor smears spots outward. Measured on isolated spots of an undeformed crystal (`python -m anri.calib detector`, written as the detector's `psf` by `python -m anri.calib params`); Eiger2 CdTe, 750 um, at 43.6 keV: `--psf 0.29 --psf-wing 0.32 1.28 --sensor 111 750`. Ask the human for the energy and detector | |
| prepare | `--no-mask`, `--no-distortion` | the detector's `mask` and distortion (`spatial`) in the parameter file are rendered by default: nothing recorded on masked pixels (after the point spread), spots on the raw pixels through the distortion. Turn one off only for an ideal detector; assemble then writes `pars/geometry.toml` without it, so the indexer reads the detector the frames follow. Thresholds, `max_rate` and saturation are not modelled (prepare logs those the file gives) | |
| prepare | `--profile`, `--beam-size` | the experiment (`[beam]` `profile` and `size`): `gaussian` scans rows of dty (scanning 3DXRD); `box` lights the sample through slits, one rotation at y0, cubes for a 3D map (DCT), its edges blurred by `--beam-fwhm`. Ask the human for the slits | |
| prepare | `--beam-z`, `--layer` | part of a 3D map: `--beam-z` centres a box beam lower than the map (with `--beam-size`) at that height, and only the layers it reaches are read; `--layer` renders one layer alone as a 2D map (e.g. a slice of a 3D phantom in a pencil beam). A 3D TensorMap whose grains each have one UBI renders grain by grain | `anri.simulate.stages.map_layers` |
| prepare | `--dty-step`, `--margin` | every voxel inside the radius the rows reach at every ω | `footprint`; `plot_footprint` |
| prepare | `--tth-max` | the share of each ring on the detector: a ring running off it loses spots an indexer reads as weak reflections | `ring_coverage`; `plot_rings` |
| prepare | `--scan-dataset` | simulate a measured scan exactly: its frames' ω and dty, and its frames' shape (checked against the detector's). Its geometry and y0 are not read: give `<pars>` and `--y0` (or an offset on dty in the parameter file) | |
| prepare | `--phases` | each of the map's phases (by its name in the map) and its CIF: the lattice the written parameters record, the space group, `\|F\|^2` and the attenuation. The map's own lattice is only logged; its UBIs are the sample. Without it: the map's lattices, `\|F\|^2 = 1`, warned. Ask the human for the CIFs | |
| prepare | `--mu`, `--mu-map`, `--no-absorption` | absorption along the incoming and diffracted paths, as the indexer's fit models it: from each phase's CIF, a coefficient per phase, or a map (e.g. from absorption tomography). Ask the human for the sample's composition | |
| render | `--cut`, with prepare's `--density` | how much of each peak the recording keeps at each density (expected value: Poisson counts, the cut and the group rule): below the density where peaks stop disappearing, small and thin features vanish | `probe_rows`; `plot_survival` |
| render | `--pixels-in-spot` | the segmentation of the data you mimic: ImageD11 records kept pixels only in 8-connected groups of at least this many per frame (default 3, as ImageD11) | |
| render | `--noise`, `--seed` | `poisson` (default): each pixel's count drawn, a realisation of what the detector records; `round` is for tests only, neither a realisation nor the expected value. Change `--seed` for another realisation (each pixel's count is keyed by (seed, row, frame, pixel): the same however the frames are split) | |
| render | `--window`, `--max-frames` | the share of each peak its window misses; peaks broad in ω (near η = 0 and 180°, or with a spread) need more frames | `probe_rows`; `plot_capture` |
| render | `--splat` | grain maps only (one UBI per grain, e.g. DCT): renders whole spots, 10-20x faster, totals within ~1e-3 of the per-voxel render | |
| render | `--frames-per-call` | a box beam's one long rotation: render it in chunks of frames (e.g. 10°) so its peaks fit in memory | |
| render | `--rows a:b` | rows are independent: split them between jobs, then `assemble` gathers every part and refuses a missing or doubled row | |

Set `--cut` and `--pixels-in-spot` to the segmentation used on the data you mimic (the dataset's `lima_segmenter`
options; a background file subtracted there is not simulated). The rendered file is a realisation of the theory page
"What the detector records": compare a method's expected recorded values with it, never with rounded counts. To compare a map with measured frames,
prepare with `--scan-dataset` and the y0 the map's fit used (`show` prints it), then compare `observed_row` (or
`raw_image`) with `model_row`, scaled by `row_scale`; `plot_frame_compare` overlays them.

## Phantoms

`anri.phantom.polycrystal` makes a 2D polycrystal of grains split into misoriented cells, with twin lamellae and,
optionally, cell orientations that accumulate like a random walk, a spread inside each cell, and bent grains;
`anri.phantom.tensormap` turns it into a TensorMap to render. [phantom](phantom.md) says how to choose its options
for a microstructure, what it cannot make, and what to check before using it. Use a phantom with orientation spread
along the rays to test a method: a uniform orientation per voxel turns a gradient into an unphysical ladder of
sub-peaks. Before using a phantom to judge a method, check that where its orientation varies continuously along the
rays its peaks render as continuous arcs (bananas), not ladders spaced by the grid's steps; separate maxima from real
structure (twins, cells misoriented beyond the resolution) are fine.
The repository's `tests/data/phantoms` holds phantom TensorMaps ready to render (an AM-like 316L, a deformed 316L,
quartz).

## The forward model from Python (`anri.fwd`)

- `anri.fwd.render.render_row`: every peak of one phase that reaches one dty row, as sparse pixels; `render_phases`
  sums several phases.
  Its stats give, per peak, `captured` (the share of its Gaussian in its window), `in_range`, and `face_light`
  [n_peaks, 6], the light beyond each face of the window (frames below, above; rows below, above; columns below,
  above), with `face_decay`, so that the light n cells beyond a face is at most face_light x face_decay^n. A fit must
  leave out, or account for, the cells next to a face whose light is above its tolerance.
- `anri.fwd.render.grain_entries`: a grain map as its label volume and one UBI per grain (`anri.fwd.render.grain_voxels`
  lists its voxels on the host, `anri.fwd.render.to_device` on the device). The same pixels as giving every voxel its
  grain's UBI, with the peaks that reach a row found grain by grain first (faster).
  `render_row(..., splat=True)` renders a grain map spot by spot, 10-20x faster: each voxel added at its own detector
  position onto the spot's tile, then one peak shape per spot. Totals agree with the per-voxel render to ~1e-3, pixels
  to a few % of the brightest. It needs one `sig_rot` per grain. Use it for DCT-like maps with many voxels per grain.
- `anri.fwd.render.to_device`: a phase's entries, hkls and |F|^2 put on the device once (a grain map's sorted by
  grain). Use it when calling `render_row` many times (rows, or chunks of frames): with host arrays, every call
  copies the whole map to the device again and sorts a grain map on the host. `write_rendered_rows` does this.
- The detector, in the geometry dict (`anri.io.imaged11.geom_from_pars`): `sig_psf`, or `psf_mix` ((fraction, sd),
  ...) for a point spread that is a mixture of Gaussians; `sensor` (attenuation coefficient, thickness) for a thick
  sensor's depth kernel, its mean shift left to the calibration. Each extra component or slice is one more render.
- `anri.fwd.render.make_row`: the row dict from one scan's per-frame ω and dty. Frames integrate over their ω (and
  dty) range: never treat a frame as one angle. Where dty moves within a row (fly scans), its rate within each frame
  comes from the readings' differences (each reading taken as its frame's centre, the motion uniform), and the beam's
  weight is taken along that path. Ask how a dataset's dty was recorded if a scan steps dty between frames.
- `anri.fwd.render.guess_batch_size`: the largest `batch` that fits a share of free memory. Use it rather than
  guessing on a shared GPU.
- `anri.fwd.render.check_render`: checks rendered peaks against a Monte Carlo simulation of the beam's spreads.
  Run it after changing the beam or geometry.
- `anri.fwd.peak.get_centroid`: a peak's centroid in (sc, fc, ω), for `etasign` +1 or -1 (vmap over both η
  branches), e.g. to check a grain against ImageD11's peaks.

Render a few rows first and time them: the first call compiles. Then size the whole job from that.

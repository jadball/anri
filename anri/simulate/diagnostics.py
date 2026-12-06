"""The numbers behind each choice of the simulation's options, for notebooks, workflow widgets or logs.

Pure functions of a prepare stage file (read with :func:`anri.simulate.stages.load_prepare`) or of a rendered dataset; they draw
nothing. The plots of :mod:`anri.simulate.plots` draw them.
"""

from __future__ import annotations

from collections.abc import Callable

import h5py
import numpy as np

from anri.io.imaged11 import PIXELS_IN_SPOT


def footprint(p: dict) -> dict:
    """Return where the sample is against the scanned dty range, to check the rows cover it (``dty_step``, ``margin``).

    Parameters
    ----------
    p
        From :func:`anri.simulate.stages.load_prepare`

    Returns
    -------
    dict
        "names", "pos" (per phase [N, 2] sample positions), "radius" (of the sample), "covered" (the radius the rows
        reach at every omega, from y0 to the nearer end of the rows), "dty" (row centres), "y0", "beam_fwhm"
    """
    r = p["prov"]["resolved"]
    dty = p["dty"][:, 0]
    step = r["dty_step"]
    y0 = p["prov"]["options"]["y0"]
    covered = min(y0 - (dty.min() - step / 2), dty.max() + step / 2 - y0)
    from anri.fwd.render import grain_voxels

    pos = [np.asarray((grain_voxels(e) if "labels" in e else e)["pos"])[:, :2] for e, _, _ in p["phases"]]
    return {"names": p["names"], "pos": pos,
            "radius": r["sample_radius"], "covered": covered, "dty": dty, "y0": y0, "beam_fwhm": r["beam_fwhm"]}  # fmt: skip


def ring_coverage(p: dict, n_tth: int = 300, n_eta: int = 720) -> dict:
    """Return how much of each 2theta's ring lands on the detector, and where each phase's reflections are (``tth_max``).

    Spots on a ring that leaves the detector are lost wherever they fall off it, so the reflections are usually kept
    to rings wholly on it.

    Parameters
    ----------
    p
        From :func:`anri.simulate.stages.load_prepare`
    n_tth, n_eta
        Rings and points per ring to trace (from the sample at the origin)

    Returns
    -------
    dict
        "tth" [n_tth] and "on_detector" [n_tth] (fraction of each ring), "names", "reflections" (per phase, each
        reflection's 2theta), "tth_max" (the prepare file's)
    """
    import jax
    import jax.numpy as jnp

    from anri.crystal.structure import B_matrix
    from anri.diffract.scatter import tth_eta_to_k_out
    from anri.geom.detector import raytrace_to_det
    from anri.io.imaged11 import lattice_from_cell

    g, wl = p["geom"], float(p["pars"]["wavelength"])
    ns, nf = p["det_shape"]
    refl = []
    for name, (_, hkls, _) in zip(p["names"], p["phases"]):
        B = B_matrix(lattice_from_cell(p["cells"][name])[0])
        ds = np.linalg.norm(np.asarray(hkls) @ B.T, axis=1)
        refl.append(np.degrees(2 * np.arcsin(np.clip(ds * wl / 2, 0, 1))))
    top = max(max(float(r.max()) for r in refl), float(p["prov"]["resolved"]["tth_max"])) * 1.15
    tth = np.linspace(0.5, top, n_tth)
    eta = np.linspace(-180, 180, n_eta, endpoint=False)
    tt, ee = np.meshgrid(tth, eta, indexing="ij")
    k_in = jnp.asarray(g["k_in_lab"])

    def one(t: jax.Array, e: jax.Array) -> tuple[jax.Array, jax.Array]:
        k = tth_eta_to_k_out(t, e, wl, k_in)
        return raytrace_to_det(k, jnp.zeros(3), g["s_step_lab"], g["f_step_lab"], g["det_origin_lab"])

    sc, fc = (np.asarray(x).reshape(tt.shape) for x in jax.vmap(one)(jnp.asarray(tt.ravel()), jnp.asarray(ee.ravel())))
    on = (sc >= 0) & (sc <= ns - 1) & (fc >= 0) & (fc <= nf - 1)
    return {"tth": tth, "on_detector": on.mean(1), "names": p["names"], "reflections": refl,
            "tth_max": float(p["prov"]["resolved"]["tth_max"])}  # fmt: skip


def probe_rows(p: dict, rows: list, cut: float = 1.0, window: tuple = (3, 7, 7), max_frames: int | None = 31,
               densities: np.ndarray | None = None, batch: int = 8192, log: Callable = print,
               pixels_in_spot: int = PIXELS_IN_SPOT, lost_share: float = 0.05) -> dict:  # fmt: skip
    """Render a few rows without writing them: how much of each peak the recording keeps at any density, and its window.

    Each peak is rendered on its own (as :func:`anri.fwd.render.render_peaks`, on the peaks :func:`anri.fwd.render.row_peaks`
    selects, as the renderer does) and looked up in the row's summed pixels, so overlapping peaks count. A peak is
    judged in the row that sees its voxel best: where the voxel crosses the beam within half a dty step of the row's
    dty, at the peak's omega (peaks of voxels at the beam's edge are faint in this row and bright in their own), and
    centred in the scan's omega range (a peak centred beyond its ends has its Friedel mate in the scan).

    What a peak keeps is the expectation of what :func:`anri.simulate.stages.record` writes: Poisson counts, the cut
    and the group rule, each pixel's expected recorded value (:func:`anri.io.imaged11.recorded_moments`, from the row's
    summed light around it) shared between the peaks lighting it in proportion to their light. Intensities scale with
    the density, so one render gives every density.

    Parameters
    ----------
    p
        From :func:`anri.simulate.stages.load_prepare`
    rows
        Row indices to render (e.g. the middle row and one near the sample's edge)
    cut, window, max_frames, pixels_in_spot
        See :func:`anri.simulate.stages.stage_render` (``pixels_in_spot`` at most 3)
    densities
        The densities to evaluate (default: 1/100 to 1000 times the prepare file's, log-spaced)
    batch
        Peaks rendered at once
    lost_share
        A peak counts as gone at a density where it keeps, in expectation, less than this share of its light

    Returns
    -------
    dict
        "densities" [F], "lost_below" [n] (each peak's lowest density of ``densities`` at which it keeps at least
        ``lost_share``; inf if none), "kept_share" [n, F] (the expected share of each peak's light recorded, at each
        density), "rows", "density" (the prepare file's), "cut", "pixels_in_spot", "lost_share"; and for the windows
        "captured" (the share of each peak within the scan's omega range that its window holds), "n_outside" (peaks
        centred beyond its ends), "window_frames"
    """
    import time

    import jax
    import jax.numpy as jnp

    from anri.fwd.render import _as_jax, _render_peaks, grain_voxels, make_row, render_phases, row_peaks
    from anri.geom.gonio import find_dty_for_beam_xy
    from anri.io.imaged11 import geometry_frame, neighbourhoods, recorded_moments

    d0 = float(p["prov"]["options"]["density"])
    densities = d0 * np.logspace(-2, 3, 101) if densities is None else np.asarray(densities, float)
    factors = densities / d0
    step, y0 = p["prov"]["resolved"]["dty_step"], p["prov"]["options"]["y0"]
    scan_fr = geometry_frame(p["geom"]["wedge"], p["geom"]["chi"], y0)
    npix = p["det_shape"][0] * p["det_shape"][1]
    _, ws, wf = window
    render = jax.jit(_render_peaks, static_argnums=(8, 9))  # as render_peaks, also giving each peak's in_range
    share_fn = jax.jit(lambda nb, f: recorded_moments(nb * f, cut, pixels_in_spot)[0] / jnp.maximum(nb[:, 2, 2] * f, 1e-30))
    chunk = 1 << 15  # pixels per call: one compile
    kept, captured, frames, n_out = [], [], [], 0
    for i in rows:
        t0 = time.perf_counter()
        row = make_row(p["omega"][i], p["dty"][i])
        frame, pixel, value, st = render_phases(p["phases"], p["geom"], row, p["det_shape"], window=tuple(window),
                                                max_frames=max_frames)  # fmt: skip
        key_m = np.asarray(frame).astype(np.int64) * npix + np.asarray(pixel)  # sorted by (frame, pixel)
        value_m = np.asarray(value)
        nb = neighbourhoods(np.asarray(frame), np.asarray(pixel), value_m.astype(np.float32), p["det_shape"])
        nb = np.concatenate([nb, np.zeros((-len(nb) % chunk, 5, 5), np.float32)])
        share_m = np.stack([np.concatenate([np.asarray(share_fn(jnp.asarray(nb[c0 : c0 + chunk]), f))
                                            for c0 in range(0, len(nb), chunk)])[: len(value_m)]
                            for f in factors], 1)  # [pixels, F]: E[r] / lambda of each pixel at each density
        share_m = np.concatenate([share_m, np.zeros((1, len(factors)), np.float32)])  # row for pixels not lit
        inr = np.asarray(st["in_range"])
        inside = inr >= 0.5
        captured.append(np.asarray(st["captured"])[inside] / inr[inside])
        n_out += int(np.sum(~inside))
        if "window_frames" in st:
            frames.append(np.asarray(st["window_frames"])[inside])
        n_row = 0
        for entries, hkls, F2 in p["phases"]:
            entries = grain_voxels(entries) if "labels" in entries else entries  # listed voxel by voxel
            ent, hk, f2, geom, row_j = _as_jax(entries, hkls, F2, p["geom"], row)
            e, h, b, cls, classes = row_peaks(ent, hk, geom, row_j, p["det_shape"], tuple(window), max_frames)
            pos = np.asarray(entries["pos"])
            for k, wo in enumerate(classes):
                sel = np.flatnonzero(cls == k)
                for s0 in range(0, sel.size, batch):
                    idx = np.pad(sel[s0 : s0 + batch], (0, batch - len(sel[s0 : s0 + batch])))
                    n = min(batch, sel.size - s0)
                    fr, px, val, _, in_scan, _ = render(jnp.asarray(e[idx]), jnp.asarray(h[idx]), jnp.asarray(b[idx]),
                                                        ent, hk, f2, geom, row_j, (wo, ws, wf), p["det_shape"], None)  # fmt: skip
                    fr, px, v = np.asarray(fr)[:n], np.asarray(px)[:n], np.asarray(val)[:n].astype(np.float64)
                    v[fr < 0] = 0.0
                    total = v.sum(1)
                    key = fr.astype(np.int64) * npix + px
                    j = np.full(key.shape, len(key_m))  # each cell's pixel in the row (the zero row if not lit)
                    if len(key_m):
                        at = np.minimum(np.searchsorted(key_m, key), len(key_m) - 1)
                        j = np.where(key_m[at] == key, at, len(key_m))
                    # the peak's omega: its brightest frame; its voxel's dty at that omega
                    best = np.pad(fr[np.arange(n), np.argmax(v, 1)], (0, batch - n))  # fixed shapes: one compile
                    om = np.asarray(p["omega"][i])[np.maximum(best, 0)]
                    dty_v = np.asarray(find_dty_for_beam_xy(jnp.asarray(pos[e[idx]]), geom["k_in_lab"], jnp.asarray(om),
                                                            scan_fr))[:n]  # fmt: skip
                    own = (np.abs(dty_v - float(np.mean(p["dty"][i]))) <= step / 2) & (total > 0)
                    own &= np.asarray(in_scan)[:n] >= 0.5  # peaks centred beyond the scan's ends: their mates count
                    if not own.any():
                        continue
                    v, j, total = v[own], j[own], total[own]
                    kept.append(np.einsum("nc,ncf->nf", v, share_m[j]) / total[:, None])
                    n_row += int(own.sum())
        log(f"row {i}: {st['n_peaks']} peaks, {n_row} of them judged here ({time.perf_counter() - t0:.1f} s)")
    kept_share = np.concatenate(kept)
    reach = kept_share >= lost_share  # rises with the density: every pixel's expected recorded share does
    lost = np.where(reach.any(1), densities[np.argmax(reach, 1)], np.inf)
    return {"densities": densities, "lost_below": lost, "kept_share": kept_share, "rows": list(rows), "density": d0,
            "cut": cut, "pixels_in_spot": pixels_in_spot, "lost_share": lost_share,
            "captured": np.concatenate(captured), "n_outside": n_out,
            "window_frames": np.concatenate(frames) if frames else None}  # fmt: skip


def row_image(sparse_file: str, row: int, omega_motor: str = "rot_center") -> dict:
    """Return one row of a rendered (or measured) ImageD11 sparse file summed over its frames, and per frame.

    Parameters
    ----------
    sparse_file
        The sparse pixels file
    row
        Row index (the scan group "<row + 1>.1")
    omega_motor
        The omega motor's name in the scan's measurement group

    Returns
    -------
    dict
        "image" [n_slow, n_fast] summed over the frames, "per_frame" [n_frames] total counts, "omega" [n_frames]
    """
    with h5py.File(sparse_file, "r") as h:
        g = h[f"{row + 1}.1"]
        shape = (int(g.attrs["shape0"]), int(g.attrs["shape1"]))
        r, c, v = g["row"][()], g["col"][()], g["intensity"][()].astype(np.float64)
        nnz = g["nnz"][()]
        omega = g[f"measurement/{omega_motor}"][()]
    image = np.zeros(shape)
    np.add.at(image, (r, c), v)
    frame = np.repeat(np.arange(len(nnz)), nnz)
    return {"image": image, "per_frame": np.bincount(frame, weights=v, minlength=len(nnz)), "omega": omega}


# ------------------------------------------------------------------------------------- measured frames against the model
def _corrected(row: np.ndarray, col: np.ndarray, shape: tuple, spatial: tuple | None) -> np.ndarray:
    """Pixel index (slow x n_fast + fast) of each pixel moved by the detector distortion, to the nearest pixel."""
    r, c = row.astype(np.float64), col.astype(np.float64)
    if spatial is not None:
        dx, dy = spatial
        r, c = r + dy[row, col], c + dx[row, col]
    r = np.clip(np.rint(r), 0, shape[0] - 1).astype(np.int64)
    c = np.clip(np.rint(c), 0, shape[1] - 1).astype(np.int64)
    return r * shape[1] + c


def observed_row(ds: dict, row: int, spatial: tuple | None = None) -> dict:
    """Return every measured pixel of one row of a DataSet (its sparse file), where an ideal detector would see it.

    Parameters
    ----------
    ds
        From :func:`anri.io.imaged11.read_dataset`
    row
        Row of the DataSet (its scan ``ds["scans"][row]``)
    spatial
        The detector distortion (:func:`anri.io.imaged11.read_spatial`), or None

    Returns
    -------
    dict
        "frame" (within the row), "pixel" (slow x n_fast + fast), "value", "shape"
    """
    from anri.io.imaged11 import read_sparse_frames

    px = read_sparse_frames(ds["sparsefile"], ds["scans"][row])
    return {"frame": px["frame"], "pixel": _corrected(px["row"], px["col"], px["shape"], spatial),
            "value": px["intensity"].astype(np.float64), "shape": px["shape"]}  # fmt: skip


def raw_image(
    ds: dict, row: int, frames: range, spatial: tuple | None = None, detector: str | None = None
) -> np.ndarray:
    """Return raw detector frames of one row of a DataSet (its master file) summed, where an ideal detector would see them.

    Parameters
    ----------
    ds, row, spatial
        See :func:`observed_row`
    frames
        Frames of the row
    detector
        The detector's name in the master file (default: the DataSet's)
    """
    from anri.io.imaged11 import read_raw_frames

    img = read_raw_frames(ds["masterfile"], ds["scans"][row], frames, detector or ds["detector"])
    if spatial is None:
        return img
    r, c = np.nonzero(img)
    out = np.zeros(img.size)
    np.add.at(out, _corrected(r, c, img.shape, spatial), img[r, c])
    return out.reshape(img.shape)


def model_row(p: dict, row: int, window: tuple = (3, 7, 7), max_frames: int | None = 31) -> dict:
    """Return one rendered row, every phase summed: "frame", "pixel", "value" (before any cut), "shape".

    Parameters
    ----------
    p
        From :func:`anri.simulate.stages.load_prepare` (e.g. prepared from the DataSet, so the rows and frames match)
    row
        Row of the scan
    window, max_frames
        See :func:`anri.simulate.stages.stage_render`
    """
    from anri.fwd.render import make_row, render_phases

    frame, pixel, value, _ = render_phases(p["phases"], p["geom"], make_row(p["omega"][row], p["dty"][row]),
                                           p["det_shape"], window=tuple(window), max_frames=max_frames)  # fmt: skip
    return {"frame": np.asarray(frame), "pixel": np.asarray(pixel).astype(np.int64), "value": np.asarray(value),
            "shape": tuple(p["det_shape"])}  # fmt: skip


def row_scale(obs: dict, model: dict, cut: float = 1.0, n_iter: int = 5) -> float:
    """Return the factor that best scales a model row onto a measured one (least squares, censored at the cut).

    Measured pixels below the segmentation cut are missing from the data, not zero, so the fit uses the pixels the
    data hold and those the scaled model puts above the cut; the set is updated a few times.
    """
    npix = obs["shape"][0] * obs["shape"][1]
    ko = obs["frame"].astype(np.int64) * npix + obs["pixel"]
    km = model["frame"].astype(np.int64) * npix + model["pixel"]
    keys, inv = np.unique(np.concatenate([ko, km]), return_inverse=True)
    o, m = np.zeros(keys.size), np.zeros(keys.size)
    np.add.at(o, inv[: ko.size], obs["value"])
    np.add.at(m, inv[ko.size :], model["value"])
    s = o.sum() / max(m.sum(), 1e-30)
    for _ in range(n_iter):
        use = (o > 0) | (s * m > cut)
        s = float((o[use] * m[use]).sum() / max((m[use] ** 2).sum(), 1e-30))
    return s


def frames_image(px: dict, frames: range) -> np.ndarray:
    """Return the pixels of some frames of a row (:func:`observed_row` or :func:`model_row`) summed into an image."""
    ns, nf = px["shape"]
    sel = (px["frame"] >= frames.start) & (px["frame"] < frames.stop)
    return np.bincount(px["pixel"][sel], weights=px["value"][sel], minlength=ns * nf).reshape(ns, nf)

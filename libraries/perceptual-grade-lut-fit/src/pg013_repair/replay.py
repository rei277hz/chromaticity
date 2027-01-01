"""Render full native windows and verify the visibility of the exact delivered PNGs."""
from hashlib import sha256
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")

import numpy as np

from .. import ap1_guard, b20_short, b21_render, b27_hdr as pq, linear
from ..pg013_hue import coverage, display_audit, pixels, render
from . import frames, study


def sdr_reduced(codes):
    h, w = codes.shape[:2]
    y, x = np.arange(0, h, 4), np.arange(0, w, 4)
    sums = np.add.reduceat(np.add.reduceat(codes, y, axis=0), x, axis=1)
    count = np.minimum(4, h-y)[:, None] * np.minimum(4, w-x)
    return b20_short.oklab(sums / count[..., None] / 257.)


def transitions(display, view, signals, labs):
    """Probe between the two PG outputs in high-difference blocks, holding AP1 fixed across views."""
    hdr = view.endswith("_HDR")
    delta = (labs[0]-labs[1]) * ((720., 360., 720.) if hdr else (100., 100., 100.))
    distance = np.linalg.norm(delta, axis=-1)
    n = min(64, distance.size)
    indices = np.argpartition(distance.ravel(), -n)[-n:]
    y, x = np.unravel_index(indices, distance.shape)
    y = np.minimum(4*y[:, None, None] + np.arange(4)[:, None], signals[0].shape[0]-1)
    x = np.minimum(4*x[:, None, None] + np.arange(4), signals[0].shape[1]-1)
    a, b = (s[y, x].reshape(-1, 3) for s in signals)
    ramp = a[:, None] + (b-a)[:, None]*np.linspace(0., 1., 65)[None, :, None]
    peer = ("OpenDRT" if view.startswith("ACES") else "ACES") + ("_HDR" if hdr else "")

    def steps(name):
        codes = display.codes(name, "ap1", ramp)
        return np.linalg.norm(np.diff(display_audit.perceptual(codes, hdr), axis=1), axis=-1)

    primary, other = steps(view), steps(peer)
    i, j = np.unravel_index(primary.argmax(), primary.shape)
    suspicious = ((primary >= (5. if hdr else 2.5)) & (primary > 8*other)
                  & (primary > 8*np.median(primary, axis=1)[:, None]))
    return dict(peer=peer, probes=len(ramp), flagged=int(suspicious.any(axis=1).sum()),
                peak=float(primary[i, j]), peer_at_peak=float(other[i, j]),
                ap1_at_peak=ramp[i, j:j+2].tolist())


def replay(scene, row, display, output, flags):
    view, gamut = row["view"], row["gamut"]
    hdr = view.endswith("_HDR")
    matrix = ap1_guard.gamut_matrix(gamut) @ linear.AP1_TO_XYZ_D65
    valid = ~flags[..., 3:].any(axis=-1)
    signals, labs, images = [], [], {}
    was_outside = coverage.outside(scene @ matrix.T)
    for role in study.MATCHES[row["match"]][:2]:
        mapped = frames.output(scene, gamut, row["density"], role)
        codes = render.quantize(display.codes(view, "ap1", mapped), hdr)
        data = pq.encode(codes) if hdr else render.encode_sdr(codes, display.profile)
        decoded = pq.decode(data) if hdr else pixels.decode_sdr(data, display.profile)
        if not np.array_equal(decoded, codes):
            raise ValueError("Delivered PNG differs from the rendered samples")
        file = f"{row['id']}-{role}.png"
        (output / file).write_bytes(data)
        outside = coverage.outside(mapped @ matrix.T)
        images[role] = dict(file=file, png=sha256(data).hexdigest(),
                            ap1=sha256(mapped.astype("<f8", copy=False)).hexdigest(),
                            remaining=int((valid & outside & was_outside).sum()),
                            introduced=int((valid & outside & ~was_outside).sum()),
                            outside_negative_j=int((flags[..., 3] & outside).sum()))
        labs.append(pq.reduced(decoded) if hdr else sdr_reduced(decoded))
        signals.append(mapped)
    frame, local = (pq.visibility if hdr else b21_render.visibility)(*labs)
    if not study.eligible(frame, local) or (frame, local) != (row["frame"], row["local"]):
        raise ValueError(f"Visibility changed for {row} after PNG replay to {frame}, {local}")
    return dict(id=row["id"], size=list(scene.shape[1::-1]), images=images, frame=frame, local=local,
                outside=int((valid & was_outside).sum()), negative_j=int(flags[..., 3].sum()),
                transitions=transitions(display, view, signals, labs))


if __name__ == "__main__":
    args = frames.arguments(replay=True)
    selection = json.loads(args.selection.read_text())
    display = render.Display(args.color, args.opendrt)
    if display.pipeline != selection["pipeline"] or frames.model.pg.calibration_sha256() != selection["atlas"]:
        raise ValueError("Output or display pipeline changed after screening")
    results = []
    for name, path in args.input:
        rows = [r for r in selection["selected"] if name == r["source"]]
        if rows:
            scene = frames.source(name, Path(path))
            flags = frames.affected(scene)
            for row in rows:
                results.append(replay(scene, row, display, args.output_dir, flags))
    (args.output_dir / "summary.json").write_text(json.dumps(results, allow_nan=False))

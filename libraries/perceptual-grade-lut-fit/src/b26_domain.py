"""Refit 8547 with A02_1000 pixels and independent bridge coordinate changes."""
import argparse
from dataclasses import dataclass
from functools import cached_property
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax.numpy as jnp
import numpy as np

from . import alt_order_run as run, alt_tone, b10_fit, b10_model, b22_fit, b25_a02, b25_fit
from . import b25_model, b26_bridge as bridge, control_appearance as app, f9_model, full


A02 = b25_a02.DESIGN
COMMON = bridge.design(b25_model.design(), 0)
LINEAR, WARP, TONE, SATURATION = 1, 2, 4, 8
EXPOSURE, PROTECTION = 16, 32
LABELS = {LINEAR: "Linear", WARP: "Warp", TONE: "Tone", SATURATION: "Saturation"}
ALL = sum(LABELS)
# Keep the original ten identifiers, including the combined Warp bit.
_OTHER = ALL ^ WARP
SPLIT = {
    EXPOSURE: "Warp Exposure", PROTECTION: "Neutral Protection",
    _OTHER | PROTECTION: "All except Warp Exposure", _OTHER | EXPOSURE: "All except Neutral Protection",
}
CASES = (0, *LABELS, *(ALL ^ bit for bit in LABELS), ALL, *SPLIT)
GROUPS = {
    LINEAR: [5, 6, 7, 8],
    EXPOSURE: f9_model._ANCHORS[:, 0],
    PROTECTION: [f9_model._PROTECTION],
    TONE: [9, 10, 11, alt_tone.SHADOW, alt_tone.FIT],
    SATURATION: [app.PIVOT],
}


@dataclass(frozen=True)
class Design:
    bits: int
    seed = 0
    regional_indices = ()
    response_reserve = False
    reset = A02.reset
    mask = staticmethod(A02.mask)

    @property
    def key(self):
        return f"B26-domain-{self.bits}"

    @cached_property
    def selected(self):
        if self.bits not in range(16) and self.bits not in SPLIT:
            raise ValueError("Invalid domain group mask")
        flags = self.bits | EXPOSURE | PROTECTION if self.bits & WARP else self.bits
        result = np.zeros_like(A02.origin, dtype=bool)
        for key, indices in GROUPS.items():
            if key & flags:
                result[indices] = True
        return result

    @cached_property
    def origin(self):
        return np.where(self.selected, COMMON.origin[:-3], A02.origin)

    def warp_values(self, z):
        # Match the JAX selection exactly for the host's line-search check.
        return np.where(self.selected[full.WARP], COMMON.warp_values(z), A02.warp_values(z))

    @cached_property
    def warp_bounds(self):
        return self.warp_values(np.zeros_like(self.origin)), self.warp_values(np.ones_like(self.origin))

    def certified(self, values, *, widths=60.):
        # COMMON contains both native ranges and uses the same hue geometry.
        # Restrict its box to the two independently selected physical ranges.
        low, high = self.warp_bounds
        return bool(np.all((low - 1.e-12 <= values) & (values <= high + 1.e-12))
                    and COMMON.certified(values, widths=widths))


def decode(z, active, design):
    """Select physical values only after the two coupled decoders have run."""
    native = f9_model.decode(z, active, A02)
    common = bridge.decode(jnp.r_[z, COMMON.origin[-3:]], COMMON.mask("xyz"), COMMON)
    return jnp.where(design.selected, common[:-3], native)


@dataclass(frozen=True)
class Backend:
    PARENT: Design
    decode = staticmethod(decode)

    @staticmethod
    def predict(theta, scene, *, mode, design):
        return f9_model.predict(theta, scene, mode=mode, design=A02)

    @staticmethod
    def render(theta, scene, *, mode, design):
        return f9_model.render(theta, scene, mode=mode, design=A02)


def reserve(d, mode, scale):
    # Same travel cost as b25_a02.reserve, with the reset expressed in the
    # actual coordinates used by the trial (including Neutral Protection).
    return b10_fit.Reserve(d, mode, scale)


def translate(unit):
    """Encode the saved native winner in bridge units without optimizing it."""
    theta = np.asarray(b25_a02.settings(unit, "xyz"))
    z = np.array(unit, dtype=float)
    radii = 1. + theta[5:7] / 100.
    z[5:7] = b10_model._log_unit(np.maximum(radii, b10_model._RADIUS[0]), b10_model._RADIUS)
    z[7] = .5 + (theta[7] + theta[8]) / (4. * b10_model._ROTATION)
    z[8] = .5 + (theta[7] - theta[8]) / (2. * b10_model._SEPARATION)
    z[9:12] = COMMON.input_units(np.log2(theta[9:12] / COMMON.reset[9:12]))
    for i in (alt_tone.SHADOW, alt_tone.FIT):
        z[i] = .5 + theta[i] / 6.
    i = f9_model._PROTECTION
    z[i] = b10_model._log_unit(theta[i], b10_model._HALF)
    for indices in (f9_model._ANCHORS[:, 0], app.PIVOT):
        z[indices] = .5 + (z[indices] - .5) / COMMON.base.transform[0][indices]
    z = np.clip(z, 0., 1.)
    full = np.r_[z, COMMON.origin[-3:]]
    if not COMMON.certified(COMMON.warp_values(full)):
        raise ValueError("Invalid Warp certificate on translated A02 settings")
    moved = np.asarray(bridge.decode(full, COMMON.mask("xyz"), COMMON))[:-3]
    changed = A02.mask("xyz") & ~np.isclose(moved, theta, atol=1.e-9, rtol=1.e-10)
    mismatches = {A02.names()[i]: dict(native=float(theta[i]), common=float(moved[i]))
                  for i in np.flatnonzero(changed)}
    return moved, dict(unit=full.tolist(), representable=not mismatches, changes=mismatches)


def starts(d):
    for _, i, unit in b25_a02.starts("xyz"):
        z = d.origin.copy()
        z[0] = unit[0]
        yield d, i, z


def settings(d, fit):
    winner = min([dict(start=None, objective=fit["reset_loss"], best_unit=d.origin.tolist()),
                  *fit["starts"]], key=lambda r: r["objective"])
    if winner["best_unit"] != fit["unit"] or winner["start"] != fit["start"]:
        raise ValueError("Changed domain training winner")
    # Inactive Output slots 58 and 59 have different harmless reset codes.
    active = d.mask("xyz")
    for (_, i, expected), trial in zip(starts(d), fit["starts"], strict=True):
        if (trial["start"] != i or trial["iterations"] > b25_fit.BUDGET[1]
                or not np.allclose(np.array(trial["initial_unit"])[active], expected[active], atol=1.e-12, rtol=0.)):
            raise ValueError("Changed exposure start or budget")
    z = np.asarray(fit["unit"])
    if not np.all((0. <= z) & (z <= 1.)) or not d.certified(d.warp_values(z)):
        raise ValueError("Invalid control domain winner")
    return decode(z, d.mask("xyz"), d)


def evaluate(args):
    workers = run.pin(CASES.index(args.bits), len(CASES))
    d = Design(args.bits)
    data, pilot, meta = b25_fit.training(args.chart, args.grade, args.profile, "xyz", args.reference)
    normalizer = pilot["pilot"]["loss"]
    if (meta["grade"] != "ev0-rgc-8547" or meta["photo_count"] != 100
            or not np.allclose(decode(d.origin, d.mask("xyz"), d), A02.reset, atol=1.e-10, rtol=1.e-10)):
        raise ValueError("Unexpected 8547 training profile or non-neutral reset")
    if args.bits in (0, ALL):
        saved = run.read(args.endpoint)
        fit = saved["fit"]
        if args.bits == 0:
            b25_a02._expect(saved)
        else:
            if saved["cell"] != 0:
                raise ValueError("Expected common-domain A02 bridge endpoint")
            # The three appended B25 controls are all inactive in cell zero.
            fit = dict(fit, unit=fit["unit"][:-3], starts=[
                dict(r, best_unit=r["best_unit"][:-3], initial_unit=r["initial_unit"][:-3]) for r in fit["starts"]])
        if (saved["inputs"] != meta or fit["normalizer"] != normalizer
                or fit["penalty_weight"] != b22_fit.TRAVEL_WEIGHT):
            raise ValueError("Changed endpoint data or travel scale")
    else:
        fit = b10_fit.solve(d, "xyz", {"xyz": (data, normalizer)}, workers, b25_fit.BUDGET,
                            b22_fit.TRAVEL_WEIGHT, lambda *_: list(starts(d)),
                            backend_factory=Backend, reserve_factory=reserve)["xyz"]
    theta = settings(d, fit)
    result = dict(bits=d.bits, inputs=meta, fit=fit, scores={})
    if d.bits == 0:
        moved, result["translation"] = translate(fit["unit"])
        result["translation"]["scores"] = {}
    for size, path, grade in ((256, args.chart, args.grade), (512, args.validation_chart, args.validation_grade)):
        source, target, mass, info = b22_fit.inputs(path, grade, args.profile, "xyz", "photo", size)
        if (info["grade"] != meta["grade"] or info["weights_sha256"] != meta["weights_sha256"]
                or (info["chart_sha256"] == meta["chart_sha256"]) != (size == 256)):
            raise ValueError("Unmatched 8547 charts")
        if size == 512:
            result["validation_inputs"] = info
        result["scores"].update(b25_a02.errors(theta, "xyz", source, target, mass))
        if d.bits == 0:
            result["translation"]["scores"].update(b25_a02.errors(moved, "xyz", source, target, mass))
    if not np.isclose(result["scores"]["fit"], fit["loss"], rtol=1.e-6):
        raise ValueError("Domain fit failed native A02 replay")
    if d.bits == ALL and any(not np.isclose(result["scores"][k], v, rtol=1.e-6)
                             for k, v in saved["scores"].items()):
        raise ValueError("Joint decoder differs from bridge cell zero")
    return result


def summarize(rows):
    if (tuple(r["bits"] for r in rows) != CASES
            or any(r[k] != rows[0][k] for k in ("inputs", "validation_inputs") for r in rows)):
        raise ValueError("Incomplete or mismatched 8547 domain study")
    yield "# 8547 control domains with A02_1000 pixel math"
    yield ""
    yield ("All rows use the same landmarks and open XYZ pipeline. The two endpoints replay the original "
           "four-start fits. The twelve mixed rows use the same four exposure starts, 200-step budget, "
           "travel penalty formula, training-only selection and 100-scene profile. Lower MSE is better.")
    yield ""
    yield "| Bridge controls | Start | Fit | Holdout | Independent 512 |"
    yield "|---|---:|---:|---:|---:|"
    for r in rows:
        mask = r["bits"]
        label = "Native A02" if not mask else "All" if mask == ALL else LABELS.get(mask, SPLIT.get(mask))
        if label is None:
            label = "All except " + LABELS[ALL ^ mask]
        scores = r["scores"]
        yield (f'| {label} | {r["fit"]["start"]} | {scores["fit"]:.5f} | '
               f'{scores["holdout"]:.5f} | {scores["validation"]:.5f} |')
    yield ""
    yield ("Linear changes the spread and heading coordinates. Warp changes both the six exposure ranges "
           "and the Neutral Protection range and scaling. The last four rows separate these changes. "
           "Tone changes ordered inputs and the Shadow Contrast and tangent ranges. Saturation widens the global "
           "stops range. Differences include optimization and travel-cost effects. The effects can interact.")
    yield ""
    t = rows[0]["translation"]
    s = t["scores"]
    yield ("The saved A02 winner fits the bridge bounds exactly." if t["representable"] else
           "Translating the saved A02 winner changes " + ", ".join(t["changes"]) + ".")
    yield (f'Without refitting, the translated controls score {s["fit"]:.5f} on training, '
           f'{s["holdout"]:.5f} on holdout and {s["validation"]:.5f} on the independent chart. '
           "This transfer was never an optimizer start.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("chart", "grade", "profile", "reference", "validation-chart", "validation-grade", "endpoint", "output-dir"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--bits", type=int, choices=CASES)
    p.add_argument("--row", action="append", type=Path)
    args = p.parse_args()
    if args.row:
        rows = [run.read(p) for p in args.row]
        summary = "\n".join(summarize(rows)) + "\n"
        run.save(args.output_dir, dict(rows=rows, budget=b25_fit.BUDGET))
        (args.output_dir / "summary.md").write_text(summary)
    else:
        run.save(args.output_dir, evaluate(args))


if __name__ == "__main__":
    main()

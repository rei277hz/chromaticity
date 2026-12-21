"""Small replay fixture shared by the report and offline browser tests."""
from dataclasses import replace
import json

import numpy as np

from color_tools.grading_image_study.chart_io import write_xyz
from color_tools.perceptual_grade_lut_fit import (
    chart_fit, control_scores as scores, control_toning as model,
    control_toning_replay as replay, control_toning_report as report, control_toning_search as search,
    control_toning_select as select, full, optimizer, xyz,
)


def example(folder):
    baseline = model.BASELINE
    designs = [baseline, replace(baseline, omit=tuple(map(int, model.COLOR[2]))),
               model.Design(shape="midtone", family="broad", levels=(2, 4, 8), responsive=True)]
    locations = select.locations([(np.eye(8), np.zeros((8, 2)))])
    return build_report(folder, designs, model, report, {"locations": locations}, replay.diagnostics)


def build_report(folder, designs, model, report, selection, measure, *, hue_step=None):
    pixels = np.linspace(0., .25, 16)[:, None] * xyz.WHITE
    source = xyz.Chart(pixels, np.zeros(16, dtype=np.uint8), np.arange(16) % 2 == 0,
                       ("neutral_ramp",), 4, "test-chart")
    profile = {"weights_sha256": "test-profile", "mean_nearest_delta_e": {"fit": 1., "holdout": 1.}}
    weights = np.full(16, 1. / 8.)
    groups = scores.source_groups(source, hue_step=hue_step)
    name = "ev0-rgc-5219"
    grade = folder / (name + ".exr")
    write_xyz(grade, pixels * .9, source.size)
    fit = getattr(model, "FULL_FIT", None)
    data = search.metadata(grade, source, profile, "xyz", designs, starts=model.STARTS, fit=fit)
    scene, target, mass = chart_fit.training_inputs(source, xyz.read_image(grade, 4), weights, "xyz")
    records = []
    for design, i, z in search.tasks(designs, "xyz", starts=model.STARTS):
        unit = design.origin
        theta = design.reset.copy()
        theta[full.WARP] = model.PARENT.warp_values(unit)
        _, output = model.render(theta, scene, mode="xyz", design=design)
        records.append({**(fit or {}), "design": design.key, "start": i, "initial_unit": z.tolist(),
                        "settings": theta.tolist(), "best_unit": unit.tolist(), "iterations": 0,
                        "jax_loss": optimizer.replay_loss(output - target, mass), "termination": "test",
                        "nonfinite_trials": 0})
    path = folder / f"{name}-0.json"
    path.write_text(json.dumps(dict(data, records=records, cpu_usage={})))
    grade_result = replay.target(folder, folder, "capacity", [designs], grade, "xyz", source, profile,
                                 weights, groups, model=model, measure=measure)
    result = {"targets": {name: grade_result}, "weights": profile, "selection": selection,
              "coverage": scores.coverage(source, weights, groups),
              "designs": {d.key: report.describe(d, "capacity") for d in designs}}
    return report.summarize(result, {d.key: d for d in designs})

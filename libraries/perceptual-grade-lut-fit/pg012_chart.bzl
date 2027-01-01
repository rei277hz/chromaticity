"""Continuous chart comparisons and the modCAM16 and PG 0.1.3 rounding studies."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate", "source_tree")
load(":b22_weights.bzl", "b22_reserve")
load(":review.bzl", "review_runner")

_PACKAGE = "color_tools.perceptual_grade_lut_fit"

def _run(name, tool, args):
    generate(name = name, tool = ":pg012_chart_" + tool + "_runner", args = args, outputs = {"result": "result.json"})
    return "$(location :" + name + "[result])"

def _fits(name, targets, common, space, lane, selection = None, slot = 0):
    rows = {}
    for i, (grade, mode) in enumerate(targets):
        task = name + "-" + grade
        args = common + [
            "--grade", "$(location :control-grade-shadow-" + grade + ")",
            "--mode", mode, "--space", space, "--lane", str(9 * lane + i),
        ]
        if selection:
            args += ["--selection", selection, "--slot", str(slot)]
        _run(task, "fit", args)
        rows[grade + ".json"] = ":" + task + "[result]"
    source_tree(name = name, srcs = rows)
    return "$(location :" + name + ")"

def pg012_chart(targets, chart, validation):
    native.export_file(name = "pg012-modcam16-rounded", src = "pg012_modcam16_rounded.json", mode = "reference")
    native.export_file(name = "pg013-rounded", src = "pg013_rounded.json", mode = "reference")
    for version in ["pg013", "pg014"]:
        for suffix, deps in [
            ("model", [":pg012_chart", ":" + version + "_spec"] + ([":pg013_model"] if version == "pg014" else [])),
            ("reference", [":" + version + "_model", ":pg012_reference"]),
            ("fixtures", [":" + version + "_reference", ":pg012_fixtures_code"]),
        ]:
            module = version + "_" + suffix
            native.python_library(
                name = module + "_code" if suffix == "fixtures" else module,
                srcs = {module + ".py": "src/" + module + ".py"},
                base_module = _PACKAGE,
                deps = deps,
                visibility = ["PUBLIC"],
            )
        native.python_binary(
            name = version + "_fixtures_runner",
            main_module = _PACKAGE + "." + version + "_fixtures",
            deps = [":" + version + "_fixtures_code"],
        )
        generate(
            name = version + "-fixtures",
            tool = ":" + version + "_fixtures_runner",
            outputs = {"json": "fixtures.json"},
            visibility = ["PUBLIC"],
        )
    native.python_test(
        name = "pg013_reference_tests",
        srcs = ["tests/pg013_reference_test.py"],
        base_module = "",
        env = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1",
               "MODEL": "$(location :pg013-rounded)"},
        deps = [":pg013_reference", ":pg012_chart_report"],
    )
    native.python_library(
        name = "pg012_chart",
        srcs = {"pg012_chart.py": "src/pg012_chart.py"},
        base_module = _PACKAGE,
        deps = [":pg012_model", ":jmh_density", ":pg013_spec"],
    )
    review_runner("pg012_chart_fit", [":pg012_chart", ":jmh_decide", ":jmh_train"])
    review_runner("pg012_chart_place", [":pg012_chart", ":jmh_place"])
    review_runner("pg012_chart_grid", [":pg012_chart_place", ":jmh_screen", ":pg012_fixtures_code"])
    review_runner("pg012_chart_report", [":pg01_spec", ":pg012_spec"])
    review_runner("pg013_report", [":pg012_chart_report", ":pg013_spec"])
    native.python_test(
        name = "pg012_chart_report_tests",
        srcs = ["tests/pg012_chart_report_test.py"],
        base_module = "",
        deps = [":pg012_chart_report", ":pg013_report"],
    )
    native.python_test(
        name = "pg012_chart_tests",
        srcs = ["tests/pg012_chart_test.py"],
        base_module = "",
        env = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"},
        deps = [":pg012_chart_place", ":pg012_fixtures_code"],
    )
    targets = targets + [("ev0-2383fix", "aces")]
    if len(targets) != 9 or not all([
        native.glob(["grades/shadow-256/" + grade + ".exr"]) and native.glob(["grades/validation-512/" + grade + ".exr"])
        for grade, _ in targets
    ]):
        return
    for name, variant, settings in [
        ("pg012_chart_frozen_tests", "cam", ":pg012-modcam16-rounded"),
        ("pg013_frozen_tests", "pg013", ":pg013-rounded"),
    ]:
        native.python_test(
            name = name,
            srcs = ["tests/pg012_chart_frozen_test.py"],
            base_module = "",
            env = {
                "MODEL": "$(location " + settings + ")",
                "VARIANT": variant,
                "CHART_256": "$(location " + chart + ")",
                "CHART_512": "$(location " + validation + ")",
                "GRADES_256": "$(location :jmh-primary-grades)",
                "GRADES_512": "$(location :jmh-validation-grades)",
                "PROFILE": "$(location :current_profile)",
                "JAX_ENABLE_X64": "1",
                "JAX_PLATFORMS": "cpu",
                "OPENBLAS_NUM_THREADS": "1",
            },
            deps = [":pg012_chart", ":pg012_chart_report", ":ok_score"] + (
                [":pg013_reference"] if variant == "pg013" else []
            ),
        )
    review_runner("pg012_chart_probe", [":pg012_chart", ":pg012_fixtures_code", ":jmh_duo_probe", ":jmh_trio_study"])
    review_runner("pg012_chart_select", [":pg012_chart_probe", ":jmh_shadow_select", ":jmh_decide"])
    native.python_test(
        name = "pg012_chart_grid_tests",
        srcs = ["tests/pg012_chart_grid_test.py"],
        base_module = "",
        env = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"},
        deps = [
            ":pg012_chart_grid",
            ":pg012_chart_select",
            ":pg012_chart_sweep",
            ":pg012_chart_repeats",
            ":pg012_chart_replay",
            ":pg013_support",
            ":pg013_recheck",
        ],
    )
    common = ["--chart", "$(location " + chart + ")", "--profile", "$(location :current_profile)"]
    _fits("pg013-standard", targets, common + ["--standard"], "pg013", 0)
    review_runner("pg012_chart_replay", [":pg012_chart_select", ":jmh_trio_scenes", ":ok_pair"])
    frames = []
    for index, _, checksum, cohort, _ in b22_reserve():
        frames += ["--frame", "$(location :b21-frame-" + str(index) + "-exr)", checksum, cohort]
    generate(
        name = "pg012-chart-reserve",
        tool = ":pg012_chart_replay_runner",
        args = frames,
        outputs = {"samples": "reserve.npz"},
    )
    replay = common + [
        "--grades", "$(location :jmh-primary-grades)",
        "--validation", "$(location " + validation + ")",
        "--validation-grades", "$(location :jmh-validation-grades)",
        "--reserve", "$(location :pg012-chart-reserve[samples])",
    ]
    standard = _run("pg013-standard-replay", "replay", replay + [
        "--standard", "--fits", "$(location :pg013-standard)",
    ])
    generate(
        name = "pg013-standard-export",
        tool = ":pg013_report_runner",
        args = ["--standard", standard],
        outputs = {"selected": "selected.json"},
    )
    _pg013(targets, common, replay)
    review_runner("pg012_chart_sweep", [":pg012_chart_select", ":pg012_chart_fit"])
    review_runner("pg012_chart_repeats", [":pg012_chart_sweep"])
    continuous = []
    for i, space in enumerate(["cam", "jmh"]):
        prefix = "pg012-chart-" + space
        initial = _fits(prefix + "-seed", targets, common, space, i)
        placement = ["--initial", initial]
        for grade, mode in targets:
            placement += ["--input", "$(location :control-grade-shadow-" + grade + ")", mode]
        for index, tag in enumerate(["fixed", "free"]):
            lane = 2 * i + index
            name = prefix + "-" + tag
            args = common + ["--space", space] + placement + ["--lane", str(lane * 4)] + (["--fixed"] if tag == "fixed" else [])
            trials = []
            for seed in range(4):
                trial = _run(name + "-" + str(seed), "place", args + ["--seed", str(seed)])
                trials += ["--trial", trial]
            choice = _run(name, "place", args + trials)
            confirmed = _fits(name + "-fits", targets, common, space, lane, choice)
            validation_row = _run(name + "-replay", "replay", replay + [
                "--lane", str(lane), "--choice", choice, "--fits", confirmed,
            ])
            continuous += ["--continuous", tag, space, validation_row]
            if space == "cam" and tag == "fixed":
                first = _screen(targets, common, placement, choice, confirmed, space, "pg012-chart")
                decision = _screen(targets, common, placement, choice, confirmed, space, "pg012-chart", first)
                frozen = _sweep(targets, common, decision, confirmed, space, "pg012-chart")
                final = _run("pg012-chart-final-replay", "replay", replay + ["--choice", frozen, "--lane", "4"])

    outputs = {"summary": "summary.md", "report": "report.json"}
    generate(
        name = "pg012-chart-continuous",
        tool = ":pg012_chart_report_runner",
        args = continuous,
        outputs = outputs,
    )
    generate(
        name = "pg012-chart-study",
        tool = ":pg012_chart_report_runner",
        args = continuous + [
            "--screen", "$(location :pg012-chart-round-screen[result])",
            "--screen", "$(location :pg012-chart-refine-screen[result])",
            "--initial-sweep", "$(location :pg012-chart-sweep[result])",
            "--repeats", "$(location :pg012-chart-remaining[result])",
            "--decision", decision,
            "--frozen", frozen,
            "--final", final,
        ],
        outputs = outputs | {"selected": "selected.json"},
    )

def _pg013(targets, common, replay):
    review_runner("pg013_support", [":pg012_chart_grid"])
    review_runner("pg013_recheck", [":pg012_chart_select"])
    placement = ["--initial", _fits("pg013-seed", targets, common, "pg013", 0)]
    for grade, mode in targets:
        placement += ["--input", "$(location :control-grade-shadow-" + grade + ")", mode]
    studies = []
    for idx, name in enumerate(["pg013-fixed", "pg013-free"]):
        args = common + placement + ["--space", "pg013", "--lane", str(4 * idx)]
        if idx == 0:
            args += ["--fixed"]
        trials = []
        for seed in range(4):
            trial = _run(name + "-" + str(seed), "place", args + ["--seed", str(seed)])
            trials += ["--trial", trial]
        choice = _run(name, "place", args + trials)
        confirmed = _fits(name + "-fits", targets, common, "pg013", idx, choice)
        studies += ["--" + name[6:], _run(name + "-replay", "replay", replay + [
            "--lane", str(idx), "--choice", choice, "--fits", confirmed,
        ])]
        if idx == 0:
            fixed = choice
            first = _screen(targets, common, placement, choice, confirmed, "pg013", "pg013")
            refined = _screen(targets, common, placement, choice, confirmed, "pg013", "pg013", first)
            generate(
                name = "pg013-support-screen",
                tool = ":pg013_support_runner",
                args = ["--grid", "$(location :pg013-round-screen[result])", "--prior", refined],
                outputs = {"result": "result.json"},
            )
            decision = _confirm(
                targets, common, "pg013-support", "pg013", choice, confirmed,
                "$(location :pg013-support-screen[result])", 12, refined,
            )
            sweep = _sweep(targets, common, decision, confirmed, "pg013", "pg013")
            frozen = _recheck(targets, common, sweep, confirmed)
            generate(
                name = "pg013-before-sweep",
                tool = ":pg013_recheck_runner",
                args = ["--sweep", decision, "--origin"],
                outputs = {"result": "result.json"},
            )
            studies += ["--origin", _run("pg013-origin-replay", "replay", replay + [
                "--choice", "$(location :pg013-before-sweep[result])", "--lane", "5",
            ])]
            final = _run("pg013-final-replay", "replay", replay + ["--choice", frozen, "--lane", "4"])
    for i, variant in enumerate(["jmh", "pg013"]):
        label = "baseline" if i == 0 else "unchanged"
        name = "pg013-" + label
        fits = _fits(name, targets, common + ["--confirm"], variant, 2 + i)
        studies += ["--" + label, _run(name + "-replay", "replay", replay + [
            "--lane", str(2 + i), "--choice", fixed, "--fits", fits, "--reference", variant,
        ])]
    generate(
        name = "pg013-study",
        tool = ":pg013_report_runner",
        args = studies + [
            "--screen", "$(location :pg013-round-screen[result])",
            "--screen", "$(location :pg013-refine-screen[result])",
            "--screen", "$(location :pg013-support-screen[result])",
            "--initial-sweep", "$(location :pg013-sweep[result])",
            "--repeats", "$(location :pg013-remaining[result])",
            "--decision", decision,
            "--frozen", frozen,
            "--final", final,
        ],
        outputs = {"summary": "summary.md", "report": "report.json", "selected": "selected.json"},
    )

def _recheck(targets, common, sweep, confirmed):
    # After a fresh-start rejection try every lower half stop above the origin.
    slots = 5
    generate(
        name = "pg013-lower-grid",
        tool = ":pg013_recheck_runner",
        args = ["--sweep", sweep, "--slots", str(slots)],
        outputs = {"result": "result.json"},
    )
    rows = _probes(targets, common, "pg013-lower", "pg013", "$(location :pg013-lower-grid[result])", slots)
    generate(
        name = "pg013-frozen",
        tool = ":pg013_recheck_runner",
        args = ["--sweep", sweep, "--baseline", confirmed] + rows,
        outputs = {"result": "result.json"},
    )
    return "$(location :pg013-frozen[result])"

def _screen(targets, common, placement, choice, confirmed, variant, study, prior = None):
    prefix = study + ("-refine" if prior else "-round")
    args = common + placement + ["--fixed", choice] + (["--refine", prior] if prior else [])
    parts = []
    for i in range(2):
        parts += ["--part", _run(prefix + "-screen-" + str(i), "grid", args + ["--index", str(i)])]
    shortlist = _run(prefix + "-screen", "grid", args + parts)
    slots = 9 if variant == "pg013" and not prior else 6
    return _confirm(targets, common, prefix, variant, choice, confirmed, shortlist, slots, prior)

def _confirm(targets, common, prefix, variant, choice, confirmed, shortlist, slots, prior):
    results = _probes(targets, common, prefix, variant, shortlist, slots)
    return _run(prefix + "-decision", "select", [
        "--baseline", confirmed, "--fixed", choice,
    ] + results + (["--prior", prior] if prior else []))

def _probes(targets, common, prefix, variant, shortlist, slots):
    results = []
    for slot in range(slots):
        fits = _fits(prefix + "-" + str(slot), targets, common, variant, slot, shortlist, slot)
        row = _run(prefix + "-probe-" + str(slot), "select", common + [
            "--grades", "$(location :jmh-primary-grades)", "--grid", shortlist,
            "--fits", fits, "--slot", str(slot),
        ])
        results += ["--row", row]
    return results

def _sweep(targets, common, choice, confirmed, variant, study):
    args = ["--choice", choice]
    for stage, n in [("sweep", 6), ("repeat", 1), ("confirm", 1)]:
        prefix = study + "-" + stage
        files = {}
        for i, (grade, _) in enumerate(targets):
            for slot in range(n):
                name = prefix + "-" + str(slot) + "-" + grade
                _run(name, "sweep", common + args + [
                    "--grade", "$(location :control-grade-shadow-" + grade + ")",
                    "--groups", str(n), "--slot", str(slot), "--lane", str(i + 9 * slot),
                ])
                files[name + ".json"] = ":" + name + "[result]"
        source_tree(name = prefix + "-rows", srcs = files)
        result = _run(prefix, "sweep", args + ["--data", "$(location :" + prefix + "-rows)"])
        if stage == "repeat":
            result = _run(study + "-remaining", "repeats", [
                "--initial", "$(location :" + study + "-sweep[result])", "--repeated", result,
            ])
        args = ["--choice", choice, "--prior", result]
    fresh = _fits(study + "-recheck", targets, common, variant, 0, result)
    suffix = "-sweep-check" if variant == "pg013" else "-frozen"
    return _run(study + suffix, "sweep", common + args + [
        "--fresh", fresh, "--baseline", confirmed, "--grades", "$(location :jmh-primary-grades)",
    ])

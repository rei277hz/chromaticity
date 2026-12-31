"""Independent study of the working space, with training-only layout selection."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate", "source_tree")
load(":duo.bzl", "duo")
load(":jmh_controls.bzl", "jmh_controls", "jmh_review_tools")
load(":jmh_density.bzl", "jmh_density", "jmh_density_refits")
load(":pg012_tone.bzl", "pg012_tone")
load(":pg_hk.bzl", "pg_hk")
load(":six.bzl", "six")
load(":trio.bzl", "trio")

_PACKAGE = "color_tools.perceptual_grade_lut_fit"
_ENV = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"}
_SPACES = ["cam", "oklch", "oklch-plus"]
_BROWSER = {
    "BROWSER": "$(location //tools/web-build:chromium)",
    "BROWSER_LIBS": "$(location :browser_libs[libraries])",
    "BROWSER_FONTS": "$(location //products/perceptual-grade-book/print:pdf_fonts)",
    "NODE": "$(location //tools/web-build:node[binary])",
    "NPM": "$(location //tools/web-build:npm)",
}

def _library(name, sources, deps, test = None, test_deps = []):
    native.python_library(
        name = name,
        base_module = _PACKAGE,
        srcs = {s + ".py": "src/" + s + ".py" for s in sources},
        deps = deps,
    )
    if test:
        native.python_test(
            name = name + "_tests",
            srcs = ["tests/" + test + ".py"],
            base_module = "",
            env = _ENV | (_BROWSER if name in ("ok_report", "jmh_report", "jmh_shadow_report") else {}),
            deps = [":" + name] + test_deps,
        )

def _run(name, tool, args):
    generate(name = name, tool = ":" + tool + "_runner", args = args, outputs = {"result": "result.json"})
    return "$(location :" + name + "[result])"

def ok_study(targets, chart, validation, corpus):
    native.export_file(name = "pg01-jmh-rounded", src = "pg01_jmh_rounded.json", mode = "reference")
    _library("ok_space", ["ok_space"], [":pg01_reference"], "test_ok_space")
    _library("ok_jmh", ["ok_jmh"], [":pg01_reference"], "ok_jmh_test", test_deps = [":ok_jmh_audit"])
    _library("ok_jmh_audit", ["ok_jmh_audit"], [":ok_jmh"])
    _library("ok_model", ["ok_model"], [":ok_space", ":ok_jmh", ":pg01_fixtures_code"], "test_ok_model")
    _library("ok_reference", ["ok_reference"], [":ok_model"], "test_ok_reference")
    _library("ok_train", ["ok_train"], [":ok_model", ":b22_fit"])
    _library("ok_place", ["ok_place"], [":ok_train", ":f9_place"], "ok_place_test")
    _library("ok_score", ["ok_score"], [":ok_train"], "ok_score_test")
    _library("ok_pair", ["ok_pair"], [":ok_train"], "ok_pair_test")
    _library("ok_report", ["ok_report", "ok_behavior", "ok_study"], [":ok_score", ":ok_place", ":ok_pair", ":ok_jmh_audit"], "ok_report_test")
    _library("jmh_train", ["jmh_train"], [":ok_score"])
    _library("jmh_place", ["jmh_place"], [":ok_place", ":jmh_train"])
    _library("jmh_grid", ["jmh_grid"], [":ok_place"], "jmh_grid_test")
    _library("jmh_decide", ["jmh_decide"], [":ok_place"], "jmh_decide_test")
    _library("jmh_report", ["jmh_report"], [":ok_report"], "jmh_report_test")
    _library("jmh_frozen", ["jmh_frozen"], [":ok_reference", ":ok_train"], "jmh_frozen_test")
    _library("jmh_screen", ["jmh_screen"], [":jmh_grid", ":jmh_place"])
    _library("jmh_round", ["jmh_round"], [":jmh_decide", ":jmh_screen", ":ok_report"])
    _library("jmh_replay", ["jmh_replay"], [":jmh_round"])
    _library("jmh_result", ["jmh_result"], [":jmh_frozen", ":jmh_replay", ":jmh_report"], "jmh_result_test")
    native.python_library(
        name = "jmh_shadow",
        base_module = _PACKAGE,
        srcs = {"jmh_shadow.py": "src/jmh_shadow.py"},
        resources = {"pg01_jmh_rounded.json": "pg01_jmh_rounded.json"},
        deps = [":ok_model", ":ok_train"],
    )
    _library("jmh_probes", ["jmh_probes"], [":jmh_shadow", ":ok_report", ":jmh_train"], "jmh_probes_test")
    _library("jmh_shadow_report", ["jmh_shadow_report"], [":ok_report"], "jmh_shadow_report_test")
    _library("jmh_trial", ["jmh_trial"], [":jmh_shadow", ":jmh_train", ":jmh_decide"], "jmh_trial_test")
    _library("jmh_shadow_replay", ["jmh_shadow_replay"], [":jmh_trial", ":jmh_probes"], "jmh_shadow_replay_test")
    _library("jmh_shadow_select", ["jmh_shadow_select"], [":jmh_trial"])
    _library("jmh_shadow_decision", ["jmh_shadow_decision"], [":jmh_shadow_select", ":jmh_probes"], "jmh_shadow_decision_test")
    _library("jmh_shadow_result", ["jmh_shadow_result"], [":jmh_shadow_decision", ":jmh_shadow_report", ":jmh_result"])
    _library("jmh_shadow_frozen", ["jmh_shadow_frozen"], [":jmh_shadow"])
    for module in [
        "jmh_trial", "jmh_shadow_select", "jmh_shadow_replay", "jmh_shadow_decision", "jmh_shadow_result", "jmh_shadow_frozen",
        "ok_train", "ok_place", "ok_score", "ok_study", "ok_pair",
        "jmh_train", "jmh_place", "jmh_screen", "jmh_round", "jmh_replay", "jmh_result",
    ]:
        dep = "ok_report" if module == "ok_study" else module
        native.python_binary(name = module + "_runner", main_module = _PACKAGE + "." + module, deps = [":" + dep])

    audit = _run("pg01-oklch-audit", "ok_study", ["audit"])
    jmh_audit = _run("pg01-jmh-audit", "ok_study", ["audit-refits"])
    targets = targets + [("ev0-2383fix", "aces")]
    jmh_review_tools()
    jmh_density(chart, validation, _BROWSER)
    pg012_tone(_BROWSER)
    pg_hk(corpus, _BROWSER)
    if len(targets) != 9 or not all([
        native.glob(["grades/shadow-256/" + grade + ".exr"]) and native.glob(["grades/validation-512/" + grade + ".exr"])
        for grade, _ in targets
    ]):
        return
    common = ["--chart", "$(location " + chart + ")", "--profile", "$(location :current_profile)"]
    jmh_density_refits(targets, common, chart, validation)
    _comparison(targets, common, validation, audit, False)
    _comparison(targets, common, validation, jmh_audit, True)
    _rounding(targets, common, chart, validation, jmh_audit)
    _shadows(targets, common, chart, validation)
    jmh_controls(common, validation, _BROWSER)
    trio(targets, common, validation, _BROWSER)
    duo(targets, common, validation, _BROWSER)
    six(targets, common, validation, _BROWSER)
    native.python_test(
        name = "pg01_jmh_browser_tests",
        srcs = ["tests/ok_report_test.py"],
        base_module = "",
        env = _ENV | _BROWSER | {"STUDY_HTML": "$(location :pg01-jmh-study[html])"},
        deps = [":ok_report"],
    )
    pair = common + [
        "--validation", "$(location " + validation + ")",
        "--report", "$(location :pg01-oklch-study[report])",
    ]
    for grade, _ in targets:
        pair += ["--grades", "$(location :control-grade-shadow-" + grade + ")", "$(location :b22-validation-" + grade + ")"]
    generate(
        name = "pg01-oklch-pair",
        args = pair,
        outputs = {"data": "pair.json", "summary": "comparison.md"},
        tool = ":ok_pair_runner",
    )

def _round_fits(targets, common, key, selection = None):
    fits = {}
    for lane, (grade, mode) in enumerate(targets):
        name = "jmh-confirm-" + key + "-" + grade
        args = common + ["--id", key, "--lane", str(lane), "--grade", "$(location :control-grade-shadow-" + grade + ")", "--mode", mode]
        if selection:
            args += ["--selection", selection]
        _run(name, "jmh_train", args)
        fits[grade + ".json"] = ":" + name + "[result]"
    name = "jmh-confirm-" + key
    source_tree(name = name, srcs = fits)
    return "$(location :" + name + ")"

def _shortlist(targets, common, placement, fixed, fits, refine = None):
    prefix = "jmh-round-refined" if refine else "jmh-round-screen"
    args = placement + ["--fixed", fixed] + (["--refine", refine] if refine else [])
    studies = []
    for i in range(2):
        studies += ["--study", _run(prefix + "-" + str(i), "jmh_screen", args + ["--index", str(i)])]
    shortlist = _run(prefix, "jmh_screen", args + studies)
    start = 7 if refine else 1
    for i in range(start, start + 6):
        key = "round-" + str(i)
        fits[key] = _round_fits(targets, common, key, shortlist)
    return shortlist

def _rounding(targets, common, chart, validation, audit):
    pg = _round_fits(targets, common, "pg")
    source_tree(
        name = "jmh-initial",
        srcs = {grade + ".json": ":jmh-fit-jmh-fixed-" + grade + "[result]" for grade, _ in targets},
    )
    placement = common + ["--initial", "$(location :jmh-initial)"]
    for grade, mode in targets:
        placement += ["--input", "$(location :control-grade-shadow-" + grade + ")", mode]
    layouts = {}
    fits = {"pg": pg}
    for key in ["fixed", "free"]:
        name = "jmh-round-" + key
        args = placement + ["--id", key]
        trials = []
        for i in range(4):
            trial = _run(name + "-" + str(i), "jmh_place", args + ["--seed", str(i)])
            trials += ["--trial", trial]
        layouts[key] = _run(name, "jmh_place", args + trials)
        fits[key] = _round_fits(targets, common, key, layouts[key])
    shortlist = _shortlist(targets, common, placement, layouts["fixed"], fits)
    args = ["--shortlist", shortlist, "--free", layouts["free"], "--fixed", layouts["fixed"]]
    for key in ["pg", "free", "fixed"] + ["round-" + str(i) for i in range(1, 7)]:
        args += ["--fits", key, fits[key]]
    first = _run("jmh-round-first", "jmh_round", args)
    refined = _shortlist(targets, common, placement, layouts["fixed"], fits, first)
    args = ["--previous", first, "--shortlist", refined]
    for i in range(7, 13):
        key = "round-" + str(i)
        args += ["--fits", key, fits[key]]
    decision = _run("jmh-round-decision", "jmh_round", args)
    replay = common + ["--validation", "$(location " + validation + ")", "--decision", decision]
    for grade, _ in targets:
        replay += ["--grades", "$(location :control-grade-shadow-" + grade + ")", "$(location :b22-validation-" + grade + ")"]
    result = ["--decision", decision, "--audit", audit]
    for lane, key in enumerate(["pg", "free", "fixed"] + ["round-" + str(i) for i in range(1, 13)]):
        args = replay + ["--id", key, "--lane", str(lane)]
        result += ["--replay", _run("jmh-replay-" + key, "jmh_replay", args)]
    generate(
        name = "pg01-jmh-round-study",
        args = result,
        outputs = {"report": "report.json", "summary": "summary.md", "html": "index.html", "selected": "selected.json"},
        tool = ":jmh_result_runner",
    )
    native.python_test(
        name = "pg01_jmh_round_browser_tests",
        srcs = ["tests/jmh_report_test.py"],
        base_module = "",
        env = _ENV | _BROWSER | {"STUDY_HTML": "$(location :pg01-jmh-round-study[html])"},
        deps = [":jmh_report"],
    )
    for name, prefix in [("primary", "control-grade-shadow-"), ("validation", "b22-validation-")]:
        source_tree(name = "jmh-" + name + "-grades", srcs = {g + ".exr": ":" + prefix + g for g, _ in targets})
    native.python_test(
        name = "pg01_jmh_round_export_tests",
        srcs = ["tests/jmh_export_test.py"],
        base_module = "",
        env = {
            "GENERATED": "$(location :pg01-jmh-round-study[selected])",
            "FROZEN": "$(location :pg01-jmh-rounded)",
        },
    )
    native.python_test(
        name = "pg01_jmh_round_replay_tests",
        srcs = ["tests/jmh_frozen_test.py"],
        base_module = "",
        env = _ENV | {
            "STUDY_SPEC": "$(location :pg01-jmh-rounded)",
            "STUDY_CHART": "$(location " + chart + ")",
            "STUDY_VALIDATION": "$(location " + validation + ")",
            "STUDY_PROFILE": "$(location :current_profile)",
            "STUDY_PRIMARY_GRADES": "$(location :jmh-primary-grades)",
            "STUDY_VALIDATION_GRADES": "$(location :jmh-validation-grades)",
        },
        deps = [":jmh_frozen"],
    )

def _comparison(targets, common, validation, audit, refits):
    prefix = "jmh-" if refits else "ok-"
    group = "pg01-jmh-" if refits else "pg01-oklch-"
    final = ["report-refits" if refits else "report", "--audit", audit]
    if refits:
        final += common + ["--validation", "$(location " + validation + ")"]
        for grade, _ in targets:
            final += ["--grades", "$(location :control-grade-shadow-" + grade + ")", "$(location :b22-validation-" + grade + ")"]
    searches = {}
    fits = {}
    scores = {}
    for space in (["cam", "oklch", "jmh"] if refits else _SPACES):
        identity = ["--space", space] + (["--study", "pg01-jmh-v1"] if refits else [])
        args = identity + common
        placements = []
        for layout in ["fixed", "refit"]:
            tag = space + "-" + layout
            search = []
            if layout == "refit":
                trials = []
                for seed in range(4):
                    name = prefix + "place-" + space + "-" + str(seed)
                    trials += ["--trial", _run(name, "ok_place", args + placements + ["--seed", str(seed)])]
                name = prefix + "layout-" + space
                selected = _run(name, "ok_place", identity + trials)
                searches[space + ".json"] = ":" + name + "[result]"
                search = ["--selection", selected]
                final += ["--selection", selected]
            for i, (grade, mode) in enumerate(targets):
                path = "$(location :control-grade-shadow-" + grade + ")"
                row = args + ["--grade", path, "--mode", mode, "--lane", str(i)]
                key = tag + "-" + grade
                fit = _run(prefix + "fit-" + key, "ok_train", row + search)
                fits[key + ".json"] = ":" + prefix + "fit-" + key + "[result]"
                if layout == "fixed":
                    placements += ["--input", path, mode, fit]
                    if refits:
                        continue
                score = _run(prefix + "score-" + key, "ok_score", row + search + [
                    "--fit", fit, "--validation", "$(location " + validation + ")",
                    "--validation-grade", "$(location :b22-validation-" + grade + ")",
                ])
                scores[key + ".json"] = ":" + prefix + "score-" + key + "[result]"
                final += ["--score", score]
    source_tree(name = group + "layouts", srcs = searches)
    source_tree(name = group + "fits", srcs = fits)
    source_tree(name = group + "validation", srcs = scores)
    generate(
        name = group + "study",
        args = final,
        outputs = {"report": "report.json", "summary": "summary.md", "html": "index.html"},
        tool = ":ok_study_runner",
    )

def _shadow_fit(targets, common, name, steps, slots, selection = None):
    # Limit simultaneous XLA processes even on a large worker. Each grade
    # can reuse its imports and compiled operations for several layouts.
    files = {}
    for batch in range(min(4, len(slots))):
        for lane, (grade, mode) in enumerate(targets):
            key = name + "-" + str(batch) + "-" + grade
            args = common + [
                "--grade", "$(location :control-grade-shadow-" + grade + ")", "--mode", mode,
                "--steps", str(steps), "--lane", str(9 * batch + lane),
            ]
            args += (["--selection", selection, "--slot"] if selection else ["--id"]) + slots[batch::4]
            _run(key, "jmh_trial", args)
            files[str(batch) + "-" + grade + ".json"] = ":" + key + "[result]"
    source_tree(name = name, srcs = files)
    return "$(location :" + name + ")"

def _shadows(targets, common, chart, validation):
    isolated = [
        "current", "t10", "t8p5", "t7", "t5", "auto-tangent", "auto-position", "toe",
        "d125", "d25", "d375", "d50", "s12", "s10", "s9p5", "s8", "s7", "l4p25", "l3p5",
        "disabled", "m9p5", "m8", "m7", "m6", "m5", "m4p25",
    ]
    first = _shadow_fit(targets, common, "jmh-shadow-isolated", 60, isolated)
    screen = _run("jmh-shadow-first", "jmh_shadow_select", ["--fits", first])
    combined = _shadow_fit(targets, common, "jmh-shadow-combined", 60, [str(i) for i in range(11)], screen)
    shortlist = _run("jmh-shadow-shortlist", "jmh_shadow_select", ["--fits", combined, "--first", screen])
    baseline = _shadow_fit(targets, common, "jmh-shadow-baseline", 500, ["current"])
    finals = _shadow_fit(targets, common, "jmh-shadow-finals", 500, [str(i) for i in range(8)], shortlist)
    grades = []
    for grade, _ in targets:
        grades += ["--grade", "$(location :control-grade-shadow-" + grade + ")"]
    decision = ["--shortlist", shortlist]
    for i in range(9):
        args = common + grades + ["--slot", str(i), "--fits", finals if i else baseline]
        if i:
            args += ["--shortlist", shortlist]
        decision += ["--model", _run("jmh-shadow-probes-" + str(i), "jmh_shadow_decision", args)]
    frozen = _run("jmh-shadow-decision", "jmh_shadow_decision", decision)
    replay = common + ["--validation", "$(location " + validation + ")", "--decision", frozen]
    for grade, _ in targets:
        replay += ["--grades", "$(location :control-grade-shadow-" + grade + ")", "$(location :b22-validation-" + grade + ")"]
    result = ["--decision", frozen, "--scenes", "$(location :jmh-shadow-scenes)"]
    result += ["--ablation", _run("jmh-shadow-frozen", "jmh_shadow_frozen", common + [
        "--validation", "$(location " + validation + ")", "--primary-grades", "$(location :jmh-primary-grades)",
        "--validation-grades", "$(location :jmh-validation-grades)",
    ])]
    for i in range(9):
        args = replay + ["--slot", str(i), "--lane", str(i)]
        result += ["--replay", _run("jmh-shadow-replay-" + str(i), "jmh_shadow_replay", args)]
    generate(
        name = "pg01-jmh-shadow-study",
        args = result,
        outputs = {"report": "report.json", "summary": "summary.md", "html": "index.html", "scenes": "scenes"},
        tool = ":jmh_shadow_result_runner",
    )
    native.python_test(
        name = "pg01_jmh_shadow_browser_tests",
        srcs = ["tests/jmh_shadow_report_test.py"],
        base_module = "",
        env = _ENV | _BROWSER | {"STUDY_HTML": "$(location :pg01-jmh-shadow-study)/index.html"},
        deps = [":jmh_shadow_report"],
    )

"""Cross-score the photo winners and study stage order under two independently fitted objectives."""
load("//build_defs:artifacts.bzl", "generate", "source_tree")

def order_study(targets, chart, validation_chart):
    _finalists(targets, chart, validation_chart)
    for report, suffix in [("study-shadow", ""), ("refined", "-refined")]:
        collect = []
        for grade, _ in targets:
            name = "alternatives-uniform" + suffix + "-" + grade
            generate(
                name = name,
                args = [
                    "--chart", "$(location " + chart + ")",
                    "--grade", "$(location :control-grade-shadow-" + grade + ")",
                    "--profile", "$(location :shadow_profile)",
                    "--study", "$(location :alternatives-" + report + ")",
                ],
                outputs = {"metrics": "metrics.json"},
                tool = ":alt_uniform_audit_runner",
            )
            collect.extend(["--result", "$(location :" + name + "[metrics])"])
        generate(
            name = "alternatives-uniform" + suffix,
            args = collect,
            outputs = {"report": "report.json", "summary": "summary.md"},
            tool = ":alt_uniform_audit_runner",
        )
    short, inputs = _screen(targets, chart)
    for phase, count, suffix in [("fit", 48, ""), ("refine", 8, "-refined")]:
        report = "alternatives-paired" + suffix
        trials = _fit(targets, inputs, short, phase, count)
        base = ["--selection", short]
        common = ["--chart", "$(location " + chart + ")"]
        for grade, mode in targets:
            args = _inputs(chart, grade, mode)
            common.extend(["--input", args[3], mode, args[7]])
        if phase == "refine":
            common.extend([
                "--validation", "$(location " + validation_chart + ")",
                "--validation-grades", "$(location :alternatives-validation-grades)",
                "--validation-profile", "$(location :weights-validation-chart[profile])",
            ])
        collect = []
        for batch, path in enumerate(trials):
            name = report + "-score-" + str(batch)
            generate(
                name = name,
                args = base + common + ["--batch", str(batch), "--trials", path],
                outputs = {"result": "result.json"},
                tool = ":alt_order_report_runner",
            )
            collect.extend(["--result", "$(location :" + name + "[result])"])
        generate(
            name = report,
            args = base + collect,
            outputs = {"report": "report.json", "summary": "summary.md", "selection": "selection.json"},
            tool = ":alt_order_report_runner",
        )
        short = "$(location :" + report + "[selection])"
        inputs = {grade: _inputs(chart, grade, mode) for grade, mode in targets}

def _inputs(chart, grade, mode):
    return [
        "--chart", "$(location " + chart + ")",
        "--grade", "$(location :control-grade-shadow-" + grade + ")",
        "--mode", mode,
        "--profile", "$(location :alternatives-profile-" + grade + "[profile])" if mode == "aces" else "$(location :shadow_profile)",
    ]

def _finalists(targets, chart, validation_chart):
    # Refit the complete photo shortlist with equal weights. The training
    # actions see only the selection, one graded chart and the source.
    lanes = {}
    base = ["--chart", "$(location " + chart + ")", "--selection", "$(location :alternatives-finalists[selection])"]
    common = base + [
        "--photo", "$(location :alternatives-refined[report])",
        "--validation", "$(location " + validation_chart + ")",
        "--validation-grades", "$(location :alternatives-validation-grades)",
        "--validation-profile", "$(location :weights-validation-chart[profile])",
    ]
    for grade, mode in targets:
        args = _inputs(chart, grade, mode)
        common.extend(["--input", args[3], mode, args[7]])
    collect = []
    for batch in range(9):
        prefix = "alternatives-final-" + str(batch)
        trials = {}
        for grade, mode in targets:
            name = prefix + "-" + grade
            cost, shard = min([(lanes.get(i, (0, None))[0], i) for i in range(32)])
            args = base + [
                "--grade", "$(location :control-grade-shadow-" + grade + ")",
                "--mode", mode,
                "--batch", str(batch),
                "--shard", str(shard),
            ]
            if shard in lanes:
                args.extend(["--previous", "$(location :" + lanes[shard][1] + "[done])"])
            generate(
                name = name,
                args = args,
                outputs = {"result": "result.json", "done": "done"},
                tool = ":alt_final_fit_runner",
            )
            trials[grade + ".json"] = ":" + name + "[result]"
            lanes[shard] = (cost + (2 if mode == "aces" else 1), name)
        source_tree(name = prefix, srcs = trials)
        generate(
            name = prefix + "-score",
            args = common + ["--batch", str(batch), "--trials", "$(location :" + prefix + ")"],
            outputs = {"result": "result.json"},
            tool = ":alt_final_report_runner",
        )
        collect.extend(["--result", "$(location :" + prefix + "-score[result])"])
    generate(
        name = "alternatives-final",
        args = collect,
        outputs = {"report": "report.json", "summary": "summary.md"},
        tool = ":alt_final_report_runner",
    )

def _run(name, args):
    generate(
        name = name,
        args = args,
        outputs = {"result": "result.json", "done": "done"},
        tool = ":alt_order_run_runner",
    )
    return "$(location :" + name + "[result])"

def _screen(targets, chart):
    photo = ["--photo-short", "$(location :alternatives-order-short[selection])"]
    previous = photo + [
        "--reference", "$(location :alternatives-reference-trials)",
        "--orders", "$(location :alternatives-orders-trials)",
    ]
    inputs = {}
    collect = []
    for i, (grade, mode) in enumerate(targets):
        args = _inputs(chart, grade, mode)
        sweep = _run("alternatives-paired-sweep-" + grade, ["sweep"] + previous + args + ["--shard", str(3 * i)])
        inputs[grade] = args + ["--sweep", sweep]
        collect.extend(["--result", sweep])
    screen = _run("alternatives-paired-sweep", ["sweep"] + photo + collect)
    base = ["short", "--selection", screen]
    collect = []
    for objective in ["photo", "uniform"]:
        for i in range(3):
            for grade, _ in targets:
                name = "alternatives-paired-short-" + grade + "-" + objective + "-" + str(i)
                args = base + inputs[grade] + photo + [
                    "--objective", objective, "--batch", str(i), "--shard", str(len(collect) // 2),
                ]
                collect.extend(["--result", _run(name, args)])
    short = _run("alternatives-paired-short", base + collect)
    return short, inputs

def _fit(targets, inputs, selection, phase, count):
    lanes = {}
    outputs = []
    for batch in range(count):
        prefix = "alternatives-paired-" + phase + "-" + str(batch)
        trials = {}
        for grade, mode in targets:
            name = prefix + "-" + grade
            cost, shard = min([(lanes.get(i, (0, None))[0], i) for i in range(32)])
            args = [phase] + inputs[grade] + [
                "--batch", str(batch), "--shard", str(shard), "--selection", selection,
            ]
            if shard in lanes:
                args.extend(["--previous", "$(location :" + lanes[shard][1] + "[done])"])
            _run(name, args)
            trials[grade + ".json"] = ":" + name + "[result]"
            lanes[shard] = (cost + (2 if mode == "aces" else 1), name)
        source_tree(name = prefix, srcs = trials)
        outputs.append("$(location :" + prefix + ")")
    return outputs

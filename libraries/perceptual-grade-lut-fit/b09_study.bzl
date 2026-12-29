"""B09. Matched S3 and Peak references, continuous placement and independent replay."""
load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate", "source_tree")
load(":b10_study.bzl", "b10_study")
load(":b11_study.bzl", "b11_study")
load(":b12_study.bzl", "b12_study")

def b09_study(targets, inputs, validation, training, reference):
    root = "results/control-study/b09/"
    phases = ["false", "singles", "cross", "placements", "fits", "trials", "replay", "long-fits", "long-trials", "long-replay"]
    frozen = phases.index(read_root_config("lut_fit", "b09_frozen", "false"))
    archive = ":b08-verdict[result]"
    short_archive = ":b08-short-verdict[result]"
    if read_root_config("lut_fit", "b08_frozen", "false") == "long-replay":
        native.export_file(name = "b09-archive", src = "results/control-study/b08/study/report.json", mode = "reference")
        archive = ":b09-archive"
        native.export_file(name = "b09-short-archive", src = "results/control-study/b08/short-study/report.json", mode = "reference")
        short_archive = ":b09-short-archive"
    history = ["--archive", "$(location " + archive + ")"]

    def checkpoint(phase, files):
        name = "b09-" + phase
        source_tree(name = name, srcs = files)
        if frozen >= phases.index(phase):
            name = "archived-" + name
            source_tree(name = name, srcs = {k: root + phase + "/" + k for k in files})
        return "$(location :" + name + ")"

    def action(label, args, tool):
        name = "b09-" + label
        generate(
            name = name,
            args = args,
            outputs = {"result": "result.json"},
            tool = ":b09_" + tool + "_runner",
        )
        return "$(location :" + name + "[result])"

    def screen(phase, count, args):
        files = {}
        for i in range(count):
            label = phase + "-" + str(i)
            action(label, training + args + ["--index", str(i), "--lanes", str(count)], "screen")
            files[str(i) + ".json"] = ":b09-" + label + "[result]"
        return checkpoint(phase, files)

    singles = screen("singles", 46, reference)
    refs = action("references", history, "starts")

    def fit_models(prefix, selected, starts, count, baseline = False):
        phases_used = {"fits": {}, "trials": {}}
        rows = {}
        for i in range(count):
            label = str(i)
            args = ["--selection", selected, "--starts", str(starts), "--index", label, "--lanes", str(count)]
            previous = []
            for phase in phases_used:
                name = "b09-" + prefix + phase + "-" + label
                generate(
                    name = name,
                    args = (inputs if baseline else training) + args + previous,
                    outputs = {grade: grade + ".json" for grade, _ in targets},
                    tool = ":b09_starts_runner" if baseline else ":b09_fit_runner",
                )
                phases_used[phase][label] = ":" + name
                if not baseline and frozen >= phases.index(prefix + phase):
                    name = "archived-" + name
                    source_tree(name = name, srcs = {
                        grade + ".json": root + prefix + phase + "/" + label + "/" + grade + ".json"
                        for grade, _ in targets
                    })
                previous = ["--trials", "$(location :" + name + ")"]
            name = "b09-" + prefix + "replay-" + label
            generate(
                name = name,
                args = validation + args + previous,
                outputs = {"result": "result.json"},
                tool = ":b08_replay_runner" if baseline else ":b09_replay_runner",
            )
            rows[label + ".json"] = ":" + name + "[result]"
        for phase, files in phases_used.items():
            source_tree(name = "b09-" + prefix + phase, srcs = files)
        if baseline:
            name = "b09-" + prefix + "replay"
            source_tree(name = name, srcs = rows)
            if read_root_config("lut_fit", "b09_refs", "false") == "true":
                source_tree(name = "archived-" + name, srcs = {k: root + prefix + "replay/" + k for k in rows})
                name = "archived-" + name
            return "$(location :" + name + ")"
        return checkpoint(prefix + "replay", rows)

    matched = fit_models("refs-", refs, 4, 2, baseline = True)

    # Optional A02 comparison, independent of B09 selection and ranking.
    a02 = ["--selection", "$(location :b08-a02-selection[result])"]
    grade_files = {grade: grade + ".json" for grade, _ in targets}
    generate(
        name = "b09-a02-fits",
        args = inputs + a02 + ["--a02", "--index", "0"],
        outputs = grade_files,
        tool = ":b09_starts_runner",
    )
    for stage, previous, data, outputs in [
        ("trials", "fits", inputs, grade_files),
        ("replay", "trials", validation, {"result": "result.json"}),
    ]:
        generate(
            name = "b09-a02-" + stage,
            args = data + a02 + ["--trials", "$(location :b09-a02-" + previous + ")"],
            outputs = outputs,
            tool = ":b08_a02_runner",
        )

    factors = ["--references", refs, "--singles", singles]
    proposals = action("proposals", factors, "search")
    cross = screen("cross", 24, reference + ["--proposals", proposals])
    factors += ["--cross", cross]
    finalists = action("finalists", factors, "search")
    placed = screen("placements", 12, ["--finalists", finalists])
    selected = action("selection", factors + ["--placements", placed], "search")
    rows = fit_models("", selected, 2, 18)

    def reaudit(label, extra):
        files = {}
        for i in range(2):
            part = label + "-" + str(i)
            action(part, inputs + ["--archive", "$(location " + short_archive + ")", "--index", str(i)] + extra, "references")
            files[str(i) + ".json"] = ":b09-" + part + "[result]"
        name = "b09-" + label
        source_tree(name = name, srcs = files)
        if read_root_config("lut_fit", "b09_" + label.replace("-", "_"), "false") == "true":
            name = "archived-" + name
            source_tree(name = name, srcs = {k: root + label + "/" + k for k in files})
        return "$(location :" + name + ")"

    short_refs = reaudit("short-refs", [])
    long_refs = reaudit("long-refs", ["--rows", matched])

    short_transport = action("short-transport", inputs + ["--references", short_refs], "transport")
    long_transport = action("long-transport", inputs + ["--references", long_refs], "transport")

    report = action("short-verdict", [
        "--archive", "$(location " + short_archive + ")", "--selection", selected,
        "--rows", rows, "--references", short_refs,
    ], "report")
    confirmation = action("confirmation", ["--short", report], "report")
    confirmed = fit_models("long-", confirmation, 4, 4)
    b10_study(targets, training, inputs, validation,
              ":archived-b09-long-trials-0" if frozen >= phases.index("long-trials") else ":b09-long-trials-0")
    b11_study(targets, training, inputs, validation)
    b12_study(targets, training, inputs, validation)
    generate(
        name = "b09-a02-comparison",
        args = [
            "--a02", "$(location :b09-a02-replay[result])",
            "--confirmed", confirmed,
            "--photos", "$(location :inputs-b06)",
        ],
        outputs = {"html": "index.html", "report": "report.json"},
        tool = ":b09_a02_runner",
    )
    final = action("verdict", history + [
        "--short", report, "--selection", confirmation, "--rows", confirmed, "--references", long_refs,
    ], "report")

    def publish(prefix, verdict, transport, lanes):
        data = action(prefix + "results", ["--base", verdict, "--transport", transport], "report")
        previews = []
        for i in range(lanes):
            part = action(prefix + "preview-" + str(i), [
                "--report", data, "--photos", "$(location :inputs-b06)", "--index", str(i), "--lanes", str(lanes),
            ], "view")
            previews.extend(["--preview", part])
        generate(
            name = "b09-" + prefix + "study",
            args = ["--report", data] + previews,
            outputs = {"report": "report.json", "summary": "summary.md", "html": "index.html"},
            tool = ":b09_view_runner",
        )

    publish("short-", report, short_transport, 10)
    publish("", final, long_transport, 6)

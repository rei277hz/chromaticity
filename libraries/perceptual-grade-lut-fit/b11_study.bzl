"""B11 photographic rounding on B10-008. Archive only completed study phases."""
load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate", "source_tree")

def b11_study(targets, training, inputs, validation):
    root = "results/control-study/"
    checkpoint = read_root_config("lut_fit", "b11_frozen", "false")
    phase = ["false", "source", "search", "selection", "fits", "trials", "replay"].index(checkpoint)
    baseline = ":b10-moderated-replay-8[result]"
    if phase:
        native.export_file(name = "b11-continuous", src = root + "b10/moderated-replay/8.json", mode = "reference")
        baseline = ":b11-continuous"
    continuous = ["--continuous", "$(location " + baseline + ")"]

    def collection(label, rows, frozen):
        name = "b11-" + label
        source_tree(name = name, srcs = rows)
        if frozen:
            name = "archived-" + name
            source_tree(name = name, srcs = {k: root + "b11/" + label + "/" + k for k in rows})
        return "$(location :" + name + ")"

    search = {}
    for i in range(2):
        name = "b11-search-" + str(i)
        generate(
            name = name,
            args = training + continuous + ["--index", str(i)],
            outputs = {"result": "result.json"},
            tool = ":b11_round_runner",
        )
        search[str(i) + ".json"] = ":" + name + "[result]"
    studies = collection("search", search, phase == 2)
    generate(
        name = "b11-selection",
        args = training + continuous + ["--studies", studies],
        outputs = {"result": "result.json"},
        tool = ":b11_round_runner",
    )
    chosen = ":b11-selection[result]"
    if phase >= 3:
        native.export_file(name = "archived-b11-selection", src = root + "b11/selection/result.json", mode = "reference")
        chosen = ":archived-b11-selection"
    selection = ["--selection", "$(location " + chosen + ")"]
    grade_files = {grade: grade + ".json" for grade, _ in targets}
    batches = {"fits": {}, "trials": {}}
    replays = {}
    for i in range(6):
        key = str(i)
        args = selection + ["--index", key, "--lanes", "6"]
        previous = []
        for step, data, frozen in [("fits", training, phase == 4), ("trials", inputs, phase == 5)]:
            name = "b11-" + step + "-" + key
            generate(name = name, args = data + args + previous, outputs = grade_files, tool = ":b11_fit_runner")
            batches[step][key] = ":" + name
            if frozen:
                name = "archived-" + name
                source_tree(name = name, srcs = {
                    path: root + "b11/" + step + "/" + key + "/" + path
                    for path in grade_files.values()
                })
            previous = ["--trials", "$(location :" + name + ")"]
        name = "b11-replay-" + key
        generate(
            name = name,
            args = validation + args + previous,
            outputs = {"result": "result.json"},
            tool = ":b11_fit_runner",
        )
        replays[key + ".json"] = ":" + name + "[result]"
    for step, files in batches.items():
        source_tree(name = "b11-" + step, srcs = files)
    rows = collection("replay", replays, phase >= 6)
    common = continuous + ["--rows", rows]
    fixed = read_root_config("lut_fit", "b10_frozen", "false") == "placements"
    generate(
        name = "b11-report",
        args = common + selection + [
            "--parent", "$(location :b10-parent)" if fixed else "$(location :b09-long-replay-0[result])",
            "--s3", "$(location :b10-s3)" if fixed else "$(location :b09-long-refs-0[result])",
            "--a02", "$(location :b10-a02)" if fixed else "$(location :b09-a02-replay[result])",
        ],
        outputs = {"report": "report.json", "summary": "summary.md", "selected": "selected.json"},
        tool = ":b11_report_runner",
    )
    generate(
        name = "b11-view",
        args = common + ["--report", "$(location :b11-report[report])"],
        outputs = {"html": "index.html"},
        tool = ":b11_view_runner",
    )
    source_tree(name = "b11-study", srcs = {
        "index.html": ":b11-view[html]",
        "report.json": ":b11-report[report]",
        "selected.json": ":b11-report[selected]",
        "summary.md": ":b11-report[summary]",
    })

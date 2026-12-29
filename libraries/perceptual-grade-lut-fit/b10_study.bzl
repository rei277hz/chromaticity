"""Independent continuous B10 readiness study using the frozen B09-024 training fits."""
load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate", "source_tree")

def b10_study(targets, training, inputs, validation, parent):
    files = {}
    for i in range(4):
        name = "b10-place-" + str(i)
        generate(
            name = name,
            args = training + ["--parent", "$(location " + parent + ")", "--index", str(i)],
            outputs = {"result": "result.json"},
            tool = ":b10_place_runner",
        )
        files[str(i) + ".json"] = ":" + name + "[result]"
    source_tree(name = "b10-placements", srcs = {k: files[k] for k in ("0.json", "1.json")})
    source_tree(name = "b10-curvature", srcs = {k: files[k] for k in ("2.json", "3.json")})
    root = "results/control-study/"
    checkpoint = read_root_config("lut_fit", "b10_frozen", "false")
    fixed = checkpoint == "placements" or checkpoint == "replay" or checkpoint.endswith("-replay")
    source_tree(name = "b10-all-placements", srcs = files)
    placed = ":b10-all-placements"
    if fixed:
        source_tree(name = "b10-placed", srcs = {
            k: root + "b10/" + ("placements/" if k in ("0.json", "1.json") else "curvature/") + k
            for k in files
        })
        placed = ":b10-placed"
    layout = ["--placements", "$(location " + placed + ")"]
    generate(
        name = "b10-selection",
        args = layout,
        outputs = {"result": "result.json"},
        tool = ":b10_fit_runner",
    )
    grade_files = {grade: grade + ".json" for grade, _ in targets}
    if fixed:
        for key, path in [
            ("parent", "long-replay/0.json"),
            ("s3", "long-refs/0.json"),
            ("a02", "a02-replay/result.json"),
        ]:
            native.export_file(name = "b10-" + key, src = root + "b09/" + path, mode = "reference")
    for title, starts, indices, lanes in [
        ("warm", 2, range(5), 5),
        ("cold", 4, [1, 3, 4], 5),
        ("guarded", 4, [6], 4),
        ("moderated", 4, [5, 7, 8], 4),
    ]:
        rows = {}
        for i in indices:
            args = [
                "--selection", "$(location :b10-selection[result])", "--index", str(i),
                "--lanes", str(lanes), "--starts", str(starts),
            ]
            if title == "moderated":
                args.append("--moderate")
            previous = []
            for step, data in [("fits", training + layout), ("trials", inputs), ("replay", validation)]:
                name = "b10-" + title + "-" + step + "-" + str(i)
                generate(
                    name = name,
                    args = data + args + previous,
                    outputs = {"result": "result.json"} if step == "replay" else grade_files,
                    tool = ":b10_replay_runner" if step == "replay" else ":b10_fit_runner",
                )
                previous = ["--trials", "$(location :" + name + ")"]
            rows[str(i) + ".json"] = ":" + name + "[result]"
        collection = "b10-" + title + "-replay"
        source_tree(name = collection, srcs = rows)
        if checkpoint in ("replay", title + "-replay"):
            collection = "archived-" + collection
            source_tree(name = collection, srcs = {k: root + "b10/" + title + "-replay/" + k for k in rows})
        generate(
            name = "b10-" + title,
            args = [
                "--rows", "$(location :" + collection + ")",
                "--parent", "$(location :b10-parent)" if fixed else "$(location :b09-long-replay-0[result])",
                "--s3", "$(location :b10-s3)" if fixed else "$(location :b09-long-refs-0[result])",
                "--a02", "$(location :b10-a02)" if fixed else "$(location :b09-a02-replay[result])",
            ],
            outputs = {"report": "report.json", "summary": "summary.md"},
            tool = ":b10_report_runner",
        )

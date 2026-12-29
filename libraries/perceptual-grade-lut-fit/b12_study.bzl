"""Continuous B12 study. Reuse completed phases without regenerating reference runs."""
load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate", "source_tree")

def b12_study(targets, training, inputs, validation):
    _b13_study(targets, inputs, validation)
    root = "results/control-study/b12/"
    phase = read_root_config("lut_fit", "b12_frozen", "false")
    frozen = ["false", "source", "selection", "fits", "trials", "replay", "coverage"].index(phase)
    continuous = ":b10-moderated-replay-8[result]"
    if frozen:
        native.export_file(name = "b12-continuous", src = "results/control-study/b10/moderated-replay/8.json", mode = "reference")
        continuous = ":b12-continuous"
    base = "$(location " + continuous + ")"
    result = {"result": "result.json"}
    generate(
        name = "b12-selection",
        args = training + ["--continuous", base],
        outputs = result,
        tool = ":b12_fit_runner",
    )
    chosen = ":b12-selection[result]"
    if frozen >= 2:
        native.export_file(name = "archived-b12-selection", src = root + "selection/result.json", mode = "reference")
        chosen = ":archived-b12-selection"
    grades = {grade: grade + ".json" for grade, _ in targets}
    batches = {"fits": {}, "trials": {}}
    rows = {}
    coverage = {}
    for i in range(4):
        key = str(i)
        row = continuous
        if i < 3:
            args = ["--index", key, "--lanes", "3", "--selection", "$(location " + chosen + ")"]
            prior = []
            for step, data in [("fits", training), ("trials", inputs)]:
                name = "b12-" + step + "-" + key
                generate(name = name, args = data + args + prior, outputs = grades, tool = ":b12_fit_runner")
                batches[step][key] = ":" + name
                if phase == step:
                    name = "archived-" + name
                    source_tree(name = name, srcs = {
                        path: root + step + "/" + key + "/" + path
                        for path in grades.values()
                    })
                prior = ["--trials", "$(location :" + name + ")"]
            name = "b12-replay-" + key
            generate(name = name, args = validation + args + prior, outputs = result, tool = ":b12_fit_runner")
            rows[key + ".json"] = ":" + name + "[result]"
            row = rows[key + ".json"]
            if frozen >= 5:
                name = "archived-" + name
                native.export_file(name = name, src = root + "replay/" + key + ".json", mode = "reference")
                row = ":" + name
        name = "b12-coverage-" + key
        generate(
            name = name,
            args = inputs[:2] + ["--row", "$(location " + row + ")", "--index", key, "--lanes", "4"],
            outputs = result,
            tool = ":b12_coverage_runner",
        )
        coverage[key + ".json"] = ":" + name + "[result]"
    for step, files in batches.items():
        source_tree(name = "b12-" + step, srcs = files)
    generate(
        name = "b12-ablation",
        args = inputs + ["--row", base, "--index", "0", "--lanes", "1", "--ablation"],
        outputs = result,
        tool = ":b12_coverage_runner",
    )
    args = ["--continuous", base]
    for step, files, threshold in [("replay", rows, 5), ("coverage", coverage, 6)]:
        name = "b12-" + step
        source_tree(name = name, srcs = files)
        if frozen >= threshold:
            name = "archived-" + name
            source_tree(name = name, srcs = {k: root + step + "/" + k for k in files})
        args += ["--rows" if step == "replay" else "--coverage", "$(location :" + name + ")"]
    a02 = ":b09-a02-replay[result]"
    b10 = read_root_config("lut_fit", "b10_frozen", "false")
    if b10 in ("placements", "replay") or b10.endswith("-replay"):
        a02 = ":b10-a02"
    generate(
        name = "b12-study",
        args = args + ["--ablation", "$(location :b12-ablation[result])", "--a02", "$(location " + a02 + ")"],
        outputs = {"report": "report.json", "summary": "summary.md"},
        tool = ":b12_report_runner",
    )

def _b13_study(targets, inputs, validation):
    preview = ["//products/perceptual-grade-blender:", "//products/perceptual-grade-blender/tools/reports:"]
    archive = {g + ".json": "results/control-study/b12/fits/2/" + g + ".json" for g, _ in targets}
    existing = native.glob(["results/control-study/b12/fits/2/*.json"])
    if not all([path in existing for path in archive.values()]):
        return
    source_tree(name = "b13-training-archive", srcs = archive)
    train = inputs + ["--archive", "$(location :b13-training-archive)"]
    variants = ["T12", "T9", "T13", "T12_C2"]
    placements = {}
    for variant in variants:
        name = "b13-place-" + variant
        generate(
            name = name,
            args = train + ["--variant", variant],
            outputs = {"result": "result.json"},
            tool = ":b13_place_runner",
        )
        placements[variant + ".json"] = ":" + name + "[result]"
    source_tree(name = "b13-placements", srcs = placements, visibility = preview)
    _b14_study(placements, train, validation)
    _b15_study(train, validation)
    _b16_study(train, validation)
    _b17_study(train, validation)
    _b18_study(train, validation)
    fits = {}
    for mode in ["free", "fixed"]:
        for variant in variants:
            key = variant + "-" + mode
            generate(
                name = "b13-fit-" + key,
                args = train + ["--variant", variant, "--transition", mode, "--placements", "$(location :b13-placements)"],
                outputs = {"result": "result.json"},
                tool = ":b13_fit_runner",
            )
            fits[key + ".json"] = ":b13-fit-" + key + "[result]"
    source_tree(name = "b13-fits", srcs = fits, visibility = preview)
    rows = []
    for variant in variants:
        name = "b13-replay-" + variant
        generate(
            name = name,
            args = validation + [
                "--variant", variant,
                "--placements", "$(location :b13-placements)",
                "--free", "$(location :b13-fit-" + variant + "-free[result])",
                "--fixed", "$(location :b13-fit-" + variant + "-fixed[result])",
            ],
            outputs = {"result": "result.json"},
            tool = ":b13_report_runner",
        )
        rows += ["--row", "$(location :" + name + "[result])"]
    generate(
        name = "b13-study",
        args = rows,
        outputs = {"result": "result.json"},
        tool = ":b13_report_runner",
        visibility = preview,
    )

def _b14_study(placements, train, validation):
    """Isolate removal of the shadow knot, then allow both remaining placements to move."""
    result = {"result": "result.json"}
    generate(
        name = "b14-place",
        args = train,
        outputs = result,
        tool = ":b14_place_runner",
    )
    source_tree(name = "b14-placements", srcs = placements | {"T14.json": ":b14-place[result]"})
    rows = []
    for variant, locations in [("matched", "b13-placements"), ("T14", "b14-placements")]:
        settings = ["--variant", variant, "--placements", "$(location :" + locations + ")"]
        fits = []
        for mode in ["free", "fixed"]:
            name = "b14-fit-" + variant + "-" + mode
            generate(
                name = name,
                args = train + settings + ["--transition", mode],
                outputs = result,
                tool = ":b14_fit_runner",
            )
            fits += ["--" + mode, "$(location :" + name + "[result])"]
        name = "b14-replay-" + variant
        generate(
            name = name,
            args = validation + settings + fits,
            outputs = result,
            tool = ":b14_report_runner",
        )
        rows += ["--row", "$(location :" + name + "[result])"]
    generate(
        name = "b14-study",
        args = rows + ["--baseline", "$(location :b13-replay-T12[result])"],
        outputs = {"result": "result.json", "summary": "summary.md"},
        tool = ":b14_report_runner",
    )
    generate(
        name = "b14-view",
        args = ["--study", "$(location :b14-study[result])"],
        outputs = {"html": "index.html"},
        tool = ":b14_view_runner",
    )

def _b16_study(train, validation):
    """Matched T17 fits without recomputing B15 placements or fits."""
    fits = []
    for path in ["baseline", "original", "shared"]:
        target = "b16-fit-" + path
        generate(
            name = target,
            args = train + ["--path", path],
            outputs = {"result": "result.json"},
            tool = ":b16_fit_runner",
        )
        fits += ["--" + path, "$(location :" + target + "[result])"]
    generate(
        name = "b16-study",
        args = validation + fits,
        outputs = {"result": "result.json", "summary": "summary.md"},
        tool = ":b16_report_runner",
    )
    generate(
        name = "b16-view",
        args = [
            "--study", "$(location :b16-study[result])",
            "--accuracy", "$(location :b16-cone-table[accuracy])",
        ],
        outputs = {"html": "index.html"},
        tool = ":b16_view_runner",
    )
    _path_preview("b16")

def _b17_study(train, validation):
    """Fit three distinct shoulders. B reuses A with different controls."""
    fits = []
    for model in ["A", "C", "D"]:
        for path in ["original", "shared"]:
            target = "b17-fit-" + model + "-" + path
            generate(
                name = target,
                args = train + ["--model", model, "--path", path],
                outputs = {"result": "result.json"},
                tool = ":b17_fit_runner",
            )
            fits += ["--fit", model, path, "$(location :" + target + "[result])"]
    generate(
        name = "b17-study",
        args = validation + ["--b16", "$(location :b16-study[result])"] + fits,
        outputs = {"result": "result.json", "summary": "summary.md"},
        tool = ":b17_report_runner",
    )
    generate(
        name = "b17-view",
        args = [
            "--study", "$(location :b17-study[result])",
            "--accuracy", "$(location :b16-cone-table[accuracy])",
        ],
        outputs = {"html": "index.html"},
        tool = ":b17_view_runner",
    )
    _path_preview("b17")

def _b18_study(train, validation):
    """Keep B16's blend and test three shapes, full Strength and bypass."""
    fits = []
    for family in ["power", "pivot", "tail", "full", "off"]:
        target = "b18-fit-" + family
        generate(
            name = target,
            args = train + ["--family", family],
            outputs = {"result": "result.json"},
            tool = ":b18_fit_runner",
        )
        fits += ["--fit", family, "$(location :" + target + "[result])"]
    for family in ["original", "power", "pivot", "tail"]:
        target = "b18-zero-" + family
        generate(
            name = target,
            args = train + ["--family", family, "--zero"],
            outputs = {"result": "result.json"},
            tool = ":b18_fit_runner",
        )
        fits += ["--zero", family, "$(location :" + target + "[result])"]
    generate(
        name = "b18-study",
        args = validation + ["--b16", "$(location :b16-study[result])", "--original", "$(location :b16-fit-original[result])"] + fits,
        outputs = {"result": "result.json", "summary": "summary.md"},
        tool = ":b18_report_runner",
    )
    generate(
        name = "b18-view",
        args = ["--study", "$(location :b18-study[result])"],
        outputs = {"html": "index.html"},
        tool = ":b18_view_runner",
    )
    _path_preview("b18")

def _b15_study(train, validation):
    """Differentiate Low Midtones placement from the choice of tangent control."""
    result = {"result": "result.json"}
    rows = []
    for variant in ["T12", "T15", "T16", "T17", "T17-matched"]:
        placement = "T15" if variant == "T17-matched" else variant
        if placement == variant and variant != "T12":
            generate(
                name = "b15-place-" + variant,
                args = train + ["--variant", variant],
                outputs = result,
                tool = ":b15_place_runner",
            )
            source_tree(name = "b15-placements-" + variant, srcs = {variant + ".json": ":b15-place-" + variant + "[result]"})
        locations = "b13-placements" if variant == "T12" else "b15-placements-" + placement
        settings = ["--variant", variant, "--placements", "$(location :" + locations + ")"]
        fits = []
        for mode in ["free", "fixed"]:
            name = "b15-fit-" + variant + "-" + mode
            generate(
                name = name,
                args = train + settings + ["--transition", mode],
                outputs = result,
                tool = ":b15_fit_runner",
            )
            fits += ["--" + mode, "$(location :" + name + "[result])"]
        name = "b15-replay-" + variant
        generate(
            name = name,
            args = validation + settings + fits,
            outputs = result,
            tool = ":b15_report_runner",
        )
        rows += ["--baseline" if variant == "T12" else "--row", "$(location :" + name + "[result])"]
    generate(
        name = "b15-study",
        args = rows + ["--historical", "$(location :b13-replay-T12[result])"],
        outputs = {"result": "result.json", "summary": "summary.md"},
        tool = ":b15_report_runner",
    )
    generate(
        name = "b15-view",
        args = ["--study", "$(location :b15-study[result])"],
        outputs = {"html": "index.html"},
        tool = ":b15_view_runner",
    )
    _path_preview("b15")

def _path_preview(study):
    generate(
        name = study + "-preview",
        args = [
            "--page", "$(location :" + study + "-view[html])",
            "--browser", "$(location //tools/web-build:chromium)",
            "--libs", "$(location :browser_libs[libraries])",
            "--fonts", "$(location //products/perceptual-grade-book/print:pdf_fonts)",
            "--node", "$(location //tools/web-build:node[binary])",
            "--npm", "$(location //tools/web-build:npm)",
        ],
        outputs = {"png": "overview.png"},
        tool = ":" + study + "_snapshot_runner",
    )

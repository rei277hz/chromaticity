"""PG-Repair-001. Named experimental Output variants and anonymous native-frame comparisons."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate")

_BASE = "color_tools.perceptual_grade_lut_fit.pg013_repair"
_PREFIX = "pg013-repair-"
_DIR = "src/pg013_repair/"

def _module(module, deps, runner = True):
    name = _PREFIX + module
    native.python_library(
        name = name,
        srcs = {module + ".py": _DIR + module + ".py"},
        base_module = _BASE,
        deps = deps,
    )
    if runner:
        native.python_binary(
            name = name + "-runner",
            main_module = _BASE + "." + module,
            deps = [":" + name],
        )

def _loc(name):
    return "$(location :" + _PREFIX + name + ")"

def _lanes(sources, stage, tool, extra):
    lanes = {}
    for i in range(26):
        name = _PREFIX + stage + "-" + str(i)
        args = [
            "--lane", str(i),
            "--color", "$(location :b19-color)",
            "--opendrt", "$(exe //libraries/perceptual-grade-lut-fit/b19_opendrt:host)",
        ] + extra
        for key, target in sources[i::26]:
            args.extend(["--input", key, "$(location " + target + ")"])
        generate(
            name = name,
            args = args,
            outputs = {"summary": "summary.json"},
            tool = ":" + _PREFIX + tool + "-runner",
        )
        lanes[str(i)] = ":" + name
    native.filegroup(name = _PREFIX + stage, srcs = lanes)

def pg013_repair(corpus, scores):
    _module("study", [], runner = False)
    _module("model", [":pg013_reference"])
    native.alias(name = _PREFIX + "evaluate", actual = ":" + _PREFIX + "model-runner")
    _module("frames", [":pg013-repair-model", ":pg013-repair-study", ":pg013-hue-coverage", ":b22_weights"])
    sources = [(k, corpus.sources[k]) for k in sorted(corpus.sources)] + [
        (name, ":pg013-hue-source-" + name)
        for name in ["aces-0062", "aces-0063", "aces-0070", "wide"]
    ]
    _lanes(sources, "screen", "frames", [])

    native.python_test(
        name = _PREFIX + "model-tests",
        srcs = ["tests/pg013_repair_model_test.py"],
        base_module = "",
        env = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"},
        deps = [":pg013-repair-model", ":pg013-repair-study"],
    )

    _module("select", [":pg013-repair-study"])
    generate(
        name = _PREFIX + "selection",
        args = [_loc("screen")],
        outputs = {"json": "selection.json", "report": "coverage.md"},
        tool = ":pg013-repair-select-runner",
    )

    _module("replay", [":pg013-repair-frames", ":pg013-hue-display_audit"])
    _lanes(sources, "replay-images", "replay", ["--selection", _loc("selection[json]")])

    _module("review", [":pg013-repair-study", ":pg-blind"])
    native.export_file(name = _PREFIX + "guide", src = _DIR + "guide.html")
    generate(
        name = _PREFIX + "packet",
        args = [
            "--guide", _loc("guide"),
            "--notices", "$(location :pg013-hue-notices)",
            "--selection", _loc("selection[json]"),
            "--renders", _loc("replay-images"),
        ],
        outputs = {"key": "key.json", "site": "site"},
        tool = ":pg013-repair-review-runner",
    )
    native.alias(name = _PREFIX + "site", actual = ":pg013-repair-packet[site]")

    _module("browser", [":pg013-hue-browser"])
    generate(
        name = _PREFIX + "preview",
        args = [
            "--node", "$(location //tools/web-build:node[binary])",
            "--npm", "$(location //tools/web-build:npm)",
            "--browser", "$(location //tools/web-build:chromium)",
            "--libraries", "$(location :browser_libs[libraries])",
            "--fonts", "$(location //products/perceptual-grade-book/print:pdf_fonts)",
            "--site", _loc("site"),
            "--key", _loc("packet[key]"),
        ],
        outputs = {"phone": "phone.png", "desktop": "desktop.png"},
        tool = ":pg013-repair-browser-runner",
    )

    _module("votes", [":pg013-repair-review", ":b27_hdr"])
    if scores:
        if len(scores) != 1:
            fail("Keep one PG-Repair-001 export in CSV or JSON")
        native.export_file(name = _PREFIX + "responses", src = scores[0], mode = "reference")
        generate(
            name = _PREFIX + "results",
            args = [_loc("packet[key]"), _loc("responses"), _loc("site")],
            outputs = {"json": "results.json", "report": "results.md"},
            tool = ":pg013-repair-votes-runner",
        )

    native.python_test(
        name = _PREFIX + "tests",
        srcs = ["tests/pg013_repair_test.py"],
        base_module = "",
        env = {
            "JAX_ENABLE_X64": "1",
            "JAX_PLATFORMS": "cpu",
            "OPENBLAS_NUM_THREADS": "1",
            "COLOR": "$(location :b19-color)",
            "OPENDRT": "$(exe //libraries/perceptual-grade-lut-fit/b19_opendrt:host)",
            "WIDE": "$(location :pg013-hue-source-wide)",
            "SCREEN": _loc("screen"),
            "KEY": _loc("packet[key]"),
            "SITE": _loc("site"),
            "PREVIEW": _loc("preview"),
        },
        deps = [":pg013-repair-select", ":pg013-repair-replay", ":pg013-repair-votes"],
    )

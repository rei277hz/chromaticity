"""PG-Hue-001. Opt-in geometry, display diagnostics and isolated public review."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate")
load(":b21_frames.bzl", "B21_ROOTS")

_BASE = "color_tools.perceptual_grade_lut_fit.pg013_hue"
_PREFIX = "pg013-hue-"
_DIR = "src/pg013_hue/"
_DISPLAY = [
    "--color", "$(location :b19-color)",
    "--opendrt", "$(exe //libraries/perceptual-grade-lut-fit/b19_opendrt:host)",
]
_LOOKS = ["off", "full", "bright", "dark", "early", "late"]
_GAMUTS = ["ap1", "rec709", "rec2020"]

def _module(module, deps, extra = [], runner = False):
    name = _PREFIX + module
    native.python_library(
        name = name,
        srcs = {p + ".py": _DIR + p + ".py" for p in [module] + extra},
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

def pg013_hue(scores):
    _module("charts", [":pg013_model"])
    _module("metrics", ["//third_party:numpy"])
    _module("render", [":pg013-hue-charts", ":review_render", ":b27_hdr"], runner = True)
    _module("display_audit", [":pg013-hue-render", ":pg013-hue-metrics"], ["pixels"], runner = True)
    _module("geometry", [":pg013-hue-charts", ":pg013-hue-metrics", ":pg013_gamut_rays"], runner = True)
    _module("review", [":pg013-hue-charts", ":pg-blind"], runner = True)
    _module("report", [":pg013-hue-charts", ":pg013-hue-metrics"], runner = True)
    _module("browser", [], runner = True)
    _module("votes", [], runner = True)

    measurements = {}
    for space in _GAMUTS:
        name = _PREFIX + "geometry-" + space
        generate(
            name = name,
            args = [space],
            outputs = {"report": "geometry.json", "curves": "curves.npz"},
            tool = ":pg013-hue-geometry-runner",
        )
        measurements[space] = ":" + name

    renders = []
    for space in ("ap1", "rec709"):
        for look in _LOOKS:
            label = space + "-" + look
            generate(
                name = _PREFIX + label,
                args = _DISPLAY + [space, look],
                outputs = {"metadata": "metadata.json"},
                tool = ":pg013-hue-render-runner",
            )
            renders.append(_loc(label))
            name = _PREFIX + "display-" + label
            generate(
                name = name,
                args = _DISPLAY + [space, look, "--renders", _loc(label)],
                outputs = {"report": "display.json", "curves": "display.npz"},
                tool = ":pg013-hue-display_audit-runner",
            )
            measurements[label] = ":" + name

    native.export_file(name = _PREFIX + "viewer", src = _DIR + "guide.html")
    generate(
        name = _PREFIX + "packet",
        args = ["--template", _loc("viewer")] + renders,
        outputs = {"key": "key.json", "site": "site"},
        tool = ":pg013-hue-review-runner",
    )
    native.alias(name = _PREFIX + "site", actual = ":pg013-hue-packet[site]")
    native.filegroup(name = _PREFIX + "measurements", srcs = measurements)
    generate(
        name = _PREFIX + "audit",
        args = [_loc("measurements"), _loc("packet[key]")],
        outputs = {"summary": "summary.json", "report": "report.md"},
        tool = ":pg013-hue-report-runner",
    )
    browser = [
        "--node", "$(location //tools/web-build:node[binary])",
        "--npm", "$(location //tools/web-build:npm)",
        "--browser", "$(location //tools/web-build:chromium)",
        "--libraries", "$(location :browser_libs[libraries])",
        "--fonts", "$(location //products/perceptual-grade-book/print:pdf_fonts)",
    ]
    generate(
        name = _PREFIX + "preview",
        args = browser + ["--site", _loc("site"), "--key", _loc("packet[key]")],
        outputs = {"phone": "phone.png", "desktop": "desktop.png"},
        tool = ":pg013-hue-browser-runner",
    )
    if scores:
        if len(scores) != 1:
            fail("Keep one PG-Hue-001 score export (CSV or JSON)")
        native.export_file(name = _PREFIX + "responses", src = scores[0], mode = "reference")
        generate(
            name = _PREFIX + "results",
            args = [_loc("packet[key]"), _loc("responses")],
            outputs = {"json": "results.json", "report": "results.md"},
            tool = ":pg013-hue-votes-runner",
        )

    native.python_test(
        name = _PREFIX + "tests",
        srcs = ["tests/pg013_hue_test.py"],
        base_module = "",
        env = {
            "JAX_ENABLE_X64": "1",
            "JAX_PLATFORMS": "cpu",
            "OPENBLAS_NUM_THREADS": "1",
            "MODEL": "$(location :pg013-rounded)",
            "COLOR": "$(location :b19-color)",
            "KEY": _loc("packet[key]"),
            "SITE": _loc("site"),
            "PREVIEW": _loc("preview"),
            "AUDIT": _loc("audit"),
        },
        deps = [
            ":pg013-hue-display_audit",
            ":pg013-hue-geometry",
            ":pg013-hue-review",
            ":pg013-hue-votes",
        ],
    )

    _module("aces", [":pg013-hue-display_audit", "//third_party:pillow"], runner = True)
    generate(
        name = _PREFIX + "aces-trace",
        args = _DISPLAY + [_loc("audit[summary]")],
        outputs = {"report": "aces.md", "summary": "aces.json", "plot": "blue.png", "hdr": "blue-hdr.png"},
        tool = ":pg013-hue-aces-runner",
    )

    # Public diagnostics use unmodified EXRs, with no access to the blind key.
    sources = []
    for name, url, digest in [
        (
            "aces-0062",
            B21_ROOTS["ACES"] + "ACES_OT_VWG_SampleFrames.0062.exr",
            "e7dbd4ca7fbb5e72e295fcbcce1514af428f4bc729f246622d99c35247164398",
        ),
        (
            "aces-0063",
            B21_ROOTS["ACES"] + "ACES_OT_VWG_SampleFrames.0063.exr",
            "403340573606c977be27294fd38eced579d47bc1f5cbc6cceef0387c0a07f58d",
        ),
        (
            "aces-0070",
            B21_ROOTS["ACES"] + "ACES_OT_VWG_SampleFrames.0070.exr",
            "82f3b5f9dc3e3337a80d2e1960794ba6120d17092aeeb9b6ffb3e2cab3082cb9",
        ),
        (
            "xy",
            "https://raw.githubusercontent.com/ampas/aces-vwg-gamut-mapping-2020/960b8d85d643e323c2ac83e354a41faba357324b/model/docs/images/cie_1931_xy_chromaticity_diagram_plots/cie_1931_xy_colorwheel_acescg.exr",
            "6001715ba041972df80b3026687458464cd7da88d0755e9eb39a64589a797915",
        ),
        (
            "wide",
            "https://raw.githubusercontent.com/AcademySoftwareFoundation/openexr-images/e38ffb0790f62f05a6f083a6fa4cac150b3b7452/TestImages/WideColorGamut.exr",
            "7140e9262ff518215e610fc5d4584ae470e50f8b0e7f21eb403f5b1684a33101",
        ),
    ]:
        label = "source-" + name
        native.http_file(name = _PREFIX + label, out = name + ".exr", sha256 = digest, urls = [url])
        sources.extend(["--input", name, _loc(label)])
    _module("coverage", [":pg013-hue-render", ":b21_render", "//third_party/lut-fit:openexr"], runner = True)
    native.export_file(name = _PREFIX + "notices", src = _DIR + "NOTICES.txt")
    generate(
        name = _PREFIX + "inputs",
        args = _DISPLAY + ["--notices", _loc("notices")] + sources,
        outputs = {
            "report": "inputs.md",
            "summary": "inputs.json",
            "preview": "charts.png",
            "images": "images",
            "notices": "NOTICES.txt",
        },
        tool = ":pg013-hue-coverage-runner",
    )

    native.python_test(
        name = _PREFIX + "diagnostic-tests",
        srcs = ["tests/pg013_hue_diagnostic_test.py"],
        base_module = "",
        env = {
            "INPUTS": _loc("inputs"),
            "TRACE": _loc("aces-trace"),
            "REPAIR": _loc("repair-design[metrics]"),
            "JAX_ENABLE_X64": "1",
            "JAX_PLATFORMS": "cpu",
            "COLOR": "$(location :b19-color)",
            "OPENBLAS_NUM_THREADS": "1",
        },
        deps = [":pg013-hue-display_audit", ":pg013-hue-repair"],
    )

    _module("repair", [":pg013-hue-coverage"], runner = True)
    native.export_file(name = _PREFIX + "repair-template", src = _DIR + "repair.html")
    generate(
        name = _PREFIX + "repair-design",
        args = ["--template", _loc("repair-template")] + [
            arg
            for source in ("wide", "aces-0062", "aces-0063", "aces-0070")
            for arg in ("--input", source, _loc("source-" + source))
        ],
        outputs = {"report": "repair.md", "metrics": "metrics.json", "explorer": "index.html"},
        tool = ":pg013-hue-repair-runner",
    )
    generate(
        name = _PREFIX + "repair-preview",
        args = browser + ["--site", _loc("repair-design"), "--design"],
        outputs = {"phone": "phone.png", "desktop": "desktop.png"},
        tool = ":pg013-hue-browser-runner",
    )

"""PG 0.1.1 half-stop sweep, independent of the production fit targets."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate", "source_tree")
load(":review.bzl", "review_runner")

_CONFIRM = [0, 15, 16, 17, 18, 19, 20]
_CHECK = []

def _report(name, batches, screen_only):
    generate(
        name = name,
        args = (["--screen-only"] if screen_only else []) + batches,
        outputs = {"json": "result.json", "summary": "summary.md"},
        tool = ":pg011_shadows_report_runner",
    )

def pg011_shadows(targets, chart, validation):
    review_runner("pg011_shadows_fit", [":pg012_fit", ":jmh_train"])
    review_runner("pg011_shadows_report", [":pg012_spec"])
    native.python_test(
        name = "pg011_shadows_tests",
        srcs = ["tests/pg011_shadows_test.py"],
        base_module = "",
        env = {
            "JAX_ENABLE_X64": "1",
            "JAX_PLATFORMS": "cpu",
            "OPENBLAS_NUM_THREADS": "1",
            "SEEDS": "$(location :pg012_parity_controls)",
        },
        deps = [":pg011_shadows_fit", ":pg011_shadows_report"],
    )
    targets = targets + [("ev0-2383fix", "aces")]
    if len(targets) != 9 or not all([
        native.glob(["grades/shadow-256/" + grade + ".exr"]) and native.glob(["grades/validation-512/" + grade + ".exr"])
        for grade, _ in targets
    ]):
        return
    batches = []
    for stage, indices in [("screen", range(23)), ("confirm", _CONFIRM), ("check", _CHECK)]:
        for index in indices:
            prefix = "pg011-shadows-" + stage + "-" + str(index)
            files = {}
            for i, (grade, mode) in enumerate(targets):
                name = prefix + "-" + grade
                neighbors = []
                if stage == "check":
                    for other in (index - 1, index + 1):
                        target = ":pg011-shadows-confirm-" + str(other) + "-" + grade
                        neighbors += ["--neighbor", "$(location " + target + "[result])"]
                generate(
                    name = name,
                    args = [
                        "--chart", "$(location " + chart + ")",
                        "--grade", "$(location :control-grade-shadow-" + grade + ")",
                        "--profile", "$(location :current_profile)",
                        "--validation", "$(location " + validation + ")",
                        "--validation-grade", "$(location :b22-validation-" + grade + ")",
                        "--seeds", "$(location :pg012_parity_controls)",
                        "--mode", mode,
                        "--stage", stage,
                        "--index", str(index),
                        "--lane", str(9 * (index % 4) + i),
                    ] + neighbors,
                    outputs = {"result": "result.json"},
                    tool = ":pg011_shadows_fit_runner",
                )
                files[grade + ".json"] = ":" + name + "[result]"
            source_tree(name = prefix, srcs = files)
            batches += ["--batch", stage, str(index), "$(location :" + prefix + ")"]
        if stage == "screen":
            _report("pg011-shadows-screen", batches, True)
    _report("pg011-shadows", batches, False)

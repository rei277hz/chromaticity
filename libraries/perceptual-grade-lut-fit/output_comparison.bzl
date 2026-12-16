"""Build large fits in sequence on the shared remote executor."""

def _after(ctx, previous, variant, fit):
    staged = ctx.actions.declare_output(variant, dir = True)

    def stage(context, _artifacts, outputs):
        context.actions.copy_dir(outputs[staged], fit)

    # Resolve the next independent fit only after its predecessor has finished.
    # The fit itself stays cacheable and can still be built individually.
    ctx.actions.dynamic_output(
        dynamic = [previous.project("report.json")],
        inputs = [],
        outputs = [staged.as_output()],
        f = stage,
    )
    return staged

def _comparison_impl(ctx):
    fits = {}
    previous = None
    for variant, fit in ctx.attrs.fits.items():
        previous = fit if previous == None else _after(ctx, previous, variant, fit)
        fits[variant] = previous
    summary = ctx.actions.declare_output("summary", dir = True)
    ctx.actions.run(
        cmd_args(
            ctx.attrs.tool[RunInfo],
            "--reports",
            [fit.project("report.json") for fit in fits.values()],
            "--output-dir",
            summary.as_output(),
        ),
        category = "compare_output",
    )
    files = {"report": "comparison.json", "results": "results.md"}
    tree = ctx.actions.copied_dir("output", fits | {name: summary.project(name) for name in files.values()})
    return [DefaultInfo(
        default_output = tree,
        sub_targets = {key: [DefaultInfo(default_output = tree.project(name))] for key, name in files.items()},
    )]

output_comparison = rule(
    impl = _comparison_impl,
    attrs = {
        "fits": attrs.dict(attrs.string(), attrs.source()),
        "tool": attrs.exec_dep(providers = [RunInfo]),
    },
)

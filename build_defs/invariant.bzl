"""Source-bound shared Invariant proofs and external package evidence."""

InvariantProofInfo = provider(fields = {
    "proof": provider_field(Artifact),
    "inputs": provider_field(Artifact),
    "runtime_source": provider_field(str),
})

def _proof_impl(ctx):
    inventory = ctx.actions.write_json("inventory.json", {
        "version": 1,
        "properties": sorted(ctx.attrs.required_properties),
        "witnesses": sorted(ctx.attrs.required_witnesses),
        "mutations": sorted(ctx.attrs.required_mutations),
    })
    inputs = ctx.actions.copied_dir("inputs", {
        "source.py": ctx.attrs.source,
        "proof.py": ctx.attrs.requirements,
        "inventory.json": inventory,
        "verifier": ctx.attrs.verifier_sources[DefaultInfo].default_outputs[0],
        "solver/z3.whl": ctx.attrs.solver[DefaultInfo].default_outputs[0],
    })
    args = cmd_args(
        ctx.attrs.verifier[RunInfo],
        ctx.attrs.source,
        ctx.attrs.requirements,
        "--policy-module",
        ctx.attrs.policy_module,
        "--input-closure",
        inputs,
        "--timeout-ms",
        str(ctx.attrs.timeout_ms),
    )
    for flag, names in [
        ("--require-property", ctx.attrs.required_properties),
        ("--require-witness", ctx.attrs.required_witnesses),
        ("--require-mutation", ctx.attrs.required_mutations),
    ]:
        for name in names:
            args.add(flag, name)
    # Only the assembled proof provides package evidence. Development
    # targets do not depend on mutation jobs or on a successful full build.
    base = _run(ctx, args, "base")
    gate = base.project("result.json")
    parts = cmd_args("--base", base)
    for name in sorted(ctx.attrs.required_mutations):
        shard = _run(ctx, args, "mutate", name, ["--base", gate, "--mutation", name])
        parts.add("--part", shard)
    # Timings are useful for profiling but must not invalidate the package.
    timings = ctx.actions.declare_output("timings.json")
    parts.add("--timings-output", timings.as_output())
    output = _run(ctx, args, "assemble", extra = parts)
    return [DefaultInfo(default_output = output, sub_targets = {
        "check": [DefaultInfo(default_output = _run(ctx, args, "check"))],
        "focus": [DefaultInfo(default_output = _run(ctx, args, "focus", extra = ["--focus", ctx.attrs.focus]))],
        "inventory": [DefaultInfo(default_output = _run(ctx, args, "inventory").project("inventory.txt"))],
        "timings": [DefaultInfo(default_output = timings)],
        "receipt": [DefaultInfo(default_output = output.project("receipt.json"))],
        "report": [DefaultInfo(default_output = output.project("report.json"))],
        "inputs": [DefaultInfo(default_output = inputs)],
    }), InvariantProofInfo(
        proof = output,
        inputs = inputs,
        runtime_source = ctx.attrs.runtime_source,
    )]

def _run(ctx, args, mode, name = None, extra = []):
    output = ctx.actions.declare_output(mode if name == None else "mutate/" + name, dir = True)
    ctx.actions.run(
        cmd_args(args, "--mode", mode, "--output", output.as_output(), extra),
        category = "invariant_" + mode,
        identifier = name or ctx.label.name,
    )
    return output

invariant_proof = rule(impl = _proof_impl, attrs = {
    "source": attrs.source(),
    "policy_module": attrs.string(),
    "focus": attrs.string(default = read_root_config("invariant", "focus", "")),
    "requirements": attrs.source(),
    "required_properties": attrs.list(attrs.string(), default = []),
    "required_witnesses": attrs.list(attrs.string(), default = []),
    "required_mutations": attrs.list(attrs.string(), default = []),
    "runtime_source": attrs.string(),
    "timeout_ms": attrs.int(default = 10000),
    "verifier": attrs.exec_dep(default = "//libraries/invariant:verifier", providers = [RunInfo]),
    "verifier_sources": attrs.dep(default = "//libraries/invariant:verifier_sources"),
    "solver": attrs.dep(default = "//third_party:z3-solver_wheel"),
})

def require_proof_files(inventory):
    """Match every local proof to one flat key in proofs/inventory.bzl."""
    expected = {}
    for key in inventory:
        if not key or "/" in key or "\\" in key:
            fail("Expected a flat proof key in proofs/inventory.bzl, got {!r}".format(key))
        expected[key] = "proofs/" + key + "_proof.py"

    # Search recursively so moving a proof into a subdirectory cannot hide it.
    paths = glob(["proofs/**/*_proof.py"])
    missing = sorted([path for path in expected.values() if path not in paths])
    extra = sorted([path for path in paths if path not in expected.values()])
    if missing or extra:
        fail("Proof files differ from proofs/inventory.bzl. Missing {}, unregistered {}".format(missing, extra))
    return expected

def invariant_proofs(inventory, runtime_prefix = "", target_format = "proof_{}"):
    """Declare the reviewed proofs for src/ and return their labels in inventory order."""
    files = require_proof_files(inventory)
    labels = []
    for key, required in inventory.items():
        name = target_format.format(key)
        source = required["runtime_source"]
        invariant_proof(
            name = name,
            policy_module = "src." + source.removesuffix(".py").replace("/", "."),
            required_mutations = required["mutations"],
            required_properties = required["properties"],
            required_witnesses = required["witnesses"],
            requirements = files[key],
            runtime_source = runtime_prefix + source,
            source = "src/" + source,
            visibility = ["PUBLIC"],
        )
        labels.append(":" + name)
    return labels

def _bundle_impl(ctx):
    files, manifest = {}, {}
    names = []
    for dependency in ctx.attrs.deps:
        info = dependency[InvariantProofInfo]
        name = str(dependency.label)
        if name in names:
            fail("Duplicate proof dependency: " + name)
        names.append(name)
        prefix = str(len(manifest))
        manifest[name] = {
            "path": prefix,
            "runtime_source": info.runtime_source,
        }
        files[prefix + "/proof"] = info.proof
        files[prefix + "/inputs"] = info.inputs
    files["manifest.json"] = ctx.actions.write_json("manifest.json", {"version": 2, "machines": manifest})
    return [DefaultInfo(default_output = ctx.actions.copied_dir("evidence", files))]

invariant_bundle = rule(impl = _bundle_impl, attrs = {
    "deps": attrs.list(attrs.dep(providers = [InvariantProofInfo])),
})

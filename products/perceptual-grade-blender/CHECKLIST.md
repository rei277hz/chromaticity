# Output Gizmo implementation checklist

- [x] Bind Gamut Compression, Protection, Compression Reach, Compression Density and Clip Negative to the consuming node.
- [x] Dim and lock the three sliders when compression is off. Cancel an active drag on disable.
- [x] Apply forward-only scene compression once after the Grade or composed Stack.
- [x] Load the PG 0.1.4 JMh capacity for each of the three scene gamuts.
- [x] Compare actual scene RGB before and after Output for Affected Only.
- [x] Keep the xy plot, working-space label and controls available on empty Stacks.
- [x] Preserve alpha and restore normal viewing before save, bake and render.
- [x] Reconcile the packed cone table and preserve independent node settings
  through ownership conversion and bake invalidation.

See the [design](GOAL.md), [implementation](docs/kernel/OUTPUT.md) and
[interaction guide](docs/GIZMO_DESIGN.md).

## Verification commands

Read root `AGENTS.md`. Use only Buck2 remote execution for build, tests and
proofs. Keep validation scoped to this extension. The fixed formatter runner
is the sole exception. Do not run Python tests, Blender, scripts or other
validators directly.

```sh
buck2 test --remote-only --keep-going \
  //products/perceptual-grade-blender/tests:{output,preparation,stack_cpu,stack_gpu,vectorscope,installed,installed_lts,installed_animation,installed_animation_lts,localization,architecture,policy_gesture,policy_coverage,package} \
  //products/perceptual-grade-blender/tests:{vectorscope_native,localization_installed,localization_installed_lts} \
  //products/perceptual-grade-blender/tests:template_parity_{shader,compositor}_{grade,stack}
buck2 run //tools/ci:format --
buck2 build --remote-only --show-output \
  '//products/perceptual-grade-blender:extension[zip]' \
  //products/perceptual-grade-blender:{verify_policies,pg01_proof}
sl status
```

Use Bash for brace expansion. If formatting needs changes, use the approved
`buck2 run //tools/ci:format -- --fix` runner and rerun the affected checks.
Keep all validation scoped to this extension.

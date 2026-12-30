# Perceptual Grade User Manual for Blender and DaVinci Resolve

In Blender, you can share a
Grade between Shader and Compositor nodes, animate a node-owned Grade, or
combine multiple Grades in a Stack. In DaVinci Resolve, use a single DCTL
node for the PG 0.1.1 model. The [Technical Report](https://rei277hz.github.io/perceptual-grade/technical/en/index.html)
describes the shared model and its host implementations. PG 0.1.1 names
the grading model. Both products retain version 0.2.0.

<div class="download-grid">
<a class="download primary" href="downloads/perceptual_grade-v0.1.0-alpha.zip"><strong>Blender extension</strong><span>Latest published snapshot · ZIP</span></a>
<a class="download" href="downloads/perceptual_grade_dctl-v0.1.0-alpha.zip"><strong>DaVinci Resolve DCTL</strong><span>Latest published snapshot · ZIP</span></a>
</div>

The links provide the latest published packages. This manual follows current
source and may describe controls added after those package snapshots.

Begin with [installation and node connections](guide/install.md), then follow
the [workflow for your host](guide/workflow.md). In Blender, set white balance and exposure
in **Linear**, adjust hues in **Warp**, and set the tone landmarks in **Tone**.
Use **Black Level**, **Toning**, **Appearance**, and **Output** to refine the result.

The [reference chapters](https://rei277hz.github.io/perceptual-grade/technical/en/index.html)
explain the mathematics of the grading stages. The [Blender runtime policy chapter](https://rei277hz.github.io/perceptual-grade/technical/en/development/policies.html)
documents runtime publication, failure handling, and bake behavior.

See [credits](reference/credits.md) for model and implementation references,
and [license](reference/license.md) for licensing.

# Perceptual Grade 用户手册（Blender 与 DaVinci Resolve）

在 Blender 中，可以让着色器与合成器节点共享一个
Grade，为节点自有 Grade 制作动画，或用调色栈组合多个 Grade。在 DaVinci Resolve 中，
一个 Perceptual Grade DCTL 节点即可执行 PG 0.1.1 调色。[技术报告](https://rei277hz.github.io/perceptual-grade/technical/en/index.html)
介绍共享的调色模型及其在宿主软件中的实现。PG 0.1.1 是调色模型的代号，两个产品的版本号仍为 0.2.0。

<div class="download-grid">
<a class="download primary" href="downloads/perceptual_grade-v0.1.0-alpha.zip"><strong>Blender 扩展</strong><span>最新已发布快照 · ZIP</span></a>
<a class="download" href="downloads/perceptual_grade_dctl-v0.1.0-alpha.zip"><strong>DaVinci Resolve DCTL</strong><span>最新已发布快照 · ZIP</span></a>
</div>

下载链接提供最新已发布的软件包。本手册按当前源代码介绍各项控件，部分控件可能在这些软件包快照之后加入。

请从[安装与节点连接](guide/install.md)开始，再阅读[调色流程](guide/workflow.md)。
在 Blender 中，用 **Linear** 处理曝光、白平衡和颜色关系，在 **Warp** 中调整色相，
在 **Tone** 中设置影调锚点，再使用 **Black Level**、**Toning**、**Appearance** 和 **Output**
细化结果。

[参考章节](https://rei277hz.github.io/perceptual-grade/technical/en/index.html)讲解调色阶段的数学模型。
[Blender 运行时策略章节](https://rei277hz.github.io/perceptual-grade/technical/en/development/policies.html)记录运行时发布、
故障处理和烘焙行为。

模型和实现参考见[致谢](reference/credits.md)，许可信息见[许可证](reference/license.md)。

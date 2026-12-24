# 在 Blender 或 Resolve 中调色

## Blender

Grade 按 **Linear → Warp → Tone → Adaptance → Appearance → Output** 的顺序处理颜色。
**Linear** 设置曝光和白平衡；**Warp** 调整选择性色相；**Tone** 设置明度曲线；
**Adaptance** 按明度为颜色着色；**Appearance** 塑造彩度；**Output** 可将负通道值裁切为零，也可在通道值降至零之前开始平滑压缩。

先确认输入已正确解码，再设置 Linear 中的曝光与白平衡。在 Warp 中调整需要的色相，
随后依据图像动态范围设置 Tone 锚点。最后调整 Adaptance、Appearance 和 Output，
并同时观察中性色、肤色与高彩度颜色。Grade 是全局变换，无法补偿局部光照或错误的
输入色彩配置。

## DaVinci Resolve

在一个节点上使用 **Perceptual Grade** DCTL。默认的**开放正向**模式在重置后原样传递
带符号的 XYZ。先调整线性参数、色相和密度，再设置色调与黑位。用五个明度锚点调色，
再调整饱和度和彩度压缩。开放调色的最后一步是按色相调整曝光。

要还原开放调色，将参数复制到另一个节点并选择**开放逆向**。只要参数可逆，就能撤销包括
线性变换在内的完整调色。需要在最后限制色域时，可选择正向 ACEScg AP1、Rec.2020 或
Rec.709 模式。三种模式均输出线性 XYZ D65。裁切会丢失信息，逆向变换无法将其恢复。

比较调色版本时，保持曝光、视图变换和输入解码方式一致。场景线性值可以高于
显示白；应通过预期的显示变换判断，而不是截断源高光。

接下来阅读 [Linear](linear.md)、[Tone](tone.md) 和
[Warp、Adaptance、Appearance 与 Output](color.md)。

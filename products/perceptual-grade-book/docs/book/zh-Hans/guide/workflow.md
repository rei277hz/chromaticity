# 按六个阶段调色

Grade 按 **Linear → Warp → Tone → Adaptance → Appearance → Output** 的顺序处理颜色。
**Linear** 设置曝光和白平衡；**Warp** 调整选择性色相；**Tone** 设置明度曲线；
**Adaptance** 按明度为颜色着色；**Appearance** 塑造彩度；**Output** 可将负通道值裁切为零，也可在通道值降至零之前开始平滑压缩。

先确认输入已正确解码，再设置 Linear 中的曝光与白平衡。在 Warp 中调整需要的色相，
随后依据图像动态范围设置 Tone 锚点。最后调整 Adaptance、Appearance 和 Output，
并同时观察中性色、肤色与高彩度颜色。Grade 是全局变换，无法补偿局部光照或错误的
输入色彩配置。

在 Resolve 中，Cone Warp、Cone Tone、Cone Adaptation 和 Cone Appearance 的**方向**
默认为**正向**。要在锥体响应空间中撤销这四项调整，在 XYZ Output 前按 Appearance、
Adaptation、Tone、Warp 的顺序插入原节点的副本。保留各节点原有的参数，将副本的方向
设为**逆向**。Linear 和 XYZ Output 仍按各自的设置运行。

比较调色版本时，保持曝光、视图变换和输入解码方式一致。场景线性值可以高于
显示白；应通过预期的显示变换判断，而不是截断源高光。

接下来阅读 [Linear](linear.md)、[Tone](tone.md) 和
[Warp、Adaptance、Appearance 与 Output](color.md)。

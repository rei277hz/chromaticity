# Tone

Tone 在 Warp 之后应用感知明度曲线，并同时缩放带符号的明度与彩度，以保留两者的比例。
根据图像设置输入锚点，并选择 Highlights 使用的 Peak 目标。漫反射白目标固定在 203 尼特参考值。

## 设置影调锚点

Tone 的四个输入锚点必须严格递增。Shadows 的范围是 0.01 至 50 尼特，Midtones 为 0.1 至 250 尼特，White 为 1 至 1000 尼特，Highlights 为 10 至 10000 尼特。
Black 映射到零，Highlights 映射到选定的峰值。Shadows、Midtones 和 White 使曲线趋近各自的中性明度目标。
调整 White 输入可以改变图像中哪些亮度接近漫反射白。四个输入值依次默认为约 3.15、36.54、203 和
1000 尼特。**黑位压缩**（Black Compression，0 至 10 尼特，默认为 0）可逆地压缩曲线前的
近黑值，同时让黑位保持在原点。

根据图像安排这些输入值。SDR 图像的大部分影调可能位于漫反射白附近或以下。
对于 HDR，应区分漫反射表面与发光或镜面高光，不要把普通中间调推向最亮像素。
**Fit** 范围为 −2 至 +2。数值越高，曲线越接近控制点，各点的影响范围也越集中。**Peak**
可选 500、1000、2000 或 4000 尼特。在 Blender 中，选择峰值时，Highlights 输入也会移至该值，
并保持在 White 以上的允许范围内。在 Resolve 中，请单独设置 Highlights 输入，并将 Cone Tone 与
Cone Adaptation 的 Peak Nits 设为相同的值。

共享 Grade 与 Stack 控件为静态。转换为 **Node-Owned Grade** 后，可为数值控件
制作动画，但离散的 Peak 选择除外。关键帧属于包含该节点树的 Action，并由该
节点树的所有用户共享。

## 检查曲线效果

在预期场景显示变换下检查 Grade 输出及最终图像。Tone 会改变 Adaptance、Appearance 和
Output 接收的信号。Gizmo 的 Tone 标签页包含可编辑的 Tone Curve、最终 Grade 输出直方图和
Appearance Distribution。编辑 Stack 中选定的 Grade 时，可通过 Blender 的图像与 Viewer 显示
比较效果。

在 Resolve 的 Cone Tone 节点中启用**显示影调曲线**，可将中性明度曲线叠加在画面上。
空心圆标示目标锚点，实心点显示曲线在各锚点处的实际结果。曲线会随节点的方向设置切换。
渲染调色结果前，请关闭此叠加图。

[Tone 模型](https://rei277hz.github.io/perceptual-grade/technical/en/theory/tone.html)介绍平滑插值及其参考明度刻度。

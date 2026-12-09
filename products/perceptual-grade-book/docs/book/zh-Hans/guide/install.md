# 安装与连接

## Blender 扩展

在 Blender 的扩展偏好设置中选择**从磁盘安装**，然后选取最新已发布的
[Blender 扩展 ZIP](../downloads/perceptual_grade-v0.1.0-alpha.zip)。
本手册按当前源代码介绍操作，部分控件可能在该软件包快照之后加入。

在着色器或合成器编辑器中选择 **添加 → 颜色 → 调色** 或**调色栈**。
选中节点后，打开编辑器 N 面板中的**感知调色**侧栏，即可访问线性、扭曲、色调、
白偏、外观和输出面板。
编辑共享控件前，请在节点选择器中指定已有 Grade，或使用 **新建调色** 创建一个。
要编辑栈中的共享 Grade，请选中对应条目。要打开交互式示波器，请选中已关联数据块的
Grade 节点或节点自有 Grade，然后在线性面板中打开**调色面板**。

## DaVinci Resolve DCTL

下载并解压 [DCTL ZIP](../downloads/perceptual_grade_dctl-v0.1.0-alpha.zip)。
在 Resolve 的 **项目设置 → 色彩管理 → 查找表** 中打开 LUT 文件夹，复制所选语言的
DCTL 文件，然后点击**更新列表**。在调色页面上添加七个串行节点，为每个节点添加 DCTL
效果，并在效果控件中选择对应的文件。

当前源代码中的节点顺序为 **Linear → XYZ Input → Cone Warp → Cone Tone →
Cone Adaptation → Cone Appearance → XYZ Output**。Linear 接收场景线性 XYZ D65，
漫反射白为 Y = 1（203 尼特）。XYZ Output 输出场景线性 XYZ D65。处理 RGB 或对数编码素材时，
在 Linear 前添加色彩空间转换（Color Space Transform）节点，将输出色彩空间设为
**CIE XYZ**、伽马设为 **Linear**，采用 D65 白点。在 XYZ Output 后反向转换回工作色域和伽马。
将两端的色调映射和色域映射均设为 **None**，在锥体响应节点之外执行 RGB 运算和显示变换。
Cone Tone 和 Cone Adaptation 的 **Peak Nits** 控件彼此独立，请将两者设为相同数值；默认值均为
1000 尼特。
[技术报告](https://rei277hz.github.io/perceptual-grade/technical/en/development/architecture.html)介绍各个节点的输入和输出。

## 在着色器中连接材质

将 **Image Texture** 的 Color 输出连接到 Grade 的 Color 输入。把 Grade 输出连接到
需要调整的材质输入，例如 Principled BSDF 的 Base Color，并保持着色器连接到
Material Output。若要预览不受照明影响的图像，可把 Grade 输出连接到 Emission
着色器。

Image Texture 的 Color Space 应与源图像编码一致，以便 Blender 正确解码。整个节点
图使用场景支持的工作色彩空间。Perceptual Grade 支持 Linear Rec.709、Linear Rec.2020
和 ACEScg 场景空间。

## 在合成器中连接图像

在合成器中启用 **Use Nodes**。将 Image 或 Render Layers 的 Image 输出连接到
Grade Color，再把处理结果连接到后续操作或输出。添加 Viewer 分支，以便编辑时
检查结果。采样 Render Layers 前先渲染一次。

若要制作节点自有动画，请右键 Grade 节点并选择 **转换为节点自有调色**。这会将
当前设置复制到该节点。共享 Grade 和栈条目仍由数据块持有；详见[共享与复用调色](shared-grades.md)。

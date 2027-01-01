# 安装与连接

## Blender 扩展

在 Blender 的扩展偏好设置中选择**从磁盘安装**，然后选取最新已发布的
[Blender 扩展 ZIP](../downloads/perceptual_grade-v0.1.0-alpha.zip)。
本手册按当前源代码介绍操作，部分控件可能在该软件包快照之后加入。
请先备份旧版本制作的项目，再构建当前扩展以使用 PG 0.1.3。新模型不会迁移旧版调色设置。

在着色器或合成器编辑器中选择 **添加 → 颜色 → 调色** 或**调色栈**。
选中节点后，打开编辑器 N 面板中的**感知调色**侧栏，即可访问线性、扭曲、色调、
黑位、分区调色、外观和输出面板。
编辑共享控件前，请在节点选择器中指定已有 Grade，或使用 **新建调色** 创建一个。
要编辑栈中的共享 Grade，请选中对应条目。要打开交互式示波器，请选中已关联数据块的
Grade 节点或节点自有 Grade，然后在线性面板中打开**调色面板**。

## DaVinci Resolve DCTL

[已发布的 DCTL ZIP](../downloads/perceptual_grade_dctl-v0.1.0-alpha.zip) 是较早的快照。
要使用单节点 PG 0.1.3 调色，请按[构建说明](https://rei277hz.github.io/perceptual-grade/technical/en/development/building.html)
生成当前版本。简体中文选择 `Perceptual-Grade-zh-HANS.dctl`，英文选择
`Perceptual-Grade.dctl`。旧项目仍需用到的文件请保留。

在 Resolve 的 **项目设置 → 色彩管理 → 查找表** 中打开 LUT 文件夹，复制所选语言的
DCTL 文件，然后点击**更新列表**。在调色页面上为一个节点添加 DCTL 效果，并选择这个文件。

节点的输入和输出均为场景线性 XYZ D65，漫反射白为 Y = 1（203 尼特）。处理 RGB 或
对数编码素材时，在 DCTL 前添加色彩空间转换（Color Space Transform）节点，将输出
色彩空间设为 **CIE XYZ**、伽马设为 **Linear**，采用 D65 白点。在 DCTL 后反向转换回
工作色域和伽马。将两端的色调映射和色域映射均设为 **None**，另行应用显示变换。
[技术报告](https://rei277hz.github.io/perceptual-grade/technical/en/development/architecture.html)介绍节点内部的处理顺序。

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

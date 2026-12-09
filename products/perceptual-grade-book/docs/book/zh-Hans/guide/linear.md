# Linear

Linear 在 Warp、Tone、Adaptance、Appearance 和 Output 阶段之前执行精确矩阵变换，为后续调色建立
合适的曝光和色彩平衡。

## 曝光与源白

**Exposure** 以档为单位；+1 会使场景线性 RGB 加倍。先设置合适的信号范围，
但不要用它抹去高光细节。源白 x、y 控件指定 Linear 适应的色度坐标。在 Blender 中，
点击 **Match White** 可将源白恢复为 D65。在 Resolve 的 Linear DCTL 中可选择源白预设，
或选择**自定义**并输入 x、y。选择 D65 即可恢复参考白点。

Blender 中显示的 Working White 固定为 D65。Linear 还提供青红和黄蓝方向的
**Balance**、**Spread** 和 **Heading**。Balance 改变对立颜色的相对曝光；Spread
改变该方向相对白点的位移；Heading 在 xy 平面旋转方向。这些控件共同形成 Grade
矩阵。

校正白平衡时，选择在目标光照下拍摄的中性表面。调整源白直至该表面呈中性，
再检查其他颜色与肤色。若中性色正确而其他表面仍不协调，可使用 Balance、Spread
或 Heading 调整整体关系。它们作用于整幅图像，并非仅修改采样色块。

Linear Gizmo 会绘制所选节点的最终 Grade 输出。在矢量示波器中拖动，可引导估计的中性色簇。
此操作只修改源白 x、y 坐标。松开鼠标可确认；按 Esc 可恢复之前的白点。

Blender 按 Image Texture 的 Color Space 设置解码图像。调色前请确认此设置；
错误的传递函数或色域无法靠 Grade 可靠补偿。节点会处理场景工作色彩空间适配；
扩展支持 Linear Rec.709、Linear Rec.2020 和 ACEScg。

普通 Grade 在 Warp 及其后的原生阶段之前以精确矩阵计算 Linear。在 Grade Stack
中，完整的有序变换会一起采样。关于采样坐标与场景 RGB 的关系，见[工作空间](working-white.md)。

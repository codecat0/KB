---
type: concept
aliases: [3D RetinaNet]
---

# 3D RetinaNet

## 定义
RetinaNet 的单阶段 3D 检测扩展：在 [[特征金字塔网络]] 的多个尺度上逐点预测类别与 3D 框回归，分类分支通常采用 [[Focal Loss]] 缓解正负样本不平衡。

## 核心要点
1. 单阶段、密集预测，推理高效、部署灵活。
2. 在肋骨骨折检测中，3D 版本优于 2D 版本（[[SA-FracNet]] Table I/II 全部检测指标更高），说明 3D 空间上下文对微小/模糊骨折重要。
3. [[SA-FracNet]] 检测阶段以 3D RetinaNet 为基础，用预训练编码器初始化 ResNeXt-50 骨干，并配合镜像负样本、滑窗推理与框合并。

## 代表工作
- [[SA-FracNet]]: §III-B 检测基础模型；Table I/II 中 3D RetinaNet 作为关键基线（公开 FROC 80.95 / Recall 89.61；私有 FROC 74.83 / Recall 84.79）。

## 相关概念
- [[特征金字塔网络]]
- [[Focal Loss]]
- [[滑动窗口推理]]
- [[难负样本采样]]

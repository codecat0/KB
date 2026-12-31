---
type: concept
aliases: [Medical Segmentation Decathlon, 医学分割十项全能, Task06 Lung, Task07 Pancreas]
---

# MSD

## 定义
Medical Segmentation Decathlon（MSD）是医学图像分割基准集合（Simpson et al., arXiv:1902.09063, 2019），包含 10 个任务、多种模态与器官目标，常用于评估分割方法的跨任务泛化性。

## 核心要点
1. 本文使用其中 Task06 Lung（肺）与 Task07 Pancreas（胰腺）作为 HR-VWI 动脉瘤分割之外的泛化测试集（[[FAPL-VLM]] §3.1）。
2. 两者以边界模糊、周围上下文复杂著称，作者认为与 HR-VWI 动脉瘤勾画结构上相似。
3. 论文按 2D 图像（1024×1024）训练/评估，未说明切片采样方式、病例划分与训练/测试规模——与常见 3D MSD 报告口径不可直接比较。

## 代表工作
- [[FAPL-VLM]]: Table 2 在 Task06 Lung 报 71.66 Dice / 60.84 IoU、Task07 Pancreas 报 63.12 Dice / 51.84 IoU；Table 3 给出消融。

## 相关概念
- [[HiRA]]
- [[U-Net]]

---
type: concept
aliases: [FracNet, Deep-learning-assisted detection and segmentation of rib fractures from CT scans]
---

# FracNet

## 定义
FracNet（Jin et al., EBioMedicine 2020）是肋骨骨折检测与分割的开创性 3D 深度学习流水线：在 [[RibFrac]] 数据集上采用滑窗 + 3D U-Net 变体做 patch 级检测/分割，并定义了后续沿用的评测流程（滑窗推理、检测的 Se./Sp./F1 统计）。

## 核心要点
1. **方法**：滑窗采样 $64^3$ patch，3D U-Net 类网络逐 patch 预测骨折，后处理合并检测框。
2. **评测**：FracNet 流程成为肋骨骨折检测/分割的常用基准协议（[[敏感度与特异度]]、F1、[[Dice系数]]、[[交并比]]）。
3. **在 RF-DTR 中的结果**：参数量 1.40 M、FLOPs 94.87 B；RibFrac 检测 Se. 0.820 / Sp. 0.901 / F1 0.580，分割 Dice 0.695；GTRefined 检测 F1 0.473，分割 Dice 0.694。
4. **后继**：[[SA-FracNet]]、[[M2SUXNet]]、[[MAPNet]] 等肋骨骨折工作多以其为基线。

## 代表工作
- [[Deep Rib Fracture Instance Segmentation and Classification from CT on the RibFrac Challenge|RibFrac Challenge]]: 以 FracNet 为内部基线（FROC 80.16 / Dice 63.79，160 例官方测试集），并扩展为 FracNet+（融合 RibSeg 点云肋骨分割与预训练 STUNet，FROC 84.29 / Dice 67.22）。
- [[RF-DTR]]: 沿用其 $64^3$ patch 与评测流程，并作为空间域基线。
- [[SA-FracNet]]: 肋骨骨折形状感知框架，以 FracNet 为对照。

## 相关概念
- [[RibFrac]]
- [[3D U-Net]]
- [[滑动窗口推理]]

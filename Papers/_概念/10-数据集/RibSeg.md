---
type: concept
aliases: [RibSeg, RibSeg 数据集, RibSeg v2]
---

# RibSeg

## 定义
RibSeg（Yang et al., MICCAI 2021；Jin et al., 2022 v2）是基于 RibFrac 数据的肋骨分割与解剖中心线提取基准及点云基线：将阈值化骨体素下采样为稀疏点云，用点云网络分割肋骨。

## 核心要点
1. 肋骨只占 3D CT 体素 < 0.5%；按 200 HU 阈值稀疏化后随机下采样为点集（约 30K 点）输入点云网络。
2. 30K 点分割可在 1 秒内完成，滑窗 nnUNet 需 70 秒以上且精度更低（RibFrac Challenge §IV-B1 引 [38]）。
3. 常见用法是把肋骨分割结果作为骨折检测的解剖先验（提骨区域或特征融合）。

## 代表工作
- [[Deep Rib Fracture Instance Segmentation and Classification from CT on the RibFrac Challenge|RibFrac Challenge]]: RibSeg 作为 FracNet+ 的点云肋骨分割分支；朴素集成 FROC 81.69，点-体素特征融合 83.27。
- [[Deep Rib Fracture Instance Segmentation and Classification from CT on the RibFrac Challenge|RibFrac Challenge]]: 指出 TotalSegmentator 的肋骨标签来自在 RibFrac 上用 RibSeg 训练的模型。

## 相关概念
- [[PointNet++]]
- [[RibFrac]]
- [[点体素融合]]

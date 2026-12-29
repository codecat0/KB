---
type: concept
aliases: [PointNet++, PointNetPP]
---

# PointNet++

## 定义
Qi et al.（NeurIPS 2017）提出的分层点云特征学习网络：通过最远点采样、局部邻域查询与逐层 PointNet 编码聚合多尺度局部结构，是 3D 点云分类/分割的经典基线。

## 核心要点
1. 分层 Set Abstraction：采样、分组、mini-PointNet 编码逐层提取局部到全局特征。
2. 处理稀疏点云高效，适合阈值化后骨体素这类稀疏输入。
3. RibFrac Challenge 的 FracNet+ 用其作为肋骨分割点分支骨干（输入 30,000 点）。

## 代表工作
- [[Deep Rib Fracture Instance Segmentation and Classification from CT on the RibFrac Challenge|RibFrac Challenge]]: FracNet+ 点分支采用 PointNet++ 做肋骨分割。

## 相关概念
- [[RibSeg]]
- [[点体素融合]]

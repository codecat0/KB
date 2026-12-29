---
type: concept
aliases: [Dice Loss, Dice损失函数]
---

# Dice损失

## 定义
基于 Dice 系数（两集合重叠度）的损失函数，用于类别不平衡的分割任务。

## 数学形式
$$
\mathcal{L}_{\text{Dice}}=1-\frac{2\times\sum_t G_t P_t+\epsilon}{\sum_t G_t+\sum_t P_t+\epsilon}
$$

## 核心要点
1. 直接优化重叠度，对前景占比极小的骨折灶分割友好。
2. 常与交叉熵损失组合：$\mathcal{L}_{\text{Seg}}=\mathcal{L}_{\text{CE}}+\mathcal{L}_{\text{Dice}}$。
3. 评价指标 Dice（%）常与 95% Hausdorff Distance（95HD）一起报告。

## 代表工作
- [[SA-FracNet]]: Eq. (4) 分割损失组成部分。

## 相关概念
- [[交叉熵损失]]
- [[3D ResU-Net]]

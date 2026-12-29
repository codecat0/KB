---
type: concept
aliases: [Focal Loss, 焦点损失]
---

# Focal Loss

## 定义
RetinaNet 提出的分类损失，在交叉熵前乘调制因子 $(1-p_t)^\gamma$，降低易分样本权重、聚焦难分样本，缓解前景-背景严重不平衡。

## 数学形式
$$
\mathrm{FL}(p_t)=-\alpha_t(1-p_t)^\gamma\log(p_t)
$$

## 核心要点
1. 单阶段密集检测器（RetinaNet / 3D RetinaNet）的默认分类损失。
2. [[SA-FracNet]] 的 [[3D RetinaNet]] 检测器使用分类损失 + 回归损失联合训练（主文仅称 classification loss / regression loss，未逐项展开；Focal Loss 为 RetinaNet 原文 [47] 的分类损失）。

## 代表工作
- [[SA-FracNet]]: §III-B 3D RetinaNet 检测器。
- [[M2SUXNet]]: Table 3 损失消融中 Dice+Focal 为 73.85% Dice，低于 Dice+BCE 的 75.34%；作者归因于与 Dice 作用重叠且早期训练梯度波动大。
- RetinaNet（Lin et al. [47]）。

## 相关概念
- [[3D RetinaNet]]
- [[交叉熵损失]]

---
type: concept
aliases: [Momentum Contrast v2, MoCo v2]
---

# MoCo-v2

## 定义
MoCo 是使用动量编码器与负样本队列的对比学习框架；MoCo-v2 在编码器输出后加入非线性投影头，进一步提升无监督表征质量。

## 核心要点
1. 两个编码器：常规编码器（梯度更新）与 [[动量编码器]]（动量更新），避免训练初期梯度波动。
2. 负样本队列（Negative Sample Queue）提供大量负样本。
3. 投影头把编码特征映射到对比空间。
4. [[SA-FracNet]] 的 3D 适配：3D [[ResNeXt]] 骨干；投影头 $1\times1$ conv 4096 → BN → ReLU → $1\times1$ conv 256；温度 $\tau=0.3$。

## 代表工作
- [[SA-FracNet]]: 阶段一像素级对比学习采用 MoCo-v2 式动量编码器与负样本队列（Fig. 1(a)，§III-A2）。

## 相关概念
- [[动量编码器]]
- [[InfoNCE损失]]
- [[像素级对比学习]]

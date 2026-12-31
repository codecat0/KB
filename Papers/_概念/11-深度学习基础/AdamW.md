---
type: concept
aliases: [AdamW, Adam with decoupled weight decay]
---

# AdamW

## 定义
AdamW 是 Adam 的改进版：将权重衰减与梯度更新解耦（decoupled weight decay），提升泛化与正则效果（Loshchilov & Hutter, ICLR 2019）。

## 核心要点
1. 优化器状态：一阶/二阶动量 + 解耦权重衰减。
2. [[FAPL-VLM]] 使用 AdamW，学习率 $1\times10^{-4}\to1\times10^{-6}$ 余弦退火（§3.2）。

## 代表工作
- [[FAPL-VLM]]: 训练优化器配置（§3.2）。

## 相关概念
- [[余弦退火]]

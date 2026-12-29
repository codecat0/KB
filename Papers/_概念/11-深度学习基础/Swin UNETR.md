---
type: concept
aliases: [SwinUnetr, Swin UNETR, Swin-UNETR]
---

# Swin UNETR

## 定义
将 Swin Transformer 作为 U-Net 编码器的 3D 医学图像分割网络（Hatamizadeh et al., 2021），通过移位窗口自注意力与多尺度特征图捕获长程依赖。

## 核心要点
1. 编码器用分层的 Swin Transformer 块逐级下采样，输出多尺度特征图。
2. 解码器用反卷积/转置卷积上采样，并与编码器同层特征拼接（类 U-Net 跳跃连接）。
3. 全局窗口注意力有助于大范围结构建模，但在小目标、细长形目标上局部细节可能不足（[[M2SUXNet]] 作者的定性解释，并非该文实验证明的普遍结论）。
4. 依赖较大数据规模与较长训练，显存与计算开销通常高于卷积网络。

## 代表工作
- [[M2SUXNet]]: Table 6 中作为对比基线（SwinUnetr 2021，Dice 74.18% / IoU 58.96% / Precision 92.60%），是作者方法之外的最强基线。

## 相关概念
- [[3D U-Net]]
- [[注意力机制]]

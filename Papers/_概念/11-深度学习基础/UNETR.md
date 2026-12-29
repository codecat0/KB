---
type: concept
aliases: [UNETR, UNEt TRansformers, UNEt TRansformer]
---

# UNETR

## 定义
UNETR（Hatamizadeh et al., WACV 2022）是 3D 医学图像分割的 Transformer-CNN 混合架构：用 ViT 作为编码器提取多尺度特征，配 CNN 解码器并在多尺度特征间做跳跃连接。

## 核心要点
1. **结构**：3D patch embedding → ViT 编码器（多层级特征）；CNN 解码器逐级上采样并与对应层级 ViT 特征拼接。
2. **参数/计算**：RF-DTR Table 2 中参数量 19.50 M、FLOPs 27.62 B。
3. **在 RF-DTR 中的结果**：RibFrac 检测 F1 0.610、分割 Dice 0.737；GTRefined 检测 F1 0.513、分割 Dice 0.731（为空间域基线之一，属于 ViT-CNN 混合类）。
4. **相关变体**：[[UNETR++]] 是其高效改进版。

## 代表工作
- 原始方法（Hatamizadeh et al., 2022）。
- [[RF-DTR]]: 作为空间域基线对比。

## 相关概念
- [[Vision Transformer]]
- [[UNETR++]]
- [[3D U-Net]]

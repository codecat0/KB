---
type: concept
aliases: [UNETR++, UNETRpp]
---

# UNETR++

## 定义
UNETR++（Shaker et al., IEEE TMI 2024）是 UNETR 的高效改进版：提出高效成对注意力（Efficient Paired Attention, EPA）模块，在 3D 医学分割中同时用空间与通道注意力，降低参数量与计算量。

## 核心要点
1. **高效性**：RF-DTR Table 2 中参数量仅 9.06 M（六个方法最小）、FLOPs 17.49 B（最小），是效率最轻的强基线。
2. **在 RF-DTR 中的结果**：RibFrac 检测 F1 0.609、分割 Dice 0.738；GTRefined 检测 F1 0.526、分割 Dice 0.735。
3. **对照意义**：RF-DTR 的 FLOPs（17.50 B）与其几乎相同，但参数量（21.50 M）高于它——正文「显著降低参数量」的说法与之不符。

## 代表工作
- 原始方法（Shaker et al., 2024）。
- [[RF-DTR]]: 作为空间域基线对比。

## 相关概念
- [[UNETR]]
- [[注意力机制]]

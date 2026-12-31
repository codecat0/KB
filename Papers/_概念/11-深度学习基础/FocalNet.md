---
type: concept
aliases: [FocalNet, Focal Modulation Network, FocalNet-Large]
---

# FocalNet

## 定义
FocalNet（Focal Modulation Networks, Yang et al., NeurIPS 2022）用“聚焦调制（focal modulation）”替代自注意力：先以深度卷积聚合局部邻域上下文，再用全局上下文做门控调制，兼顾局部细节与长程依赖。

## 核心要点
1. 常见规模：FocalNet-T/S/B/L 等；[[FAPL-VLM]] 使用 FocalNet-Large 作为 [[SEEM]] 的视觉骨干（§3.2）。
2. 特点：深度可分离卷积 + 门控调制，计算效率较高。

## 代表工作
- [[FAPL-VLM]]: 使用 FocalNet-Large 作为视觉编码器。

## 相关概念
- [[SEEM]]
- [[深度可分离卷积]]
- [[门控机制]]
- [[视觉语言模型]]

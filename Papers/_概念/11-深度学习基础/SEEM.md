---
type: concept
aliases: [SEEM, Segment Everything Everywhere All at Once]
---

# SEEM

## 定义
SEEM（Segment Everything Everywhere All at Once, Zou et al., NeurIPS 2023，文献 [22]）是可提示的分割视觉语言模型：用图像编码器（FocalNet 家族）与文本编码器，支持点/文本等 prompt 并一次性分割万物。

## 核心要点
1. 视觉编码器常用 [[FocalNet|FocalNet-Large]]（本文取此配置，§3.2）。
2. 输出多尺度视觉特征 + 可学习/可提示的分割查询，经解码器与 mask projection 输出掩膜。
3. [[FAPL-VLM]] 将其改造为 HR-VWI 动脉瘤分割框架：在查询与多尺度特征交互的层间插入 TFEM 与 DPBM（Fig. 2）。

## 代表工作
- [[FAPL-VLM]]: 以 SEEM 为视觉语言骨干（FocalNet-Large 编码），加入频率增强与双原型库模块。

## 相关概念
- [[视觉语言模型]]
- [[FocalNet]]
- [[可学习查询]]
- [[交叉注意力]]

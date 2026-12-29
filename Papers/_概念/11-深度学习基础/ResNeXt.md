---
type: concept
aliases: [ResNeXt, 3D ResNeXt]
---

# ResNeXt

## 定义
在 ResNet 基础上引入分组卷积（cardinality）与聚合残差变换的 CNN 骨干网络。

## 核心要点
1. 用分组卷积以较低复杂度提升特征表达能力。
2. [[SA-FracNet]] 使用 3D ResNeXt-50 作为对比预训练编码器，并以其预训练权重初始化检测网络的 ResNeXt-50 骨干。
3. 因 CT 单通道、语义较弱，残差块输出通道降为 {32, 64, 128, 256} 以防过拟合。

## 代表工作
- [[SA-FracNet]]: §III-A2、§III-B，预训练与检测骨干网络。

## 相关概念
- [[MoCo-v2]]
- [[3D RetinaNet]]

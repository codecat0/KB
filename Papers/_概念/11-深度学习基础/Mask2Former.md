---
type: concept
aliases: [Masked-Attention Mask Transformer, Mask2Former]
---
# Mask2Former

## 定义
通用图像/视频分割 Transformer（CVPR 2022），用一组可学习查询通过 masked attention 解码出 per-query 二值掩码（点积），统一语义/实例/全景分割。[[MedSIGHT]] 的区域感知器即受其启发。

## 数学形式
掩码预测与损失：
$$
\hat{M}_i = \sigma(\mathbf{I}\, \mathbf{q}_i), \qquad
\mathcal{L} = \lambda_1\mathcal{L}_{\text{BCE}} + \lambda_2\mathcal{L}_{\text{Dice}} + \mathcal{L}_{\text{ce}}
$$
（原文 $\lambda_1=\lambda_2=5$）

## 核心要点
1. **masked attention**：每个查询只在注意力中关注预测掩码的前景区域，降低收敛难度与计算量；MedSIGHT 的 $r\to i$ 直接沿用。
2. 用点积（$\mathbf{I}\mathbf{q}$ + sigmoid）产生掩码，替代 MaskFormer 的 MLP，参数少且支持多尺度。
3. 采用 [[匈牙利匹配]] 分配预测与真值，配合 [[Dice损失]]+BCE+CE。
4. 训练时用"预测掩码的降采样"循环采样注意力点，提升预算效率。

## 代表工作
- [[MedSIGHT]]: 区域感知器的 masked attention、掩码点积预测与 $\lambda_1=\lambda_2=5$ 来自 Mask2Former；作者在 §5 指出差别是 Mask2Former 只有查询侧解码，无图像→区域反馈。

## 相关概念
- [[DETR]]
- [[区域感知器]]
- [[匈牙利匹配]]
- [[可学习查询]]
- [[交叉注意力]]

---
type: concept
aliases: [Detection Transformer, DETR]
---
# DETR

## 定义
Facebook 提出的端到端目标检测 Transformer（ECCV 2020）：用 CNN 特征 + Transformer 编码-解码，$N$ 个 [[可学习查询|object queries]] 直接预测一组目标，通过 [[匈牙利匹配]] 与真值做一对一分配，无需 NMS 与锚框。

## 数学形式
解码器查询更新与匹配：
$$
\mathbf{Q}^l = \text{FFN}\!\left(\text{CrossAtt}(\mathbf{Q}^{l-1}, \mathbf{E})\right), \qquad
\hat{\sigma} = \arg\min_{\sigma} \sum_i \mathcal{L}_{\text{match}}(\hat{y}_i, y_{\sigma(i)})
$$

## 核心要点
1. 集合预测范式：固定 $N$ 个查询一次输出全部目标，消除 NMS 等手工后处理。
2. 匈牙利匹配是训练核心，代价结合分类（如 $-p(c)$）与框回归（L1+GIoU）。
3. 被 [[Mask2Former]]、MaskFormer 与分割/定位 LVLM（如 MedSIGHT 的区域感知器）继承与改造，用于预测掩码/区域嵌入。
4. 原版 DETR 训练收敛慢，后续改进引入 denoising queries、多尺度特征等。

## 代表工作
- [[MedSIGHT]]: 区域感知器的预训练遵循 "DETR-style segmentation frameworks"，使用匈牙利匹配与查询式预测（§2.2、§5）。

## 相关概念
- [[Mask2Former]]
- [[匈牙利匹配]]
- [[可学习查询]]
- [[区域感知器]]

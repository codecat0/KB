---
type: concept
aliases: [Structure Measure, S-measure, Sα, 结构度量, 结构相似性度量]
---

# 结构度量Sα

## 定义
Fan 等（AAAI 2017）提出的区域感知结构相似性度量（S-measure，常记作 $S_\alpha$），同时考虑预测图与真值图的区域相似性与对象级结构相似性，用于评估显著目标 / 分割掩膜的结构完整性，越高越好。

## 数学形式
$$
S_\alpha = \alpha\, S_o + (1-\alpha)\, S_r,\qquad \alpha = 0.5
$$

其中 $S_o$ 为对象级（object-level）结构相似性，基于前景区域统计；$S_r$ 为区域级（region-level）结构相似性，按前景/背景区域分别计算结构与对比度项。

## 核心要点
1. 关注前景整体结构而非仅像素重叠，与 Dice/IoU 互补。
2. 取值 $[0,1]$，越高越好；在 COD/SOD 与息肉分割（PraNet、SUN-SEG 等）文献中被广泛报告。
3. 不能直接与 DSC/IoU 换算，不能跨评测脚本直接比较数值。
4. 论文引用为 Fan et al., "Structure-measure: A new way to evaluate foreground maps", ICCV 2017。

## 代表工作
- [[CMSA-Net]]: SUN-SEG 评测结构指标之一；PVTv2-B2 版 Easy-Seen 95.1、Easy-Unseen 86.7、Hard-Seen 92.3、Hard-Unseen 87.3（Table 1/2）。

## 相关概念
- [[增强对齐度量Eφ]]
- [[加权F-measure]]
- [[平均绝对误差]]
- [[Dice系数]]

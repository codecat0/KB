---
type: concept
aliases: [Weighted F-measure, Fwβ, F^w_β, 加权F度量, 加权F测度]
---

# 加权F-measure

## 定义
Margolin 等（CVPR 2014）提出的加权 F 度量（$F^w_\beta$），在 F-measure 基础上对像素按误差类型（FN/FP）加权，并对不同阈值/权重平均，用于更稳健评估二值前景图；越高越好。

## 数学形式
$$
F^w_\beta = \min_{w}\max_{\tau}\;\frac{\left(1+\beta^2\right)\,\mathrm{Prec}_{w}(\tau)\,\mathrm{Rec}_{w}(\tau)}{\beta^2\,\mathrm{Prec}_{w}(\tau)+\mathrm{Rec}_{w}(\tau)}
$$

其中 $\tau$ 为阈值、$w$ 为对漏检/误检像素的加权（通常取 $\beta=1$ 或 $0.3$，按距离/误差加权）。

## 核心要点
1. 相比普通 F-measure，对每个像素赋予不同权重，减少边界与区域面积对评分的偏置。
2. 取值 $[0,1]$，越高越好；常与 $S_\alpha$、$E^{mn}_\phi$、MAE 一起报告。
3. 不同实现（权重定义、阈值数、$\beta$）差异会影响数值，需要统一评测脚本。
4. 论文引用为 Margolin et al., "How to Evaluate Foreground Maps?", CVPR 2014。

## 代表工作
- [[CMSA-Net]]: SUN-SEG 评测指标之一；PVTv2-B2 版 Easy-Seen 91.6、Easy-Unseen 79.3、Hard-Seen 87.1、Hard-Unseen 79.6（Table 1/2）。

## 相关概念
- [[结构度量Sα]]
- [[增强对齐度量Eφ]]
- [[平均绝对误差]]
- [[精确率]]

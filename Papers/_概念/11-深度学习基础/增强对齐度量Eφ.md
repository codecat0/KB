---
type: concept
aliases: [Enhanced-alignment Measure, E-measure, Em, Eφ, 增强对齐度量, 增强匹配度量]
---

# 增强对齐度量Eφ

## 定义
Fan 等（CVPR 2018）提出的增强对齐度量（E-measure，常记作 $E_\phi$ 或 $E^{mn}_\phi$），同时评估像素级统计与图像级结构对齐，对前景/背景都敏感；在显著性检测与息肉分割中常以均值 $E^{mn}_\phi$ 报告，越高越好。

## 数学形式
$$
E_\phi = \frac{1}{W\times H}\sum_{i}\frac{2\,\Phi_{FM}(i)}{\Phi_{FM}^2(i)+1}
$$

其中 $\Phi_{FM}$ 由阈值化预测图与真值图构建的对齐矩阵经逐像素比较与偏差矩阵校正得到；$E^{mn}_\phi$ 为其在多个阈值上的平均。

## 核心要点
1. 同时包含像素级匹配与图像级结构匹配，能反映「整体检测对不对、边界偏差多大」。
2. 取值 $[0,1]$，越高越好；常与 $S_\alpha$、$F^w_\beta$、MAE、Dice、IoU 一起组成显著目标/息肉分割评测指标组。
3. 在 SUN-SEG 上常报告 mean 版本（$E^{mn}_\phi$）；与 $S_\alpha$ 一起使用需注意数值不可与 Dice 直接比较。
4. 论文引用为 Fan et al., "Enhanced-alignment Measure for Binary Foreground Map Evaluation", IJCAI 2018。

## 代表工作
- [[CMSA-Net]]: SUN-SEG 评测指标之一；Hard-Unseen $E^{mn}_\phi$ 91.0（MAST 91.3 略高）、Easy-Unseen 90.3 与 STDDNet 持平（Table 1/2）。

## 相关概念
- [[结构度量Sα]]
- [[加权F-measure]]
- [[平均绝对误差]]
- [[Dice系数]]

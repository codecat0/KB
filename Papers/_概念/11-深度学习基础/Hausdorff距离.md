---
type: concept
aliases: [Hausdorff Distance, HD, 豪斯多夫距离, 95HD]
---

# Hausdorff距离

## 定义
衡量两个点集/轮廓之间最大不匹配程度的距离度量：一个集合中任一点到另一个集合最近点的最大距离，对边界偏差和离群点敏感。

## 数学形式
$$
d_H(A,B) = \max\left\{\sup_{a\in A}\inf_{b\in B}\|a-b\|,\ \sup_{b\in B}\inf_{a\in A}\|a-b\|\right\}
$$

分割评价中常报告 95% Hausdorff Distance（95HD，取 95 分位以抑制离群点影响，单位通常为 mm 或像素）。

## 核心要点
1. 越小越好；Dice/IoU 对内部填充不敏感时，HD 能反映边界定位误差。
2. 对单个离群预测点非常敏感，因此常使用 95HD 或平均表面距离。
3. 报告时必须注明单位与计算对象（病灶级或全图、2D 或 3D）。

## 代表工作
- [[MAPNet]]: Table 2 中 HD 4.34 ± 3.1（MAPNet）对比 No Fusion 4.94、UNet-att 5.2、UNet 5.23、UNet-3D 6.18；原文未标注单位。

## 相关概念
- [[Dice系数]]
- [[交并比]]
- [[敏感度与特异度]]

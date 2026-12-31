---
type: concept
aliases: [Douglas-Peucker, RDP, Ramer-Douglas-Peucker, 道格拉斯-普克算法]
---

# Douglas-Peucker算法

## 定义
折线/多边形简化算法：递归保留距首尾连线最远的点，直到所有点的最大偏差低于给定容差，从而用更少顶点近似原曲线。

## 数学形式
设折线首尾为 $A,B$，对中间点求到线段 $AB$ 的最大垂直距离 $d_{\max}$：若 $d_{\max}>\varepsilon$，保留该点并递归处理两段；否则用线段 $AB$ 近似：

$$
\tilde{C} = \mathrm{DP}(C,\varepsilon),\qquad \varepsilon \ \text{为简化容差}
$$

## 核心要点
1. 容差 $\varepsilon$ 控制「顶点数 vs 形状保真度」的权衡；越大越简化、重构 IoU 越低。
2. 典型实现递归分治，最坏 $O(n^2)$、常见 $O(n\log n)$。
3. 常用于掩膜轮廓压缩、标注矢量化与生成式分割的目标序列构造。

## 代表工作
- [[SegScale]]: 轮廓简化默认容差为周长的 0.1%，并以重构 IoU ≥ 0.95 过滤 SFT 样本（§4.1）。

## 相关概念
- [[多边形坐标表示]]
- [[多边形栅格化]]

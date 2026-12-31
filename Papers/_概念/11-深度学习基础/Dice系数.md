---
type: concept
aliases: [Dice, Dice coefficient, Dice Similarity Coefficient, Dice相似系数]
---

# Dice系数

## 定义
衡量两个集合（或二值体积）重叠程度的相似性指标，常用于医学分割评价，取值 0–1，乘以 100 以百分数报告。

## 数学形式
$$
Dice = \frac{2\left|A\cap B\right|}{\left|A\right|+\left|B\right|}
$$

其中 $A$ 为预测二值集合，$B$ 为真实标注集合。

## 核心要点
1. 对前景占比小的目标（如骨折灶）比像素准确率更能反映分割质量。
2. 与交并比单调对应：$Dice = \frac{2\,IoU}{1+IoU}$，$IoU = \frac{Dice}{2-Dice}$。
3. 与精确率、召回率的关系为 $Dice=\frac{2PR}{P+R}$（同一套混淆计数下成立）。
4. 不同论文的数据划分、标注版本（原始 vs GTRefined）与统计口径（病例平均 vs 体素汇总）不同时，Dice 不能直接跨论文比较。

## 代表工作
- [[SA-FracNet]]: 公开 80 例 Dice 75.46。
- [[M2SUXNet]]: Eq. [13] 作为评价指标；自划 55 例测试集 Dice 75.34%。
- [[MAPNet]]: 私有 600 例数据 2D 投影空间 Dice 85.41 ± 3.35%（测试 50 例 CT / 301 骨折），与 3D 病灶级 Dice 口径不可直接比较。
- [[CMSA-Net]]: SUN-SEG 主评测指标；PVTv2-B2 版 Easy-Seen 92.6、Easy-Unseen 80.3、Hard-Seen 88.9、Hard-Unseen 81.3（Table 1/2）。

## 相关概念
- [[Dice损失]]
- [[交并比]]
- [[精确率]]

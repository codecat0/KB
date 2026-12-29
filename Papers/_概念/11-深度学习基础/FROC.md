---
type: concept
aliases: [FROC, Free-Response Receiver Operating Characteristic, 自由响应受试者工作特征曲线]
---

# FROC

## 定义
Free-Response ROC：医学影像检测中评估「各平均每例假阳性数（FP/scan）水平下敏感度」的曲线与指标；适用于每例可有多个病变、无候选框总数上限的检测任务。

## 数学形式

$$
\text{FROC score}=\frac{1}{|F|}\sum_{f\in F}\operatorname{Sensitivity}\big(\text{FP}=f\big)
$$

常用 $F=\{0.5,1,2,4,8\}$；$\operatorname{Sensitivity}(\text{FP}=f)$ 表示阈值化后每例平均 FP 不超过 $f$ 时可达到的最高敏感度。

## 核心要点
1. 与 [[敏感度与特异度|ROC]] 的区别：横轴是每例平均假阳性数而非假阳性率，更贴近「每例找出全部病灶」的临床阅片场景。
2. 需要「命中」判据（如预测与标注 [[交并比|IoU]] ≥ 0.2）把检测提案划分为 TP/FP/FN，再按每个提案的置信度排序计算各 FP 水平下的敏感度。
3. 排名只约束低 FP 区间的敏感度，未阈值化全部预测的 Avg FP 需单列报告，否则高多报方案可能靠置信度排序取得高 FROC。

## 代表工作
- [[Deep Rib Fracture Instance Segmentation and Classification from CT on the RibFrac Challenge|RibFrac Challenge]]: 定义 IoU≥0.2 为命中，排名指标为 FP=0.5/1/2/4/8 敏感度均值；DT1 FROC 82.98，FracNet+ 84.29。
- [[SA-FracNet]]: 在 RibFrac 80 例自定测试集上报 FROC，与官方口径不可直比。

## 相关概念
- [[敏感度与特异度]]
- [[交并比]]
- [[假阳性抑制]]
- [[精确率]]

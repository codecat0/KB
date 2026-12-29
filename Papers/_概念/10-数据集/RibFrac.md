---
type: concept
aliases: [RibFrac 数据集, RibFrac benchmark]
---

# RibFrac

## 定义
RibFrac 是公开的胸部 CT 肋骨骨折检测与分割基准数据集，规模约 660 例 CT、5,304 个肋骨骨折，是肋骨骨折自动化检测/分割研究最常用的公开基准。

## 核心要点
1. 官方划分为 train 420 / val 80 / test 160（以 RibFrac 挑战赛论文口径为准）。
2. 检测指标：FROC、不同平均假阳性数（0.5/1/2/4/8 FP）下的检测敏感度、Avg FP；分割指标：Dice、IoU、95% Hausdorff Distance（95HD）。
3. 不同论文使用的数据划分（官方 80 例 val、官方 160 例 test、自划分 55 例等）与骨折掩膜标注版本（原始标注 vs GTRefined）不同，Dice 等自报指标不能直接跨论文排名；与官方榜单比较必须使用官方测试集与统一评测口径。

## 代表工作
- [[Deep Rib Fracture Instance Segmentation and Classification from CT on the RibFrac Challenge|RibFrac Challenge]]: 官方挑战赛总结论文（arXiv 2402.09372），定义官方划分、FROC 命中判据（IoU≥0.2）与分类 5×6 混淆矩阵 macro-F1；汇总检测/分类赛道结果并给出 FracNet+ 内部方案。
- [[SA-FracNet]]: 在公开 80 例（论文称 "public test set"）与私有 40 例上报告检测与分割结果；公开 80 例 FROC 83.51 / Recall 92.64 / Dice 75.46。
- [[M2SUXNet]]: 弃用官方 160 例（无标注）测试集，将剩余 500 例自划为 395/50/55 训练/验证/测试；55 例测试集上报 Dice 75.34% / IoU 60.44% / Precision 93.79%。该自划测试集仅占 11% 病例却含 20% 骨折（均值 16.1 个/例），与官方口径不可比。
- FracNet（Jin et al., EBioMedicine 2020）: RibFrac 原始 3D U-Net 检测/分割基线。
- [[RF-DTR]]: 在 RibFrac 与自建的 [[RibFrac-GTRefined]] 上报分割 Dice 0.760 / 0.787、检测 F1 0.699 / 0.714；主文未写数据划分与评测样本数，自报值与其它论文不可直接比较。

## 相关概念
- [[RibFrac-GTRefined]]
- [[3D RetinaNet]]
- [[符号距离图]]
- [[3D ResU-Net]]

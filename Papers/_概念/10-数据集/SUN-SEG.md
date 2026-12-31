---
type: concept
aliases: [SUN-SEG, SUN-SEG dataset, SUN-SEG 数据集, SUN-SEG-Easy, SUN-SEG-Hard]
---

# SUN-SEG

## 定义
Ji 等（MIR 2022, PNS+ 论文）发布的视频息肉分割（VPS）数据集，由 SUN 数据集（Kvasir-SEG 与 CVC-ClinicDB 等图像来源）的结肠镜视频扩展而来，提供逐帧帧级息肉分割掩膜与视频级划分，是 VPS 的主流基准。

## 数学形式
数据集划分（按视频级）：

$$
\text{训练集}: 112\ \text{videos} / 19{,}544\ \text{frames}
$$

$$
\text{测试集}: \text{Easy-Seen } 33/4{,}719,\quad \text{Easy-Unseen } 86/12{,}351,\quad \text{Hard-Seen } 17/3{,}882,\quad \text{Hard-Unseen } 37/8{,}640
$$

## 核心要点
1. **Easy/Hard**：按息肉分割难度划分；**Seen/Unseen**：测试视频是否与训练视频重叠——Unseen 衡量视频级泛化能力。
2. 评测指标通常为 Dice、IoU、MAE、$S_\alpha$（[[结构度量Sα]]）、$E^{mn}_\phi$（[[增强对齐度量Eφ]]）、$F^w_\beta$（[[加权F-measure]]）。
3. 主流 VPS 方法（PNS、PNS+、MAST、SALI、STDDNet 等）均在此数据集上以 clip 方式输入（如 6 帧）对比；论文常强调所有基线的重训与统一评测。
4. 局限：单数据集评测难以证明跨数据集/跨中心泛化；临床场景还需考虑设备与人群差异。
5. 引用：Ji et al., "Progressively Normalized Self-Attention Network for Video Polyp Segmentation", MICCAI 2021 / MIR 2022（PNS+）。

## 代表工作
- [[CMSA-Net]]: 在 SUN-SEG 四子集上评测并报告 SOTA（PVTv2-B2 版 Easy-Seen Dice 92.6、Easy-Unseen 80.3、Hard-Seen 88.9、Hard-Unseen 81.3；Table 1/2）。

## 相关概念
- [[视频息肉分割]]
- [[结构度量Sα]]
- [[增强对齐度量Eφ]]
- [[加权F-measure]]
- [[Dice系数]]
- [[平均绝对误差]]

---
type: concept
aliases: [PatchDCT: Patch Refinement for High Quality Instance Segmentation, Patch DCT]
---

# PatchDCT

## 定义
PatchDCT（ICLR 2022）是 2D 实例分割的掩膜表示与精炼方法：把掩膜按 patch 编码为 DCT 向量，并用三态类别（无/部分/完全前景）门控逐 patch 精细化掩膜预测。

## 核心要点
1. **DCT 掩膜表示**：把二值掩膜按 patch 做 2D DCT，用紧凑 DCT 向量回归替代高维像素解码，降低训练成本并改善边界。
2. **三态门控标签**：由 patch 的 DCT 直流分量（DCC）决定 patch 状态（0/1/2），只对部分前景 patch 做精细回归。
3. **局限（RF-DTR §2.3）**：依赖 L1 损失、忽略频域尺度与相关性等性质——这正是 [[RF-DTR]] 用 [[马氏距离正则化]] 改进的出发点。
4. **3D 化表现**：RF-DTR 附录复现的 3D 版本在 RibFrac-GTRefined 上 Dice 0.767、F1 0.630，是最强频率域基线；从原始 RibFrac 到 GTRefined Dice 提升 7.3pt。

## 代表工作
- 原始 2D 方法（Wen et al., ICLR 2022）。
- [[RF-DTR]]: 3D 化与门控/DCT 回归的前身，并在 Table 1/3/4 中作为对比基线。

## 相关概念
- [[DCT-Mask]]
- [[DCT Tokenizer]]
- [[离散余弦变换]]
- [[Regressor-After-Gating]]

---
type: concept
aliases: [DCT-Mask: Discrete Cosine Transform Mask Representation for Instance Segmentation]
---

# DCT-Mask

## 定义
DCT-Mask（CVPR 2021）用 2D DCT 向量编码实例分割的二值掩膜：把掩膜变换到频域后以紧凑 DCT 向量预测掩膜，替代高维像素级解码，降低训练与表示成本。

## 核心要点
1. **频域掩膜表示**：掩膜按网格分块做 2D DCT，用少量低频系数即可重建掩膜轮廓。
2. **与 PatchDCT 的关系**：PatchDCT 在其基础上做逐 patch 精细化。
3. **在 RF-DTR 中的 3D 复现结果**：F1 0.312 / 0.301、Dice 0.339 / 0.340（RibFrac / GTRefined），显著低于其它所有方法——作者自行 3D 适配，是否充分调参未在正文说明，被用作频率域方法（除它之外）优于空间域的论据。

## 代表工作
- [[RF-DTR]]: 作为频率域基线之一（作者 3D 适配）。
- DCT-Mask（Shen et al., CVPR 2021）: 原始 2D 方法。

## 相关概念
- [[PatchDCT]]
- [[DCT Tokenizer]]
- [[离散余弦变换]]

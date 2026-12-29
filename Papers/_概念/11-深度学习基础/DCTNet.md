---
type: concept
aliases: [DCTNet, Discrete Cosine Transform Network]
---

# DCTNet

## 定义
DCTNet（视觉领域有多种同名工作，本笔记指 RF-DTR 引用的频域学习方法 DCTNet / Xu et al., CVPR 2020 系列，以及 Zhao et al., CVPR 2022 的 DCT 深度超分网络）属于在 DCT 频域进行特征学习或重建的网络。

## 核心要点
1. RF-DTR 引用的 Xu et al. (2020) 讨论了 CNN 的低频偏好并利用 DCT 频域学习（frequency-channel selection 去除不显著 DCT 分量）。
2. 在 RF-DTR 实验中，DCTNet 是频率域基线：3D 适配后参数量 19.50 M、FLOPs 27.62 B；RibFrac 检测 F1 0.614 / Sp. 0.973，分割 Dice 0.741；GTRefined 检测 F1 0.516、分割 Dice 0.743。
3. 定位：在 RF-DTR Table 1/3 中通常是「次优」、仅次于 RF-DTR 的强基线之一。

## 代表工作
- [[RF-DTR]]: 作为频率域对比基线（作者 3D 适配）。
- Xu et al. (CVPR 2020): Learning in the Frequency Domain / DCT frequency-channel selection。

## 相关概念
- [[离散余弦变换]]
- [[频率原理]]
- [[PatchDCT]]

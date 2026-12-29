---
type: concept
aliases: [UXNet, 3D UX-Net, 3DUXNet]
---

# 3D UX-Net

## 定义
一种面向 3D 医学图像分割的纯卷积 U 形网络（Lee et al., 2023），以 7×7×7 大核深度卷积和 1×1×1 深度卷积缩放（DCS）构建 UXNet Block，在参数受控下扩大感受野并提升分割性能。

## 数学形式
$$
z^{l} = DWC\left(LN\left(z^{l-1}\right)\right) + z^{l-1}, \qquad z'^{l} = DCS\left(LN\left(z^{l}\right)\right) + z^{l}
$$

## 核心要点
1. 每个 UXNet Block 由 DWC 子层与 DCS 子层交替组成，均采用预归一化与残差连接。
2. DCS 用 1×1×1 深度卷积在通道维缩放特征（可放大至输入通道的 4 倍），不显著增加参数，减少通道冗余。
3. 各阶段之间用卷积核 2×2×2、步长 2 的标准卷积进行下采样与通道交换；典型配置为 4 阶段 × 2 块。
4. 在多个 3D 医学分割基准上超过 Transformer 类模型，同时保持较快推理速度（原作者主张）。

## 代表工作
- [[M2SUXNet]]: 直接以 3D UX-Net 为主干，保留 UXNet Block，并在其编码器与解码器上增加 M2SF 与 EA 模块；Table 6 中重训的 3DUXNet 基线为 Dice 71.45% / IoU 55.58% / Precision 90.68%。

## 相关概念
- [[大核卷积]]
- [[深度可分离卷积]]
- [[层归一化]]
- [[3D U-Net]]

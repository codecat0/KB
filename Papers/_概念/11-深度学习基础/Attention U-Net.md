---
type: concept
aliases: [Attention U-Net, Attention UNet, UNet-att, 注意力U-Net]
---

# Attention U-Net

## 定义
在 U-Net 的跳跃连接上加入注意力门控（Attention Gate）的变体，由 Oktay 等（arXiv:1804.03999）提出：用解码器特征作为查询、编码器特征作为键/值，计算空间注意力图并相乘，突出目标区域、抑制无关背景。

## 数学形式
注意力门控（示意）：
$$
\alpha = \sigma\left(\psi^{\top}\left(\operatorname{ReLU}\left(W_x x_{\text{skip}} + W_g g_{\text{gate}}\right)\right)\right), \qquad \hat{x}_{\text{skip}} = \alpha \odot x_{\text{skip}}
$$

其中 $x_{\text{skip}}$ 为编码器跳跃特征，$g_{\text{gate}}$ 为解码器门控特征，$\alpha\in[0,1]$ 为注意力系数。

## 核心要点
1. 不增加太多参数即可让跳跃连接按空间重要性筛选特征，对胰腺、小病灶等目标有帮助。
2. 注意力权重由低分辨 decoder 特征引导，计算集中于目标区域。
3. 需要与普通 U-Net 对比证明增益，参数量/训练配置对齐后才公平。

## 代表工作
- [[MAPNet]]: Table 2 的 2D 对比基线（引用 [33]，Dice 76.47% / IoU 56.14% / HD 5.2），低于 MAPNet 的 85.41% / 80.37% / 4.34。

## 相关概念
- [[U-Net]]
- [[注意力机制]]
- [[跳跃连接]]

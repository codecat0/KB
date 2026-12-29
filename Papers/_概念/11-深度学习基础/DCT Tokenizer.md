---
type: concept
aliases: [DCT 词元化, DCT 令牌化, DCT Tokenization, 频域 tokenizer]
---

# DCT Tokenizer

## 定义
把空间数据（图像/体数据及其掩膜）按非重叠 patch 切分并逐 patch 做 DCT-II，将每个 patch 变换为该 patch 的频域系数向量（DCT token）的模块。

## 数学形式
$$
\mathcal{B}_t = \operatorname{Patchify}(t) \in \mathbb{R}^{\frac{D}{B}\times\frac{H}{B}\times\frac{W}{B}\times B\times B\times B}
$$

$$
\mathcal{F}_t = \operatorname{DCT\text{-}II}(\mathcal{B}_t), \quad t\in\{\mathcal{V},\mathcal{M}\}
$$

## 核心要点
1. **维度对齐**：patch 边长 $B$ 取 8，与 3D ViT 的 patch 尺寸一致，变换后的 DCT 张量可直接送入 ViT 投影层，无需改编码器结构。
2. **任务重述**：分割变成 patch 级 token 回归——每个 patch 预测 $B^3$ 维 DCT 掩膜 token，推理时经 iDCT 重建掩膜。
3. **门控标签**：由 DCT 直流分量 DCC 判定 patch 状态（0 无骨折 / 1 部分骨折 / 2 完全骨折），沿用 PatchDCT 的阈值规则（[[RF-DTR]] 取 DCC=0→0、DCC=$B^2/\sqrt{2}$→2、其余→1）。
4. **损失空间**：回归损失直接在 DCT token 空间计算，可用频率感知的加权度量（如 [[马氏距离正则化]]）。

## 代表工作
- [[RF-DTR]]: 首个 3D 体数据 + 掩膜联合 DCT tokenizer，$B=8$。
- [[PatchDCT]]: 2D 逐 patch DCT 掩膜表示与三态门控标签。
- [[DCT-Mask]]: 2D 掩膜 DCT 编码。

## 相关概念
- [[离散余弦变换]]
- [[PatchDCT]]
- [[DCT-Mask]]
- [[Vision Transformer]]

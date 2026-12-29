---
type: concept
aliases: [RAG, Regressor-After-Gating, 门控后回归, 门控回归器]
---

# Regressor-After-Gating（RAG）

## 定义
RF-DTR 提出的「先门控、后回归」两阶段机制：每个 ViT 阶段先预测每个 patch 的门控状态（无/部分/完全骨折），再在部分骨折的 patch 上回归其 DCT 掩膜 token，二者共享 S-Conv3D 特征。

## 数学形式
特征共享：

$$
\mathbf{h}^l_{share} = \operatorname{S\text{-}Conv3D}(\bar{\mathbf{h}}^l),\quad \bar{\mathbf{h}}^l=\operatorname{Reshape}(\mathbf{h}^l)
$$

门控与回归：

$$
\hat{\mathcal{G}}^l = \operatorname{Conv3D}(\mathbf{h}^l_{share}) \in \mathbb{R}^{\frac{D}{B}\times\frac{H}{B}\times\frac{W}{B}}
$$

$$
\hat{\mathcal{F}}^l_M = \operatorname{Conv3D}(\mathbf{h}^l_{share}) \in \mathbb{R}^{\frac{D}{B}\times\frac{H}{B}\times\frac{W}{B}\times B^3}
$$

## 核心要点
1. **回归只在部分骨折 patch 上计算**：单阶段损失中回归项只在 $\hat{\mathcal{G}}_{\mathrm{PF}}$（预测为部分骨折的 patch）上平均，门控项在全 patch 平均；避免大量健康体素主导梯度。
2. **共享权重**：4 个阶段的 RAG 模块共享参数，因为各阶段特征空间尺度与回归目标一致，深层特征可视为浅层的条件编码。
3. **效果（RF-DTR Table 4）**：空间输入 + DCT 输出若只用 L1 时 F1 仅 0.303，加入 RAG 后升到 0.653；DCT 输入 + RAG 达 0.671–0.673。RAG 是 DCT 掩膜回归能否工作的关键。
4. **消融（Table 7）**：同时对门控与回归加跨阶段惩罚时最优（F1 0.708 / Dice 0.770）。

## 代表工作
- [[RF-DTR]]: 提出并系统消融 RAG。
- [[PatchDCT]]: 2D 版本的 patch 级分类-回归精炼思路（前身）。

## 相关概念
- [[DCT Tokenizer]]
- [[跨阶段惩罚]]
- [[PatchDCT]]
- [[Vision Transformer]]

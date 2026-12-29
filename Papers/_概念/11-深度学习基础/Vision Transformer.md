---
type: concept
aliases: [ViT, Vision Transformer, 视觉Transformer]
---

# Vision Transformer（ViT）

## 定义
把图像（或 3D 体数据）切成固定大小 patch，将 patch 线性投影为 token 序列并送入 Transformer 编码器的架构；3D 版本把体数据切成 $B\times B\times B$ 立方 patch。

## 核心要点
1. **输入 token**：patch 数 × 通道 → 线性投影到 $d_{model}$，加位置编码后经若干 Transformer 层。
2. **层级化变体**：多阶段 ViT 可输出不同深度的特征 $\mathbf{h}^1,\dots,\mathbf{h}^L$，用于多尺度分割或渐进预测（如 [[RF-DTR]] 用 4 个阶段，每阶段特征均为 $\mathbb{R}^{B^3\times d_{model}}$）。
3. **与 DCT 的兼容**：[[DCT Tokenizer]] 取 $B=8$ 与 ViT patch 尺寸一致，使频域张量可直接进入 ViT 投影层。
4. **3D 医学分割**：[[UNETR]] 用 ViT 作为编码器并接 CNN 解码器；[[Swin UNETR]] 用窗口注意力降低 3D 开销。

## 代表工作
- [[RF-DTR]]: 4 阶段通用 3D ViT 编码器 + 每阶段 DCT token 回归。
- [[UNETR]]: ViT 编码器 + CNN 解码器的 3D 分割代表。
- [[Swin UNETR]]: 3D Swin Transformer 分割骨干。

## 相关概念
- [[DCT Tokenizer]]
- [[UNETR]]
- [[注意力机制]]

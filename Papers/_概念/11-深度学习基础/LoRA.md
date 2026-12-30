---
type: concept
aliases: [Low-Rank Adaptation, 低秩适应, LoRA 微调]
---
# LoRA

## 定义
参数高效微调方法：冻结预训练权重 $W_0$，只训练低秩分解矩阵 $B A$ 作为权重增量，显著减少可训练参数与显存。

## 数学形式
$$
W = W_0 + \Delta W = W_0 + \frac{\alpha}{r} B A, \qquad
B\in\mathbb{R}^{d\times r},\ A\in\mathbb{R}^{r\times k},\ r \ll \min(d,k)
$$
初始化常为 $A$ 高斯、$B$ 零，使训练开始时 $\Delta W=0$。

## 核心要点
1. 优点：可训练参数少（通常 <1%）、可插拔、便于同一基座多任务切换。
2. 关键超参：秩 $r$、缩放 $\alpha$、施加位置（通常所有线性层或仅注意力的 $Q,V$）、dropout。
3. 常用作下游适配协议的"公平比较设置"：所有模型在统一 rank/超参/数据划分下微调。
4. 注意 LoRA 结果与零样本结果分开报告：它衡量微调后的适配能力，不完全代表预训练表示质量。

## 代表工作
- [[MedSIGHT]]: 附录 F.4 / Table 9 沿 ExGra-Med 协议对所有线性层取 rank 32，在 SLAKE/VQA-RAD/PathVQA 上：close 93.2 / 82.3 / 94.2，均高于 HuatuoGPT-Vision（90.1 / 76.8 / 93.3）与 LLaVA-Med 1.5。

## 相关概念
- [[医学大视觉语言模型]]

---
type: concept
aliases: [Group Relative Policy Optimization, 组相对策略优化]
---

# GRPO

## 定义
一种无 critic（价值网络）的策略优化方法：对同一 prompt 采样一组（G）response，用组内相对奖励（标准化 advantage）更新策略，并加 KL 惩罚约束偏离参考策略。

## 数学形式
组内标准化优势：
$$
A_{i}=\frac{r_{i}-\operatorname{mean}(\{r_{j}\}_{j=1}^{G})}{\operatorname{std}(\{r_{j}\}_{j=1}^{G})}
$$
策略目标（裁剪 + KL）：
$$
\mathcal{J}(\theta)=\mathbb{E}\Big[\sum_{i}\min\big(\rho_{i}A_{i},\ \operatorname{clip}(\rho_{i},1-\epsilon,1+\epsilon)A_{i}\big)-\beta\,D_{\mathrm{KL}}(\pi_{\theta}\|\pi_{\mathrm{ref}})\Big]
$$
其中 $\rho_i=\pi_\theta(o_i|q)/\pi_{\theta_{\mathrm{old}}}(o_i|q)$。

## 核心要点
1. 出自 DeepSeekMath（Ref [19]）；相比 PPO 无需单独的价值网络，适合「可验证/可计算奖励」的任务。
2. 奖励必须组内可比较：如本论文用栅格化后掩膜的 [[交并比|mask IoU]]；畸形/截断 response 记 0 奖励。
3. 超参（论文）：每 prompt 8 条 response、采样温度 1.0、clip ratio 0.2、KL 系数 0.01、1 epoch。

## 代表工作
- [[SegScale]]: 从 SFT checkpoint 做 1 epoch GRPO，reward = mask IoU（Eq. (3)，Table 11）；共享公开 mean Dice 75.08→80.62、IoU 67.93→73.01，截断率 4.175%→0.305%（§2.5，Fig. 3）。

## 相关概念
- [[监督微调]]
- [[交并比]]
- [[自回归分割]]

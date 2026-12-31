---
title: "Frequency-Aware Prototype Learning in VLM for Intracranial Aneurysm HR-VWI Segmentation"
method_name: "FAPL-VLM"
authors: [Yixin Wang, Haipeng Wang, Xin Feng, Xiangyun Liao, Weixin Si]
year: 2026
venue: MICCAI 2026
tags: [medical-image-segmentation, intracranial-aneurysm, hr-vwi, vision-language-model, frequency-domain-learning, prototype-learning]
zotero_collection: 图像分割
image_source: local
created: 2026-12-31
---


## 速查卡片

> [!summary] Frequency-Aware Prototype Learning in VLM for Intracranial Aneurysm HR-VWI Segmentation（FAPL-VLM，MICCAI 2026）
> - **核心**: 在 SEEM 视觉语言分割框架上，用文本引导频率增强（TFEM）与前景/上下文双原型库对比门控（DPBM）应对 HR-VWI 颅内动脉瘤边界弱、目标小、背景干扰强的问题
> - **方法**: Haar [[离散小波变换|DWT]] 高频增强 + 文本条件软门控滤波（Eq. 3）注入查询（Eq. 4）；按原型–文本 [[余弦相似度]] 用 TopK/BottomK 构建双原型库（Eq. 1）+ [[对比门控机制|对比门控]]查询精炼（Eq. 2）；损失 $\mathcal{L}_{\mathrm{Dice}}+\mathcal{L}_{\mathrm{BCE}}$
> - **结果**: HiRA 按尺寸分层 Dice 68.16 / 75.07 / 79.18（三档均最高）；MSD Task06 Lung 71.66、Task07 Pancreas 63.12 Dice 亦最高；消融 full model 较 Baseline +1.70 Dice（HiRA）
> - **判决**: 👀 值得借鉴但需补证——频域门控 + 双原型库思路可复用，HiRA 数据集有独立价值；但主结果无方差/显著性、数据划分未说明，相对最强文本基线仅 +0.5~+1.3 Dice，且“小动脉瘤增益最明显”与 Table 1 不符
> - **代码**: https://github.com/wwyx2722-boop/FAPL-VLM （截至 2026-12-31 仅含 README/LICENSE，代码与测试集未上传）

---

## 一句话总结

> 用文本引导小波高频增强（TFEM）与双原型库对比门控（DPBM）改进 SEEM 分割框架，并发布首个 HR-VWI 颅内动脉瘤数据集 HiRA。

---

## 元信息

| 项目 | 内容 |
|------|------|
| 标题 | Frequency-Aware Prototype Learning in VLM for Intracranial Aneurysm HR-VWI Segmentation |
| 期刊/会议 | MICCAI 2026（MICCAI Open Access 版本） |
| 日期 | 2026（MICCAI 2026；PDF 未标注具体收稿/上线日期） |
| DOI | 无（本 PDF 未标注 DOI） |
| 作者 | Yixin Wang<sup>1,2†</sup>, Haipeng Wang<sup>2†</sup>, Xin Feng<sup>3</sup>, Xiangyun Liao<sup>2✉</sup>, Weixin Si<sup>2✉</sup>（†同等贡献，✉通讯作者） |
| 机构 | <sup>1</sup>Southern University of Science and Technology（南方科技大学）；<sup>2</sup>Shenzhen University of Advanced Technology（深圳理工大学）；<sup>3</sup>Zhujiang Hospital（珠江医院） |
| 代码 | https://github.com/wwyx2722-boop/FAPL-VLM（MIT License；截至 2026-12-31 仅 README 与 LICENSE，论文称代码与测试集将发布） |
| 数据 | HiRA / HiRes-Aneurysm（自建 HR-VWI 颅内动脉瘤数据集：83 例患者、2,182 张图像；未发布）；MSD Task06 Lung、Task07 Pancreas（公开） |

---

## 核心贡献

1. **文本引导频率增强模块 TFEM**：对多尺度特征做 Haar [[离散小波变换|DWT]]，高频子带经轻量[[深度可分离卷积]] + 通道级 [[门控机制|门控]]增强，再用文本条件软门控残差更新过滤高频噪声，并经[[交叉注意力]]注入分割查询（§2.2，Eq. 3–4）。
2. **双原型库与对比门控机制 DPBM**：从多尺度特征蒸馏候选原型，按原型–文本 [[余弦相似度]]选出前景/上下文两组原型，用对比门控做“注入前景 − 抑制上下文”的查询残差精炼（§2.1，Eq. 1–2）。
3. **首个 HR-VWI 颅内动脉瘤分割数据集 HiRA**：83 例、2,182 张对比增强 HR-VWI 图像，两位医师独立标注 + 第三位资深医师仲裁，按动脉瘤尺寸分 S/M/L 三档，每图配短文本提示（§3.1）；并在两个 MSD 数据集上做泛化评估。

---

## 问题背景

### 要解决的问题

- 颅内动脉瘤（IA）破裂可致蛛网膜下腔出血且常无明确前驱症状，是高危人群早期检出与纵向随访的关键（§1）；准确分割直接关系动脉瘤尺寸/形态测量与进展评估的可重复性。
- 数字减影血管造影（DSA）是 IA 评估金标准，但有创、昂贵，难以大规模筛查；CTA/MRA 非侵入，但以管腔为中心。高分辨率血管壁成像 HR-VWI 可直接显示动脉瘤壁强化 AWE——炎症介导壁退变与动脉瘤不稳定/破裂风险的影像学标志物（§1，Fig. 1(a)）。
- 但 IA 在 HR-VWI 上属于**小目标**：壁信号弱、边界不清，受不充分的血液抑制（slow-flow）和载瘤动脉干扰，存在严重[[类别不平衡]]；稳定精确的动脉瘤（及瘤壁）分割是增强分级与信号量化的前提（§1）。

### 现有方法的局限

- CTA 只显示管腔形态、看不到壁炎症；DSA 有创且成本高（Fig. 1(a)）。
- HR-VWI 勾画受三类因素影响：模糊的壁边界、不完全血液抑制、载瘤血管干扰（Fig. 1(b)），这些因素削弱高频边界线索。
- 现有分割方法耦合了若干问题：CNN 在类别不平衡下易模糊精细边界；密集全局注意力常被背景/载瘤血管主导而稀释病灶线索；频域边界线索未被充分利用，且下采样与聚合会衰减高频（§1）。
- [[视觉语言模型]]（VLM）可经文本引导引入语义先验，但“朴素的稠密融合常被背景结构主导，稀释弱的动脉瘤线索”（Abstract）；已有文本引导分割方法（LGA、CausalCLIPSeg、LViT、FMISeg）多把文本用于通用条件（§3.4）。
- 已有 IA 分割进展多集中在 CTA（如半监督 CTA 分割 [10]），HR-VWI 上的动脉瘤分割仍缺少基准数据与方法（§1、§3.1）。

### 本文的动机

- 用频率感知方式显式放大边界相关的[[离散小波变换|高频分量]]，并用**语言引导**约束哪些高频响应被保留，避免噪声/血管边缘伪影（TFEM）。
- 用原型压缩多尺度表征：按与文本的相关性区分前景原型与上下文原型，对分割查询做带对比门控的注意力更新，抑制血管等背景干扰、聚焦病灶（DPBM）。

#### Figure 1: Motivation and overview / 动机与总览

![[FAPL-VLM_fig1_motivation.png]]

**说明**：三栏。(a) HR-VWI 特性：CTA 只显示管腔形态（管腔可见、管壁“看不见”），HR-VWI 直接显示管壁与动脉瘤壁强化（AWE），可用于破裂风险评估；(b) 分割挑战：模糊壁边界、不完全血液抑制、载瘤血管干扰使高频边界线索变弱；(c) 作者方案：频率增强（LL/LH/HL/HH 子带中的高频）与 TopK 选出的上下文/前景原型引导聚焦交互，优化前边界毛糙的 mask 经 $\mathcal{L}=\mathcal{L}_{\mathrm{Dice}}+\mathcal{L}_{\mathrm{BCE}}$ 优化后更完整。

---

## 方法详解

### 模型架构

FAPL-VLM 是基于 **SEEM [22] 视觉语言分割框架**的多尺度特征 + 文本引导查询架构（§2，Fig. 2）：

- **输入**：2D HR-VWI 图像（统一缩放至 $1024\times1024$）+ 短放射学风格[[文本提示]]（如 "intracranial aneurysm on brain MRI"）。
- **Backbone**：[[SEEM]] [22] 的视觉编码器（[[FocalNet|FocalNet-Large]]）+ 语言编码器；用 VLM 初始化 [[可学习查询|可学习分割查询]] $Q$（共 $N$ 个）。
- **多尺度特征**：视觉编码器输出多尺度特征 $\{X^l\}_{l=1}^{L}$，同时送入 TFEM 与 DPBM。
- **交互循环（$\times L$ 层）**：每层并行执行 [[#模块 2：TFEM（Text-guided Frequency Enhancement Module，§2.2）|TFEM]] 与 [[#模块 1：DPBM（Dual Prototype Bank and Contrastive Gating Mechanism，§2.1）|DPBM]]，结果相加（$\oplus$）后送入 Self-Attention（[[注意力机制|自注意力]]）。
- **解码**：Prediction Head → Mask Projection 输出分割掩膜；监督为 $\mathcal{L}_{\mathrm{Dice}} + \mathcal{L}_{\mathrm{BCE}}$。
- **规模**：215M 参数、1.236 TFLOPs（对比 CausalCLIPSeg 为 182.16M 参数、3.29 TFLOPs，§3.2）。

#### Figure 2: Overview of the proposed framework / 总体框架

![[FAPL-VLM_fig2_framework.png]]

**说明**：上半为主干流程——图像与文本经视觉语言模型得到多尺度特征 $X^l$ 与查询 $Q$，堆叠 $L$ 层 TFEM/DPBM 后相加，经 Self-Attention、Prediction Head、Mask Projection 输出掩膜，以 $\mathcal{L}_{\text{Dice}}+\mathcal{L}_{\text{BCE}}$ 对照 Ground Truth。左下 (a) DPBM：$P_{\text{raw}}$ 与 Text Embedding 算余弦相似度，TopK/BottomK 得 $P_{\text{fg}}$ 与 $P_{\text{ctx}}$，$Q_{\text{in}}$ 分别对两个原型库做 Cross Attention，由 Gate 组合后残差更新得 $Q_{\text{out}}$。右下 (b) TFEM：$X^l$ 经 DWT 得 $X_{LL}, X_{LH}, X_{HL}, X_{HH}$，高频三支经 SepConv 后与低频支汇合为 $F_{\text{freq}}$；$V=\mathrm{LN}(F_{\text{freq}})$ 与 Text 做 Cross Attention 得 $V'$，由 Gate 控制残差更新得 $F_{\text{out}}$，再与 $Q_{\text{in}}$ 做 Cross Attention 并经 LN 得 $Q_{\text{out}}$。图注：$Q$ 为 query；K/V 在 DPBM 中为 $P_{\text{fg}}/P_{\text{ctx}}$，在 TFEM 中为 $F_{\text{out}}$；MHCA 为多头交叉注意力；“cos”为余弦对齐。

### 核心模块

#### 模块 1：DPBM（Dual Prototype Bank and Contrastive Gating Mechanism，§2.1）

**设计动机**：复杂解剖背景（血管纹理、器官结构）会诱导语义无关激活、把分割查询从病灶区域引开；DPBM 从多尺度视觉特征蒸馏紧凑原型集，按文本相关性构建**前景原型库**与**上下文原型库**，再做对比门控的查询精炼（§2.1）。

**具体实现**：
- *双原型库构建*：多尺度特征 $\{X^l\}_{l=1}^{L}$ 经轻量多尺度蒸馏得到候选原型集 $P_{\text{raw}}=\{p_k\}_{k=1}^{K_{\text{all}}}$；文本嵌入 $T$ 池化为全局文本表示 $\bar{t}$，计算原型–文本相关性 $a_k=\cos(p_k,\bar{t})$；最相关的 TopK 为前景库、最不相关的 BottomK 为上下文库（Eq. 1）。
- *对比门控查询精炼*：查询 $Q$ 分别对 $P_{\text{fg}}$ 与 $P_{\text{ctx}}$ 做多头[[交叉注意力]]（MHCA），由池化后的原型库描述子预测对比门控 $g$，按 Eq. 2 做“加前景、减上下文”的残差更新。
- 论文未给出原型蒸馏与门控 $g$ 的具体公式/实现细节（仅文字与 Fig. 2(a) 示意）。

##### 公式 1: [[原型学习|双原型库构建]]（Eq. 1）

$$
P_{\mathrm{fg}} = \operatorname{TopK}\left(P_{\mathrm{raw}},\ a_k;\ K_{\mathrm{fg}}\right), \qquad
P_{\mathrm{ctx}} = \operatorname{BottomK}\left(P_{\mathrm{raw}},\ a_k;\ K_{\mathrm{ctx}}\right)
$$

**含义**：按原型与全局文本表示的相关性排序，选最相关的 $K_{\mathrm{fg}}$ 个原型作前景库，选最不相关的 $K_{\mathrm{ctx}}$ 个作上下文库。

**符号说明**：
- $\{X^l\}_{l=1}^{L}$：多尺度视觉特征（$L$ 层）
- $P_{\mathrm{raw}} = \{p_k\}_{k=1}^{K_{\mathrm{all}}}$：经轻量多尺度蒸馏得到的候选原型集
- $T$：文本嵌入；$\bar{t}$：池化后的全局文本表示
- $a_k = \cos(p_k, \bar{t})$：第 $k$ 个原型与文本的相关性（[[余弦相似度]]）
- $K_{\mathrm{fg}}, K_{\mathrm{ctx}}$：前景库、上下文库的原型数（论文未给取值）

##### 公式 2: [[对比门控机制|对比门控查询精炼]]（Eq. 2）

$$
Q_{\mathrm{out}} = Q + g \odot \operatorname{MHCA}\left(Q, P_{\mathrm{fg}}, P_{\mathrm{fg}}\right) - (1 - g) \odot \operatorname{MHCA}\left(Q, P_{\mathrm{ctx}}, P_{\mathrm{ctx}}\right)
$$

**含义**：查询 $Q$ 以正门控 $g$ 注入病灶相关的前景原型更新，并以负门控 $1-g$ 减去上下文原型的更新，抑制背景泄漏、聚焦病灶。

**符号说明**：
- $Q$：分割查询；$Q_{\mathrm{out}}$：精炼后的查询
- $g$：对比门控（由池化后的原型库描述子预测；论文未给计算式）
- $\operatorname{MHCA}(q, k, v)$：多头交叉注意力，$q$ 为 query，$k$ 为 key，$v$ 为 value
- $\odot$：逐元素乘积

#### 模块 2：TFEM（Text-guided Frequency Enhancement Module，§2.2）

**设计动机**：高频响应保留精细纹理与边界，但对伪影与扰动更敏感；HR-VWI 边界线索弱，需要“增强频率细节 + 在语言引导下抑制语义无关激活”，再把过滤后的线索注入分割解码（§2.2）。

**具体实现**：
- *频率增强*：对特征图 $X$ 做 Haar 基 [[离散小波变换|DWT]]（[[Haar小波]]），分离低频与高频分量（Fig. 2(b) 的 $X_{LL}, X_{LH}, X_{HL}, X_{HH}$）；高频子带经轻量[[深度可分离卷积]]（SepConv）+ 通道级门控（channel-wise gate）增强，放大边界并抑制噪声；低频与高频特征融合为频率增强表征 $F_{\mathrm{freq}}$（原文未给融合公式）。
- *语言引导过滤与查询注入*：经跨模态交互 [17] 得到更新后的 token 序列；用文本 token 上的最大余弦相似度 [4] 计算 token 级视觉–文本相关性；软[[门控机制|门控]]调制残差更新以过滤 $F_{\mathrm{freq}}$（Eq. 3）；最终通过交叉注意力把过滤后的频率表征注入分割查询（Eq. 4）。
- 注意：原文在 Eq. 2 与 Eq. 3 中复用符号 $g$，但二者是不同门（对比门控 vs 语言引导软门控）。

##### 公式 3: [[门控机制|语言引导软门控残差更新]]（Eq. 3）

$$
F_{\mathrm{out}} = V + g \odot \left(V' - V\right)
$$

**含义**：以视觉 token $V$ 为基准，用软门控 $g$ 控制文本交互后的更新量 $V'-V$，只保留与文本语义相关的频率响应，得到 $F_{\mathrm{out}}$。

**符号说明**：
- $V$：频率增强特征的视觉 token（Fig. 2(b) 中 $V=\mathrm{LN}(F_{\mathrm{freq}})$）
- $V'$：经与文本跨模态交互更新后的视觉 token
- $g$：语言引导软门控（由 token 级视觉–文本最大余弦相似度得到；论文未给计算式）
- $F_{\mathrm{out}}$：过滤后的频率表征

##### 公式 4: [[交叉注意力|频率特征注入分割查询]]（Eq. 4）

$$
Q_{\mathrm{out}} = \operatorname{LN}\left(Q + \operatorname{MHCA}\left(Q, F_{\mathrm{out}}, F_{\mathrm{out}}\right)\right)
$$

**含义**：分割查询 $Q$ 以 $F_{\mathrm{out}}$ 为 key/value 做多头交叉注意力，并以 [[层归一化|LayerNorm]] 稳定，输出更新后的查询 $Q_{\mathrm{out}}$。

**符号说明**：
- $Q$：分割查询；$Q_{\mathrm{out}}$：注入频率线索后的查询
- $\operatorname{MHCA}(\cdot)$：多头交叉注意力
- $\operatorname{LN}(\cdot)$：[[层归一化]]

#### 模块 3：训练目标（Fig. 1(c)、Fig. 2 标注）

##### 公式 5: 训练损失（[[Dice损失]] + [[交叉熵损失|二元交叉熵]]）

$$
\mathcal{L} = \mathcal{L}_{\mathrm{Dice}} + \mathcal{L}_{\mathrm{BCE}}
$$

**含义**：分割监督由 Dice 损失与二元交叉熵损失相加构成（论文仅在 Fig. 1(c)、Fig. 2 标注，未给权重系数与公式编号）。

**符号说明**：
- $\mathcal{L}_{\mathrm{Dice}}$：[[Dice损失]]
- $\mathcal{L}_{\mathrm{BCE}}$：二元交叉熵损失（[[交叉熵损失]]）

---

## 实验

### 数据集

| 数据集 | 规模 | 特点 | 用途 |
|--------|------|------|------|
| HiRA / HiRes-Aneurysm | 83 例患者，2,182 张图像；S(<7 mm) 266、M(7–10 mm) 1,109、L(>10 mm) 807 | 首个 HR-VWI 颅内动脉瘤分割数据集；对比增强 HR-VWI；两位医师独立标注 + 第三位资深医师仲裁；每图配短文本提示；IRB 批准 | 训练/测试（论文未说明划分方式） |
| MSD Task06 Lung | 论文未报告 | 公开基准（[[MSD]]）；边界模糊、上下文复杂 | 泛化评估 |
| MSD Task07 Pancreas | 论文未报告 | 公开基准；同上 | 泛化评估 |

**说明**：HiRA 按动脉瘤最大径分三档（<7 / 7–10 / >10 mm），用于跨尺寸鲁棒性评估；MSD 两任务被作者视为与 HR-VWI 动脉瘤勾画“结构上类似”的公开代理（§3.1）。论文未说明 HiRA 的训练/验证/测试划分（是否按患者划分）与 MSD 的切片采样方式。

### 实现细节

- **Framework**: PyTorch；2 × NVIDIA RTX 4090
- **Visual backbone**: [[FocalNet|FocalNet-Large]]（[[SEEM]] [22] 编码器）
- **优化器**: [[AdamW]]，学习率 $1\times10^{-4}\to1\times10^{-6}$ 余弦退火（[[余弦退火]]）
- **输入/批大小**: $1024\times1024$，batch size 4
- **交互模块隐藏维度**: 256
- **模型规模**: 215M 参数、1.236 TFLOPs（CausalCLIPSeg：182.16M 参数、3.29 TFLOPs）
- **损失**: $\mathcal{L}_{\mathrm{Dice}}+\mathcal{L}_{\mathrm{BCE}}$
- **论文未报告**: 训练轮数、数据划分、随机种子、数据增强、损失权重、原型数 $K_{\mathrm{fg}}/K_{\mathrm{ctx}}$、baseline 复现配置

### 评价指标

- **[[Dice系数|Dice]]（%）** 与 **[[交并比|IoU]]（%）**（Table 1、2、3 全部使用这两项）。

### 主要结果

#### 1. 按动脉瘤尺寸分层的结果（Table 1）

**Table 1. Segmentation performance (%) on HiRA stratified by aneurysm size.**

| Methods | Small (<7 mm) Dice | Small IoU | Medium (7–10 mm) Dice | Medium IoU | Large (>10 mm) Dice | Large IoU |
|---|---|---|---|---|---|---|
| nnU-Net [9] | 62.78 | 50.53 | 73.17 | 61.91 | 76.31 | 66.87 |
| U-Net++ [21] | 60.77 | 49.59 | 70.62 | 61.33 | 75.60 | 66.19 |
| TransUNet [2] | 47.54 | 36.06 | 63.57 | 49.88 | 75.21 | 62.89 |
| Swin-UNet [1] | 59.63 | 47.64 | 69.99 | 59.86 | 75.96 | 63.35 |
| LGA [8] | 61.13 | 48.74 | 67.49 | 58.58 | 75.03 | 63.02 |
| CausalCLIPSeg [3] | 56.67 | 43.72 | 58.02 | 43.97 | 74.02 | 62.52 |
| LViT [11] | 66.75 | 55.88 | 74.59 | 65.92 | 76.17 | 67.05 |
| FMISeg [19] | 67.59 | 55.69 | 74.17 | 62.27 | 77.86 | 65.74 |
| **Ours** | **68.16** | **56.26** | **75.07** | 63.12 | **79.18** | **67.45** |

**说明**：Ours 在三档的 Dice 均最高（68.16 / 75.07 / 79.18）；IoU 在 Small 与 Large 最高，但 **Medium IoU 63.12 低于 LViT 65.92**（低 2.80）。与最强文本引导基线的差值：Small Dice +0.57（vs FMISeg 67.59）、IoU +0.38（vs LViT 55.88）；Medium Dice +0.48（vs LViT 74.59）、IoU −2.80；Large Dice +1.32（vs FMISeg 77.86）、IoU +0.40（vs LViT 67.05）。文本引导方法（LGA/CausalCLIPSeg/LViT/FMISeg）整体优于无文本方法，与作者“文本先验提供互补语义线索”的说法一致（§3.3）。

#### 2. 跨数据集泛化：MSD Task06 Lung / Task07 Pancreas（Table 2）

**Table 2. Performance comparison with existing medical image segmentation methods on the Task06 Lung and Task07 Pancreas datasets.**

| Methods | Backbone | Text | Task06 Lung Dice | Task06 Lung IoU | Task07 Pancreas Dice | Task07 Pancreas IoU |
|---|---|---|---|---|---|---|
| nnU-Net [9] | CNN | ✗ | 60.20 | 49.56 | 56.40 | 44.32 |
| U-Net++ [21] | CNN | ✗ | 57.88 | 46.19 | 56.13 | 44.46 |
| TransUNet [2] | Hybrid | ✗ | 60.96 | 50.35 | 55.86 | 43.65 |
| Swin-UNet [1] | Hybrid | ✗ | 60.13 | 49.88 | 56.58 | 44.61 |
| LGA [8] | Transformer | ✓ | 68.52 | 57.54 | 60.91 | 48.74 |
| CausalCLIPSeg [3] | Hybrid | ✓ | 68.38 | 57.78 | 60.25 | 48.67 |
| LViT [11] | Hybrid | ✓ | 69.13 | 59.25 | 61.70 | 49.82 |
| FMISeg [19] | CNN | ✓ | 70.41 | 60.53 | 62.28 | 50.89 |
| **Ours** | Hybrid | ✓ | **71.66** | **60.84** | **63.12** | **51.84** |

**说明**：Ours 在两个 MSD 任务的 Dice 与 IoU 四项指标上全部最高；相对次优 FMISeg，Lung Dice +1.25、IoU +0.31，Pancreas Dice +0.84、IoU +0.95。所有文本引导方法（60–72 Dice）明显高于无文本方法（56–61 Dice）；表内无误差棒与显著性检验。

#### 3. 消融实验（Table 3）

**Table 3. Ablation study on HiRA, MSD Task06 Lung, and MSD Task07 Pancreas.**

| Method | HiRA Dice | HiRA IoU | Task06 Lung Dice | Task06 Lung IoU | Task07 Pancreas Dice | Task07 Pancreas IoU |
|---|---|---|---|---|---|---|
| **A. Baseline (without any module)** | | | | | | |
| Baseline | 70.52 | 58.38 | 70.26 | 58.24 | 62.07 | 50.44 |
| **B. Text-guidance ablation (only one module)** | | | | | | |
| TFEM w/o Text | 70.15 | 57.86 | 69.87 | 57.82 | 61.75 | 50.12 |
| TFEM w/ Text | 71.64 | 59.60 | 70.78 | 58.53 | 62.88 | 51.23 |
| DPBM w/o Text | 71.24 | 59.13 | 70.42 | 58.25 | 62.17 | 50.36 |
| DPBM w/ Text | 71.77 | 59.77 | 70.89 | 58.67 | 62.65 | 50.86 |
| **C. Full model (TFEM + DPBM)** | | | | | | |
| Ours (Both) | **72.22** | **61.37** | **71.66** | **60.84** | **63.12** | **51.84** |

**关键发现**：
1. **单模块 + 文本均优于 Baseline**：TFEM w/ Text 较 Baseline +1.12 / +0.52 / +0.81 Dice（HiRA / Lung / Pancreas）；DPBM w/ Text +1.25 / +0.63 / +0.58 Dice；DPBM w/o Text 也有小幅提升（+0.72 / +0.16 / +0.10）。
2. **TFEM 无文本时低于 Baseline**：TFEM w/o Text（70.15 / 69.87 / 61.75）分别比 Baseline 低 0.37 / 0.39 / 0.32 Dice——未受文本约束的高频线索会引入伪影与血管边缘（作者在 Limitations 中承认）。
3. **文本引导的增益**：TFEM w/ Text − TFEM w/o Text = +1.49 / +0.91 / +1.13 Dice（≈ +0.9~+1.5）；DPBM w/ Text − DPBM w/o Text = +0.53 / +0.47 / +0.48 Dice（≈ +0.5）。
4. **两模块互补**：Ours (Both) 较 Baseline 提升 +1.70 / +1.40 / +1.05 Dice，较最强单模块（DPBM w/ Text 或 TFEM w/ Text）提升 +0.45 / +0.88 / +0.24 Dice。
5. **统计检验**：配对 Wilcoxon 符号秩检验 + Holm–Bonferroni 校正；作者报告 full model 在所有数据集与指标上显著优于 Baseline 与最佳单模块变体，TFEM w/ Text 在多数指标上优于 TFEM w/o Text（校正后 $p<0.05$）。
6. 注意：正文“improving Dice by +1.3, +1.1, and +1.5 points for TFEM, DPBM, and the full model”一句与 Table 3 数值对不上（见「锐评」）。

### 可视化结果

#### Figure 3: Representative qualitative results on HiRA / HiRA 定性结果

![[FAPL-VLM_fig3_qualitative.png]]

**说明**：三行依次为切片、动脉瘤、瘤壁分割；第一列 GT，其余列为各方法预测。红色为预测掩膜，绿色为分割误差（假阳性/假阴性）。作者称 Ours 的预测边界更锐利完整、背景与载瘤血管假阳性更少（§3.3）。

---

## 锐评

> **判决**：👀 值得借鉴但需补证。TFEM+DPBM 在 VLM 分割框架里思路清晰、可迁移，HiRA 数据集（首个 HR-VWI 动脉瘤分割基准）有独立价值；但主结果增益仅 +0.5~+1.3 Dice 且无方差/显著性检验，数据划分、文本提示、baseline 配置等关键协议缺失，“小动脉瘤增益最明显”的结论与 Table 1 不符，方法还强依赖文本引导（TFEM 无文本时低于 baseline）。适合作为 HR-VWI 动脉瘤分割的参考实现与基线来源借鉴，不宜直接当 SOTA 复现。

### 真正的新意

- **相对 FMISeg [19]（MICCAI 2025，frequency-domain multi-modal fusion for language-guided medical image segmentation）**：频域 + 语言引导的医学分割并非本文首创，本文 Table 2 也把 FMISeg 作为最强基线之一。本文差异在于：(1) 用 Haar [[离散小波变换]] 显式分频，只增强高频三子带，并在 token 级用文本条件软门控过滤（Eq. 3），而非全频段融合；(2) 原型库按原型–文本余弦相关性做 TopK/BottomK 分裂为前景/上下文双库，再以对比门控做“加前景 − 减上下文”的查询更新（Eq. 1–2）。
- **相对原型类分割工作（PRIOR [4]、Song et al. [15]、Tang et al. [16]）**：原型表示、原型–文本最大余弦相似度、原型对比此前已有；DPBM 把原型显式分为“病灶相关 / 上下文”两类并做带符号门控更新，属于组合层面的设计。
- **真正的新增**：(1) 首个 HR-VWI 颅内动脉瘤分割数据集 HiRA（83 例、2,182 图、S/M/L 分层、双医师 + 仲裁标注）；(2) TFEM 管线（DWT 高频增强 → 文本软门控过滤 → 交叉注意力注入）。
- 作者在 Limitations 中自认 “our contribution is an effective integration of existing cues rather than a new mechanism”（§4），判断诚实。

### 最强证据

- **跨数据集结果 Table 2**：MSD Task06 Lung（71.66/60.84）与 Task07 Pancreas（63.12/51.84）四项指标全部第一，较次优 FMISeg 提升 +0.84~+1.25 Dice、+0.31~+0.95 IoU——比只在自建 HiRA 上的结果更有说服力，说明模块不只是对单一数据集过拟合。
- **消融 Table 3** 是全文唯一做统计检验的地方（配对 Wilcoxon + Holm–Bonferroni）：Ours(Both) 在 3 个数据集 × 2 指标上均显著超过 Baseline 与最佳单模块。但 HiRA 上 +1.70 Dice 的消融幅度大于与外部最强基线的差距（+0.48~+1.32），说明模块本身有效、**相对已有 SOTA 的边际收益有限**。
- **效率自报**：215M 参数、1.236 TFLOPs，对比 CausalCLIPSeg 的 182.16M、3.29 TFLOPs（§3.2）——但未给 FLOPs 统计口径与实测推理时间。

### 关键缺口与适用边界

1. **数据划分/防泄漏未报告**：HiRA 为 83 例患者共 2,182 张 2D 切片，论文未说明 train/val/test 是否按患者划分。同一患者相邻切片高度相似，若按图像随机划分会高估性能；此点论文未交代（属“未核实”的协议缺口，不是已证伪）。
2. **“小动脉瘤增益最明显”与 Table 1 不符**：相对最强文本基线，Dice 增益为 Small +0.57、Medium +0.48、Large +1.32（IoU 为 +0.38、−2.80、+0.40）；最大增益在 Large，且 Medium 的 IoU 比 LViT 低 2.80。只有对比不带文本的 nnU-Net（Small +5.38）时“small 提升最明显”才成立；Abstract/§3.3 的表述未限定比较对象。
3. **主表无方差/无显著性**：Table 1、Table 2 均为单点值（无 ±std、无折数、无置信区间、无 p 值），0.48~1.32 Dice 的差距是否显著未知；统计检验只用于消融（Table 3），未用于与基线的主对比。
4. **文本依赖未充分消融**：TFEM w/o Text 低于 Baseline（作者承认）；文本提示只给 1 个示例，prompt 敏感性与模板多样性未评估，“aneurysm-specific prompts” 如何构造未描述；正文 “+1.3, +1.1, and +1.5 points for TFEM, DPBM, and the full model” 与 Table 3 对应差值（TFEM +1.49/+0.91/+1.13，DPBM +0.53/+0.47/+0.48，full−baseline +1.70/+1.40/+1.05）不一致，且 full model 没有 w/o Text 行，该句数据不可复算。
5. **基线公平性未交代**：Table 2 中 Ours 为 Hybrid backbone，基线含 Transformer/CNN/Hybrid；各基线的实现来源（自跑/引用）、backbone、训练轮数、是否同样用 $1024\times1024$ 与相同预算均未说明。MSD 原始是 3D CT 数据集，本文按 2D 切片训练/评估，与常见 3D MSD 报告口径不可直接比较。
6. **泛化与临床下游验证缺失**：单中心 83 例 HiRA + 两个 2D 代理数据集，无外部队列 HR-VWI 验证；引言称分割可为 AWE enhancement grading 奠基，但实验没有做分级或破裂风险评估。
7. **“first” 数据集声明**：作者称首个 HR-VWI 颅内动脉瘤数据集，但文中未对其它已公开 HR-VWI 数据集做对照说明，是否确为首个未独立核实。
8. **代码/数据未发布**：论文称代码与测试集将发布；截至 2026-12-31 仓库仅有 README/LICENSE（MIT），无代码与数据。

### 潜在改进方向

1. 患者级划分 + 交叉验证，主表报告均值±标准差并做基线对比的显著性检验；补充 3D 体积级评估。
2. 文本提示消融：多模板 / 空提示 / 错误提示的鲁棒性；设计无文本 fallback（如可学习类别 token）避免 TFEM 退化。
3. 组件级对照：同 backbone、同分辨率下与 FMISeg 的逐模块对比；DWT 子带选择、$K_{\mathrm{fg}}/K_{\mathrm{ctx}}$、层数 $L$ 的敏感性分析。
4. 补充门控 $g$ 与原型蒸馏的公式/细节，实测推理时间与显存。
5. 临床下游验证：AWE 增强分级、动脉瘤稳定性/破裂风险关联，而不止于 Dice。
6. 解释 Medium 档 IoU 落后与 Large 档增益最大的原因。

### 可复现性评估

- [ ] 代码开源 —— 仓库 `wwyx2722-boop/FAPL-VLM` 已创建（MIT，2026-06-15），但只有 README/LICENSE
- [ ] 预训练模型 —— 未提供
- [ ] 训练细节完整 —— 部分：优化器/学习率/分辨率/batch/硬件/backbone 给出；训练轮数、数据划分、数据增强、损失权重、$K_{\mathrm{fg}}/K_{\mathrm{ctx}}$、门控 $g$ 与原型蒸馏细节缺失
- [ ] 数据集可获取 —— HiRA 未发布（作者称将发布 test set）；MSD 公开

---

## 关联笔记

### 基于
- [[视觉语言模型]]: 文本引导语义先验的来源
- [[SEEM]]: 论文采用的视觉语言分割框架（FocalNet-Large 视觉编码器 + 语言编码器）[22]
- [[离散小波变换]]: TFEM 的频率分解工具（Haar DWT）
- [[原型学习]]: DPBM 的双原型库思想来源（PRIOR [4]、[15]、[16]）

### 对比
- [[MedCLIPSeg Probabilistic Vision–Language Adaptation for Data-Efficient and Generalizable Medical Image Segmentation|MedCLIPSeg]]: 同属 VLM/文本引导的医学图像分割适配工作，可对照其文本对齐方式
- [[RF-DTR]]: 同在医学 CT/影像上处理弱边界小目标的频域思路对照
- nnU-Net、U-Net++、TransUNet、Swin-UNet: 无文本引导的 uni-modal 基线（Table 1、2）
- LGA、CausalCLIPSeg、LViT、FMISeg: 文本引导的多模态分割基线（Table 1、2），其中 FMISeg（MICCAI 2025）为频域 + 语言引导分割

### 方法相关
- [[离散小波变换]]、[[Haar小波]]: TFEM 频率分解
- [[原型学习]]、[[对比门控机制]]、[[余弦相似度]]: DPBM
- [[门控机制]]: 通道级门控（TFEM 高频增强）与软门控（Eq. 3）
- [[交叉注意力]]: MHCA（Eq. 2、4）
- [[深度可分离卷积]]: TFEM 高频子带增强
- [[层归一化]]: Eq. 4 与 Fig. 2(b) 中 LN
- [[可学习查询]]: 分割查询 $Q$
- [[多尺度特征融合]]: 多尺度视觉特征 $\{X^l\}$
- [[类别不平衡]]: HR-VWI 小目标/前景稀疏问题
- [[Dice损失]]、[[交叉熵损失]]: 训练损失
- [[Dice系数]]、[[交并比]]: 评价指标

### 数据相关
- [[HiRA]]: 首个 HR-VWI 颅内动脉瘤分割数据集（83 例/2,182 图）
- [[MSD]]: 泛化评估数据集（Task06 Lung、Task07 Pancreas）
- [[颅内动脉瘤]]、[[HR-VWI]]、[[血管壁强化]]、[[CTA]]、[[MRA]]、[[数字减影血管造影]]: 临床背景

---

*笔记创建时间: 2026-12-31 16:47*

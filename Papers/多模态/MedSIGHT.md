---
title: "MedSIGHT: Towards Grounded Visual Comprehension in Medical Large Vision-Language Models"
method_name: "MedSIGHT"
authors: [Aofei Chang, Le Huang, Alex James Boyd, Parminder Bhatia, Taha Kass-Hout, Fenglong Ma, Cao Xiao]
year: 2026
venue: ICML 2026
proceedings: PMLR 306
tags: [medical-lvlm, grounded-visual-comprehension, medical-image-segmentation, region-perceiver, modality-aware-codebook, vector-quantization, diagnostic-segmentation, medical-vqa]
zotero_collection: 多模态
image_source: mixed
arxiv_html: https://arxiv.org/html/2606.06760v1
created: 2026-12-30
---

## 速查卡片

> [!summary] MedSIGHT: Towards Grounded Visual Comprehension in Medical Large Vision-Language Models
> - **核心**: 把区域查询解码器与 VQ 码本塞进医学 LVLM：输入多一组区域嵌入，输出多一套 576 个可生成的区域码 token，码回投解码成 mask
> - **方法**: UniMed-CLIP(冻结) → Region Perceiver（3 层双交叉注意力 + ConvAdapter，20 查询）→ 接 [I;Qr] 经 P_v→t 入 Qwen3-8B；码本 18 模态×32 码、d_c=64、β=0.25，经 W_m + P_v→t 初始化词表；区域码隐状态经 P_t→v + 分割头出 mask；五阶段训练（RP 20e → v→t 1e → 码本 3e → t→v 3e → 指令微调 3e，72K）
> - **结果**: DiagSeg 诊断 58.9 / 分割 69.9（次优 31.8）；MeCoVQA-G Avg 42.8；理解 Avg 62.3（低于灰底 Lingshu 69.5、HealthGPT-L14 64.7）；消融：RP 结构 +6.1 Seg、去统一微调崩溃
> - **判决**: 👀 系统集成值得借鉴，SOTA 主张需复证——72K 口径不含 647K+60K+250K 预训练数据；DiagSeg 与 BiomedParse 同源且有训练重叠未去污染、基线多为通用域；码本塌缩为器官原型（肝 98% 同码）；无方差/显著性
> - **代码**: https://github.com/Aofei-Chang/MedSIGHT （权重 HF `Caf0914/MedSIGHT`，DiagSeg HF `Caf0914/DiagSeg`）

---

## 一句话总结

> 用双向交叉注意力 Region Perceiver 把 CLIP patch 特征细化为区域嵌入，再用 18 模态×32 码的 VQ 码本把区域嵌入变成 LLM 词表里的可生成区域码，码向量回投后经分割头解码成 mask，五阶段渐进训练后在 DiagSeg 上端到端联合诊断与分割。

---

## 元信息

| 项目 | 内容 |
| --- | --- |
| 标题 | MedSIGHT: Towards Grounded Visual Comprehension in Medical Large Vision-Language Models |
| 期刊/会议 | ICML 2026（Proceedings of the 43rd International Conference on Machine Learning, Seoul, South Korea, PMLR 306） |
| 日期 | 2026-06-04（arXiv 2606.06760v1） |
| DOI | 10.48550/arXiv.2606.06760 |
| 作者 | Aofei Chang, Le Huang, Alex James Boyd, Parminder Bhatia, Taha Kass-Hout, Fenglong Ma, Cao Xiao |
| 机构 | The Pennsylvania State University；GE HealthCare（第一作者 Aofei Chang 工作完成于 GE HealthCare 实习期间） |
| 代码 | https://github.com/Aofei-Chang/MedSIGHT |
| 数据 | DiagSeg 基准：https://huggingface.co/datasets/Caf0914/DiagSeg；训练使用 BiomedParse、PubMedVision 等公开数据 |

---

## 核心贡献

1. **MedSIGHT 统一生成式框架**：在单一因果 LLM 输出序列内同时完成视觉理解、区域定位与像素级分割，无外接分割模块；用区域码 token 替代传统单 `[SEG]` token（§1、§2.1，Fig 2(a)）。
2. **区域感知器 + 模态感知区域码本 + 渐进训练**：RP 以双 [[交叉注意力]] 与卷积适配器上采样输出区域查询；码本按模态分组离散化并以 $W_m$、$\mathcal{P}_{v\to t}$ 接入词表；五阶段训练对齐三者（§2.2–2.4，Algorithm 1，Eq. (1)–(12)）。
3. **DiagSeg 基准**：Grounded Diagnostic Segmentation，要求模型先给出诊断再分割对应区域；1,655 条 VQA+mask，8 模态，GPT-5 生成 + 医师一致性审核（§3，附录 B，Fig 4）。
4. **多基准实验**：在 6 个医学理解基准、DiagSeg、MeCoVQA-G、LoRA 适配、边界框定位上与 LVLM/统一模型对比，并给出消融与 7B 对照（§4，附录 F，Table 2–13）。

---

## 问题背景

### 要解决的问题
医学大视觉语言模型（Med-LVLMs）擅长高层视觉问答，但难以把回答**落到像素级证据**；临床推理需要把"看到了什么（诊断）"与"在哪里（分割/定位）"放进同一个模型。作者认为要同时修**输入端**与**输出端**：输入要超越粗粒度 patch 特征，输出要超越单个 `[SEG]` 符号（§1）。

### 现有方法的局限
- **输入侧**：现有 Med-LVLMs 只用 [[CLIP]] 编码器的 patch 级特征；作者认为上层 patch token 主要编码高层语义，丢弃了病灶边界、器官轮廓、组织纹理等空间细节，导致诊断推理与视觉证据不一致（§1，Fig 1）。
- **输出侧**：LISA、MedPLIB 等用一个特殊 token（如 `[SEG]`）触发外接 SAM-Med2D 分割模块，无法区分不同解剖结构或病理发现，也无法一次输出多个区域（§1，Table 1）。
- **Table 1 的能力对比**：理解型模型（LLaVA-Med、MedFlamingo、HuatuoGPT-Vision、HealthGPT、Lingshu）只有 Patch 输入 + 诊断输出；统一型 VividMed、MedPLIB 有 Patch 输入 + 分割 + 诊断，但仍无 Region 输入与 Region Token 输出；只有 MedSIGHT 五项全 ✓。

#### Figure 1: Med-LVLMs 在 Grounded Diagnostic Segmentation 上的性能对比

![Figure 1](https://arxiv.org/html/2606.06760v1/Figure1.png)

**说明**: 横轴 Segmentation（Dice，0–80），纵轴 Diagnosis（Recall，0–70）。红星为 MedSIGHT（约 70 / 59），位于右上角；圆形为统一型 LVLM（OMG-LLaVA、LISA++、LISA、MedPLIB，Dice 10–35、Recall 10–20），三角为纯理解 LVLM（Lingshu≈56、HuatuoGPT-V≈52、Qwen3-VL≈45、LLaVA-Med≈36 的 Recall，Dice 恒为 0），粉色箭头标注 "The further to the upper right, the better."。**注意**：纯理解模型的诊断 Recall 已接近 MedSIGHT，MedSIGHT 的差异主要在分割轴。

#### Table 1: Med-LVLM 能力对比（模型类型 / 输入粒度 / 输出能力）

| Model | Model Type | Patch | Region | Region Token | Segmentation | Diagnosis |
|-------|------------|:-----:|:------:|:------------:|:------------:|:---------:|
| LLaVA-Med | Comp.-Only | ✓ | ✗ | ✗ | ✗ | ✓ |
| MedFlamingo | Comp.-Only | ✓ | ✗ | ✗ | ✗ | ✓ |
| HuatuoGPT-Vision | Comp.-Only | ✓ | ✗ | ✗ | ✗ | ✓ |
| HealthGPT | Comp.-Only | ✓ | ✗ | ✗ | ✗ | ✓ |
| Lingshu | Comp.-Only | ✓ | ✗ | ✗ | ✗ | ✓ |
| VividMed | Unified | ✓ | ✗ | ✗ | ✓ | ✓ |
| MedPLIB | Unified | ✓ | ✗ | ✗ | ✓ | ✓ |
| **MedSIGHT** | **Unified** | **✓** | **✓** | **✓** | **✓** | **✓** |

**说明**: 输入粒度分 Patch / Region，输出分 Region Token / Segmentation / Diagnosis；只有 MedSIGHT 同时具备 Region 输入与 Region Token 输出（"唯一"为作者按此表列出的模型范围内的主张）。

### 本文的动机
"真正 grounded 的 Med-LVLMs 应该既能感知细粒度视觉细节，又能通过语言表达多样的区域级理解"（§1 Motivation）。因此：
- 用 [[区域感知器]] 把 patch 特征逐步上采样并与 [[可学习查询|区域查询]] 双向交互，压缩成少量区域嵌入喂给 LLM（细粒度感知且 token 数少）；
- 用 [[模态感知码本]] 把区域嵌入离散化为可生成的区域码 token，让 LLM 像输出文字一样输出"哪个区域"，再回投解码为 mask（多样表达且可解释）；
- 三部分表示空间不同，用渐进式训练分阶段对齐（Algorithm 1）。

---

## 方法详解

### 模型架构

MedSIGHT 是 **[[医学大视觉语言模型|LVLM]] + 区域查询解码器 + 离散码本** 的统一生成式架构（Fig 2）：

- **输入**：医学图像 $I$ + 文本提示 $T$。
- **视觉编码**：冻结的 [[CLIP|UniMed-CLIP]]（ViT-L/14，记作 $\mathcal{E}$）输出 patch 级嵌入 $\mathbf{I}$。
- **区域感知**：$\mathcal{R}$ 把 $\mathbf{I}$ 细化为区域嵌入 $\mathbf{Q}_r\in\mathbb{R}^{N\times d}$ 与高分辨率图像特征 $\mathbf{I}_r$（$N=20$，$L=3$）。
- **投影入 LLM**：拼接 $[\mathbf{I};\mathbf{Q}_r]$ 经视觉→文本投影器 $\mathcal{P}_{v\to t}$ 得 $\mathbf{V}$。
- **词表扩展**：[[模态感知码本]] $\mathcal{C}$（$K=18$ 模态 × $M=32$ 码 = 576 个新 token）的嵌入 $\mathbf{C}=\mathcal{P}_{v\to t}(\mathbf{C}_v)$ 与文本嵌入 $\mathbf{T}$、视觉嵌入 $\mathbf{V}$ 一起送入 LLM $\mathcal{M}$（Qwen3-8B）。
- **输出**：文本回复（含区域码如 `[C1_16]`）；区域码 token 的隐状态 $\mathbf{H}_t$ 经文本→视觉投影器 $\mathcal{P}_{t\to v}$ 映射为 $\mathbf{H}_v$，由 RP 的分割头解码成像素级 mask。
- **可训练性**：$\mathcal{E}$ 与 $\mathcal{R}$ 全程冻结；指令微调阶段联合训练 $\mathcal{M},\mathcal{P}_{v\to t},\mathcal{P}_{t\to v},\mathbf{C}$。

![Figure 2](https://arxiv.org/html/2606.06760v1/CVPR_aofei_Fig2_LH2.png)

**Figure 2 说明**: (a) 端到端生成式框架：冻结 UniMed-CLIP → RP 生成 $\mathbf{Q}_r$ → 与 patch 嵌入拼接经 $\mathcal{P}_{v\to t}$ 入 LLM，词表扩入码本 $\mathbf{C}$；LLM 输出区域码触发 $\mathcal{P}_{t\to v}$ 与分割头解码。(b) [[区域感知器]] 结构与预训练：$L$ 层双交叉注意力 + ConvAdapter，匈牙利匹配 + 掩码/分类头。(c) [[模态感知码本]]：按模态分组的 VQ 码本（$K=18$、$M=32$）与 $\mathbf{W}_q/\mathbf{W}_m$ 投影，码向量经 $\mathcal{P}_{v\to t}$ 初始化词表嵌入。

### 整体训练流程（Algorithm 1）

- **输入数据**：$\mathcal{D}_{\text{seg}}$ 分割/检测数据集；$\mathcal{D}_{v\to t}$ 视觉→文本对齐数据；$\mathcal{D}_{t\to v}$ 文本→视觉定位数据；$\mathcal{D}_{\text{inst}}^{r}$、$\mathcal{D}_{\text{inst}}^{g}$ 指令微调数据。
- **初始化**：$\mathcal{E},\mathcal{M}$ 用预训练权重；$\mathcal{R},\mathcal{C},\mathcal{P}_{v\to t},\mathcal{P}_{t\to v}$ 随机初始化。
- **阶段 1 视觉表示准备**：在 $\mathcal{D}_{\text{seg}}$ 上训练 RP；在 $\mathcal{D}_{v\to t}$ 上用 $\mathcal{P}_{v\to t}$ 对齐视觉特征与语言空间。
- **阶段 2 码本学习与对齐**：在 $\mathcal{D}_{\text{seg}}$ 上训练模态感知码本；把区域码作为 $\mathbf{C}$ 加入 LLM 词表；在 $\mathcal{D}_{t\to v}$ 上对齐 $\mathcal{P}_{t\to v}$。
- **阶段 3 统一 grounded 指令微调**：用 $\mathcal{D}_{\text{inst}}^{r}\cup\mathcal{D}_{\text{inst}}^{g}$ 联合微调 $(\mathcal{M},\mathcal{P}_{v\to t},\mathcal{P}_{t\to v},\mathbf{C})$。
- **输出**：兼具区域推理、视觉定位与像素级分割的 MedSIGHT。（实际实现把阶段 2 拆成"码本预训练""$t\to v$ 对齐"两段，共 5 个训练阶段，见附录 D 与仓库 README。）

### 核心模块

#### 模块1：[[区域感知器]]（Region Perceiver，§2.2，附录 A.1）

**设计动机**：在保持 LLM 输入 token 数少的前提下，把 patch 级特征细化到像素/区域级，并给 LLM 提供"空间锚点"（[[可学习查询]] $\mathbf{Q}\in\mathbb{R}^{N\times d}$ 同时编码语义与空间）。

**具体实现**（Fig 2(b)）：
- $L$ 层迭代，第 $l$ 层输入 $\mathbf{Q}^{l-1}$ 与 $\mathbf{I}^{l-1}$（$\mathbf{I}^0=\mathbf{I}$）；
- 先用轻量 [[转置卷积|ConvAdapter]] 上采样得到细粒度 $\mathbf{E}^{l-1}=\text{ConvAdapter}(\mathbf{I}^{l-1})$（沿用 MaskFormer 做法，附录 D 说明 $r\to i$ 交叉注意力用 Mask2Former 的 masked attention）；
- **区域→图像**：$\mathbf{Q}^{l-1}$ 为 query、$\mathbf{E}^{l-1}$ 为 key/value，聚合空间细节后过 FFN 得 $\mathbf{Q}^l$；
- **图像→区域**：以更新后的 $\mathbf{Q}^l$ 为 key/value、$\mathbf{E}^{l-1}$ 为 query，反向更新图像特征得 $\mathbf{I}^l$，形成双向反馈；
- 输出 $\mathbf{Q}_r=\mathbf{Q}^L$（$\mathbb{R}^{N\times d}$）与 $\mathbf{I}_r=\mathbf{I}^L$（$\mathbb{R}^{H^L\times W^L\times d}$），接分割头（与 $\mathbf{I}_r$ 点积）与分类头（轻量 MLP）。

##### 方法公式 (a): [[区域感知器|ConvAdapter 特征上采样]]

$$
\mathbf{E}^{l-1} = \text{ConvAdapter}(\mathbf{I}^{l-1})
$$

**含义**: 每层先把低分辨率 patch 特征上采样为细粒度特征（沿 MaskFormer 的像素解码器思路），再送入交叉注意力。

**符号说明**:
- $\mathbf{I}^{l-1}$: 第 $l$ 层输入图像特征
- $\mathbf{E}^{l-1}$: 上采样后的细粒度特征
- $\text{ConvAdapter}$: 轻量卷积适配器（§2.2；附录未给内部结构/上采样倍率）

##### 方法公式 (b): [[交叉注意力|区域→图像交叉注意力]]

$$
\mathbf{Q}^l = \text{FFN}_r\!\left(\text{CrossAtt}_{r \to i}(\mathbf{Q}^{l-1}, \mathbf{E}^{l-1})\right)
$$

**含义**: 区域查询作 query、上采样图像特征作 key/value，聚合细粒度空间信息后经 FFN 更新；实现上用 Mask2Former 的 masked attention（附录 D）。

**符号说明**:
- $\mathbf{Q}^{l-1}$: 上一层区域查询（$\mathbf{Q}^0$ 为初始化查询）
- $\text{CrossAtt}_{r\to i}$: [[交叉注意力]]
- $\text{FFN}_r$: 前馈网络

##### 方法公式 (c): [[交叉注意力|图像→区域交叉注意力]]

$$
\mathbf{I}^l = \text{FFN}_i\!\left(\text{CrossAtt}_{i \to r}(\mathbf{E}^{l-1}, \mathbf{Q}^{l})\right)
$$

**含义**: 用刚更新的区域查询 $\mathbf{Q}^l$ 作 key/value、图像特征作 query，反过来更新图像特征，形成双向反馈（区别于 Mask2Former 的单向解码）。

**符号说明**:
- $\mathbf{E}^{l-1}$: 图像特征作 query
- $\mathbf{Q}^{l}$: 区域嵌入作 key/value
- $\text{FFN}_i$: 前馈网络

##### 公式 (1): [[区域感知器|区域感知器预训练总损失]]

$$
\mathcal{L}_{\mathcal{R}}(\mathbf{I}_r, \mathbf{Q}_r) = \mathcal{L}_{\text{seg}}(\mathbf{I}_r, \mathbf{Q}_r) + \mathcal{L}_{\text{ce}}(\mathbf{Q}_r),\qquad \mathcal{L}_{\text{seg}}(\mathbf{I}_r, \mathbf{Q}_r) = \lambda_1 \mathcal{L}_{\text{BCE}}(\mathbf{I}_r, \mathbf{Q}_r) + \lambda_2 \mathcal{L}_{\text{Dice}}(\mathbf{I}_r, \mathbf{Q}_r)
$$

**含义**: RP 预训练的总体目标：掩码分割（BCE + Dice 加权）加区域分类交叉熵；$\lambda_1=\lambda_2=5$（沿 Mask2Former）。

**符号说明**:
- $\mathbf{I}_r$: RP 输出的最高分辨率视觉特征图（$H^L\times W^L\times d$）
- $\mathbf{Q}_r$: RP 输出的 $N$ 个区域嵌入
- $\mathcal{L}_{\text{BCE}}, \mathcal{L}_{\text{Dice}}$: 二元交叉熵与 [[Dice损失]]
- $\mathcal{L}_{\text{ce}}$: 区域类别 [[交叉熵损失]]
- $\lambda_1,\lambda_2$: 两项权重，均取 5

##### 公式 (2): [[区域感知器|掩码 logits 预测]]

$$
\hat{\mathbf{M}}_i(\mathbf{I}_r, \mathbf{q}_i) = \sigma\!\left(\mathbf{I}_r \mathbf{q}_i\right), \qquad \hat{\mathbf{M}}_i \in [0,1]^{H^{L} \times W^{L}}
$$

**含义**: 每个区域查询 $\mathbf{q}_i$ 与 $\mathbf{I}_r$ 每个空间位置做点积再经 sigmoid，得到该区域的二值掩码概率图（类 Mask2Former 的 mask 预测方式）。

**符号说明**:
- $\mathbf{q}_i$: 第 $i$ 个最终区域嵌入（$\mathbf{Q}_r$ 的第 $i$ 行，$\in\mathbb{R}^d$）
- $\mathbf{I}_r$: 最高分辨率图像特征
- $\sigma(\cdot)$: sigmoid 激活
- $\hat{\mathbf{M}}_i$: 第 $i$ 个预测掩码（低分辨率 $H^L\times W^L$）

##### 公式 (3): [[区域感知器|掩码双线性插值上采样]]

$$
\tilde{\mathbf{M}}_i(\mathbf{I}_r, \mathbf{q}_i) = \texttt{Interp}\!\left(\hat{\mathbf{M}}_i(\mathbf{I}_r, \mathbf{q}_i),\, H^{*},\, W^{*}\right)
$$

**含义**: 把低分辨率预测掩码双线性插值到真值分辨率，得到用于损失计算的 $\tilde{\mathbf{M}}\in\mathbb{R}^{N\times H^*\times W^*}$。

**符号说明**:
- $\texttt{Interp}(\cdot,H^*,W^*)$: 双线性插值到 $(H^*,W^*)$
- $H^*,W^*$: 真值掩码空间分辨率
- $\tilde{\mathbf{M}}_i$: 对齐分辨率后的预测掩码

##### 公式 (4): [[交叉熵损失|掩码 BCE 损失]]

$$
\mathcal{L}_{\text{bce}}(\mathbf{I}_r, \mathbf{Q}_r) = \mathrm{BCE}\!\left(\tilde{\mathbf{M}}(\mathbf{I}_r, \mathbf{Q}_r),\, \mathbf{M}^{\mathrm{gt}}\right)
$$

**含义**: 逐区域、逐像素的二元交叉熵，监督预测掩码与真值掩码。

**符号说明**:
- $\mathbf{M}^{\mathrm{gt}} = \{\mathbf{M}_i^{\mathrm{gt}}\}_{i=1}^{N}$: 真值二值掩码张量
- $\mathrm{BCE}$: 像素级二元交叉熵

##### 公式 (5): [[Dice损失|掩码 Dice 损失]]

$$
\mathcal{L}_{\text{dice}}(\mathbf{I}_r, \mathbf{Q}_r) = \mathrm{Dice}\!\left(\tilde{\mathbf{M}}(\mathbf{I}_r, \mathbf{Q}_r),\, \mathbf{M}^{\mathrm{gt}}\right)
$$

**含义**: Dice 损失，主要处理医学分割中前景占比小的问题。

**符号说明**:
- $\mathrm{Dice}$: 1 减 [[Dice系数]] 的损失形式

##### 公式 (6): [[Dice损失|分割损失组合]]

$$
\mathcal{L}_{\text{seg}}(\mathbf{I}_r, \mathbf{Q}_r) = \lambda_1\,\mathcal{L}_{\text{bce}}(\mathbf{I}_r, \mathbf{Q}_r) + \lambda_2\,\mathcal{L}_{\text{dice}}(\mathbf{I}_r, \mathbf{Q}_r)
$$

**含义**: 分割损失为 BCE 与 Dice 的加权和。

**符号说明**:
- $\lambda_1, \lambda_2$: 权重，均为 5

##### 公式 (7): [[交叉熵损失|区域级分类损失]]

$$
\hat{\mathbf{y}}_i = \mathcal{D}_{\mathrm{cls}}(\mathbf{q}_i), \qquad \mathcal{L}_{\text{ce}}(\mathbf{Q}_r) = \frac{1}{N}\sum_{i=1}^{N}\mathrm{CE}\!\left(\hat{\mathbf{y}}_i, \mathbf{y}_i^{\mathrm{gt}}\right)
$$

**含义**: 轻量分类头对每个区域查询预测类别，与真值类标签做交叉熵，赋予区域嵌入语义。

**符号说明**:
- $\mathcal{D}_{\mathrm{cls}}$: 轻量分类头
- $\hat{\mathbf{y}}_i$, $\mathbf{y}_i^{\mathrm{gt}}$: 预测与真值区域类别
- $\mathrm{CE}$: 交叉熵

##### 公式 (8): [[区域感知器|区域感知器总目标（附录重述）]]

$$
\mathcal{L}_{\mathcal{R}}(\mathbf{I}_r, \mathbf{Q}_r) = \mathcal{L}_{\text{seg}}(\mathbf{I}_r, \mathbf{Q}_r) + \mathcal{L}_{\text{ce}}(\mathbf{Q}_r)
$$

**含义**: 附录 A.1 对公式 (1) 的重复表述；训练时用 [[匈牙利匹配]] 做一对一分配。

**符号说明**:
- 同公式 (1)

- **数据**：BiomedParse 训练集 $\mathcal{D}_{\text{seg}}$（附录 C 称 >250K 图），20 epoch，lr $1\times10^{-4}$。
- **后续分工**：预训练后 $\mathcal{R}$ 冻结，成为"区域嵌入生成器 + mask 解码头"。

#### 模块2：[[模态感知码本]]（Modality-aware Region Codebook，§2.3，附录 A.2）

**设计动机**：让 LLM 用**语言离散符号**表达区域，且跨模态量化稳定、码与像素定位保持一致。

**具体实现**（Fig 2(c)）：
- 码本 $\hat{\mathbf{C}}=\{\mathbf{c}_{k,m}\}_{k=1,m=1}^{K,M}$，$\mathbf{c}_{k,m}\in\mathbb{R}^{d_c}$，$K=18$（沿 BiomedParse 细粒度模态类目）、$M=32$、$d_c=64$；每个模态 $k$ 独占 $M$ 个码。
- 量化：$\mathbf{W}_q\in\mathbb{R}^{d_c\times d}$ 把 $\mathbf{Q}_r^i$ 投到量化空间，在**全部 $K\times M$ 个码**中取最近邻 $\{k^*,m^*\}=\arg\min\|\mathbf{W}_q\mathbf{Q}_r^i-\mathbf{c}_{k,m}\|_2^2$；再用 $\mathbf{W}_m\in\mathbb{R}^{d\times d_c}$ 映回视觉空间 $\tilde{\mathbf{Q}}_r=\mathbf{W}_m\hat{\mathbf{Q}}_r$。

##### 方法公式 (e): [[模态感知码本|最近邻量化]]

$$
\hat{\mathbf{Q}}_r^i = \mathbf{c}_{k^*,m^*}, \qquad \{k^*, m^*\} = \arg\min_{k,m} \left\| \mathbf{W}_q \mathbf{Q}_r^i - \mathbf{c}_{k,m} \right\|_2^2
$$

**含义**: 把区域嵌入投影到量化空间后在全部 $K\times M$ 个码中取最近邻；$k^*$ 即该区域所属模态、$m^*$ 即码序号，构成 token 字符串 `[C{k*}_{m*}]`。

**符号说明**:
- $\mathbf{W}_q \in \mathbb{R}^{d_c \times d}$: 量化投影矩阵
- $\mathbf{c}_{k,m} \in \mathbb{R}^{d_c}$: 第 $k$ 模态第 $m$ 个码
- $\hat{\mathbf{Q}}_r^i$: 第 $i$ 个区域的离散码

##### 方法公式 (f): [[模态感知码本|量化向量反投影]]

$$
\tilde{\mathbf{Q}}_r = \mathbf{W}_m \hat{\mathbf{Q}}_r
$$

**含义**: 把离散码从量化空间映回区域嵌入空间，使其可被 RP 分割头解码。

**符号说明**:
- $\mathbf{W}_m \in \mathbb{R}^{d \times d_c}$: 回投影矩阵
- $\hat{\mathbf{Q}}_r$: 离散码集合

- **码本训练损失**（Eq. (9)–(12)）：$\mathcal{L}_{\text{codebook}}=\mathcal{L}_{\text{VQ}}+\mathcal{L}_{\text{recon}}+\mathcal{L}_{\mathcal{R}}(\mathbf{I}_r,\tilde{\mathbf{Q}}_r)$，三项等权（附录 A.2 明说不额外加系数）；$\beta=0.25$；只训练码本、$\mathbf{W}_q$、$\mathbf{W}_m$，RP 冻结；同 $\mathcal{D}_{\text{seg}}$ 上 3 epoch，lr $1\times10^{-4}$。

##### 公式 (9): [[向量量化|VQ 损失（码本 + 承诺）]]

$$
\mathcal{L}_{\mathrm{VQ}} = \left\|\operatorname{sg}[\mathbf{Q}_r] - \tilde{\mathbf{Q}}_r\right\|_2^2 + \beta\left\|\mathbf{Q}_r - \operatorname{sg}[\tilde{\mathbf{Q}}_r]\right\|_2^2
$$

**含义**: 标准 VQ-VAE 损失：第一项把码向量拉向编码器输出（codebook loss），第二项用 [[停止梯度]] 让区域嵌入靠近被选码（commitment loss），防止码本塌缩。

**符号说明**:
- $\operatorname{sg}[\cdot]$: 停止梯度算子
- $\tilde{\mathbf{Q}}_r = \{\tilde{\mathbf{q}}_i\}$: 量化并经 $W_m$ 映回的 region 嵌入集合
- $\beta$: commitment 权重，取 0.25（沿 VQ-VAE）

##### 公式 (10): [[向量量化|重建损失]]（$\ell_2$）

$$
\mathcal{L}_{\mathrm{recon}} = \left\|\tilde{\mathbf{Q}}_r - \mathbf{Q}_r\right\|_2^2
$$

**含义**: 让量化回投后的区域嵌入逼近原始区域嵌入，保留细粒度语义。

**符号说明**:
- $\mathbf{Q}_r$: 量化前区域嵌入
- $\tilde{\mathbf{Q}}_r$: 量化回投后区域嵌入

##### 公式 (11): [[向量量化|量化后空间定位保持损失]]

$$
\mathcal{L}_{\mathcal{R}}\big(\mathbf{I}_r,\tilde{\mathbf{Q}}_r\big) = \mathcal{L}_{\mathrm{seg}}\big(\mathbf{I}_r,\tilde{\mathbf{Q}}_r\big) + \mathcal{L}_{\mathrm{ce}}\big(\tilde{\mathbf{Q}}_r\big)
$$

**含义**: 把公式 (1) 中的 $\mathbf{Q}_r$ 换成 $\tilde{\mathbf{Q}}_r$，要求"用码重建出的区域嵌入"仍能解码出正确 mask 与类别，保证码携带空间定位信息。

**符号说明**:
- $\mathcal{L}_{\text{seg}}(\cdot), \mathcal{L}_{\text{ce}}(\cdot)$: 同公式 (6)(7)，输入换为 $\tilde{\mathbf{Q}}_r$

##### 公式 (12): [[向量量化|码本训练总损失]]

$$
\mathcal{L}_{\mathrm{codebook}} = \mathcal{L}_{\mathrm{VQ}} + \mathcal{L}_{\mathrm{recon}} + \mathcal{L}_{\mathcal{R}}(\mathbf{I}_r, \tilde{\mathbf{Q}}_r)
$$

**含义**: 码本训练目标，三项等权、不另设系数（附录 A.2 明说）；只更新码本、$\mathbf{W}_q$、$\mathbf{W}_m$，RP 冻结。

**符号说明**:
- $\mathcal{L}_{\mathrm{VQ}}, \mathcal{L}_{\mathrm{recon}}, \mathcal{L}_{\mathcal{R}}$: 公式 (9)(10)(11)

- **接入 LLM 词表**：$\mathbf{C}_v=\mathbf{W}_m\mathcal{C}\in\mathbb{R}^{(KM)\times d}$，再用训练好的 $\mathcal{P}_{v\to t}$ 得初始嵌入 $\mathbf{C}=\mathcal{P}_{v\to t}(\mathbf{C}_v)$；这 576 个 token 以形如 `[C1_16]`（模态索引\_码索引）的字符串追加到词表。

##### 方法公式 (g): [[模态感知码本|码本到 LLM 词表嵌入初始化]]

$$
\mathbf{C}_v = \mathbf{W}_m \mathcal{C} \in \mathbb{R}^{(KM)\times d}, \qquad \mathbf{C} = \mathcal{P}_{v \to t}(\mathbf{C}_v)
$$

**含义**: 全部 $KM=576$ 个码先用 $\mathbf{W}_m$ 映回区域嵌入空间得 $\mathbf{C}_v$，再用训练好的 $\mathcal{P}_{v\to t}$ 初始化 LLM 词表新增 token 的嵌入 $\mathbf{C}$。

**符号说明**:
- $\mathcal{C}=\{\mathbf{c}_{k,m}\}$: 离散码集合（$K\times M$ 个）
- $\mathbf{C}_v$: 码在区域嵌入空间中的堆叠
- $\mathbf{C}$: LLM 词表中新增的 576 个 token 嵌入

- **文本→视觉对齐**（$t\to v$ 阶段）：LLM 生成区域码 token 时取隐状态 $\mathbf{H}_t$，经 $\mathcal{P}_{t\to v}$ 投回视觉空间 $\mathbf{H}_v=\mathcal{P}_{t\to v}(\mathbf{H}_t)$，由 RP 分割头用 $\mathcal{L}_{\text{seg}}(\mathbf{I}_r,\mathbf{H}_v)$ 监督；只更新 $\mathcal{P}_{t\to v}$ 与 $\mathbf{C}$，数据为 60K 自建 $\mathcal{D}_{t\to v}$，3 epoch，lr $5\times10^{-4}$。

##### 方法公式 (h): [[模态感知码本|文本→视觉投影]]

$$
\mathbf{H}_v = \mathcal{P}_{t \to v}(\mathbf{H}_t)
$$

**含义**: LLM 生成区域码 token 时取其隐状态 $\mathbf{H}_t$，经文本→视觉投影器投回视觉空间，再交 RP 分割头解码（监督为 $\mathcal{L}_{\text{seg}}(\mathbf{I}_r,\mathbf{H}_v)$）。

**符号说明**:
- $\mathbf{H}_t$: 区域码 token 的 LLM 隐状态
- $\mathcal{P}_{t\to v}$: 文本→视觉投影器
- $\mathbf{H}_v$: 视觉空间中的区域提示特征

#### 模块3：渐进式训练与统一指令微调（§2.4，附录 C–D）

- **$v\to t$ 对齐**：$\mathbf{V}=\mathcal{P}_{v\to t}([\mathbf{I};\mathbf{Q}_r])$，冻结 LLM/$\mathcal{E}$/$\mathcal{R}$，只训 $\mathcal{P}_{v\to t}$；数据为 PubMedVision 647K 图像-文本对，1 epoch，lr $5\times10^{-4}$；此阶段不用码本。

##### 方法公式 (d): [[区域令牌|视觉投影输入]]

$$
\mathbf{V} = \mathcal{P}_{v \to t}\!\left([\mathbf{I}; \mathbf{Q}_r]\right)
$$

**含义**: 把 patch 嵌入与区域嵌入拼接后映射到 LLM 空间，作为视觉输入。

**符号说明**:
- $[\mathbf{I}; \mathbf{Q}_r]$: 拼接
- $\mathcal{P}_{v\to t}$: 视觉→文本投影器（MLP/连接器，附录未给结构）

- **统一指令微调**：解冻 $\mathcal{M}$，联合微调 $\mathcal{M},\mathcal{P}_{v\to t},\mathcal{P}_{t\to v},\mathbf{C}$，$\mathcal{L}_{\text{final}}=\mathcal{L}_{\text{LLM}}+\mathcal{L}_{\text{seg}}$；$\mathcal{R},\mathcal{E}$ 冻结；数据 $\mathcal{D}_{\text{inst}}^{r}$（PubMedVision 随机采 60K）+ $\mathcal{D}_{\text{inst}}^{g}$（从 BiomedParse 均匀采 12K 图，用预训练 RP+码本抽出区域码，连图/mask/描述/码一起交给 GPT-5-mini 生成 2–4 轮对话，提示词见 Fig 5），共 72K；3 epoch，lr $2\times10^{-5}$。

##### 方法公式 (i): [[区域令牌|统一指令微调最终损失]]

$$
\mathcal{L}_{\text{final}} = \mathcal{L}_{\text{LLM}} + \mathcal{L}_{\text{seg}}
$$

**含义**: 统一 grounded 指令微调阶段同时优化语言建模损失（文本与区域码生成）与分割损失（区域码隐状态解码出的 mask 与真值一致）。

**符号说明**:
- $\mathcal{L}_{\text{LLM}}$: 标准自回归语言建模损失（含区域码 token）
- $\mathcal{L}_{\text{seg}}$: 公式 (6)，输入为 $\mathbf{H}_v$ 解码的掩码

##### Figure 5: 构建 grounding 指令微调数据 $\mathcal{D}_{\text{inst}}^{g}$ 使用的 GPT-5-mini 提示词

![[MedSIGHT_fig5_prompt.png]]

**说明**: 附录 C 原文嵌入的提示词页（源 PDF `CVPR-Prompts_Part2.pdf` 本地渲染，存于 `多模态/assets/MedSIGHT_fig5_prompt.png`）。转录：

```text
Prompt for unified instruction tuning data generation
System Message:
You are an expert radiologist and dataset curator. You are provided with region-level annotations for one or more medical images.
Each image item includes the following fields: "image_id": integer identifier of the image; "masks": a list of region objects, each containing:
(1) "quantizer_code": unique identifier for this region (e.g., "M1_25").
(2) "sentences": free-text region descriptions (list of strings).
Assume you can see the image implicitly and must use only the provided annotation information (sentences) to perform the tasks below.

Task
For each input image, generate user–assistant dialogues that demonstrate how a model should reason about the image, focusing on segmentation, detection, and localization tasks.

Segmentation and Detection Rules
When the user requests segmentation/detection/localization, the Assistant MUST: (1) Mention the corresponding quantizer codes inline, e.g., "tumor [M1_25]".
(2) Include "mask_ids_order": a list of 0-based indices into the "masks" list, in the same order the Assistant refers to them.

Dialogue Composition Guidelines
(1) Generate 2-4 dialogue rounds per image. (2) The first dialogue should naturally introduce the overall task context, using a realistic and conversational style (not a meta or dataset tone). (3) After the introduction, you should only include those segmentation-related user intents, such as: Direct segmentation/detection requests ("Please segment the tumor."). (4) If there are multiple masks, prioritize clinically significant regions (e.g., tumors, lesions, major organs).
```

#### 模块4：DiagSeg 基准构建（§3，附录 B，Fig 4）

- **任务定义**：给图像和诊断性问题（如 "What is the abnormality observed on this imaging? Please provide the diagnosis and then segment it."），模型须先给出诊断判断，再输出与该诊断对齐的分割 mask。
- **来源**：从 BiomedParse 的异常区域三元组（image–mask–description）抽样，覆盖 13 个源数据集与 8 个模态；共 1,655 条 VQA+mask。
- **生成**：GPT-5（`beta-gpt-5-2025-08-07`）按 Fig 4 提示词生成，严格受 mask 与描述约束；每个 mask 生成一条诊断 QA，答案含短诊断（供开放式 VQA 评测），只含器官无异常的 mask 跳过。
- **人工校验**：100 例随机子集由一名执业医师按 1–5 打"一致性"分，均分 4.96/5（98% 得 5、2% 得 3）；扩展 240 例（8 模态 × 30）两位独立专家均分 4.77 / 4.79（Table 6）。

##### Figure 4: 构建 DiagSeg 使用的 GPT-5 提示词

![[MedSIGHT_fig4_prompt.png]]

**说明**: 附录 B.2 原文嵌入的提示词页（arXiv HTML 未提供该图外链，此处为源 PDF `CVPR-Prompts_Part1.pdf` 本地渲染，存于 `多模态/assets/MedSIGHT_fig4_prompt.png`）。转录：

```text
Prompt for DiagSeg dataset construction
System Message:
You are an expert radiologist and dataset curator. You are given region-level annotations for one or more medical images.
Each image item includes: "image_id": an integer id, "masks": a list of region objects, each with:
"id": id of this mask  "sentences": free-text descriptions (list of strings).
Assume you can see the image implicitly and must use only the provided annotation information (sentences) to perform the tasks below.

Task (produce a single JSON output per image):
• Generate evaluation data in the form of VQA about the image and segmentation based on the provided region information.
• The generated data should target at evaluating diagnosis and segmentation concurrently.
• Follow the style of radiology and clinical reasoning, and make sure the generated questions are natural, factual, and unambiguous.

QA generation rules:
• For each image, generate one diagnostic Q&A pair for each provided mask.
• Each QA serves with 2 evaluation targets: VQA and segmentation.
• For each QA, include a short version of answer for the convenience of evaluation VQA (short diagnosis for open-ended VQA).
• For the mask with only organ and without abnormalities, you should skip it by generating empty QAs.
• For the mask with abnormalities, you may use open-ended questions to ask the diagnosis.
```

##### Table 6: DiagSeg 扩展人工校验（240 例，两专家）

| Modality | Expert A Mean | Expert B Mean | Pearson r | Spearman r |
|----------|:---:|:---:|:---:|:---:|
| CT | 4.90 | 5.00 | n/a | n/a |
| Dermatoscopy | 4.13 | 4.20 | 0.869 | 0.896 |
| Endoscopy | 5.00 | 5.00 | n/a | n/a |
| MRI | 4.80 | 4.67 | 0.775 | 0.777 |
| OCT | 4.97 | 5.00 | n/a | n/a |
| Pathology | 4.83 | 4.90 | 0.745 | 0.745 |
| Ultrasound | 5.00 | 5.00 | n/a | n/a |
| X-Ray | 4.50 | 4.53 | 0.935 | 0.935 |
| **Overall (240 cases)** | **4.77** | **4.79** | -- | -- |

**说明**: 1–5 分"与 GPT-5 生成内容的一致性"。n/a 为一方或双方评分零方差（全同分）。四模态满分附近导致相关不可算；Dermatoscopy 均分最低（4.13/4.20）但相关性最高（0.87/0.90）。这是对"生成 QA 与 mask/描述是否一致"的校验，不是诊断正确率校验。

---

## 实验

### 数据集

**训练数据（§4.1，附录 C）**

| 数据 | 规模 | 用途 |
|------|------|------|
| BiomedParse 训练集 $\mathcal{D}_{\text{seg}}$ | >250K 图像 | 阶段 1 RP 预训练（20 epoch）、阶段 2 码本（3 epoch） |
| PubMedVision $\mathcal{D}_{v\to t}$ | 647K 图像-文本对 | 阶段 1 $v\to t$ 对齐（1 epoch） |
| 自建 $\mathcal{D}_{t\to v}$ | 60K | 阶段 2 $t\to v$ 对齐（3 epoch），含码本 token 的 mask 定位监督 |
| $\mathcal{D}_{\text{inst}}^{r}$ | 60K（PubMedVision 随机采样） | 阶段 3 通用医学指令微调 |
| $\mathcal{D}_{\text{inst}}^{g}$ | 12K（BiomedParse 均匀采 12K 图，RP+码本抽码，GPT-5-mini 生成 2–4 轮对话） | 阶段 3 grounded 指令微调 |
| 合计（指令微调） | 72K | 摘要"72K instruction pairs"仅指这部分 |

**评测基准**：DiagSeg（Joint，1,655）、SLAKE（1,061）、VQA-RAD（451）、PathVQA（6,761）、MMMU-Med（180）、OmniMedVQA（82,316）、MeCoVQA-G（4,126）；外加 S-Chain / MedTrinity-25M 各 100 图边界框、三个 VQA 的 LoRA 适配（Table 7、10）。

#### Table 7: 评测基准数据统计

| Task | Dataset | Data Scale |
|------|---------|-----------|
| Joint | DiagSeg | 1,655 |
| Comp. | SLAKE | 1,061 |
| Comp. | VQA-RAD | 451 |
| Comp. | PathVQA | 6,761 |
| Comp. | MMMU-Med | 180 |
| Comp. | OmniMedVQA | 82,316 |
| Seg. | MeCoVQA-G | 4,126 |

**说明**: MMMU-Med 用验证 split、OmniMedVQA 沿用 HealthGPT 的模态选择（附录 E.2）；MeCoVQA-G 4,142 条删至 4,126 条。

### 实现细节

- **Backbone**：LLM = Qwen3-8B（[[Lingshu- A Generalist Foundation Model for Unified Multimodal Medical Understanding and Reasoning|Lingshu]] 之外的对照用 Qwen2.5-7B）；视觉编码器 = UniMed-CLIP ViT-L/14（[[CLIP]] 医学版）。
- **RP**：$L=3$、$N=20$ 区域查询、$\lambda_1=\lambda_2=5$、$r\to i$ 用 Mask2Former 的 masked attention；20 epoch，lr $1\times10^{-4}$。
- **码本**：$K=18$、$M=32$、$d_c=64$、$\beta=0.25$、三项等权；3 epoch，lr $1\times10^{-4}$。
- **对齐**：$v\to t$ 1 epoch lr $5\times10^{-4}$（只训 $\mathcal{P}_{v\to t}$）；$t\to v$ 3 epoch lr $5\times10^{-4}$（训 $\mathcal{P}_{t\to v}$ 与 $\mathbf{C}$）。
- **指令微调**：3 epoch，lr $2\times10^{-5}$，解冻 LLM，联合训 $\mathcal{M},\mathcal{P}_{v\to t},\mathcal{P}_{t\to v},\mathbf{C}$。
- **硬件**：4×H100。
- **数据生成模型**：`beta-gpt-5-2025-08-07`（DiagSeg）、`beta-gpt-5-mini-2025-08-07`（$\mathcal{D}_{\text{inst}}^{g}$）。
- **未给出**：batch size、优化器/调度/warmup、随机种子、$\mathcal{P}_{v\to t}/\mathcal{P}_{t\to v}$ 与 ConvAdapter 结构细节、推理时 token 数与延迟。
- **LoRA 适配**：所有线性层 rank 32，统一超参/划分，沿 ExGra-Med 协议（附录 F.4）。

### 主要结果

- **医学视觉理解（Table 2）**：Avg 62.3，高于所有非灰底基线（最好 HuatuoGPT-Vision 58.3）；低于灰底 Lingshu-7B 69.5、HealthGPT-L14 64.7；VQA-RAD close 79.9 与 DiagSeg-Diagnosis 58.9 为全表最高。
- **DiagSeg（Table 3）**：诊断 Avg 58.9（次优 OMG-LLaVA 18.3）、分割 Avg 69.9（次优 LISA 31.8 / MedPLIB 31.8）；US 诊断 51.7 < MedPLIB 71.9。
- **MeCoVQA-G（Table 4）**：Avg 42.8 最高，但 5/8 模态不如 MedPLIB。
- **消融（Table 5）**：去 $\mathbf{Q}_r$ 平均理解列下降 2–7 pp、DiagSeg-Seg −10.7；去码本 Seg −9.5；去 $v\to t$ 全列下降；去 $t\to v$ Seg −10.5 且理解下降；去统一微调后崩溃（Avg 从 62.3 级降到 30–45）。
- **扩展实验**：LoRA 三项 close 最高（Table 9）；bbox mIoU 14.0/16.2 最高（Table 10）；7B 变体仍领先（Table 11）；RP 结构消融 +6.1 DiagSeg-Seg（Table 12）；码本大小 Seg 单调升、理解早饱和（Table 13）。

#### 医学视觉理解（Table 2）

| Type | Model | #Params | #Data | VQA-RAD close | VQA-RAD all | SLAKE close | SLAKE all | PathVQA close | PathVQA all | MMMU-Med | OMVQA | DiagSeg-Diagnosis | Avg. |
|------|-------|---------|-------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Comp. | BLIP-2 | 6.7B | - | 43.4 | 36.8 | 41.6 | 35.3 | 48.5 | 28.8 | 27.3 | 26.9 | 22.3 | 34.5 |
| Comp. | LLaVA-v1.5 | 7B | 158K | 51.8 | 42.8 | 37.1 | 37.7 | 53.5 | 31.4 | 32.7 | 44.7 | 45.3 | 41.9 |
| Comp. | InstructBLIP | 7B | 364K | 61.0 | 44.8 | 66.8 | 43.3 | 56.0 | 32.3 | 25.3 | 29.0 | 35.9 | 43.8 |
| Comp. | Yi-VL | 6B | 10K | 52.6 | 42.1 | 52.4 | 38.4 | 54.9 | 30.9 | 38.0 | 50.2 | 33.0 | 43.6 |
| Comp. | InternVL2 | 8B | 7.3M | 64.9 | 49.0 | 66.6 | 50.1 | 60.0 | 31.9 | 43.3 | 54.5 | 42.3 | 51.4 |
| Comp. | Llama-3.2 | 11B | - | 68.9 | 45.5 | 72.4 | 52.1 | 62.8 | 33.6 | 39.3 | 63.2 | 46.4 | 53.8 |
| Comp. | Med-Flamingo | 8.3B | 1.3M | 58.6 | 43.0 | 47.0 | 25.5 | 61.9 | 31.3 | 28.7 | 34.9 | 34.6 | 40.6 |
| Comp. | LLaVA-Med | 7B | 60K | 60.2 | 48.1 | 58.4 | 44.8 | 62.3 | 35.7 | 30.0 | 41.3 | 35.3 | 46.2 |
| Comp. | HuatuoGPT-Vision | 7B | 647K | 69.7 | 60.0 | 69.0 | 60.1 | 63.6 | 41.3 | 43.3 | 66.4 | 51.1 | 58.3 |
| Comp. | Qwen3-VL† | 8B | - | 72.8 | 53.4 | 76.9 | 66.1 | 66.9 | 36.9 | 46.7 | 75.3 | 44.5 | 59.9 |
| Comp. | InternVL3.5† | 8B | 16.3M | 67.7 | 48.9 | 82.1 | 72.2 | 67.0 | 38.6 | 46.0 | 84.5 | 44.6 | 61.3 |
| Comp. | HealthGPT-M3† | 3.8B | 1.5M | 73.7 | 55.9 | 74.6 | 56.4 | 78.7 | 39.7 | 43.3 | 68.5 | 44.1 | 59.4 |
| Comp. | HealthGPT-L14† | 14B | 1.5M | 77.7 | 58.3 | 76.4 | 64.5 | 85.9 | 44.4 | 49.2 | 74.4 | 51.2 | 64.7 |
| Comp. | Lingshu-7B† | 7B | 7.1M | 78.3 | 64.5 | 77.2 | 70.8 | 85.0 | 55.5 | 60.7 | 78.4 | 55.4 | 69.5 |
| Unified | OMG-LLaVA | 7B | 1.2M | 56.3 | 37.6 | 54.6 | 39.9 | 65.2 | 36.2 | 32.7 | 18.3 | 28.0 | 41.0 |
| Unified | MIMO* | 7B | - | 58.8 | - | 57.0 | - | 52.4 | - | - | - | - | - |
| Unified | MedPLIB | 14B/7B | 500K | 58.3 | 34.8 | 48.4 | 37.4 | 35.2 | 18.2 | 28.7 | 61.9 | 13.1 | 37.3 |
| Unified | **MedSIGHT** | 8B | 72K | **79.9** | **61.4** | **70.9** | **60.2** | **66.3** | **42.6** | **51.3** | **68.9** | **58.9** | **62.3** |

**说明**: close = 封闭式准确率，all = 全部问题（封闭+开放）；close/all 沿 LLaVA-Med 协议（开放用 Recall）。† = 原文灰底标注"部分训练于评测基准"的模型。`#Data` 原文定义为"LLM 模块微调阶段所用数据量"，MedPLIB 为 14B 总参/7B 激活的 MoE。*MIMO 未开源，只在原论文三个公开 VQA 数据集上评测。**读表要点**：MedSIGHT 加粗为其行，但按数值 Lingshu-7B 平均 69.5、HealthGPT-L14 64.7 高于 62.3；MedSIGHT 仅在 VQA-RAD close 与 DiagSeg-Diagnosis 两列超过所有灰底模型。

#### DiagSeg 联合诊断-分割（Table 3）

| Model | #Params | Diag CT | Diag MRI | Diag X-ray | Diag Path | Diag US | Diag End | Diag Der | Diag OCT | Diag Avg. | Seg CT | Seg MRI | Seg X-ray | Seg Path | Seg US | Seg End | Seg Der | Seg OCT | Seg Avg. |
|-------|---------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| LISA | 7B | 11.8 | 7.9 | 3.8 | 21.6 | 5.9 | 2.9 | 33.4 | 27.8 | 14.1 | 15.7 | 9.8 | 34.0 | 45.2 | 39.3 | 28.9 | 62.6 | 19.1 | 31.8 |
| LISA++ | 7B | 9.3 | 19.6 | 5.1 | 16.7 | 6.2 | 19.4 | 35.7 | 16.7 | 15.1 | 1.9 | 12.5 | 21.6 | 26.9 | 8.9 | 6.8 | 31.2 | 0.7 | 13.8 |
| LaSagnA | 7B | 3.6 | 4.1 | 1.0 | 8.2 | 5.1 | 0.0 | 14.8 | 2.8 | 4.4 | 9.3 | 8.7 | 18.2 | 30.0 | 14.1 | 18.0 | 34.9 | 12.6 | 18.2 |
| GLaMM | 7B | 11.4 | 20.6 | 6.9 | 16.6 | 38.9 | 10.6 | 22.3 | 3.1 | 16.9 | 1.6 | 4.5 | 16.6 | 22.8 | 9.9 | 5.6 | 26.3 | 0.8 | 11.0 |
| OMG-LLaVA | 7B | 12.7 | 23.0 | 10.7 | 17.0 | 34.6 | 5.5 | 26.9 | 15.7 | 18.3 | 0.9 | 5.1 | 15.5 | 20.7 | 11.7 | 7.7 | 25.9 | 1.0 | 11.1 |
| MedPLIB | 14B/7B | 4.5 | 18.5 | 15.3 | 5.3 | **71.9** | 22.4 | 29.0 | 0.4 | 13.1 | 3.8 | 47.1 | 29.8 | 19.3 | 49.9 | 16.6 | 80.4 | 7.2 | 31.8 |
| **MedSIGHT** | 8B | **54.6** | **54.4** | **59.1** | **80.1** | 51.7 | **62.4** | **40.2** | **69.3** | **58.9** | **65.8** | **82.3** | **57.7** | **52.9** | **65.8** | **70.0** | **87.7** | **55.6** | **69.9** |

**说明**: Diagnosis 用 Recall、Segmentation 用 mean Dice（§4.3）。模态缩写：CT、MRI、X-ray、Path（Digital Pathology）、US（Ultrasound）、End（Endoscopy）、Der（Dermatoscopy）、OCT。MedSIGHT 在诊断 7/8、分割 8/8 模态最高；US 诊断输给 MedPLIB（附录 F.1 归因于 SA-Med2D-20M 乳腺超声重叠，未验证）。

#### MeCoVQA-G 文本提示分割（Table 4）

| Model | Der | CT | PET | X-Ray | End | MR | US | FP | Avg. |
|-------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| LISA | 45.6 | 7.3 | 4.4 | 4.2 | 30.0 | 9.3 | 16.4 | 6.5 | 15.5 |
| LISA++ | 32.0 | 4.2 | 2.3 | 2.1 | 8.8 | 6.3 | 7.2 | 3.4 | 8.3 |
| LaSagnA | 33.6 | 5.0 | 2.3 | 2.6 | 18.0 | 8.7 | 14.1 | 4.7 | 11.1 |
| GLaMM | 33.5 | 2.6 | 1.0 | 2.2 | 9.6 | 3.2 | 4.1 | 2.9 | 7.8 |
| OMG-LLaVA | 23.6 | 3.5 | 0.8 | 2.2 | 11.7 | 2.7 | 5.5 | 3.5 | 6.7 |
| BiomedParse | 69.6 | 40.5 | 18.8 | 25.4 | 66.2 | 20.8 | 8.8 | 72.0 | 40.3 |
| MedPLIB | **79.8** | **57.2** | **65.6** | 6.6 | 46.1 | **26.3** | **34.4** | 5.1 | 40.1 |
| **MedSIGHT** | 71.7 | 46.4 | 22.1 | **26.7** | **70.8** | 23.1 | 9.2 | **72.1** | **42.8** |

**说明**: MeCoVQA-G 来自 MedPLIB（原文 4,142 条，删除 mask 缺失/错误条目后 4,126 条），8 模态含 OOD；MedPLIB 在 5/8 模态高于 MedSIGHT，MedSIGHT 平均最高主要靠 X-Ray、End、FP。

#### 消融实验（Table 5）

| Qr | C | Align v→t | Align t→v | Unified Tuning | VQA-RAD close | VQA-RAD all | SLAKE close | SLAKE all | PathVQA close | PathVQA all | MMMU-Med | OMVQA | DiagSeg-VQA | DiagSeg-Seg | MeCo |
|:--:|:-:|:--------:|:--------:|:--------------:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| ✓ | ✓ | ✓ | ✓ | ✓ | **79.9** | **61.4** | **70.9** | **60.2** | **66.3** | **42.6** | 51.3 | **68.9** | **58.9** | **69.9** | **42.8** |
| ✗ | ✓ | ✓ | ✓ | ✓ | 72.8 | 59.4 | 66.8 | 57.9 | 62.6 | 40.7 | **54.7** | 65.3 | 54.4 | 59.2 | 37.6 |
| ✓ | ✗ | ✓ | ✗ | ✓ | 77.2 | 61.0 | 66.3 | 58.5 | 63.7 | 40.8 | 50.0 | 67.0 | 56.4 | 60.4 | 40.0 |
| ✓ | ✓ | ✗ | ✓ | ✓ | 73.6 | 56.4 | 57.9 | 53.1 | 64.4 | 40.9 | 49.3 | 65.5 | 56.6 | 63.2 | 42.7 |
| ✓ | ✓ | ✓ | ✗ | ✓ | 74.0 | 60.3 | 66.3 | 57.9 | 65.4 | 42.3 | 50.0 | 66.9 | 58.7 | 59.4 | 40.6 |
| ✓ | ✓ | ✓ | ✓ | ✗ | 44.9 | 41.6 | 43.5 | 44.2 | 29.3 | 24.5 | 31.3 | 44.6 | 45.1 | - | - |

**说明**: 第 2 行去 $\mathbf{Q}_r$；第 3 行把码本换成单个 `[SEG]` token（同时无 $t\to v$ 对齐）；第 4 行无 $v\to t$ 对齐；第 5 行无 $t\to v$ 对齐；第 6 行无统一微调（模型不会输出区域码，故分割列为 "-"）。

#### 码本分析（Table 8、Table 13）

##### Table 8: Top-3 区域码分布（100 张腹部 CT，BiomedParse 测试集）

| Anatomy | Rank | Code ID | Frequency |
|---------|------|---------|:---:|
| Liver | Top-1 | C1_16 | 98% |
| Liver | Top-2 | C1_7 | 2% |
| Liver | Top-3 | - | 0% |
| Kidney | Top-1 | C1_19 | 96% |
| Kidney | Top-2 | C1_11 | 3% |
| Kidney | Top-3 | C1_7 | 1% |

**说明**: 作者用来论证"码分配语义一致而非随机"（附录 F.2）；我的解读：同时说明码本高度集中于器官原型，多样性主要体现为跨器官/病灶。

##### Table 13: 码本大小消融（每模态码数 $M$）

| Codebook size | VQA-RAD close | VQA-RAD all | DiagSeg-VQA | DiagSeg-Seg |
|:---:|:---:|:---:|:---:|:---:|
| 8 | 78.7 | 61.0 | 58.6 | 67.9 |
| 16 | 79.9 | 61.2 | 58.6 | 69.1 |
| 32 | **79.9** | **61.4** | **58.9** | 69.9 |
| 64 | 79.5 | 61.3 | 58.8 | **71.4** |

**说明**: 码本主要影响分割（DiagSeg-Seg 67.9→71.4 随 $M$ 单调升），理解指标 8 码即接近饱和；默认取 $M=32$ 为稳定性折衷（附录 F.8）。

#### 区域感知器结构消融（Table 12）

| Setting | VQA-RAD close | VQA-RAD all | DiagSeg-VQA | DiagSeg-Seg |
|---------|:---:|:---:|:---:|:---:|
| Removing $\mathbf{Q}_r$ | 72.8 | 59.4 | 54.4 | 59.2 |
| Simpler Visual Features | 76.0 | 59.7 | 56.6 | 63.8 |
| **MedSIGHT** | **79.9** | **61.4** | **58.9** | **69.9** |

**说明**: "Simpler Visual Features" 保持相同分割预训练数据与损失，但把双交叉注意力 + 迭代细化换成单向 query decoder（附录 F.7）。这是隔离"架构 vs 额外监督"的关键实验，+6.1 DiagSeg-Seg Dice。

#### LoRA 下游微调（Table 9）

| Model | SLAKE close | SLAKE open | VQA-RAD close | VQA-RAD open | PathVQA close | PathVQA open |
|-------|:---:|:---:|:---:|:---:|:---:|:---:|
| LLaVA-Med 1.5 | 88.5 | 83.3 | 74.4 | 36.7 | 93.2 | 38.0 |
| HuatuoGPT-Vision 7B | 90.1 | 85.6 | 76.8 | 41.2 | 93.3 | 37.1 |
| ExGra-Med | 88.9 | 85.1 | 75.2 | 38.9 | 93.3 | 37.9 |
| **MedSIGHT** | **93.2** | **89.9** | **82.3** | **43.9** | **94.2** | **38.1** |

**说明**: close 报 Accuracy，open 报 Recall（附录 F.4，沿 ExGra-Med 协议）。close 优势明显（+3.1 / +5.5 / +0.9 pp），open 优势仅 +0.1–2.7 pp。

#### 零样本边界框定位（Table 10）

| Model | mIoU (S-Chain) | mIoU (MedTrinity-25M) |
|-------|:---:|:---:|
| LISA | 8.8 | 7.7 |
| LISA++ | 9.6 | 7.3 |
| OMG-LLaVA | 12.1 | 7.6 |
| MedPLIB | 13.0 | 10.9 |
| **MedSIGHT** | **14.0** | **16.2** |

**说明**: 各取 100 张子集（S-Chain 英文测试集随机 100；MedTrinity 仅用专家标注 bbox 子集 100），bbox 由解码 mask 外接得到（附录 F.5）。排名第一但绝对 mIoU 很低。

#### Backbone 公平性（Table 11，7B 变体）

| Model | VQA-RAD close | VQA-RAD all | DiagSeg-VQA | DiagSeg-Seg |
|-------|:---:|:---:|:---:|:---:|
| LLaVA-Med | 60.2 | 48.1 | 35.3 | -- |
| HuatuoGPT-Vision | 69.7 | 60.0 | 51.1 | -- |
| OMG-LLaVA | 56.3 | 37.6 | 28.0 | 11.1 |
| MedPLIB | 58.3 | 34.8 | 13.1 | 31.8 |
| MedSIGHT (Qwen2.5-7B) | 74.8 | 60.2 | **62.2** | 67.4 |
| MedSIGHT (Qwen3-8B) | **79.9** | **61.4** | 58.9 | **69.9** |

**说明**: 其他组件与数据日程完全相同，只换 LLM 基座；7B 变体在所有列显著高于同尺度基线，且在 DiagSeg-VQA 超过 8B（+3.3）。

### 可视化结果

#### Figure 3: 码本代表性码的分割 logit 可视化

![Figure 3](https://arxiv.org/html/2606.06760v1/cases.png)

**说明**: 每个码展示 4 张重建分割 logit 图。`[C1_16]` 主要聚焦腹部 CT 肝脏（红框）、`[C1_19]` 肾脏、`[C10_3]` 肿瘤，说明码学到可解释的解剖/病理定位先验（§4.5；§6/附录 F.2 符号 $K$ 见码本设计）。

- **Fig 3**：码本典型码的 logit 图显示 `[C1_16]`→肝、`[C1_19]`→肾、`[C10_3]`→肿瘤，码具解剖语义。

#### Figure 6: 案例分析

![Figure 6](https://arxiv.org/html/2606.06760v1/Case_Study_cropped.png)

**说明**: 三个样例展示生成文本中的区域码与对应解码 mask：乳腺超声 `[C3_11]`（病灶）、脑 MRI `[C10_3]`（肿瘤）、腹部 CT 同时输出 `[C1_16]`（肝）与 `[C1_7]`（脾）并解码双区域 mask，说明单次回复可含多码、不局限于单 `[SEG]` token（附录 F.3）。

- **Fig 6**：乳腺 US、脑 MRI、腹部 CT（肝+脾多码同出）三例展示"先诊断后分割"及多区域输出；第三例是"多码优于单 `[SEG]`"的直接例证。
- **Fig 4/5**：数据构造提示词原文（已在方法详解模块 4 / 模块 3 转录）。

---

## 锐评

> **判决**：👀 值得借鉴的系统集成，但"理解与分割双 SOTA"的主张只成立一半，需独立复证。真正新增的是把 [[Mask2Former]]/[[DETR]] 式"区域查询解码器"双向改写为 [[区域感知器]]、用 [[向量量化]] 的 [[模态感知码本]] 把单个 `[SEG]` 扩成 576 个 [[区域令牌]]（18 模态 × 32 码）、再用五阶段渐进训练与 [[CLIP]] 视觉编码器、Qwen3-8B 接成一个端到端生成式框架——机制组件全是借用（作者 §5 自认受 DETR/Mask2Former 启发），新意在"医学 LVLM 的输入细粒度 + 输出离散化 + 免外部分割器"的工程整合，以及新任务/基准 DiagSeg。最可信的证据是监督匹配的架构消融（Table 12：同等分割监督下换成单向 query decoder，DiagSeg-Seg 从 69.9 降到 63.8）与 LoRA 下游适配（Table 9 三项 close-ended 最高）；但理解任务平均 62.3 实际低于灰底（评测污染）模型 Lingshu-7B 69.5 与 HealthGPT-L14 64.7，只在 VQA-RAD close 与自建 DiagSeg 上领先全部模型；DiagSeg 构造自 RP/码本预训练同一 BiomedParse 语料且作者自己承认训练与源数据集"部分重叠"，主分割结果（69.9 vs 次优 31.8 Dice）含明显主场效应与基线失衡（6 个基线中 5 个为通用域模型）。"仅用 72K 指令对"只统计了 LLM 微调阶段，不含 647K PubMedVision 对齐、60K 自建 grounding 数据与 BiomedParse（>250K 图）预训练。代码、权重、DiagSeg 均已开源，值得复现其"区域码本 + 回解"思路，不宜直接引用其 SOTA 结论。

### 真正的新意

- **[[区域感知器]]（Region Perceiver，§2.2，Fig 2(b)，Eq. (1)–(8)）**：$N=20$ 个 [[可学习查询|区域查询]] + $L=3$ 层迭代；每层先用 [[转置卷积|ConvAdapter]] 上采样图像特征 $\mathbf{E}^{l-1}$，再做**双向 [[交叉注意力]]**（$r\to i$ 更新查询、$i\to r$ 再用更新后的查询反馈更新图像特征），最后接掩码/分类双头，用 [[匈牙利匹配]] 与 [[Dice损失]]+BCE+[[交叉熵损失]] 监督。论文 §5 明确承认"inspired by early work DETR and Mask2Former"，差别在 Mask2Former 无视觉→区域反馈，这里加了反向路径与可学习特征上采样；$r\to i$ 的 masked attention 直接沿用 Mask2Former（附录 D）。因此这是结构改造，不是新原理。
- **[[模态感知码本]]（§2.3，Fig 2(c)，Eq. (9)–(12)）**：VQ-VAE 式最近邻量化（$K=18$ 个模态 × $M=32$ 个码，$d_c=64$，[[停止梯度]] + commitment $\beta=0.25$），额外加 $\ell_2$ 重建与量化后 $\mathcal{L}_{\mathcal{R}}$ 定位保持损失；码本向量经 $W_m$、$\mathcal{P}_{v\to t}$ 初始化成 LLM 词表新增的 576 个 [[区域令牌|区域码 token]]（如 `[C1_16]`）。这是 [[向量量化]] 在医学 LVLM 输出侧的首次（据作者，未全面检索）系统化使用；对比 LISA/MedPLIB 的"单 `[SEG]` token + 外接 SAM-Med2D"范式，区别在于**多码、可组合、无外部分割器**。
- **渐进式五阶段训练（Algorithm 1，附录 D）**：RP 20 epoch → $v\to t$ 对齐 1 epoch → 码本 3 epoch → $t\to v$ 对齐 3 epoch → 统一指令微调 3 epoch，每阶段冻结/解冻集合明确。工程价值在于解决"视觉特征空间—量化空间—LLM 嵌入空间"三者维度与语义错位的稳定优化，但不是新训练范式。
- **DiagSeg 任务与基准（§3，附录 B）**：把"先诊断再分割"形式化为 Grounded Diagnostic Segmentation，用 GPT-5（`beta-gpt-5-2025-08-07`）基于 BiomedParse 异常区域的 image–mask–description 三元组生成 1,655 条 VQA+mask，覆盖 8 个模态。属数据/评测贡献，且是与训练语料同源的"主场"基准（见下）。
- **性质判断**：新意 =「已有组件的医学领域组合 + 词表级区域码本设计 + 新评测任务」，不是新机制、不是新规模化规律。最值得学的是"把区域码作为 LLM 词表可生成 token，再经反向投影回解码器出 mask"的闭环设计。

### 最强证据

- **Table 12 监督匹配消融（附录 F.7）**：与 MedSIGHT 共享同等分割预训练监督、但把双向交叉注意力+迭代细化换成单向 query decoder（"Simpler Visual Features"），VQA-RAD close 76.0 / all 59.7、DiagSeg-VQA 56.6、DiagSeg-Seg 63.8，MedSIGHT 为 79.9 / 61.4 / 58.9 / 69.9（+3.9 / +1.7 / +2.3 / +6.1）。这条隔离了"多一份分割监督"的混杂，支持 RP 架构（而非仅监督量）带来增益；存疑处是未说明两者参数量/训练预算是否对齐。
- **Table 9 LoRA 下游适配（附录 F.4）**：统一 rank-32、统一数据划分下，SLAKE close 93.2 vs HuatuoGPT-Vision 90.1，VQA-RAD close 82.3 vs 76.8，PathVQA close 94.2 vs 93.3；open-ended 差距小（VQA-RAD open 43.9 vs 41.2）。说明区域令牌带来的表示优势能迁移到微调场景。
- **Table 11 7B 对照（附录 F.6）**：换 Qwen2.5-7B 后 DiagSeg-VQA 62.2 / DiagSeg-Seg 67.4 / VQA-RAD close 74.8，仍高于同尺度医学 LVLM；7B 甚至在 DiagSeg-VQA 上超过 8B（62.2 vs 58.9）——支持"增益不全来自更强 LLM"，同时也暗示 1–2 pp 差异在噪声内。
- **Table 4 MeCoVQA-G 总体平均 42.8 最高**：超过 BiomeParse 40.3 与部分训练于该基准训练集的 MedPLIB 40.1；但这主要来自 X-Ray/End/FP 三个模态（见缺口第 6 条）。
- **定性可解释性（Fig 3、Fig 6）**：`[C1_16]` 的 logit 图聚焦肝脏、`[C1_19]` 肾脏、`[C10_3]` 肿瘤；Fig 6 展示乳腺 US、脑 MRI、CT 肝+脾同时输出多码（`[C1_16]`+`[C1_7]`）并解码多区域 mask，是"多码替代单 `[SEG]`"主张最直观的支撑。

### 关键缺口与适用边界

1. **"72K 指令对"是选择性口径**：Table 2 标题明确 `#Data` 只是 "the amount of data used during the LLM module fine-tuning stage"。此外实际用到：PubMedVision 647K 做 $v\to t$ 对齐（§4.1）、自建 60K $\mathcal{D}_{t\to v}$ grounding 数据、以及 BiomedParse 全训练集（附录 C 称 "pool of BiomedParse with more than 250K images"）训练 RP 20 epoch 与码本 3 epoch。总监督量远大于 72K；与 HuatuoGPT-Vision（647K 微调）的对比不是同数据量比较。我的判断：可以说"LLM 指令微调阶段更省数据"，不能说"只用 72K 数据训练"。（作者主张 vs 论文证据明确区分于此。）
2. **理解任务"SOTA"与 Table 2 不符**：平均 62.3 低于灰底 Lingshu-7B 69.5、HealthGPT-L14 64.7，略高于灰底 InternVL3.5 61.3 与 Qwen3-VL 59.9。9 个子指标中 MedSIGHT 只在 VQA-RAD close（79.9 > Lingshu 78.3）与 DiagSeg-Diagnosis（58.9 > Lingshu 55.4，自建基准）超过所有灰底模型；SLAKE close 70.9 vs Lingshu 77.2 / HealthGPT-L14 76.4，PathVQA close 66.3 vs HealthGPT-L14 85.9 / Lingshu 85.0，MMMU-Med 51.3 vs Lingshu 60.7，OMVQA 68.9 vs Lingshu 78.4 / InternVL3.5 84.5。§4.2 正文的表述（"comparable or even superior (e.g., VQA-RAD-close)"）是诚实的，但 Abstract 与贡献 (4) "state-of-the-art ... in both visual comprehension and segmentation" 与表格不一致。另一点：灰底标注是双刃剑——MedSIGHT 自身用 PubMedVision（647K 图像-文本对）做对齐与 $\mathcal{D}_{\text{inst}}^{r}$ 采样，论文未对其与 VQA-RAD/SLAKE/PathVQA/OMVQA/MMMU 的重叠做逐项去污染检查（此为推断风险，未核实，不是已证明缺陷）。
3. **DiagSeg 是主场基准，训练重叠未排除**：DiagSeg 抽自 BiomedParse 的异常区域子集（附录 B.1 列出 Breast Ultrasound、ISIC、CESM、KiTS23、MSD、LIDC-IDRI、NeoPolyp、OCT-CME、PanNuke、COVID-19-CT、QaTa-COV19、SIIM-ACR、UwaterlooSkinCancer 共 13 个源），而 BiomedParse 训练集同时用于 RP、码本、$\mathcal{D}_{t\to v}$ 和 $\mathcal{D}_{\text{inst}}^{g}$（附录 C：从 BiomedParse 均匀采 12K 图）。附录 B.1 自己写明 "existing unified medical LVLMs, including MedSIGHT and MedPLIB, partially overlap with these datasets during training"，但 §3 又写 DiagSeg 来自 "the test sets of multiple public medical datasets"，口径冲突，且全文没有逐图/逐数据集去重率与剔除后结果。因此 69.9 vs 31.8 的巨大领先不能全部归因于方法。
   - **基线失衡**：6 个基线中 LISA、LISA++、LaSagnA、GLaMM、OMG-LLaVA 均为通用域模型（域差距巨大），唯一医学统一模型 MedPLIB 在 US 上反超（诊断 71.9 vs 51.7）。作者归因于 MedPLIB 训练集 SA-Med2D-20M 与 DiagSeg 乳腺 US 重叠（附录 F.1），该解释合理但未验证；同一逻辑同样适用于 MedSIGHT 在其余 7 个模态的分数。
   - **指标宽松**：诊断用 Recall（沿 LLaVA-Med 协议），对开放式回答宽松；人类验证只评"GPT-5 生成 QA 与 mask/description 的一致性"（100 例单一医师均分 4.96/5，98% 得 5、2% 得 3；扩展 240 例 30/模态两位专家 4.77 / 4.79；CT、End、OCT、US 四模态零方差，Pearson/Spearman 为 n/a），没有评估诊断本身的临床正确率，也没有与医师独立诊断做对照。
   - **无误差棒**：全文所有结果单次点值，无种子/置信区间/显著性检验。
4. **消融的混杂与反例（Table 5，Table 13）**：
   - 去掉 $\mathbf{Q}_r$ 后 MMMU-Med 从 51.3 **升到** 54.7，与 §4.5 "drop across almost all datasets" 的概括相左，正文未提；
   - "w/o $\mathcal{C}$" 一行同时去掉了 Align $t\to v$（第 3 行 Align $t\to v$ 列为 ✗），所以"换成单 `[SEG]` token 导致 Seg 69.9→60.4"里混有"少一个对齐阶段"的贡献，码本多样性与 $t\to v$ 对齐无法分离；
   - 码本大小（Table 13）：$M=8$ 时 DiagSeg-Seg 已 67.9、VQA-RAD close 78.7，$M=32$ 为 69.9 / 79.9，码本从 144 扩到 576 token 的净增益约 +2.0 Dice；$M=64$ 的 Seg 71.4 最高但论文仍取 32（为稳定性，属合理取舍）。结合 Table 8：100 张腹部 CT 中肝区域 98% 落 `C1_16`、肾区域 96% 落 `C1_19`，说明码本实际塌缩为器官级原型，"细粒度多样性"故事有限；
   - 7B 在 DiagSeg-VQA 上超过 8B（62.2 vs 58.9），说明 1–3 pp 差异可能只是训练噪声，缺少重复实验支撑。
5. **Figure 1 自身的信息**：诊断 Recall 轴上纯理解模型 Lingshu≈56、HuatuoGPT-V≈52、Qwen3-VL≈45，与 MedSIGHT 58.9 的差距远小于分割轴（它们 Dice=0）。即"联合诊断+分割"对诊断带来的收益相对有限，MedSIGHT 真正差异化的是输出分割 mask，而分割主评测正是自建、有重叠风险的 DiagSeg。
6. **MeCoVQA-G 平均掩盖模态表现（Table 4）**：MedPLIB 在 8 模态中的 5 个高于 MedSIGHT（Der 79.8 vs 71.7、CT 57.2 vs 46.4、PET 65.6 vs 22.1、MR 26.3 vs 23.1、US 34.4 vs 9.2）；MedSIGHT 平均 42.8 领先来自 X-Ray（26.7 vs 6.6）、End（70.8 vs 46.1）、FP（72.1 vs 5.1）。作者强调 MedPLIB 部分训练于 MeCoVQA-G 训练集，但未说明 MedSIGHT 的 BiomedParse/PubMedVision 语料与 MeCoVQA-G 源数据是否重叠（附录 E.3 仅说按 MedPLIB GitHub issue 删除了 mask 缺失/错误条目）。PET 22.1、US 9.2、MR 23.1、X-Ray 26.7 的绝对值说明跨模态零样本分割仍弱。
7. **绝对性能边界**：DiagSeg 诊断 Recall 58.9、多个模态 40–60%；边界框 mIoU 仅 14.0（S-Chain）/16.2（MedTrinity-25M），且是由解码 mask 外接 bbox 得来（附录 F.5），绝对水平很低；US 诊断 51.7 < MedPLIB 71.9 的解释是未验证推断。码本对未见模态的泛化未测（Conclusion 承认需 template/void codes），$K=18$ 的模态划分绑定 BiomedParse 的细粒度类别，推理时如何确定模态 $k$ 也未在正文说明（推断：按代码最近邻在全码本上取，但附录未交代）。
8. **外部观察（仓库 README，非论文证据）**：作者另发 comprehension-only 变体 MedSIGHT-Comp，README 称其在医学 VQA 基准上"achieves even higher performance than the full unified model"并推荐纯理解场景使用（https://github.com/Aofei-Chang/MedSIGHT-Comp）。若属实，意味着码本/分割分支对理解无正贡献甚至略负，与"统一框架同时提升理解与分割"的叙事存在张力；该数字我未独立验证。
9. **写作与一致性小问题**：§1 把码本结构指向 "Figure 1(b)"（应为 Fig 2(c)）；§2.3 "quantified from the continuous codebook representation" 应为 quantized；附录 F.2 "quanlatitive" 应为 quantitative；§4.2 灰底例子只点名 HealthGPT 与 InternVL3.5，未提 Lingshu/Qwen3-VL；Table 5 首行把 MMMU-Med 51.3 加粗而 w/o $\mathbf{Q}_r$ 的 54.7 更高，加粗逻辑与数值矛盾（加粗的是完整模型列，但 54.7 更大）。

### 潜在改进方向

1. **去污染与独立复证**：把 DiagSeg 逐图与 BiomedParse、PubMedVision 及 $\mathcal{D}_{t\to v}/\mathcal{D}_{\text{inst}}$ 做哈希/感知哈希比对，公布重叠率并在剔除后重报分数；或由第三方在全新来源（真实院内测试集、MedSAM3 类外部评测）复验。
2. **解开码本与 $t\to v$ 对齐的混杂**：补"单 `[SEG]` token + 保留 $t\to v$ 对齐"的对照行，并做 $M\in\{1,8,32,64\}$ × 有/无 $t\to v$ 的 2D 消融，量化"多码"本身的净增益。
3. **统计可靠性**：报告多随机种子均值±标准差或 bootstrap 置信区间，说明 Dice 是逐样本平均还是像素汇总，并对 1–3 pp 差异做显著性检验。
4. **码本泛化**：在真正未见模态（PET、FP、病理等）上测试最近邻映射是否崩溃与模态 $k$ 如何推断；引入 null/template 码或模态自适应路由（作者 Conclusion 已提及）；把码本从器官原型推向病灶级（现 98%/96% 集中度过高）。
5. **补齐医学统一基线**：与 BiomedParse、MedSAM3 等强分割模型在同一 prompt/同一分辨率下比；在相同视觉 backbone 下对比 LISA/MedPLIB；报告参数量、输入 token 数、推理延迟与显存，说明 576 个新 token 的代价。
6. **诊断评估升级**：在 Recall 之外报告临床正确的诊断准确率、病灶级 F1 与医师作答参考上界，并对 DiagSeg 诊断正确性（而非仅与描述一致性）做人类审计。

### 可复现性评估

- [x] 代码开源：https://github.com/Aofei-Chang/MedSIGHT （README 列出 5 阶段脚本：`source/` 的 `train_full.sh`/`train_vq_full.sh`，`RegLLM/scripts/` 的 `align_stage1.sh`/`align_regtok_1110.sh`/`instruct_region_1110.sh`；仅静态查看 README，未运行）
- [x] 预训练模型：README 列出 HuggingFace `Caf0914/MedSIGHT` 的 Region Perceiver（`region_perceiver/0079280.pt`）、Region Codebook、Stage-1 mm-adapter、最终 MedSIGHT（`medsight_full_instruct`）；另有 MedSIGHT-Comp 独立仓库（未下载核验）
- [ ] 训练细节完整：论文给了 epoch/lr（RP 20e/1e-4、码本 3e/1e-4、$v\to t$ 1e/5e-4、$t\to v$ 3e/5e-4、指令微调 3e/2e-5）、$\lambda_1=\lambda_2=5$、$\beta=0.25$、$L=3$、$N=20$、$K=18$、$M=32$、$d_c=64$、4×H100、GPT-5/mini 版本号；**缺** batch size、优化器/调度/warmup、随机种子、DiagSeg 与训练集去重、$\mathcal{D}_{t\to v}$ 与 $\mathcal{D}_{\text{inst}}^{g}$ 的采样清单（部分可从代码脚本获取，未逐项核对）
- [x] 数据集可获取：DiagSeg（README 给 https://huggingface.co/datasets/Caf0914/DiagSeg ）；BiomedParse、PubMedVision 为公开资源；README 声称已发布 grounding instruction set

---

## 关联笔记

### 基于
- [[Mask2Former]]: RP 的 masked attention、掩码点积预测与 $\lambda_1/\lambda_2=5$ 损失权重直接沿用
- [[DETR]]: 匈牙利匹配与区域查询式分割框架
- [[CLIP]]（UniMed-CLIP ViT-L/14）: 冻结视觉编码器
- [[Lingshu- A Generalist Foundation Model for Unified Multimodal Medical Understanding and Reasoning|Lingshu]]: 同代医学 LVLM 对照（其 7.1M 训练数据、灰底评测）

### 对比
- [[Qwen2.5-VL Technical Report|Qwen2.5-VL]] / Qwen3-VL / InternVL3.5: 通用 LVLM 理解基线
- MedPLIB、LISA/LISA++/LaSagnA/GLaMM/OMG-LLaVA、BiomedParse: 统一/分割基线
- [[Med3DVLM- An Efficient Vision-Language Model for 3D Medical Image Analysis|Med3DVLM]]: 另一条"医学 LVLM 细粒度 3D 表示"路线

### 方法相关
- [[区域感知器]]: 核心视觉模块
- [[模态感知码本]]、[[向量量化]]、[[区域令牌]]: 离散区域表达
- [[交叉注意力]]、[[可学习查询]]、[[匈牙利匹配]]: RP 的注意力与匹配机制
- [[视觉定位]]、[[医学大视觉语言模型]]: 任务与模型类别
- [[Dice损失]]、[[交叉熵损失]]、[[停止梯度]]、[[转置卷积]]、[[层归一化]]、[[注意力机制]]
- [[LoRA]]: 下游适配实验

### 数据相关
- [[DiagSeg]]: 本文提出的联合诊断-分割基准
- MeCoVQA-G（MedPLIB）、BiomedParse、PubMedVision、SLAKE、VQA-RAD、PathVQA、MMMU-Med、OmniMedVQA、S-Chain、MedTrinity-25M

---

*笔记创建时间: 2026-12-30*

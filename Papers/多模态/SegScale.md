---
title: "SegScale: Exploring Scaling Laws for Generalizable Medical Image Segmentation"
method_name: "SegScale"
authors: [Sicheng Yang, Hongqiu Wang, Haipeng Zhou, Fei Song, Jiashu Xu, Rui Tang, Long Bai, Guang Yang, Nassir Navab, Yike Guo, Lei Zhu]
year: 2026
venue: arXiv
tags: [medical-image-segmentation, vision-language-model, autoregressive-segmentation, scaling-law, reinforcement-learning, grpo, polygon-representation]
zotero_collection: 多模态
image_source: online
arxiv_html: https://arxiv.org/html/2612.39464v1
created: 2026-12-31
---


## 速查卡片

> [!summary] SegScale: Exploring Scaling Laws for Generalizable Medical Image Segmentation
> - **核心**: 把医学图像分割改写为「逐点描边」的下一词元预测：视觉-语言模型直接以文本生成目标边界多边形坐标，不用专用分割解码器
> - **方法**: 底座 Qwen3.5-9B；掩膜 → Douglas-Peucker 简化多边形坐标序列 → SFT（逐词元 NLL）→ GRPO（每提示 8 采样，mask IoU 奖励）；270 数据集 / 12 模态 / 3.62M 图像 / 16.15M 标注
> - **结果**: 共享公开 80.62 Dice / 73.01 IoU（BiomedParse 75.23）；内部 72.21（41.38）；外部 64.04（UniBiomed 41.49）；0.8B→9B Dice 51.05→64.58，数据 25%→100% 64.58→75.08；RL +5.54 Dice、截断率 4.175%→0.305%
> - **判决**: 👀 值得借鉴但需补证——方向（让分割成为 LLM 原生能力）与数据/RL 收益有说服力；但 "scaling law" 仅 4 个模型点、无幂律拟合，基线数据量不对等，自回归解码成本（最高 32,768 tokens）未量化
> - **代码**: https://github.com/script-Yang/SegScale

---

## 一句话总结

> 把分割掩膜转成顺时针多边形坐标文本序列，让 Qwen3.5-9B 以下一词元预测逐点描出边界，再用 IoU 奖励的 GRPO 提升掩膜重叠，并在 270 个数据集、12 种模态上探究模型/数据缩放与强化学习收益。

---

## 元信息

| 项目 | 内容 |
| --- | --- |
| 标题 | SegScale: Exploring Scaling Laws for Generalizable Medical Image Segmentation |
| 期刊/会议 | arXiv 预印本（cs.CV；页面未注明投稿会议） |
| 日期 | 2026-12-23（arXiv 2612.39464v1） |
| DOI | 10.48550/arXiv.2612.39464 |
| 作者 | Sicheng Yang, Hongqiu Wang, Haipeng Zhou, Fei Song, Jiashu Xu, Rui Tang, Long Bai, Guang Yang, Nassir Navab, Yike Guo, Lei Zhu |
| 机构 | 香港科技大学（广州）；香港中文大学；慕尼黑工业大学（CAMP）；帝国理工学院 |
| 代码 | https://github.com/script-Yang/SegScale（Apache 2.0，含 SFT / RL / 评测代码） |
| 数据 | 270 个数据源（246 训练 + 24 外部评测）的链接见 Table 1；模型权重 https://huggingface.co/yscript/SegScale |

---

## 核心贡献

1. **分割即下一词元预测**：把掩膜表示为多边形坐标序列，用通用 VLM 的标准语言建模头直接输出坐标文本，再栅格化为掩膜，**不引入专用掩膜解码器**（§2.1–2.2，§4.1，Eq. (1)）。
2. **跨 270 数据集 / 12 模态的规模化训练与评测**：过滤去重后用 246 个数据集的 3.62M 图像、16.15M 标注训练；在 774,619 个 image–target 对（34 公开子集 / 77 内部子集 / 24 外部数据集）上评测（§2.1，§4.1，Tables 8–9）。
3. **缩放规律与 RL 的实证**：0.8B–9B 模型缩放、25%–100% 数据缩放均降低 token loss 并提升 Dice；GRPO 以 mask IoU 为奖励，在 7/9 模态提升 9B 模型，Dice 75.08→80.62，截断率 4.175%→0.305%（§2.4–2.5，Fig. 3）。
4. **注意力随描边移动的可视化**：提取每个顶点预测前的自注意力权重，展示视觉注意力沿目标边界移动（§2.6，§4.6，Figs. 4–5，Eqs. (5)–(6)）。
5. **三个基准上均达第一**：共享公开、内部、外部基准的 mean Dice 均第一，并在附录给出 13 张完整数据/结果表。

---

## 问题背景

### 要解决的问题
医学图像分割需要为任意图像与文本目标输出像素级掩膜；现有系统多为任务专用网络或「VLM + 专用 mask decoder」，模型发布后各自孤立演进。作者设想：边界逐点描拟天然对应自回归生成，若把分割做成 LLM 的**原生能力**，就能直接继承 LLM 生态在预训练、后训练与推理上的进展（§1）。

### 现有方法的局限
- **专用解码器路线**：SAM3、Medical-SAM3、BiomedParse、UniBiomed 等仍通过专用 mask decoder 输出掩膜，难以直接享受 LLM 训练/后训练/推理基础设施的红利（§1）。
- **已有 VLM 描边工作**：近期有研究让冻结的多模态 LLM 在 CT/MRI 切片上生成轮廓（RadContour、MedSegHarness），自然图像里也有 PolyFormer（多边形序列生成）和 SimpleSeg（点预测）（Refs [9,11,12,14]）；但**是否语言建模的缩放规律与 RL 也适用于自回归医学分割并不清楚**（§1）。

### 本文的动机
边界逐点描拟 ≈ 自回归生成；坐标文本可直接用标准 LM head 输出，绕开专用解码器；因此扩大数据与模型规模、并用 RL 直接优化掩膜重叠应当带来增益（§1，§2.2）。

---

## 方法详解

### 模型架构

SegScale 采用**视觉-语言模型**统一的生成式架构（无专用 mask decoder）：
- **输入**：图像 $I$（统一 resize 至 $1024\times1024$）+ 文本提示（"Segment the {target} in this image."）
- **视觉编码器**：把图像编码为视觉 token（注意力分析中提到共 1,024 个图像 token，对应 $32\times32$ 网格）
- **语言模型**：自回归地一次一个点地生成边界坐标文本，每个预测以已生成的坐标为条件；用标准 LM head 生成坐标
- **输出**：[[多边形坐标表示|多边形坐标序列]]（JSON 嵌套列表），经 [[多边形栅格化|栅格化]] 得到原分辨率二值掩膜
- **训练**：两阶段——[[监督微调]]（逐词元损失，Eq. (2)）→ [[GRPO]]（mask IoU 奖励，Eq. (3)）

#### Figure 1: Overview of SegScale for autoregressive medical image segmentation

![Figure 1](https://arxiv.org/html/2612.39464v1/SegScale_ABCD.png)

**说明**: a 展示跨解剖区域的代表性分割目标；b 为 12 种成像模态的目标分布（外圈条为各模态训练标注数的对数刻度）；c 是数据预处理与两阶段训练：二值掩膜 → 多边形坐标序列 → SFT 自回归生成（以心脏 MRI 心肌内外边界为例）→ RL 每提示生成 8 条 response，按预测/参考掩膜 IoU 给奖励（胸 CT 全心示例中 7 条完整、1 条截断记 0 奖励）；d 是 SegScale、UniBiomed、BiomedParse、Medical-SAM3、SAM3 在共享公开/内部/外部三个基准上的分模态 mean Dice 雷达图（各轴刻度独立）。

### 核心模块

#### 模块1: 掩膜到多边形坐标的表示与数据构造

**设计动机**：把二维掩膜变成一维、可被 LLM 逐 token 生成的多边形坐标序列；每个轮廓按顺时针、从最上（并列取最左）顶点开始，坐标量化到 $[1,1000]$（§4.1）。

**具体实现**（§4.1）：
- 提取每个连通分量的**外边界**与**孔洞的内边界**（如心肌需两条嵌套轮廓）；轮廓用 [[Douglas-Peucker算法]] 简化，默认容差为轮廓周长的 0.1%
- 横纵坐标分别按图像宽高归一化，乘 1000 后四舍五入为 $[1,1000]$ 的整数；去掉零长边
- 从最上（并列取最左）顶点起**顺时针**排列，省略重复的起始顶点；轮廓按绝对面积降序；整体编码为嵌套列表
- 重构时用 [[偶奇填充规则|even–odd 规则]] 填充：$\widetilde{M}=\mathcal{R}(\mathcal{C}(M))$；SFT 只保留非空且重构 IoU ≥ 0.95 的掩膜；RL 另从原始训练划分中采 100,000 个 image–prompt 对并平衡目标类别

##### 公式1: [[多边形坐标表示|掩膜的多边形序列表示]]

$$
P=\mathcal{C}(M)=(C_{1},\ldots,C_{K}),\qquad C_{k}=\big((x_{k,1},y_{k,1}),\ldots,(x_{k,n_{k}},y_{k,n_{k}})\big)
$$

**含义**: 将二值掩膜 $M$ 表示为由 $K$ 个有序多边形（轮廓）组成的序列，每个轮廓是一串顶点坐标。

**符号说明**:
- $M$: 目标二值掩膜
- $\mathcal{C}(\cdot)$: 掩膜 → 多边形序列的转换算子
- $K$: 轮廓（contour）数量
- $n_k$: 第 $k$ 个轮廓的顶点数
- $(x_{k,j}, y_{k,j})$: 第 $k$ 个轮廓第 $j$ 个顶点的归一化整数坐标

#### 模块2: 提示词与输出格式约束

系统提示固定 JSON 输出格式、坐标刻度与轮廓排序规则；用户提示只把目标描述填入模板。这套约束保证模型输出可被确定性解析与栅格化（§4.1，Table 13）。

#### Table 13: SegScale prompts

| 字段 | 内容 |
| --- | --- |
| System prompt | `You segment the requested target in a medical image. Output only a JSON array of polygon rings, with schema [[[x,y],...],...]. Do not output prose, Markdown, class names, or confidence scores. Coordinates are integers: round(x/image_width*1000), round(y/image_height*1000), clipped to [1,1000]. List all external and hole boundaries; reconstruction uses the even-odd fill rule. Use clockwise rings starting at their topmost then leftmost vertex, ordered by decreasing absolute area.` |
| User prompt | `<image>` Segment the {target} in this image. |

**说明**: system prompt 原文即约束 JSON schema、坐标量化到 $[1,1000]$、外/内边界都输出、偶奇填充、顺时针从最上最左开始、按面积降序；user prompt 中 `<image>` 为输入图像，`{target}` 为目标描述。

#### 模块3: 监督微调（SFT）

**设计动机**：先让模型在「图像 + 目标描述」条件下逐 token 学会生成参考轮廓序列（§4.2）。

##### 公式2: [[监督微调|逐词元负对数似然损失]]

$$
\mathcal{L}_{\mathrm{tok}}(B;\theta)=-\frac{1}{\sum_{i\in B}T_{i}}\sum_{i\in B}\sum_{t=1}^{T_{i}}\log p_{\theta}\left(y_{i,t}\mid x_{i},y_{i,<t}\right)
$$

**含义**: 对一个 batch 内所有参考 response token 的平均负对数似然（[[交叉熵损失|交叉熵]] 形式），以图像与目标描述 $x_i$ 及前序 token 为条件。

**符号说明**:
- $B$: 一个 batch 的样本集合
- $\theta$: 模型参数
- $x_i$: 第 $i$ 个样本的图像与其目标描述
- $y_i$: 参考轮廓序列；$y_{i,t}$ 为其第 $t$ 个 token
- $T_i$: 序列 $y_i$ 的长度（包含结束标记、不包含 prompt）
- $y_{i,<t}$: 第 $t$ 个 token 之前的已生成序列

#### 模块4: 强化学习（GRPO）

**设计动机**：同一掩膜可由多种坐标序列表示，SFT 只模仿单一参考序列；因此从 SFT 最终 checkpoint 做一 epoch 的 [[GRPO]]，用 mask [[交并比|IoU]] 作奖励直接优化重叠与轮廓完整性（§4.2）。

**具体实现**（§4.2，§4.3.1，Table 11）：
- 每 prompt 采样 8 条 response；畸形或截断的 response 奖励为 0
- 对每条 response 的轮廓栅格化为掩膜 $P_k$，与参考掩膜 $G$ 在有效标注区域 $V$ 内算 IoU；无 validity mask 时 $V$ 为整图；在 $V$ 内两掩膜都为空时 $r_k=1$
- GRPO 在每个 8-response 组内做奖励归一化；采样温度 1.0、策略 clipping 0.2、KL 惩罚系数 0.01

##### 公式3: [[GRPO|IoU 奖励函数]]

$$
r_{k}=\frac{|P_{k}\cap G\cap V|}{|(P_{k}\cup G)\cap V|}
$$

**含义**: 第 $k$ 条 response 的奖励等于预测掩膜与参考掩膜在有效标注区域内的交并比。

**符号说明**:
- $P_{k}$: 第 $k$ 条 response 栅格化后的预测掩膜
- $G$: 参考（ground-truth）掩膜
- $V$: 有效标注区域（无 validity mask 时为整图）
- $r_{k}$: 第 $k$ 条 response 的标量奖励

#### 模块5: 逐顶点注意力轨迹提取

**设计动机**：验证模型是否真的"看着边界"逐点生成（§4.6）。

**具体实现**（§4.6）：
- 对每个顶点 $v$，找到其 $x$ 坐标首位数字对应的 token 位置 $t_v$，在 $r_v=t_v-1$ 位置提取注意力（因果掩码保证当前顶点的两个坐标都不可见）
- 从全部 full-attention 层、输出门控前的自注意力中取权重；分母含所有可见的图像与文本 token
- 把 1,024 个图像 token 的注意力权重重塑为 $32\times32$ 空间网格，对 8 个 full-attention 层的 16 个头取平均得到逐顶点注意力图；保留原始权重、不做二次归一化，以保留不同顶点对图像总注意力的差异

##### 公式5: [[注意力机制|逐顶点自注意力权重]]

$$
\alpha^{\ell h}_{v,j}=\frac{\exp\left(q_{r_{v}}^{\top}k_{j}/\sqrt{d}\right)}{\sum_{u=1}^{r_{v}}\exp\left(q_{r_{v}}^{\top}k_{u}/\sqrt{d}\right)}
$$

**含义**: 在预测顶点 $v$ 之前的位置 $r_v$，第 $\ell$ 层第 $h$ 头对 token $j$ 的注意力权重。

**符号说明**:
- $\ell$: 层索引；$h$: 注意力头索引
- $q_{r_{v}}$: 位置 $r_v$ 的 query 向量（经归一化与旋转位置编码）
- $k_{j}$: token $j$ 的 key 向量（同上处理）
- $d$: query/key 维度
- $u$: 求和遍历所有可见 token（$1\ldots r_v$）

##### 公式6: [[注意力机制|空间注意力图]]

$$
A_{v}(a,b)=\frac{1}{16\,|\mathcal{F}|}\sum_{\ell\in\mathcal{F}}\sum_{h=1}^{16}\alpha^{\ell h}_{v,j(a,b)}
$$

**含义**: 将逐顶点注意力按 16 头、8 个 full-attention 层平均，并重排到 $32\times32$ 空间网格，得到顶点 $v$ 的空间注意力图。

**符号说明**:
- $\mathcal{F}=\{4,8,12,16,20,24,28,32\}$: 8 个 full-attention 层
- $a,b$: $32\times32$ 空间网格坐标
- $j(a,b)$: 空间位置 $(a,b)$ 图像 token 的序列位置
- $A_v(a,b)$: 顶点 $v$ 预测前对空间位置 $(a,b)$ 的平均注意力权重

---

## 实验

### 数据集

**训练数据（§2.1，§4.1，Tables 8–9）**：270 个数据集中 246 个用于训练、24 个留作外部评测。训练原始收集 6,473,190 张图像/切片与 25,770,345 条标注记录（含自动标注、弱标注与负样本）；按来源可追溯性、标注可靠性、数据完整性与许可筛选，并做像素级去重、歧义/不匹配/冲突排查后，SFT 保留重构 IoU ≥ 0.95 的非空掩膜，得到 **3,623,416 张唯一图像 / 16,147,201 条唯一标注**，覆盖 12 种成像模态（CT、MRI、Ultrasound、PET、X-ray、Intraoral scanning、Endoscopy、Pathology、Microscopy、Dermoscopy、Fundus、OCT）。RL 另从原始训练划分中采 100,000 个 image–prompt 对并平衡目标类别。

**评测基准（§2.1，§4.1）**：共 774,619 个 image–target 对，约为 BiomedParse 原始测试集（102,855 条 image–mask–label）的 7.5 倍：

| 基准 | 规模（image–target pairs） | 子集/数据集数 | 模态数 | 说明 |
| --- | --- | --- | --- | --- |
| 共享公开 shared public | 96,907 | 34 subsets | 9 | UniBiomed benchmark 与 BiomedParseData 公开 test split 的交集，保证同一 image–target 对逐像素可比 |
| 内部 internal | 396,440 | 77 subsets | 12 | SegScale 自身测试划分，排除共享公开基准已含的对与许可证不明确的子集 |
| 外部 external | 281,272 | 24 datasets | 6 | 训练未见的数据集，评估泛化 |
| 合计 | 774,619 | — | — | — |

**口径要点**：训练与评测在图像级不重叠；在可靠标识符可用时也在患者/病例级检查分离（§4.1）。评测在参考掩膜原始分辨率上计算（§4.4）。

#### Table 8: Raw data by modality

| Modality | Raw images | Raw annotations |
| --- | --- | --- |
| CT | 3,803,560 | 19,271,817 |
| MRI | 1,155,864 | 3,931,500 |
| Ultrasound | 347,572 | 515,851 |
| PET | 206,771 | 206,771 |
| X-ray | 183,795 | 457,515 |
| Intraoral scanning | 11,400 | 139,544 |
| Endoscopy | 237,049 | 478,282 |
| Pathology | 440,776 | 662,422 |
| Microscopy | 35,653 | 34,229 |
| Dermoscopy | 10,023 | 10,142 |
| Fundus | 17,966 | 34,782 |
| OCT | 22,761 | 27,490 |
| Total | 6,473,190 | 25,770,345 |

**说明**: 过滤筛选前的训练原始收集量（12 模态），与 Table 9 的筛选/去重后数量对照；图像 6.47M→3.62M（−44%）、标注 25.77M→16.15M（−37%）。

#### Table 9: Distinct images and annotations used during the supervised training stage, by modality

| Modality | Distinct images | Distinct annotations |
| --- | --- | --- |
| CT | 2,243,024 | 12,455,602 |
| MRI | 703,947 | 2,395,448 |
| Ultrasound | 243,628 | 408,144 |
| PET | 27,489 | 27,489 |
| X-ray | 50,648 | 96,668 |
| Intraoral scanning | 8,343 | 82,676 |
| Endoscopy | 152,132 | 358,611 |
| Pathology | 133,874 | 233,790 |
| Microscopy | 23,815 | 24,638 |
| Dermoscopy | 6,201 | 6,201 |
| Fundus | 15,843 | 33,086 |
| OCT | 14,472 | 24,848 |
| Total | 3,623,416 | 16,147,201 |

**说明**: 去重并保留重构 IoU ≥ 0.95 非空掩膜后的 SFT 训练数据量。

#### Table 1: Source datasets（270 个数据集）

| Dataset | Modality | Source links |
| --- | --- | --- |
| AbdomenAtlas 1.0 Mini [24] | CT | https://huggingface.co/datasets/AbdomenAtlas/AbdomenAtlas1.0Mini |
| AbdomenCT-1K [25] | CT | https://github.com/JunMa11/AbdomenCT-1K AbdomenCT1K.zip |
| AeroPath [26] | CT | https://github.com/raidionics/AeroPath CT_Aeropath |
| ATM22 [27, 28, 29, 30, 31] | CT | https://atm22.grand-challenge.org/ |
| BTCV [32] | CT | https://doi.org/10.7303/syn3193805 BTCV.zip |
| CADPE [33] | CT | https://ieee-dataport.org/open-access/cad-pe CADPE.zip |
| CARE [34] | CT | https://github.com/kanydao/U-SAM CARE.zip |
| Colorectal Liver Metastases [35, 36] | CT | https://www.cancerimagingarchive.net/collection/colorectal-liver-metastases/ Colorectal_Liver_Metastases.zip |
| Continuous Registration task1 [37, 17] | CT | https://continuousregistration.grand-challenge.org/data/ Continuous_Registration_task1.zip |
| COVID-19-20 [38, 39, 40] | CT | https://covid-segmentation.grand-challenge.org/ COVID_19_20.zip |
| COVID-19-Seg [41, 42] | CT | COVID-19 CT segmentation benchmark Original masks (Ma et al.) MedSegDB (COVID_19_Seg.zip) |
| COVID19 CT Scans [41, 42, 6, 17] | CT | Original masks (Ma et al.) COVID-19 CT scans (Tianchi) BiomedParseData (COVID-19_CT.zip) IMed-361M (COVID19CTscans.zip) |
| CPTAC-PDA [43, 44] | CT | Original CPTAC-PDA scans (TCIA) CT scans and masks from CPTAC-PDA and MSD (Zenodo) |
| CT AdrenalTumor [45, 46] | CT | https://www.cancerimagingarchive.net/collection/adrenal-acc-ki67-seg/ CT_AdrenalTumor |
| CT Lymph Nodes [47, 48] | CT | https://www.cancerimagingarchive.net/collection/ct-lymph-nodes/ |
| CT ORG [49, 50] | CT | https://www.cancerimagingarchive.net/collection/ct-org/ CT_ORG.zip |
| CTPelvic1K [51] | CT | https://zenodo.org/records/4588403 CTPelvic1K.zip |
| CTSpine1K Z [52] | CT | https://github.com/MIRACLE-Center/CTSpine1K CTSpine1K_Z.zip |
| CURVAS [53] | CT | https://curvas.grand-challenge.org/ CT_CURVAS |
| DeepLesion [54, 55, 56] | CT | https://huggingface.co/datasets/wanglab/CT_DeepLesion-MedSAM2 |
| Finding-Lungs-in-CT [57, 17] | CT | https://www.kaggle.com/datasets/kmader/finding-lungs-in-ct-data finding-lungs-in-ct-data_2d.zip, finding-lungs-in-ct-data_3d.zip |
| FLARE21 [58] | CT | https://flare.grand-challenge.org/FLARE21/ FLARE21.zip |
| FLARE22 [59, 60] | CT | https://flare22.grand-challenge.org/Home/ FLARE22.zip |
| HCC-TACE-Seg [61, 62] | CT | https://www.cancerimagingarchive.net/collection/hcc-tace-seg/ HCC-TACE-Seg.zip |
| HiPaS [63] | CT | https://zenodo.org/records/14879605 ; https://github.com/Arturia-Pendragon-Iris/HiPaS_AV_Segmentation |
| ImageCAS [64] | CT | https://www.kaggle.com/datasets/xiaoweixumedicalai/imagecas |
| ImageTBAD [65] | CT | https://www.kaggle.com/datasets/xiaoweixumedicalai/imagetbad |
| InSTANCE2022 / SA Instance22 [66, 18, 67] | CT | https://instance.grand-challenge.org/Instance2022/ raw/SA-Med2D-16M (multipart) |
| ISLES2018 [68] | CT | https://zenodo.org/records/17736412 |
| KiTS [69, 70, 6, 71, 17] | CT | https://github.com/neheller/kits19 ; https://github.com/neheller/kits21 ; https://github.com/neheller/kits23 kits23.zip KiTS.zip, KiTS2021.zip, KiTS2023.zip |
| LCTSC [72, 73] | CT | https://www.cancerimagingarchive.net/collection/lctsc/ CT_ThoracicOrgans-TCIA-LCTSC |
| LIDC-IDRI [74, 6, 75] | CT | https://www.cancerimagingarchive.net/collection/lidc-idri/ LIDC-IDRI.zip |
| LiTS [76] | CT | https://competitions.codalab.org/competitions/17094 |
| LNDb [77] | CT | https://zenodo.org/records/7153205 LNDb.zip |
| Mayo Pancreas [78, 79] | CT | Full_low_dose_TCIA_CT_image_and_segmentations.zip ; https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/ |
| NasalSeg [80] | CT | https://github.com/YichiZhang98/NasalSeg |
| PARSE [81, 63] | CT | https://parse2022.grand-challenge.org/Dataset/ |
| PleThora [82, 83, 84] | CT | https://www.cancerimagingarchive.net/analysis-result/plethora/ ; https://www.cancerimagingarchive.net/collection/nsclc-radiomics/ PleThora.zip |
| Prostate Anatomical Edge Cases [85, 86] | CT | https://www.cancerimagingarchive.net/collection/prostate-anatomical-edge-cases/ Prostate-Anatomical-Edge-Cases.zip |
| RIDER-LungCT-Seg [87, 88, 89] | CT | https://www.cancerimagingarchive.net/analysis-result/rider-lungct-seg/ |
| SegRap2023 [90] | CT | https://segrap2023.grand-challenge.org/ SegRap2023_ct.zip, SegRap2023_cta.zip |
| StructSeg2019 [91] | CT | https://structseg2019.grand-challenge.org/ StructSeg2019.zip |
| STS-Tooth 3D Integrity [92, 93] | CT | https://zenodo.org/records/10597292 |
| STS-Tooth 3D ROI [92, 93] | CT | https://zenodo.org/records/10597292 |
| TotalSegmentator hip implant [94, 95] | CT | https://zenodo.org/records/20272031 |
| VerSe [96] | CT | https://github.com/anjany/verse Verse2019.zip ; https://osf.io/t98fz/ dataset-verse20test.zip |
| VESSEL2012 [97, 3] | CT | https://vessel12.grand-challenge.org/ VESSEL2012.zip |
| WAW-TACE [98, 95] | CT | https://zenodo.org/records/12741586 |
| WORD [99] | CT | https://github.com/hilab-git/word WORD.zip |
| AMOS [100] | CT / MRI | https://amos22.grand-challenge.org/ amos22.zip AMOS2022_CT.zip |
| CHAOS [101] | CT / MRI | https://chaos.grand-challenge.org/ CHAOS.zip CHAOS_Task_4_t1.zip CHAOS_Task_4_t2.zip |
| HaN-Seg [102] | CT / MRI | https://zenodo.org/records/7442914 MR_HeadHaN HaNSeg.zip |
| Learn2Reg [103, 104] | CT / MRI | https://learn2reg.grand-challenge.org/Datasets/ Learn2Reg2022_L2R_task1_AbdomenCTCT.zip, Learn2Reg2022_L2R_task1_AbdomenMRCT_seg_CT.zip, Learn2Reg2022_L2R_task1_AbdomenMRCT_seg_MR.zip |
| Medical Segmentation Decathlon [105] | CT / MRI | http://medicaldecathlon.com/ MSD.zip MSD_Liver.zip, MSD_Spleen.zip, MSD_Heart.zip, MSD_Prostate.zip |
| MM-WHS [106] | CT / MRI | https://zmiclab.github.io/zxh/0/mmwhs/ MMWHS_CT.zip, MMWHS_MR.zip |
| SLAWT [107] | CT / MRI | https://www.doc.ic.ac.uk/˜rkarim/la_lv_framework/wall/index.html SLAWT.zip |
| TopBrain [108, 109] | CT / MRI | https://topbrain2025.grand-challenge.org/data/ |
| TopCoW [109] | CT / MRI | https://topcow24.grand-challenge.org/ CT_TopCoW24, MR_TopCoW24 |
| TotalSegmentator [95, 110] | CT / MRI | https://github.com/wasserth/TotalSegmentator |
| ACDC [111] | MRI | https://www.creatis.insa-lyon.fr/Challenge/acdc/databases.html ACDC.zip |
| ADAM2020 [112] | MRI | ADAM2020.zip |
| ASC18 / LA2018 [113] | MRI | https://www.cardiacatlas.org/atriaseg2018-challenge/atria-seg-data/ raw/SA-Med2D-16M (multipart) |
| ATLAS (stroke) [114] | MRI | https://atlas.grand-challenge.org/ ISLES_ATLAS.zip |
| ATLAS 2023 (liver) [115] | MRI | https://atlas-challenge.u-bourgogne.fr ATLAS2023.zip |
| Brain Tumor Figshare [116, 117] | MRI | https://figshare.com/articles/dataset/brain_tumor_dataset/1512427/8 |
| BraTS [118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130] | MRI | https://www.med.upenn.edu/cbica/brats/ BraTS2013.zip, BraTS2015.zip, BraTS-TCGA-GBM.zip, BraTS-TCGA-LGG.zip, BraTS2018.zip, BraTS2019.zip, BraTS2020.zip, BraTS2021.zip, BraTS2023_GLI.zip, BraTS2023_MEN.zip, BraTS2023_MET.zip, BraTS2023_PED.zip, BraTS2023_SSA.zip ; https://www.med.upenn.edu/cbica/brats2021/ |
| CIMPS [131] | MRI | https://zenodo.org/records/7013610 |
| CirrMRI600+ [132] | MRI | https://osf.io/cuk24/ |
| CMRxMotion 2022 [133, 134] | MRI | https://cmr.miccai.cloud/ CMRxMotions.zip |
| CrossMoDA (2021 and 2022) [135, 136] | MRI | https://crossmoda.grand-challenge.org/ ; https://doi.org/10.5281/zenodo.6504721 CrossMoDA2022.zip |
| Duke Breast 100 [137, 138, 139] | MRI | https://www.cancerimagingarchive.net/wp-content/uploads/duke_README.txt ; https://doi.org/10.7937/TCIA.e3sv-re93 |
| EMIDEC [140] | MRI | https://emidec.com/dataset EMIDEC.zip (1) EMIDEC.zip (2) |
| Heart Seg MRI [141] | MRI | https://github.com/catactg/lasc Heart_Seg_MRI.zip |
| HNTS-MRG 2024 [142] | MRI | https://hntsmrg24.grand-challenge.org/ MR_HNTS-MRG_HeadTumor |
| HVSMR 2016 [143, 18] | MRI | HVSMR 2016 challenge archive (distribution closed) SA-Med2D-20M collection SA-Med2D multipart archive directory |
| HVSMR-2.0 [144] | MRI | https://figshare.com/articles/dataset/HVSMR-2_0_orig_/25226360 |
| ISLES2015 [145] | MRI | https://zenodo.org/records/19135955 |
| ISLES2022 [146] | MRI | https://isles22.grand-challenge.org/ ISLES_MM.zip |
| LGG MRI [147, 130] | MRI | https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation Brain-MRI.zip, braimMRI.zip LGG.zip |
| LLD-MMRI [148, 55, 149] | MRI | https://huggingface.co/datasets/wanglab/LLD-MMRI-MedSAM2 |
| LMSLS [150] | MRI | LMSLS.zip |
| M&Ms [151] | MRI | https://www.ub.edu/mnms/ MMs.zip |
| M&Ms 2 [152] | MRI | https://www.ub.edu/mnms-2/ |
| M-CRIB [153, 154, 155] | MRI | https://github.com/DevelopmentalImagingMCRI/M-CRIB_atlas ; https://osf.io/4vthr/ ; https://osf.io/mnwv9/ |
| MR CervicalCancer [156, 157] | MRI | https://www.cancerimagingarchive.net/collection/cc-tumor-heterogeneity/ MR_CervicalCancer |
| MR IBD [158] | MRI | https://zenodo.org/records/13839321 MR_IBD |
| MR Spine2014 [159] | MRI | MR_Spine2014 |
| MRBrainS13 [160, 161] | MRI | https://doi.org/10.34894/645ZIN |
| MRBrainS18 [162] | MRI | https://doi.org/10.34894/E0U32Q |
| MyoPS2020 T2 [163, 164] | MRI | https://zmiclab.github.io/zxh/0/myops20/ Myops2020_t2.zip |
| NCI-ISBI2013 [165, 166, 167] | MRI | https://www.cancerimagingarchive.net/analysis-result/isbi-mr-prostate-2013/ ISBI-MR-Prostate-2013.zip NCI_ICBI.zip |
| NIH MRISegmenter [168] | MRI | https://github.com/rsummers11/MRISegmenter ; https://nihcc.box.com/s/zbrocs18g9ctrl0gb4n3hq7dlotpuwg5 MRISegmenter_FINAL_Data_T1only_public_5Aug2025.zip |
| Nottingham [169] | MRI | https://zenodo.org/records/5153568 |
| OAIZIB-CM [170] | MRI | https://zenodo.org/records/14934086 OAIZIB-CM (images and labels) |
| PanSegData [171] | MRI | https://osf.io/kysnj/ |
| PicaiBaseline [172, 3] | MRI | https://pi-cai.grand-challenge.org/DATA/ Picai.zip |
| Promise09 [173, 3] | MRI | BWH submission example (one scan) MICCAI 2009 participant paper Promise09.zip |
| PROMISE12 [174] | MRI | https://promise12.grand-challenge.org/ ; https://zenodo.org/records/8014041 PROMISE12.zip ; https://promise12.grand-challenge.org/Download/ |
| Prostate MRI Segmentation Dataset [17] | MRI | Prostate_MRI_Segmentation_Dataset.zip |
| PROSTATEx [175, 176, 177, 178, 179] | MRI | https://www.cancerimagingarchive.net/collection/prostatex/ ; https://www.cancerimagingarchive.net/analysis-result/prostatex-seg-hires/ ; https://www.cancerimagingarchive.net/analysis-result/prostatex-seg-zones/ PROSTATEx-Seg-HiRes.zip, PROSTATEx-Seg-Zones.zip |
| QIN-PROSTATE-Repeatability [180, 181] | MRI | https://www.cancerimagingarchive.net/collection/qin-prostate-repeatability/ |
| ReMIND [182, 183] | MRI | https://www.cancerimagingarchive.net/collection/remind/ |
| SA Brain PTM [184, 185] | MRI | https://brainptm-2021.grand-challenge.org/BrainPTM-2021/ raw/SA-Med2D-16M (multipart) |
| SA COSMOS2022 [186] | MRI | https://vessel-wall-segmentation-2022.grand-challenge.org/ raw/SA-Med2D-16M (multipart) |
| SAML prostate multi-site [187] | MRI | https://github.com/liuquande/SAML |
| SPIDER [188] | MRI | https://spider.grand-challenge.org/ MR_Spider_IVD, MR_Spider_Spine, MR_Spider_Vertebrae |
| Spine Generic [189] | MRI | data-multi-subject/r20230223 data-multi-subject (processed) |
| SPPIN2023 [190] | MRI | Evaluation code and data agreement Access requests via the corresponding author SPPIN 2023 training set v1 (restricted access) IMed-361M (SPPIN2023.zip) |
| Sunnybrook [191] | MRI | https://www.cardiacatlas.org/sunnybrook-cardiac-data/ |
| TotalSegmentator liver segments MR [192, 110] | MRI | https://zenodo.org/records/20746820 |
| UTEndoMRI [193] | MRI | https://zenodo.org/records/15750762 |
| UW-Madison GI Tract [194, 195] | MRI | https://www.kaggle.com/competitions/uw-madison-gi-tract-image-segmentation |
| WMH [196] | MRI | https://doi.org/10.34894/AECRSD |
| RESECT [197, 198] | MRI / Ultrasound | https://archive.sigma2.no/dataset/5D6BFC33-F58D-4F56-88E8-C40AF269D6F2 ; https://osf.io/jv8bk/ MR_RESECT, US_RESECT |
| SegThy [199] | MRI / Ultrasound | https://www.cs.cit.tum.de/camp/publications/segthy-dataset/ |
| μ\mu-RegPro [200] | MRI / Ultrasound | https://muregpro.github.io/ μ\mu-RegPro_t2.zip, μ\mu-RegPro_us.zip |
| 105US [201] | Ultrasound | https://doi.org/10.35097/qccrp1pkbk1j0dq0 |
| AbdomenUS [202] | Ultrasound | https://www.kaggle.com/datasets/ignaciorlando/ussimandsegm ; https://www.kaggle.com/datasets/ignaciorlando/ussimandsegm/versions/5 |
| ACOUSLIC [203] | Ultrasound | https://zenodo.org/records/12697994 |
| AUL [204] | Ultrasound | https://zenodo.org/records/7272660 |
| BrEaST [205, 206] | Ultrasound | https://www.cancerimagingarchive.net/collection/breast-lesions-usg/ BrEaST-Lesions_USG-images_and_masks-Dec-15-2023.zip |
| BUS-UCLM [207] | Ultrasound | https://github.com/noeliavallez/BUS-UCLM-Dataset ; https://data.mendeley.com/datasets/7fvgj4jsp7/3 |
| BUSBRA [208] | Ultrasound | https://zenodo.org/records/8231412 |
| BUSI [209] | Ultrasound | BreastUS.zip |
| CAMUS [210, 6, 55] | Ultrasound | https://www.creatis.insa-lyon.fr/Challenge/camus/index.html CAMUS.zip ; https://www.creatis.insa-lyon.fr/Challenge/camus/databases.html |
| CETUS 2014 [211, 212] | Ultrasound | https://www.creatis.insa-lyon.fr/Challenge/CETUS/ CETUS2014.zip |
| CuRIOUS2022 [197, 198] | Ultrasound | https://curious2022.grand-challenge.org/data/ |
| DDTI [213] | Ultrasound | Original database paper (SPIE) |
| DeepACSA [214] | Ultrasound | https://zenodo.org/records/5799204 ; https://github.com/PaulRitsche/DeepACSA |
| FALLMUD [215, 216, 217] | Ultrasound | https://kalisteo.cea.fr/index.php/fallmud/ |
| FASS [218] | Ultrasound | https://data.mendeley.com/datasets/4gcpm9dsc3/1 |
| FeEcho4D [219] | Ultrasound | https://feecho4d.github.io/Website/ |
| FetalHeadBiometry [220] | Ultrasound | https://zenodo.org/records/8265464 |
| FH-PS-AOP [221, 222, 223, 224, 6] | Ultrasound | https://ps-fh-aop-2023.grand-challenge.org/ FH-PS-AOP.zip |
| FOCUS [225, 226, 227] | Ultrasound | https://zenodo.org/records/14597550 FOCUS-dataset.zip |
| GIST514-DB [228] | Ultrasound | https://github.com/howardchina/query2 usd514-db |
| HC18 [229] | Ultrasound | https://zenodo.org/records/1327317 |
| LEG-3D-US [230] | Ultrasound | https://www.cs.cit.tum.de/camp/publications/leg-3d-us-dataset/ US_Low-limb-Leg |
| LiverUS [6, 231] | Ultrasound | LiverUS.zip |
| MMOTU [232] | Ultrasound | https://github.com/cv516Buaa/MMOTU_DS2Net |
| MUP [233, 234] | Ultrasound | https://zenodo.org/records/10475293 |
| Nerve-native [235] | Ultrasound | https://www.kaggle.com/competitions/ultrasound-nerve-segmentation |
| NMD-Ultrasound [236] | Ultrasound | https://data.mendeley.com/datasets/3jykz7wz8d/1 DATASET_10.1016j.compbiomed.2021.104623.zip |
| OASBUD [237, 238] | Ultrasound | OASBUD.mat |
| TDSC-ABUS 2023 [239] | Ultrasound | https://tdsc-abus2023.grand-challenge.org/ TDSC-ABUS2023.zip |
| TN3K [240] | Ultrasound | https://github.com/haifangong/TRFE-Net-for-thyroid-nodule-segmentation |
| UFUV [241] | Ultrasound | https://github.com/bio-mlhui/LGRNet UFUV.zip |
| UterUS [242] | Ultrasound | https://github.com/UL-FRI-LGM/UterUS |
| VTUS [243] | Ultrasound | https://github.com/scott-yjyang/Vivim VTUS.zip |
| AutoPET [244, 245] | PET | https://www.cancerimagingarchive.net/collection/fdg-pet-ct-lesions/ |
| ARCADE [246] | X-ray | arcade.zip |
| BTXRD [247] | X-ray | https://doi.org/10.6084/m9.figshare.27865398 |
| CBIS-DDSM [248, 249] | X-ray | https://www.cancerimagingarchive.net/collection/cbis-ddsm/ |
| CDD-CESM [250, 251] | X-ray | https://www.cancerimagingarchive.net/collection/cdd-cesm/ CDD-CESM.zip |
| ChestX-Det [252] | X-ray | https://github.com/Deepwise-AILab/ChestX-Det-Dataset test_data.zip ChestX_Det_test.json |
| COVID-19 Radiography [253, 254] | X-ray | https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database Radiography.zip |
| COVID-QU-Ex [255, 6, 256, 257] | X-ray | https://www.kaggle.com/datasets/anasmohammedtahir/covidqu COVID-QU-Ex.zip |
| covid19cxr [258, 3] | X-ray | https://github.com/ieee8023/covid-chestxray-dataset covid19cxr.zip |
| Crass [259] | X-ray | https://crass.grand-challenge.org/Details/ Crass.zip |
| CXR Masks and Labels [260, 261, 262, 6] | X-ray | NLM chest radiographs Shenzhen lung masks (annotation release) CXR_Masks_and_Labels.zip sz_cxr.zip |
| Indiana University [263, 264] | X-ray | https://lhncbc.nlm.nih.gov/CHRB/CHRB-resources.html indiana.zip |
| JSRT-SCR [265, 266] | X-ray | https://zenodo.org/records/7056076 ; https://imgcom.jsrt.or.jp/download/ |
| NLM-Montgomery [267] | X-ray | https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/index.html |
| PadChest [268, 3] | X-ray | https://bimcv.cipf.es/bimcv-projects/padchest/ PadChest.zip |
| PTX-498 [269, 270] | X-ray | PTX-498-v2-fix.zip |
| QaTa-COV19 [257, 6, 271] | X-ray | https://www.kaggle.com/datasets/aysendegerli/qatacov19-dataset QaTa-COV19.zip |
| SIIM-ACR Pneumothorax [272, 273] | X-ray | https://www.kaggle.com/c/siim-acr-pneumothorax-segmentation/overview siim-acr-pneumothorax.zip |
| STS 2024 [274] | X-ray | https://zenodo.org/records/17712688 |
| STS-Tooth 2D [93] | X-ray | https://zenodo.org/records/10597292 |
| Teeth3DS (segmentation) [275] | Intraoral scanning | Teeth3DS segmentation data in the Teeth3DS+ project Teeth3DS+ archive (OSF) |
| AutoLaparo [276] | Endoscopy | https://autolaparo.github.io/ AutoLaparo.zip |
| BAGLS [277] | Endoscopy | https://www.bagls.org/ BAGLS.zip |
| CholecSeg8k [278] | Endoscopy | https://www.kaggle.com/datasets/newslab/cholecseg8k |
| CVC-ClinicDB [279, 280] | Endoscopy | CVC-ClinicDB project page CVC data use agreement IMed-361M (cvc_clinicdb.zip) MedSegDB (CVC_ClinicDB.zip) |
| CVC-ColonDB [281, 280] | Endoscopy | CVC-ColonDB in the CVC database directory CVC data use agreement |
| DSAD [282] | Endoscopy | https://huggingface.co/datasets/nct-tso/dsad nct-tso/dsad |
| edd2020 [283, 284, 3] | Endoscopy | https://edd2020.grand-challenge.org/ edd2020.zip |
| Endoscapes2023 [285] | Endoscopy | https://physionet.org/content/endoscapes-2023/1.0.0/ endoscapes.zip |
| EndoVis 2015 Rigid [286] | Endoscopy | Segmentation_Rigid_Testing_Revision.zip Segmentation_Rigid_Testing_GT.zip |
| EndoVis2017 [287] | Endoscopy | https://endovissub2017-roboticinstrumentsegmentation.grand-challenge.org/ EndoVis2017.zip |
| FetoPlac [288] | Endoscopy | https://rdr.ucl.ac.uk/articles/dataset/Fetoscopy_Placenta_Dataset/30536171 |
| FetReg2021 [289, 290] | Endoscopy | FetReg2021_dataset.zip |
| GraSP [291, 292, 293] | Endoscopy | https://github.com/BCV-Uniandes/GraSP GraSP (1 fps) |
| GynSurg [294] | Endoscopy | https://ftp.itec.aau.at/datasets/GynSurge/ |
| HyperKvasir [295] | Endoscopy | https://datasets.simula.no/hyper-kvasir/ hyper-kvasir-segmented-images.zip |
| Kvasir Instrument [296] | Endoscopy | https://datasets.simula.no/kvasir-instrument/ Kvasir_Instrument.zip |
| Kvasir-SEG [297] | Endoscopy | https://datasets.simula.no/kvasir-seg/ kvasir_seg_aliyun.zip, kvasir_seg.zip |
| KvasirCapsule-SEG [298, 299] | Endoscopy | https://github.com/DebeshJha/Kvasircapsule-SEG kvasircapsule_seg.zip KvasircapsuleSeg.zip |
| NeoPolyp [300, 6] | Endoscopy | https://www.kaggle.com/c/bkai-igh-neopolyp/data NeoPolyp.zip |
| PolypDB (Karolinska) [301] | Endoscopy | https://osf.io/pr7ms/ ; https://github.com/DebeshJha/PolypDB |
| PolypGen [302] | Endoscopy | https://doi.org/10.7303/syn26376615 PolypGen.zip |
| SAR-RARP50 [303] | Endoscopy | SAR-RARP50 train (ZIP) SAR-RARP50 test (ZIP) |
| SegSTRONG-C [304] | Endoscopy | https://segstrongc.cs.jhu.edu/ ; https://huggingface.co/datasets/hding2455/SegSTRONGC hding2455/SegSTRONGC |
| SISVSE [305] | Endoscopy | https://sisvse.github.io/ ; https://www.kaggle.com/datasets/yjh4374/sisvse-dataset |
| SUN-SEG [306] | Endoscopy | https://github.com/GewelsJI/VPS/blob/main/docs/DATA_PREPARATION.md sun_seg |
| SurgAI3.8K [307] | Endoscopy | SurgAI3.8K project page SurgAI3.8K images (v1.0) SurgAI3.8K segmentation masks (v1.0) |
| TTTSNet [308] | Endoscopy | https://zenodo.org/records/16309259 |
| UW-Sinus-Surgery [309, 310] | Endoscopy | https://github.com/SURA23/Sinus-Surgery-Endoscopic-Image-Datasets |
| VPS-ASU-Mayo [311, 312] | Endoscopy | ASU-Mayo video database and contact for access |
| BreastCancerCell_UCSB [313] | Pathology | https://bioimage.ucsb.edu/research/bio-segmentation |
| CAMELYON16 [314] | Pathology | https://registry.opendata.aws/camelyon/ |
| CoCaHis [315] | Pathology | CoCaHis.zip |
| CoNIC [316] | Pathology | https://conic-challenge.grand-challenge.org/ |
| CoNSeP [317] | Pathology | https://github.com/vqdang/hover_net |
| CPD and 6-4PP [318] | Pathology | https://zenodo.org/records/7282326 |
| CRAG [319] | Pathology | Warwick CRAG dataset (sign-in required) |
| CryoNuSeg [320] | Pathology | https://github.com/masih4/CryoNuSeg |
| DigestPath [321] | Pathology | https://digestpath2019.grand-challenge.org/Dataset/ |
| EBHI-Seg [322] | Pathology | EBHI-SEG.rar |
| GlaS [323] | Pathology | GlaS.zip |
| Herlev [324, 325] | Pathology | https://mde-lab.aegean.gr/index.php/downloads/ smear2005.zip |
| HuBMAP_Kidney [326] | Pathology | https://zenodo.org/records/7729610 |
| Human Protein Atlas (colon) [327, 328] | Pathology | https://www.kaggle.com/competitions/hubmap-organ-segmentation/data ; https://www.proteinatlas.org/ |
| Lizard [329] | Pathology | Warwick Lizard dataset (sign-in required) |
| MoNuSAC2020 [330] | Pathology | https://monusac-2020.grand-challenge.org/ |
| MoNuSeg [331] | Pathology | https://monuseg.grand-challenge.org/Data/ |
| NuCLS [332] | Pathology | https://sites.google.com/view/nucls/ ; https://gigadb.org/dataset/102207 mask-20220301T093101Z-001.zip rgb-20220301T093104Z-001.zip train_test_splits-20220301T093106Z-001.zip |
| NuInsSeg [333] | Pathology | https://zenodo.org/records/10518968 |
| OCCISC / ISBI 2015 [334] | Pathology | https://cs.adelaide.edu.au/˜carneiro/isbi15_challenge/dataset.html Testing_R1_01Dec2014.zip Testing_R2_Jan2015.zip AnnotationTest.mat |
| OCCISC_ISBI2014 [335, 334] | Pathology | https://cs.adelaide.edu.au/˜carneiro/isbi14_challenge/dataset.html |
| PanNuke [336, 337] | Pathology | https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke/ PanNuke.zip |
| PanopTILs [338] | Pathology | https://sites.google.com/view/panoptils/ |
| PUMA [339] | Pathology | https://zenodo.org/records/15050523 |
| SegPANDA200 [340] | Pathology | https://huggingface.co/datasets/mkawaiUYH/SegPANDA200 segPANDA200.tar.gz |
| SegPath [341] | Pathology | https://dakomura.github.io/SegPath/ |
| SICAPv2 [342] | Pathology | https://data.mendeley.com/datasets/9xxm58dvs3/1 SICAPv2.zip |
| TNBC [343] | Pathology | TNBC_NucleiSegmentation.zip |
| WSSS4LUAD [344, 345, 7] | Pathology | https://wsss4luad.grand-challenge.org/ WSSS4LUAD.zip |
| AxonEM [346] | Microscopy | https://connectomics-bazaar.github.io/proj/AxonEM/index.html Microscopy_AxonEM |
| CREMI [347] | Microscopy | https://cremi.org/data/ Microscopy_cremi |
| MUCIC-HL60 [348] | Microscopy | https://cbia.fi.muni.cz/datasets/ Microscopy_MUCIC-HL60 |
| NIS3D [349] | Microscopy | https://github.com/yu-lab-vt/NIS3D Microscopy_NIS3D |
| NucMM [350] | Microscopy | https://connectomics-bazaar.github.io/proj/nucMM/index.html Microscopy_nucmm |
| PCMMD [351] | Microscopy | https://data.mendeley.com/datasets/3v2nrxpr9s/1 |
| SELMA3D [352, 353, 354, 355, 356] | Microscopy | https://selma3d.grand-challenge.org/data/ Microscopy_SELMA3D_ADplaques, Microscopy_SELMA3D_neural_activity_marker, Microscopy_SELMA3D_nuceus, Microscopy_SELMA3D_vessel |
| UroCell [357] | Microscopy | https://github.com/MancaZerovnikMekuc/UroCell Microscopy_urocell_Endolysosomes, Microscopy_urocell_Mitochondria |
| ISIC 2016 Task 1 [358] | Dermoscopy | https://challenge.isic-archive.com/landing/2016/37/ isic2016_task1.zip |
| ISIC 2017 Task 1 [359] | Dermoscopy | https://challenge.isic-archive.com/landing/2017/42/ isic2017_task1.zip |
| ISIC 2018 Task 1 (BiomedParse) [6, 360] | Dermoscopy | BiomedParseData (ISIC.zip) |
| ISIC 2018 Task 1 (IMed-361M) [360] | Dermoscopy | ISIC 2018 Task 1 (lesion boundary segmentation) IMed-361M (isic2018_task1.zip) |
| PH2 [361] | Dermoscopy | Original study (University of Lisbon) |
| UWaterlooSkinCancer [362, 363] | Dermoscopy | https://vip.uwaterloo.ca/skin-cancer-detection/ UWaterlooSkinCancer.zip |
| ADAM Task 2 [364, 365] | Fundus | https://amd.grand-challenge.org/ ichallenge_adam_task2.zip |
| DDR [366] | Fundus | https://github.com/nkicsl/DDR-dataset |
| Drishti-GS [367, 368, 17] | Fundus | https://huggingface.co/datasets/General-Medical-AI/IMed-361M drishti_gs_cup.zip, drishti_gs_od.zip |
| DRIVE [369, 6] | Fundus | https://drive.grand-challenge.org/DRIVE/ DRIVE.zip |
| e-ophtha [370] | Fundus | https://www.adcis.net/en/third-party/e-ophtha/ |
| FIVES [371] | Fundus | FIVES (RAR) |
| Fundus-AVSeg [372] | Fundus | Fundus-AVSeg.zip |
| G1020 [373, 6] | Fundus | G1020.zip |
| GAMMA [374] | Fundus | https://gamma.grand-challenge.org/Home/ gamma.zip GAMMA.zip |
| IDRiD [375, 376] | Fundus | https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid IDRD2018.zip |
| MAPLES-DR [377] | Fundus | https://github.com/LIV4D/MAPLES-DR |
| PALM [378] | Fundus | https://palm.grand-challenge.org/ PALM.zip |
| PAPILA [379] | Fundus | PAPILA v1 (ZIP) PAPILA.zip |
| REFUGE 2018 [380] | Fundus | https://refuge.grand-challenge.org/Details/ REFUGE.zip |
| RIGA+ [381, 382, 383] | Fundus | https://zenodo.org/records/6325549 RIGA+.zip |
| RIM-ONE DL [384] | Fundus | https://github.com/miag-ull/rim-one-dl rimonedl.zip |
| RITE [385] | Fundus | https://eye.medicine.uiowa.edu/rite-dataset |
| TJDR [386] | Fundus | https://github.com/NekoPii/TJDR |
| Harvard-FairDomain [387] | Fundus / OCT | https://github.com/Harvard-Ophthalmology-AI-Lab/FairDomain dataset.zip |
| FAZID [388, 389] | OCT | https://www.icpsr.umich.edu/sites/icpsr/view/studies/117543/versions/V2 |
| OCT-Chiu2015 [390] | OCT | Chiu et al. (2015), Duke OCT data for retinal fluid segmentation |
| OCT-CME [391, 392, 393] | OCT | OCT-CME.zip |
| OCT-retinal-layers [390] | OCT | Chiu et al. (2015), Duke OCT data for retinal layer segmentation |
| OCTA-25K (FAZ subset) [394] | OCT | FAZ segmentation masks for 2,244 images (restricted access) |
| OCTA-500 [395] | OCT | https://ieee-dataport.org/open-access/octa-500 OCTA500_6M/test OCTA500_3M/test |
| ROSE [396] | OCT | https://imed.nimte.ac.cn/dataofrose.html |
| ROSSA-test [397] | OCT | ROSSA/test (100 OCT angiograms) |
| Soul [398] | OCT | https://doi.org/10.6084/m9.figshare.24893358.v3 |

**说明**: 原文 Table 1 列出全部 270 个数据源的模态与链接（246 训练 + 24 外部评测）；表格按原文顺序与三列（Dataset / Modality / Source links）完整保留。同一单元格内的多个链接以 " ; " 分隔。所有数据来自第三方公开来源，原文未整包重发布。

### 实现细节

- **Backbone**: Qwen3.5-9B；SFT 与 RL 两阶段均更新全部模型参数
- **输入**: 统一 resize 到 $1024\times1024$；最大序列长度 32,768 tokens
- **优化器 / 学习率**: AdamW；SFT peak $10^{-5}$（cosine decay，warmup 1000），RL peak $1\times10^{-6}$（constant，无 warmup）；weight decay 0.01；梯度范数裁剪 1.0
- **Batch / Epoch**: 全局 batch SFT 192、RL 96；两阶段各 1 epoch
- **GRPO**: 每 prompt 8 条 response，采样温度 1.0，clip ratio 0.2，KL penalty 0.01，奖励 mask IoU
- **硬件**: 每个阶段（SFT 与 RL）各 24 张 NVIDIA B200
- **软件栈**: verl 0.9.1；PyTorch 2.11.0 + CUDA 13.0；FSDP2 + hybrid sharding（HSDP）；FlashAttention 2.8.3；Flash Linear Attention 0.5.2；BF16；梯度检查点、dynamic batching、padding removal 均启用；thinking mode 关闭；推理用 vLLM 0.24.0
- **推理**: greedy decoding（temperature 0），thinking mode 关闭
- **对比方法**: 12 个基线均使用公开权重、未微调；同一基准内所有模型接收相同图像与目标描述，**不使用点/框/参考掩膜等空间提示**；专用分割模型用官方推理设置（§4.3.2）

#### Table 10: Hyperparameters for supervised fine-tuning and reinforcement learning

| Hyperparameter | SFT | RL (GRPO) |
| --- | --- | --- |
| Optimizer | AdamW | AdamW |
| Adam coefficients $(\beta_1,\beta_2)$ | (0.9, 0.999) | (0.9, 0.999) |
| Peak learning rate | $10^{-5}$ | $1\times10^{-6}$ |
| Final learning rate | $1\times10^{-6}$ | $1\times10^{-6}$ |
| Learning rate schedule | Cosine decay | Constant |
| Warmup steps | 1,000 | 0 |
| Weight decay | 0.01 | 0.01 |
| Gradient norm clipping | 1.0 | 1.0 |
| Global batch size | 192 | 96 |
| Epochs per sampling list | 1 | 1 |
| Max sequence length (tokens) | 32,768 | 32,768 |
| Input image size (pixels) | $1024\times1024$ | $1024\times1024$ |

**说明**: SFT 与 RL 两阶段超参对照。

#### Table 11: GRPO hyperparameters

| Setting | Value |
| --- | --- |
| Reward | Mask IoU |
| Responses per prompt | 8 |
| Sampling temperature | 1.0 |
| Policy clip ratio | 0.2 |
| KL penalty coefficient | 0.01 |

**说明**: 采样 8 条 response、温度 1.0、clip 0.2、KL 0.01，奖励为 mask IoU。

#### Table 12: Hardware and software for training and inference

| Setting | Configuration |
| --- | --- |
| Training framework | verl 0.9.1 |
| Platform | PyTorch 2.11.0 with CUDA 13.0 |
| Training GPUs per stage (SFT and RL) | 24× NVIDIA B200 |
| Distributed strategy | PyTorch FSDP2 with hybrid sharding (HSDP) |
| FlashAttention | 2.8.3 |
| Flash Linear Attention (FLA) | 0.5.2 |
| Compute precision | BF16 |
| Gradient checkpointing | Enabled |
| Dynamic batching | Enabled |
| Padding removal | Enabled |
| Thinking mode | Disabled |
| Inference engine | vLLM 0.24.0 |

**说明**: 训练与推理的硬件/软件配置；每阶段 24 张 B200，推理用 vLLM 0.24.0。

### 评估指标

##### 公式4: [[Dice系数|Dice]] 与 [[交并比|IoU]]

$$
\operatorname{Dice}(P,G)=\frac{2|P\cap G|}{|P|+|G|},\qquad \operatorname{IoU}(P,G)=\frac{|P\cap G|}{|P\cup G|}
$$

**含义**: 在参考掩膜原始分辨率上计算预测掩膜 $P$ 与参考掩膜 $G$ 的重叠；只在有效标注区域内统计（无则以整图为区域）。

**符号说明**:
- $P, G$: 预测与参考掩膜的前景像素集合
- $|\cdot|$: 像素数
- 两掩膜都空时两个指标均为 1；仅一个为空时为 0
- 截断的 response 在定量评测中 Dice 与 IoU 均记 0
- 聚合方式：先在每个子集/数据集内对 image–target 对求均值，再对子集/数据集得分取**非加权**均值；均以百分比报告（§4.4）

### 主要结果

SegScale 在三个基准的 mean [[Dice系数|Dice]] 均最高；在 5 个对比模型里，在 34 个公开子集中的 16 个、77 个内部子集中的 63 个、24 个外部数据集中的 16 个排第一（ BiomedParse 在前两个基准排第二，UniBiomed 在外部基准排第二）（§2.3）。

**与视觉-语言模型比较（共享公开基准，96,907 对，§2.3）**：SegScale 取得 mean Dice 80.62%、mean IoU 73.01%，显著高于下一名 DeepSeek-V4.1-Flash-1017 的 29.15% / 21.20%；相对其底座 Qwen3.5-9B 提升 70.75 个 Dice 百分点、66.97 个 IoU 百分点。参与对比的 9 个 VLM 为：Qwen3.5-9B、Qwen3.8-27B、DeepSeek-V4.1-Flash-1017、Hulu-Med 7B/32B、Lingshu 7B/32B、SimpleSeg-Qwen2.5-VL-7B（同协议、同评测集）。

**共享公开基准（34 子集，§2.3）**：mean Dice 80.62% vs BiomedParse 75.23%（配对 t 检验 $P=0.0240$）；在 18 个子集上平均领先 12.09 个百分点，其余子集平均落后 2.15 个百分点；MSD 前列腺 MRI 子集上 Dice 比 BiomedParse 高 44.65 个百分点；在 9 种模态中的 6 种 mean Dice 最高、7 种 mean IoU 最高。

**内部基准（77 子集，12 模态，§2.3）**：mean Dice 72.21% vs BiomedParse 41.38%（$P=1.81\times10^{-15}$）；12 种模态的 mean Dice 与 IoU 均排第一（Tables 4–5）。

**外部泛化（24 数据集，6 模态，§2.3）**：mean Dice 64.04%，UniBiomed 41.49%，BiomedParse 40.52%；在 19/24 个数据集上优于 BiomedParse，24 个数据集的平均 Dice 提升 23.52 个百分点（$P=8.62\times10^{-4}$）；6 种模态的 mean Dice 与 IoU 均第一（Tables 6–7）。

**定性分析（§2.3，Fig. 2e）**：SUN-SEG 息肉示例中 SegScale 覆盖整个息肉，BiomedParse 与 Medical-SAM3 漏掉上部；显微图中 SegScale、Medical-SAM3、SAM3 都能分开相邻细胞核，但后两者高估了部分弱信号核的范围；眼底图里 SegScale 完整勾出视盘（BiomedParse 中心有缺口），en face OCT 中 SegScale 同时描出视盘环的内外边界保持环状（BiomedParse 只分割了环所包围的区域）。

#### Figure 2: Segmentation performance of SegScale across the shared public, internal and external benchmarks

![Figure 2](https://arxiv.org/html/2612.39464v1/SegScale_results.png)

**说明**: a 九款视觉-语言模型在共享公开基准上的 mean Dice / IoU（误差棒为 34 个子集的 s.e.m.）；b 共享公开基准九种模态的 Dice 对比（柱与须为 mean 与 range），基线为四个专用分割模型中 mean Dice 最高的 BiomedParse；c,d 77 个内部子集与 24 个外部数据集的 mean Dice 及分布（白点为中位数，黑线为四分位距）；双侧配对 t 检验的未校正 P 值：$P=0.0240$（共享公开）、$P=1.81\times10^{-15}$（内部）、$P=8.62\times10^{-4}$（外部）；e 五种模型在 12 种模态上的定性对比（GT 绿、预测蓝，下方为 Dice）。

#### Table 2: Mean Dice/IoU (%) by modality in the shared public evaluation

| Modality | SegScale | UniBiomed | BiomedParse | Medical-SAM3 | SAM3 |
| --- | --- | --- | --- | --- | --- |
| CT | 80.17/72.10 | 62.44/53.09 | 76.09/67.24 | 6.96/5.19 | 5.26/4.50 |
| MRI | 81.55/73.14 | 73.32/62.85 | 77.44/69.29 | 24.15/18.90 | 25.30/22.00 |
| Ultrasound | 83.72/75.31 | 76.45/65.19 | 70.27/62.79 | 39.41/33.97 | 0.76/0.49 |
| X-ray | 81.28/76.65 | 64.69/55.81 | 76.25/72.74 | 59.09/50.93 | 7.50/6.07 |
| Endoscopy | 94.16/90.71 | 85.07/78.35 | 91.31/86.98 | 83.70/78.18 | 0.89/0.53 |
| Pathology | 72.84/63.82 | 58.85/46.46 | 76.14/66.13 | 45.37/33.37 | 31.77/25.62 |
| Dermoscopy | 94.19/89.35 | 89.59/82.26 | 94.01/88.85 | 92.82/87.07 | 54.01/49.85 |
| Fundus | 62.59/49.66 | 63.38/48.89 | 46.30/41.15 | 40.38/28.97 | 14.02/8.27 |
| OCT | 85.80/76.70 | 79.85/68.18 | 85.88/76.87 | 79.39/68.70 | 0.00/0.00 |
| Dataset mean | 80.62/73.01 | 68.61/58.49 | 75.23/68.17 | 36.19/30.29 | 12.54/10.50 |

**说明**: 共享公开基准按模态的 Dice/IoU（%）；原文以加粗/下划线标注各指标最高/次高值，此处保留数值未复刻加粗格式。SegScale 在 9 种模态中 6 种 mean Dice 最高、7 种 mean IoU 最高。

#### Table 3: Mean Dice/IoU (%) by dataset in the shared public evaluation

| Dataset | Modality | SegScale | UniBiomed | BiomedParse | Medical-SAM3 | SAM3 |
| --- | --- | --- | --- | --- | --- | --- |
| AMOS-CT [100] | CT | 93.04/88.33 | 77.46/69.11 | 90.04/84.52 | 4.91/3.88 | 6.74/5.99 |
| MSD 03 Liver [105] | CT | 92.79/88.32 | 78.77/73.07 | 88.17/82.36 | 5.31/4.26 | 9.93/8.89 |
| MSD 08 Hepatic Vessel [105] | CT | 69.88/57.38 | 32.83/23.50 | 63.79/50.54 | 8.74/7.42 | 1.52/1.36 |
| MSD 07 Pancreas [105] | CT | 76.01/66.53 | 57.71/46.36 | 64.03/53.59 | 2.75/2.18 | 22.84/18.89 |
| LIDC-IDRI [74, 6, 75] | CT | 73.18/64.43 | 49.67/39.86 | 74.03/64.47 | 0.64/0.38 | 0.01/0.00 |
| COVID-19 CT [41, 42, 6] | CT | 85.75/75.93 | 76.32/62.89 | 85.94/75.89 | 33.44/24.09 | 0.00/0.00 |
| MSD 10 Colon [105] | CT | 66.07/56.27 | 61.76/51.31 | 61.36/52.58 | 2.44/1.60 | 0.03/0.02 |
| MSD 06 Lung [105] | CT | 67.71/57.39 | 40.52/30.80 | 65.80/53.91 | 4.39/2.86 | 6.31/5.39 |
| MSD 09 Spleen [105] | CT | 97.05/94.33 | 86.95/80.90 | 91.65/87.34 | 0.04/0.02 | 0.00/0.00 |
| MSD 01 Brain Tumour [105] | MRI | 85.25/76.96 | 72.83/61.77 | 80.53/70.75 | 53.69/43.37 | 23.65/20.34 |
| AMOS-MRI [100] | MRI | 81.65/76.34 | 65.90/57.28 | 86.40/79.44 | 10.41/8.54 | 9.00/8.22 |
| ACDC [111] | MRI | 88.17/82.74 | 75.09/66.18 | 91.93/85.84 | 38.31/29.97 | 66.10/60.12 |
| MSD 04 Hippocampus [105] | MRI | 78.92/67.58 | 71.76/58.95 | 81.23/69.81 | 17.08/10.75 | 0.94/0.54 |
| LGG [147, 130] | MRI | 89.10/81.70 | 85.82/77.00 | 89.80/82.41 | 33.17/28.46 | 5.47/3.14 |
| MSD 05 Prostate [105] | MRI | 70.32/57.62 | 61.47/48.91 | 25.67/17.79 | 14.23/9.81 | 21.16/16.89 |
| MSD 02 Heart [105] | MRI | 77.43/69.05 | 80.41/69.86 | 86.51/78.98 | 2.18/1.41 | 50.81/44.73 |
| CAMUS [210, 6] | Ultrasound | 92.14/85.80 | 87.18/77.88 | 91.89/85.42 | 38.77/30.60 | 0.00/0.00 |
| FH-PS-AOP [224, 6] | Ultrasound | 95.20/91.17 | 75.17/62.91 | 88.24/80.80 | 45.17/41.80 | 1.18/0.78 |
| BUSI [209] | Ultrasound | 81.93/73.88 | 81.80/73.19 | 81.39/73.45 | 71.37/62.27 | 1.75/1.14 |
| LiverUS [231] | Ultrasound | 65.62/50.37 | 61.67/46.79 | 19.57/11.50 | 2.33/1.20 | 0.09/0.04 |
| COVID-QU-Ex [255, 6, 256, 257] | X-ray | 94.72/91.16 | 81.34/73.37 | 95.04/91.50 | 70.67/58.27 | 10.41/9.14 |
| Radiography (COVID-19) [253, 254] | X-ray | 98.19/96.70 | 84.96/78.11 | 98.37/96.93 | 73.05/60.45 | 10.58/9.63 |
| Radiography (lung opacity) [253, 254] | X-ray | 97.72/95.61 | 64.77/54.08 | 97.89/95.93 | 84.49/77.57 | 4.90/3.03 |
| SIIM-ACR Pneumothorax [272, 273] | X-ray | 35.14/25.94 | 35.85/25.28 | 9.88/5.94 | 10.31/7.81 | 0.24/0.12 |
| Radiography-viral-pneumonia [253, 254] | X-ray | 97.88/95.90 | 60.58/49.45 | 98.02/96.14 | 88.50/81.62 | 6.22/3.91 |
| CDD-CESM [250, 251] | X-ray | 48.63/37.59 | 34.95/25.62 | 37.78/28.90 | 12.48/8.93 | 3.81/2.76 |
| CXR Masks and Labels [260, 261, 6] | X-ray | 96.66/93.63 | 90.34/84.73 | 96.80/93.85 | 74.14/61.84 | 16.36/13.91 |
| NeoPolyp [300, 6] | Endoscopy | 94.16/90.71 | 85.07/78.35 | 91.31/86.98 | 83.70/78.18 | 0.89/0.53 |
| PanNuke [336, 337] | Pathology | 61.98/50.33 | 40.89/29.35 | 63.64/51.82 | 34.12/25.02 | 30.14/24.12 |
| GlaS [323] | Pathology | 83.70/77.31 | 76.81/63.57 | 88.64/80.45 | 56.62/41.71 | 33.39/27.13 |
| UWaterlooSkinCancer [362, 363] | Dermoscopy | 94.19/89.35 | 89.59/82.26 | 94.01/88.85 | 92.82/87.07 | 54.01/49.85 |
| REFUGE [380] | Fundus | 83.86/73.01 | 78.76/66.04 | 88.95/80.45 | 15.25/9.11 | 4.19/2.96 |
| DRIVE [369, 6] | Fundus | 41.31/26.31 | 47.99/31.75 | 3.64/1.85 | 65.52/48.83 | 23.84/13.59 |
| OCT-CME [391, 392, 393] | OCT | 85.80/76.70 | 79.85/68.18 | 85.88/76.87 | 79.39/68.70 | 0.00/0.00 |
| Dataset mean | 80.62/73.01 | 68.61/58.49 | 75.23/68.17 | 36.19/30.29 | 12.54/10.50 |  |

**说明**: 共享公开基准 34 个子集的完整 Dice/IoU（%）结果（对应 Table 3 全部行列）。

#### Table 4: Mean Dice/IoU (%) by modality in the internal evaluation

| Modality | SegScale | UniBiomed | BiomedParse | Medical-SAM3 | SAM3 |
| --- | --- | --- | --- | --- | --- |
| CT | 86.59/81.09 | 35.41/29.88 | 34.85/30.99 | 40.74/35.86 | 14.01/12.93 |
| MRI | 77.20/69.02 | 31.80/25.21 | 42.16/36.26 | 14.46/11.02 | 20.87/18.51 |
| Ultrasound | 77.80/69.37 | 34.16/27.20 | 48.89/40.52 | 33.71/27.20 | 2.53/1.87 |
| PET | 65.68/55.97 | 9.80/5.80 | 22.40/16.03 | 4.09/2.49 | 0.00/0.00 |
| X-ray | 69.23/62.30 | 41.68/36.97 | 52.06/47.96 | 44.51/37.72 | 5.12/3.93 |
| Intraoral scanning | 83.76/80.52 | 3.94/2.76 | 4.32/2.98 | 9.21/5.02 | 2.13/1.09 |
| Endoscopy | 79.19/71.93 | 36.84/30.98 | 49.08/44.42 | 51.96/46.54 | 0.36/0.26 |
| Pathology | 63.49/55.26 | 39.17/31.34 | 54.09/43.72 | 36.39/28.45 | 0.01/0.00 |
| Microscopy | 67.19/59.89 | 8.19/4.82 | 5.76/3.31 | 23.39/20.77 | 20.71/17.95 |
| Dermoscopy | 90.88/84.60 | 73.56/63.08 | 90.05/83.31 | 87.11/79.69 | 21.40/18.49 |
| Fundus | 60.16/51.21 | 26.95/20.13 | 42.69/36.39 | 23.72/15.83 | 4.54/3.22 |
| OCT | 48.80/36.97 | 6.41/4.24 | 10.86/7.99 | 14.31/9.79 | 0.00/0.00 |
| Dataset mean | 72.21/64.30 | 31.20/25.28 | 41.38/35.72 | 32.20/26.54 | 7.46/6.42 |

**说明**: 内部基准 12 种模态的 Dice/IoU（%）；SegScale 在全部模态的 mean Dice 与 IoU 均第一。

#### Table 5: Mean Dice/IoU (%) by dataset in the internal evaluation

| Dataset | Modality | SegScale | UniBiomed | BiomedParse | Medical-SAM3 | SAM3 |
| --- | --- | --- | --- | --- | --- | --- |
| VerSe 2020 [96] | CT | 62.31/55.53 | 0.15/0.09 | 6.42/4.53 | 18.73/15.88 | 0.84/0.77 |
| AbdomenCT-1K [25] | CT | 93.92/90.19 | 46.18/39.60 | 42.99/38.29 | 51.05/45.89 | 15.91/14.49 |
| KiTS23 [71, 70, 6] | CT | 89.55/84.62 | 60.36/52.61 | 83.95/77.32 | 15.64/12.80 | 0.57/0.41 |
| WORD [99] | CT | 86.15/78.68 | 55.11/44.85 | 25.67/21.27 | 34.08/26.59 | 15.15/13.48 |
| SegRap2023-Task 01 [90] | CT | 84.74/76.65 | 5.51/3.86 | 0.85/0.59 | 13.43/10.46 | 0.07/0.06 |
| KiTS19 [69] | CT | 85.96/82.30 | 35.27/27.30 | 57.40/52.27 | 61.43/55.45 | 13.32/12.27 |
| PleThora [82, 83, 84] | CT | 93.44/89.07 | 0.36/0.19 | 2.04/1.13 | 86.44/80.83 | 0.00/0.00 |
| FLARE22 (labeled) [59, 60] | CT | 93.42/89.29 | 57.92/50.88 | 53.61/47.85 | 50.77/44.80 | 40.82/38.66 |
| BTCV-Abdomen [32] | CT | 89.85/83.50 | 57.85/49.57 | 40.74/35.64 | 35.05/30.04 | 39.38/36.22 |
| OAIZIB-CM [170] | MRI | 91.77/86.21 | 1.23/0.77 | 6.44/4.44 | 18.21/16.39 | 0.00/0.00 |
| BraTS2021 [128] | MRI | 59.80/49.22 | 33.83/24.38 | 16.78/11.26 | 34.85/26.66 | 14.72/11.86 |
| LA2018 [113] | MRI | 69.26/57.97 | 18.04/12.80 | 7.95/5.40 | 0.25/0.18 | 15.71/14.22 |
| M&Ms [151] | MRI | 83.41/76.05 | 71.56/62.15 | 89.51/81.89 | 38.65/29.67 | 67.22/60.09 |
| μ-RegPro T2 [200] | MRI | 87.86/80.64 | 27.21/19.59 | 63.28/52.28 | 4.50/2.78 | 0.00/0.00 |
| SPPIN2023 [190] | MRI | 67.37/57.75 | 4.88/3.29 | 15.26/10.62 | 3.15/2.19 | 0.00/0.00 |
| PROMISE12 [174] | MRI | 90.89/84.51 | 49.91/40.60 | 91.16/84.81 | 20.89/14.78 | 76.61/69.78 |
| ATLAS2023 [115] | MRI | 84.66/77.87 | 35.81/28.76 | 55.42/49.47 | 7.59/6.15 | 0.11/0.07 |
| PROSTATEx (zones) [176, 177] | MRI | 75.19/64.42 | 31.00/24.63 | 37.37/29.07 | 2.55/1.43 | 0.00/0.00 |
| CHAOS [101] | MRI | 86.62/81.16 | 31.93/26.48 | 53.48/46.35 | 1.58/1.34 | 0.00/0.00 |
| CMRxMotions [133, 134] | MRI | 60.05/53.86 | 39.93/32.20 | 54.59/47.91 | 24.44/18.72 | 34.63/30.26 |
| EMIDEC [140] | MRI | 69.56/58.56 | 36.23/26.85 | 14.72/11.60 | 16.85/11.95 | 41.39/35.78 |
| VTUS [243] | Ultrasound | 81.06/71.00 | 20.09/15.45 | 50.15/42.65 | 40.89/34.00 | 18.64/14.25 |
| μ-RegPro [200] | Ultrasound | 87.09/80.27 | 37.52/27.39 | 59.71/48.72 | 46.53/36.02 | 0.01/0.01 |
| UFUV [241] | Ultrasound | 67.26/53.58 | 12.22/7.37 | 54.30/41.67 | 11.24/7.77 | 0.04/0.02 |
| NMD-Ultrasound [236] | Ultrasound | 87.97/80.05 | 11.90/7.45 | 30.29/22.70 | 5.14/3.30 | 3.41/2.17 |
| CAMUS (MedSAM2) [210, 55] | Ultrasound | 93.24/87.64 | 85.41/75.23 | 96.47/93.21 | 39.31/30.66 | 0.00/0.00 |
| TDSC-ABUS 2023 [239] | Ultrasound | 57.29/49.78 | 32.45/26.31 | 28.22/22.31 | 43.33/37.30 | 0.00/0.00 |
| GIST514-DB [228] | Ultrasound | 70.59/63.30 | 6.48/4.23 | 37.93/30.40 | 29.67/26.93 | 0.00/0.00 |
| FOCUS [225, 226, 227] | Ultrasound | 88.94/81.37 | 64.35/51.08 | 56.42/42.49 | 53.11/39.32 | 0.00/0.00 |
| AbdomenUS [202] | Ultrasound | 66.78/57.29 | 37.03/30.31 | 26.55/20.54 | 34.16/29.52 | 0.68/0.36 |
| AutoPET [244, 245] | PET | 65.68/55.97 | 9.80/5.80 | 22.40/16.03 | 4.09/2.49 | 0.00/0.00 |
| Radiography (normal) [253, 254] | X-ray | 99.11/98.36 | 91.73/87.75 | 99.05/98.16 | 74.49/62.22 | 15.60/14.82 |
| QaTa-COV19 [257, 6, 271] | X-ray | 79.72/70.53 | 50.85/37.78 | 80.01/70.43 | 56.58/45.81 | 8.05/4.70 |
| ARCADE [246] | X-ray | 57.41/46.23 | 0.63/0.35 | 3.83/2.23 | 18.95/11.63 | 0.05/0.02 |
| ChestX-Det [252] | X-ray | 43.49/33.70 | 1.86/1.15 | 20.06/14.15 | 18.43/12.80 | 5.52/3.16 |
| CBIS-DDSM [248, 249] | X-ray | 39.75/32.71 | 11.95/7.52 | 12.25/8.34 | 2.79/1.81 | 1.50/0.87 |
| Shenzhen CXR [260, 261, 262] | X-ray | 95.91/92.30 | 93.08/87.29 | 97.13/94.45 | 95.79/92.06 | 0.00/0.00 |
| Teeth3DS [275] | Intraoral scanning | 83.76/80.52 | 3.94/2.76 | 4.32/2.98 | 9.21/5.02 | 2.13/1.09 |
| SUN-SEG [306] | Endoscopy | 79.18/72.54 | 59.79/52.58 | 84.77/78.79 | 78.31/71.85 | 0.00/0.00 |
| SAR-RARP50 [303] | Endoscopy | 73.51/63.59 | 6.67/4.22 | 2.60/1.38 | 9.16/7.04 | 0.04/0.03 |
| SISVSE [305] | Endoscopy | 75.64/67.11 | 4.57/2.92 | 10.36/7.20 | 6.81/5.16 | 0.70/0.60 |
| SegSTRONG-C [304] | Endoscopy | 81.53/74.06 | 16.84/9.48 | 2.97/1.56 | 77.36/66.22 | 0.00/0.00 |
| DSAD [282] | Endoscopy | 63.26/54.63 | 5.80/3.85 | 8.88/5.55 | 0.66/0.49 | 0.02/0.01 |
| FetReg2021 [289, 290] | Endoscopy | 59.35/47.67 | 0.96/0.51 | 15.36/10.99 | 34.88/26.37 | 2.27/1.38 |
| PolypGen [302] | Endoscopy | 88.75/83.01 | 70.48/62.38 | 84.66/78.68 | 82.78/76.04 | 0.43/0.30 |
| Endoscapes2023 [285] | Endoscopy | 55.18/46.36 | 5.35/3.26 | 16.92/10.90 | 24.85/20.69 | 0.81/0.79 |
| Kvasir-SEG [297] | Endoscopy | 91.78/86.33 | 80.42/72.26 | 89.34/83.07 | 88.87/82.10 | 0.00/0.00 |
| CVC-ColonDB [281, 280] | Endoscopy | 92.17/86.14 | 63.55/55.97 | 90.80/84.58 | 90.31/83.72 | 0.00/0.00 |
| CVC-ClinicDB [279, 280] | Endoscopy | 94.43/90.10 | 72.66/63.60 | 88.78/82.07 | 87.42/80.17 | 0.00/0.00 |
| KvasirCapsule-SEG [298, 299] | Endoscopy | 95.54/91.61 | 55.01/40.75 | 93.53/88.29 | 42.06/38.66 | 0.00/0.00 |
| SegPANDA200 [340] | Pathology | 76.17/69.57 | 24.39/16.83 | 21.45/14.44 | 20.27/14.09 | 0.03/0.02 |
| SICAPv2 [342] | Pathology | 69.34/59.78 | 66.20/55.87 | 24.41/15.62 | 20.45/13.84 | 0.00/0.00 |
| NuCLS [332] | Pathology | 26.52/20.41 | 9.15/5.90 | 45.06/34.30 | 40.93/30.25 | 0.00/0.00 |
| CRAG [319] | Pathology | 65.99/57.88 | 82.73/71.33 | 79.42/68.72 | 51.62/39.98 | 0.00/0.00 |
| CoCaHis [315] | Pathology | 65.17/53.99 | 47.02/35.26 | 67.92/52.92 | 6.64/4.46 | 0.00/0.00 |
| OCCISC [334] | Pathology | 77.75/69.93 | 5.52/2.85 | 86.27/76.34 | 78.40/68.09 | 0.00/0.00 |
| MUCIC-HL60 [348] | Microscopy | 92.00/86.60 | 21.62/12.96 | 7.01/4.45 | 69.13/61.78 | 62.12/53.85 |
| SELMA3D (vessel) [352, 354] | Microscopy | 40.10/26.18 | 1.21/0.61 | 2.65/1.37 | 0.17/0.09 | 0.00/0.00 |
| AxonEM [346] | Microscopy | 69.48/66.89 | 1.75/0.89 | 7.62/4.13 | 0.87/0.44 | 0.00/0.00 |
| ISIC [358, 359, 360, 6] | Dermoscopy | 90.88/84.60 | 73.56/63.08 | 90.05/83.31 | 87.11/79.69 | 21.40/18.49 |
| DDR [366] | Fundus | 41.54/29.08 | 1.70/1.00 | 0.11/0.06 | 0.80/0.47 | 0.59/0.46 |
| MAPLES-DR [377] | Fundus | 41.37/33.47 | 18.81/13.35 | 21.40/18.04 | 12.46/8.24 | 3.45/1.96 |
| G1020 [373, 6] | Fundus | 82.97/71.92 | 39.44/30.03 | 89.56/81.77 | 19.20/11.63 | 9.11/6.83 |
| RIM-ONE DL [384] | Fundus | 75.78/63.91 | 5.04/2.75 | 52.94/41.04 | 18.20/10.63 | 19.80/14.93 |
| TJDR [386] | Fundus | 48.05/37.29 | 3.61/2.11 | 0.36/0.24 | 0.78/0.56 | 0.00/0.00 |
| FIVES [371] | Fundus | 18.29/11.08 | 23.11/14.00 | 4.86/2.53 | 56.61/40.47 | 9.61/5.15 |
| PAPILA [379] | Fundus | 79.15/68.92 | 28.91/20.57 | 78.29/68.76 | 29.20/18.98 | 0.87/0.71 |
| IDRiD [375, 376] | Fundus | 54.56/44.70 | 14.41/11.58 | 19.11/16.92 | 8.06/4.93 | 1.04/0.53 |
| Drishti-GS [367, 368] | Fundus | 91.57/85.71 | 45.63/32.11 | 77.01/63.25 | 47.92/33.05 | 4.52/3.84 |
| Fundus-AVSeg [372] | Fundus | 11.53/6.56 | 10.64/6.09 | 2.70/1.39 | 23.71/15.10 | 0.07/0.04 |
| ADAM Task 2 [364, 365] | Fundus | 96.64/93.57 | 78.57/66.34 | 81.29/68.91 | 45.26/32.31 | 3.72/3.28 |
| GAMMA [374] | Fundus | 80.45/68.35 | 53.58/41.70 | 84.70/73.76 | 22.40/13.64 | 1.70/0.92 |
| Harvard-FairDomain [387] | OCT | 88.56/80.30 | 21.53/15.58 | 52.11/38.85 | 49.44/35.96 | 0.01/0.01 |
| OCTA-500 6M [395] | OCT | 31.31/19.69 | 4.91/2.72 | 0.69/0.36 | 5.13/2.96 | 0.00/0.00 |
| OCTA-500 3M [395] | OCT | 45.39/31.58 | 1.65/0.88 | 0.36/0.18 | 3.03/1.77 | 0.00/0.00 |
| ROSSA [397] | OCT | 53.38/37.30 | 3.25/1.67 | 0.30/0.16 | 11.88/7.15 | 0.00/0.00 |
| ROSE [396] | OCT | 25.36/15.98 | 0.72/0.37 | 0.81/0.41 | 2.07/1.09 | 0.01/0.00 |
| Dataset mean | 72.21/64.30 | 31.20/25.28 | 41.38/35.72 | 32.20/26.54 | 7.46/6.42 |  |

**说明**: 内部基准 77 个子集的完整 Dice/IoU（%）结果（对应 Table 5 全部行列）。

#### Table 6: Mean Dice/IoU (%) by modality in the external evaluation

| Modality | SegScale | UniBiomed | BiomedParse | Medical-SAM3 | SAM3 |
| --- | --- | --- | --- | --- | --- |
| CT | 63.20/55.75 | 50.28/40.86 | 16.83/13.81 | 5.64/4.22 | 0.82/0.71 |
| MRI | 55.33/47.14 | 32.24/25.59 | 45.78/39.05 | 13.26/10.52 | 3.70/3.02 |
| Ultrasound | 65.09/54.56 | 50.19/38.59 | 59.90/49.46 | 50.93/42.13 | 1.17/1.06 |
| X-ray | 67.87/60.88 | 44.20/39.33 | 59.75/54.19 | 39.33/32.56 | 4.63/2.93 |
| Endoscopy | 90.41/84.01 | 33.44/28.49 | 33.73/31.32 | 68.43/61.13 | 1.62/1.48 |
| Pathology | 56.05/47.64 | 43.01/35.55 | 50.21/41.86 | 42.38/33.51 | 0.51/0.43 |
| Dataset mean | 64.04/56.03 | 41.49/33.78 | 40.52/34.69 | 28.77/23.93 | 2.08/1.67 |

**说明**: 外部 24 数据集按 6 种模态汇总的 Dice/IoU（%）；SegScale 全部模态第一。

#### Table 7: Mean Dice/IoU (%) by dataset in the external evaluation

| Dataset | Modality | SegScale | UniBiomed | BiomedParse | Medical-SAM3 | SAM3 |
| --- | --- | --- | --- | --- | --- | --- |
| CARE [34] | CT | 32.08/23.59 | 35.59/25.98 | 6.19/4.58 | 1.28/0.81 | 0.01/0.01 |
| Mayo Pancreas [78, 79] | CT | 56.45/46.51 | 55.96/43.73 | 26.46/21.63 | 1.31/1.08 | 3.53/3.05 |
| HCC-TACE-Seg [61, 62] | CT | 62.55/55.07 | 39.21/31.99 | 9.39/7.85 | 1.08/0.89 | 0.04/0.03 |
| Prostate-Anatomical-Edge [85, 86] | CT | 89.44/84.04 | 52.68/46.12 | 14.34/12.38 | 28.08/20.85 | 0.19/0.19 |
| CPTAC-PDA [43, 44] | CT | 48.87/39.81 | 58.27/46.03 | 36.94/29.99 | 1.24/0.90 | 0.82/0.73 |
| Colorectal Liver Metastases [35, 36] | CT | 89.81/85.47 | 59.93/51.28 | 7.68/6.42 | 0.87/0.78 | 0.30/0.27 |
| Spine Generic [189] | MRI | 41.05/33.29 | 3.08/1.91 | 7.36/5.27 | 9.96/8.73 | 0.00/0.00 |
| NIH MRISegmenter [168] | MRI | 66.89/59.88 | 36.52/30.23 | 58.09/52.65 | 5.36/4.44 | 0.00/0.00 |
| ReMIND [182, 183] | MRI | 47.58/39.88 | 40.64/32.68 | 48.52/40.12 | 27.71/23.37 | 0.00/0.00 |
| PanSegData [171] | MRI | 43.48/34.79 | 25.62/19.47 | 45.02/36.74 | 0.47/0.38 | 0.00/0.00 |
| CirrMRI600+ [132] | MRI | 49.29/44.07 | 25.24/20.84 | 44.74/39.46 | 1.29/1.07 | 0.14/0.09 |
| Sunnybrook [191] | MRI | 82.71/72.82 | 68.08/55.30 | 83.96/74.08 | 30.45/21.62 | 25.73/21.03 |
| Nottingham [169] | MRI | 56.30/45.25 | 26.54/18.69 | 32.79/25.03 | 17.60/13.99 | 0.00/0.00 |
| MUP [233, 234] | Ultrasound | 55.52/44.07 | 52.73/39.57 | 46.72/36.47 | 27.72/19.62 | 0.00/0.00 |
| BrEaST [205, 206] | Ultrasound | 77.64/68.39 | 51.03/41.31 | 71.97/62.49 | 69.67/60.56 | 3.52/3.17 |
| OASBUD [237, 238] | Ultrasound | 62.11/51.21 | 46.81/34.91 | 60.99/49.43 | 55.40/46.22 | 0.00/0.00 |
| PTX-498 [269, 270] | X-ray | 39.97/29.81 | 7.88/4.95 | 23.82/16.59 | 3.99/2.96 | 0.00/0.00 |
| Indiana University [263, 264] | X-ray | 95.76/91.95 | 80.52/73.72 | 95.68/91.78 | 74.68/62.15 | 9.25/5.86 |
| GraSP [291, 292, 293] | Endoscopy | 89.53/82.66 | 14.12/8.67 | 5.07/2.72 | 37.95/29.15 | 0.44/0.39 |
| EndoVis 2015 Rigid [286] | Endoscopy | 88.40/81.28 | 5.61/3.36 | 1.29/0.66 | 76.77/68.55 | 4.41/4.05 |
| PolypDB (Karolinska) [301] | Endoscopy | 93.30/88.09 | 80.60/73.43 | 94.83/90.58 | 90.59/85.68 | 0.00/0.00 |
| EBHI-Seg [322] | Pathology | 82.53/72.63 | 84.29/74.13 | 75.64/64.66 | 51.70/40.33 | 0.00/0.00 |
| Herlev [324, 325] | Pathology | 56.31/47.24 | 6.89/5.46 | 41.17/36.21 | 39.49/34.28 | 1.53/1.29 |
| TNBC [343] | Pathology | 29.32/23.04 | 37.84/27.07 | 33.83/24.72 | 35.94/25.92 | 0.00/0.00 |
| Dataset mean | 64.04/56.03 | 41.49/33.78 | 40.52/34.69 | 28.77/23.93 | 2.08/1.67 |  |

**说明**: 外部 24 个数据集的完整 Dice/IoU（%）结果（对应 Table 7 全部行列）。

### 缩放效应（§2.4，§4.5）

评估均在共享公开基准（34 个子集）上进行；token loss 用 [[教师强制]] 计算——以图像、文本提示与前面参考 token 为条件，对全部参考 response token 的负对数似然求平均，单位 nats/token（即 Eq. (2) 口径）；Dice 用 greedy decoding 生成轮廓后按 §4.4 评测。

- **模型缩放**：在相同 25% 训练数据上微调 Qwen3.5 的 0.8B、2B、4B、9B 四个模型（相同样本顺序与优化设置）。模型越大，token loss 持续下降，mean Dice 从 51.05% 升到 64.58%；增益随规模递减，**超过一半的总提升来自 0.8B→2B**（Fig. 3a）。
- **数据缩放**：9B 模型用 0%、25%、50%、100% 训练数据。数据从 25% 增至 100% 时 token loss 降低 17.6%，mean Dice 从 64.58% 升至 75.08%（Fig. 3b；0% 为未微调的预训练模型）。

### 强化学习效果（§2.5）

- RL 的 mean IoU 奖励在训练早期稳定上升后趋于平稳（Fig. 3c）。
- 对 9B 模型，RL 在 9 种模态中的 7 种同时提升 Dice 与 IoU（Fig. 3e）。
- 共享公开 34 个子集上：mean Dice 75.08%→80.62%，mean IoU 67.93%→73.01%。眼底摄影提升最大（mean Dice 45.33%→62.59%），主要来自 DRIVE（7.77%→41.31%），而 REFUGE 仅小幅 82.90%→83.86%。
- 截断预测频率大幅下降：34 个子集上的平均截断率 4.175%→0.305%。
- 个案（Fig. 3f）：某 CT 图在 SFT 后生成 31,603 个 token 仍未闭合肝脏轮廓（截断记 0 分）；RL 后仅用 822 个 token 就画完整条轮廓，Dice 98.9%。

#### Figure 3: Scaling and reinforcement learning in SegScale

![Figure 3](https://arxiv.org/html/2612.39464v1/SegScale_RL_ABCD.png)

**说明**: a,b token loss（紫）与 Dice（蓝）随模型规模（a，对数横轴）和训练数据比例（b）的变化；b 中 0% 为未微调模型，25% / 50% 为随机采样的 SFT 子集，100% 为全量；c RL 训练每步 mean IoU 奖励（浅紫）与 20 步滑动平均（深紫）；d,e RL 前后 9 种模态与 34 个共享公开子集的 mean 截断率（d）与分割性能（e）；f SFT 达到 token 上限而 RL 后完成的个例（SFT trace 为未闭合轮廓，SFT closed 为把最后完整顶点与首点用白色虚线连接的示意掩膜，仅作说明，定量评测中截断预测 Dice/IoU 均记 0；SFT + RL 为完整预测；GT 绿、预测蓝）。

### 可视化结果（§2.6）

#### Figure 4: Autoregressive contour generation across 12 imaging modalities

![Figure 4](https://arxiv.org/html/2612.39464v1/SegScale_12.png)

**说明**: 每行展示 SegScale 从第一个顶点到最终掩膜逐步描出目标边界的过程；百分比为已生成顶点占完整序列的比例；白色虚线连接未闭合轮廓的端点；末两列为预测掩膜（蓝）与 GT 掩膜（绿）及对应 Dice。对多区域目标（肺、腺体、细胞核等）SegScale 会先完成一条轮廓再开始下一条。

#### Figure 5: Spatial attention during autoregressive boundary tracing in SegScale

![Figure 5](https://arxiv.org/html/2612.39464v1/SegScale_attention.png)

**说明**: 每组左侧为逐渐生成的轮廓，右侧为预测圈出的顶点之前的注意力图；百分比为该顶点在序列中的相对位置；暖色表示更高的注意力权重（全图共用同一刻度）。以肝脏为例，注意力随轮廓从上缘→右侧→下缘移动，轮廓闭合时回到起点附近。

---

## 锐评

> **判决**：👀 值得借鉴但需补证——方向上（把分割做成 LLM 原生能力）值得跟进，大规模数据与 RL 的收益也较扎实；但标题里的 "scaling laws" 证据偏薄（仅 4 个同族模型点、无幂律拟合），对比基线的训练数据量不对等，且自回归解码最高 32,768 token 的推理成本完全没有量化。

### 真正的新意

- 「掩膜 → 多边形坐标序列 → 下一词元预测」这一核心机制并非首创：PolyFormer 已在指代分割里做顺序多边形生成（Ref [9]），SimpleSeg 用 VLM 做像素级点预测（Ref [14]），RadContour 与 MedSegHarness 已展示冻结 MLLM 在 CT/MRI 切片上生成轮廓（Refs [11,12]）。SegScale 的新增主要是**规模化**（246 数据集 / 3.62M 图像 / 16.15M 标注、12 模态）、**GRPO + mask IoU 的后训练**，以及**模型/数据缩放与逐顶点注意力可解释分析**（§1，§2.4–2.6，Figs. 3–5）。准确说这是「已有机制 + 数据/训练/规模」的组合式贡献，而非机制级突破。
- 工程配方写得清楚且有复用价值：坐标量化、Douglas-Peucker 简化、偶奇填充、prompt JSON 约束（§4.1，Table 13），SFT→RL 两阶段、截断给 0 奖励等（§4.2，Fig. 1c）。

### 最强证据

- **缩放趋势**（§2.4，Fig. 3a–b）：相同 25% 数据下 0.8B→9B token loss 单调下降、Dice 51.05→64.58；9B 在数据 25%→100% 时 token loss −17.6%、Dice 64.58→75.08。这支持"语言建模的缩放方向也能作用于自回归分割"，但只在 Qwen3.5 同族、单次实验上成立。
- **RL 的行为级证据**（§2.5）：除了 mean Dice 75.08→80.62（+5.54）与 IoU 67.93→73.01，截断率从 4.175% 降到 0.305%，并给出 31,603 tokens 未闭合 → RL 后 822 tokens、Dice 98.9% 的个例（Fig. 3f）。截断大幅归零这条最能说明 IoU 奖励确实在"教会模型画完整个轮廓"，而不只是拟合参考序列。
- **分割效果对比**（§2.3，Fig. 2b，Tables 2–3）：最公平的一块是共享公开基准（96,907 对、34 子集、同一 image–target 对）：80.62 vs BiomedParse 75.23（$P=0.0240$）；外部 24 数据集 64.04 vs UniBiomed 41.49、BiomedParse 40.52（$P=8.62\times10^{-4}$），跨未见数据集的泛化证据较有分量。

### 关键缺口与边界

- **"Scaling law" 名不副实**：只有 4 个同族模型点（0.8B/2B/4B/9B，且模型缩放仅用 25% 数据）与 4 个数据比例点，没有幂律拟合、指数估计或 compute-optimal 分析，也没有报告 seed/方差（§2.4，§4.5）。更准确的描述是"缩放趋势观察"。
- **基线不对等**：12 个基线均用公开权重、未微调（§4.3.2）；通用 VLM（如 DeepSeek-V4.1-Flash 29.15）本就不是为分割训练的，大比分落后不说明架构优劣。真正有意义的是 BiomedParse/UniBiomed，但它们的训练数据规模明显小于 246 数据集 / 3.62M 图像的 SegScale，**缺少数据量匹配的对照**。
- **推理成本未量化**：自回归逐点画边界，单图最多 32,768 tokens（RL 前截断率 4.175%）；论文只在 §3 讨论耗时长、并行轮廓生成、投机解码等未来方向，全文没有与专用分割器（一次前向出 mask）的延迟/吞吐/显存对比——这是该方法的关键代价。
- **坐标化过滤偏差**：SFT 只保留多边形重构 IoU ≥ 0.95 的掩膜（§4.1），原始 25.77M→16.15M 标注（图像 6.47M→3.62M）经筛选与去重掉了很大比例，二者各自贡献未拆分；边界极毛糙、洞多的目标在训练分布上偏"多边形友好"，而评测仍用完整掩膜。
- **评测口径**：统计检验只给未校正 P 值（原文自述 "unadjusted"）；按子集非加权平均，子集数小（34/77/24）且不均衡；外部 24 数据集的 Dice 分布方差较大（Fig. 2d）。**内部基准是 SegScale 自己的数据划分**（图像级不重叠；病例级仅在 ID 可得时检查），严格说不是外部泛化。
- **奖励只用 IoU**：作者自己承认小偏差对大器官 IoU 影响小、邻近关键结构的边界误差未被加权（§3）；RL 在 7/9 模态提升，意味着仍有 2 个模态未涨（细节只在 Fig. 3e，正文未展开）。
- **未核实项**：Hugging Face 权重页本次因网络未能抓取核对（按论文/README 记载）；"注意力沿边界移动"是定性可视化（Fig. 5），没有定量指标把注意力偏移与 Dice 关联起来。

### 潜在改进方向

1. 用曲率自适应顶点密度（作者也提到，§3）减少 token 数，并补延迟/吞吐/显存成本对比。
2. 拟合幂律关系、报告多 seed 方差、补 compute-matched 与数据量匹配的基线。
3. 奖励加入边界精度、临床任务权重与截断惩罚的课程式设计；并行生成多轮廓。
4. 3D 体积一致性（当前按 2D 切片处理，没有体积一致性约束）。

### 可复现性评估

- [x] 代码开源：GitHub 仓库 Apache 2.0，含 `sft/`、`rl/`、`evaluation/`、`segscale/` 与多机训练脚本（本次为静态查看 README，未本地复跑）
- [x] 预训练模型：README 与论文指向 Hugging Face `yscript/SegScale`（本次未能抓取 HF 页面核对具体权重列表）
- [x] 训练细节完整：超参（Tables 10–11）、提示词（Table 13）、硬件软件（Table 12）齐全
- [x] 数据集可获取：270 个数据源链接见 Table 1，非整包重发布、需按各自许可证获取；筛选/去重规则写在 §4.1

---

## 关联笔记

### 对比
- [[MedSIGHT|MedSIGHT]]: 医学 LVLM 的另一条分割路线（区域码 token + mask 解码头），同属"统一理解与分割"
- [[Lingshu- A Generalist Foundation Model for Unified Multimodal Medical Understanding and Reasoning|Lingshu]]: 论文中的通用医学 LVLM 基线之一
- [[Qwen2.5-VL Technical Report|Qwen2.5-VL]] / [[Qwen3-VL原理|Qwen3-VL]]: 同族通用 VLM 底座谱系（本文底座为 Qwen3.5-9B）

### 方法相关
- [[自回归分割]]: 核心范式
- [[多边形坐标表示]]: 掩膜 → 坐标序列的表示
- [[Douglas-Peucker算法]] / [[偶奇填充规则]] / [[多边形栅格化]]: 数据构造与重建
- [[监督微调]] / [[GRPO]]: 两阶段训练
- [[缩放规律]] / [[教师强制]]: 缩放实验口径
- [[注意力机制]]: 逐顶点注意力轨迹分析
- [[Dice系数]] / [[交并比]]: 评估指标与 RL 奖励
- [[医学大视觉语言模型]] / [[视觉语言模型]] / [[文本提示]]

### 数据相关
- [[MSD]]: 共享公开基准中的 Medical Segmentation Decathlon 子集（如前列腺 MRI）
- [[TotalSegmentator]]: 常用 CT/MRI 器官分割标注来源之一

---

*笔记创建时间: 2026-12-31*

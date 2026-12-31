---
title: "Modality-Agnostic Domain Generalizable Medical Image Segmentation via Self-Coordinated Focusing"
method_name: "SCFNet"
authors: [Wentao Tang, Hongmin Deng, Linbo Qing, Rui Tan]
year: 2026
venue: MICCAI 2026 (LNCS 16881)
tags: [domain-generalization, medical-image-segmentation, dynamic-convolution, wavelet-transform, attention-mechanism, multi-modal, u-net]
zotero_collection: 图像分割
image_source: local
created: 2026-12-31
---

## 速查卡片

> [!summary] Modality-Agnostic Domain Generalizable Medical Image Segmentation via Self-Coordinated Focusing
> - **核心**: 受人类视觉「动态聚焦 + 协调融合」机制启发，提出自协调聚焦网络 SCFNet，在 4 种成像模态、10 个数据集上做跨中心 [[域泛化]] 医学图像分割。
> - **方法**: [[动态卷积|动态聚焦卷积 DFC]] 按输入预感知目标类型与空间尺度分布，动态调节卷积聚合权重与感受野尺度；[[小波变换|交互注意力融合解码 IAFD]] 用 Haar 小波分解低层特征并做跨层级交互注意力门控融合。
> - **结果**: 已见场景（Table 1）与未见跨中心场景（Table 2）全部 10 个指标均为最优；未见场景对次优基线 DSC 领先 +0.08～+4.02 pp、IoU 领先 +0.10～+4.36 pp（最大增益在放射 COVID19-2 与超声 STU）。
> - **判决**: ⚠️ 增量组合、关键证据缺席——DFC/IAFD 是 CondConv 动态核 + 多扩张率尺度注意力 + 小波门控注意力的叠加；全文无模块消融、无参数量/FLOPs/推理耗时、单次运行无方差、基线均为通用分割架构而非专门 DG 方法；「modality-agnostic」实为按模态分别训练的统一架构，未做跨模态零样本。可借鉴「位置相关多尺度感受野」与「频带分解 + 跨层门控」两个设计点，不宜在补消融与开源前当作可复现的 SOTA 基线。
> - **代码**: 未开源（MICCAI Open Access 页面 Code Repository: N/A；截至 2026-12-31 未检索到公开仓库）

---

## 一句话总结

> 用动态聚焦卷积（按输入动态调核权重与感受野尺度）加小波交互注意力解码，在 10 个数据集 4 种模态上做跨中心域泛化分割。

---

## 元信息

| 项目 | 内容 |
|------|------|
| 标题 | Modality-Agnostic Domain Generalizable Medical Image Segmentation via Self-Coordinated Focusing |
| 期刊/会议 | MICCAI 2026（LNCS 16881, pp. 359–369） |
| 日期 | 2026（MICCAI 2026 会议；Open Access 页面日期 2026-09-21） |
| DOI | [10.1007/978-3-032-38072-2_35](https://doi.org/10.1007/978-3-032-38072-2_35) |
| 作者 | Wentao Tang, Hongmin Deng, Linbo Qing*, Rui Tan（*通讯作者） |
| 机构 | School of Electronics and Information Engineering, Sichuan University, Chengdu 610065, China（四川大学电子信息学院） |
| 代码 | 未开源（MICCAI Open Access 页面 Code Repository: N/A，截至 2026-12-31 未检索到公开代码） |
| 数据 | 10 个公开数据集：ISIC2018、PH2、COVID19-1、COVID19-2、BUSI、STU、CVC-ClinicDB、Kvasir、CVC-ColonDB、ETIS（§3.1，均为公开基准，本文未发布新数据） |

---

## 核心贡献

1. **SCFNet 框架**: 提出自协调聚焦网络，采用 U 形编码器-解码器，在编码器各级用 DFC 做输入自适应特征感知、解码阶段用 IAFD 做跨层级信息融合，声称在多种模态与未见域上均有高性能（§1 贡献 1、§2、Fig. 2(a)）。
2. **动态聚焦卷积 DFC**: 基于对输入类型与空间尺度分布特征的「预感知」，动态调整卷积聚合权重与感受野，实现对特征提取过程中感知操作的调节（§2.1、Eq. (1)–(9)、Fig. 2(b)）。
3. **交互注意力融合解码 IAFD**: 用 [[小波变换]] 分解低层语义特征，通过跨层特征交互注意力与主导信息融合，提升解码阶段信息整合效率（§2.2、Eq. (10)–(16)、Fig. 2(c)）。

---

## 问题背景

### 要解决的问题

医学图像分割是影像采集与临床决策之间的关键环节，精确勾画早期肿瘤等病灶对及时诊断和治疗很重要（§1）。深度学习分割模型从实验室走向临床的主要障碍是**图像外观差异造成的域间隙（domain gap）**：医学影像数据规模有限、不同中心/设备/模态之间存在显著域间偏移，训练集与测试集「同分布」的基本假设经常被违反，模型容易过拟合训练域，在真实临床场景中泛化不足（§1）。本文目标是构建一个**模态无关（modality-agnostic）、可跨中心泛化**的医学图像分割模型。

### 现有方法的局限

- 作者认为现有域泛化技术所依赖的「感知与特征提取机制是**静态的**」：卷积核权重、感受野与特征融合方式在训练后固定，不会根据输入图像的目标类型、尺度分布做调整，因此在域偏移下适应性不足（Abstract、§1）。
- 医学图像中目标在**类型与空间尺度**上差异很大（如皮肤镜病灶、CT 双肺病灶、超声结节、肠镜息肉），静态的多尺度/注意力操作对所有输入一视同仁，难以在跨模态、跨中心场景中同时适配不同尺度的目标（§1、§2.1）。

#### Figure 1: 人类视觉感知机制 / The perception mechanism of human vision

![[SCFNet_fig1_human_vision.png]]

**说明**: 论文的生物学动机图。(a) 人类视觉认知中的聚焦机制：先进行背景组织/低分辨率扫描得到**粗预感知（coarse pre-perception，Step 1）**，再由大脑进行**期望驱动的聚焦感知（expectancy-focused perception，Step 2）**，在高分辨率下聚焦病灶区域。(b) 人类视觉系统的协调聚焦与信息处理：视网膜（视杆/视锥细胞）→ 自底向上的感知（perception，第一次/第二次）→ 初级视觉皮层（边缘/线条）、次级视觉皮层（区域/轮廓）、视觉区 V4（结构）、下颞叶皮层（类别）→ 病灶区域/病灶类型；同时存在自顶向下的期望与反馈（expectation/feedback）通路。作者借此提炼出「全局到局部、交互、自适应聚焦」的原则，作为 DFC 与 IAFD 的设计出发点（§1）。

### 本文的动机

人类视觉认知是一个「感知—反馈—动态聚焦」的迭代闭环：不同感官细胞具有不同的感受野与感知模式，认知系统能高效协调并重新分配注意力，从而在不同场景下灵活选择聚焦策略（§1）。作者把这一机制映射为两个模块：

- **DFC** ≈ 先对输入做「类型 + 空间尺度分布」的预感知，再动态调整卷积的聚合权重与感受野尺度，实现输入自适应、目标感知的特征提取；
- **IAFD** ≈ 解码阶段对低层语义信息做频带分解，并在高低层语义之间建立交互注意力，模拟视觉系统中「协调聚焦与信息交互融合」的过程。

---

## 方法详解

### 模型架构

SCFNet 采用 **U 形编码器-解码器架构**（§2、Fig. 2(a)）：

- **输入**: 单幅医学图像（$1\times3\times H\times W$ 形式，皮肤镜/放射/肠镜缩放到 $256\times256$，超声 $512\times512$），逐模态分别训练。
- **编码器（4 级）**: 每级由 DFC Block 构成并做 $2\times2$ 最大池化下采样；按 Fig. 2(a) 通道与分辨率依次为 $32\times H\times W$、$64\times\frac{H}{2}\times\frac{W}{2}$、$128\times\frac{H}{4}\times\frac{W}{4}$、$256\times\frac{H}{8}\times\frac{W}{8}$（DFC Block 1–4）[[跳跃连接|skip connection]] 形式的结构在此体现为多级特征向解码器传递。
- **解码器（3 级融合 + 输出）**: 自瓶颈向上依次为 IAFD Block 1–3 与 DFC Block 5–7；每级 IAFD 接收「深层上采样特征 + 同级编码器特征」做跨层级交互融合，再由 DFC Block 输出/上采样，最终 DFC Block 7 产出分割结果。
- **核心模块**: [[动态卷积|动态聚焦卷积 DFC]]（编码与解码各级的特征感知）、[[小波变换|交互注意力融合解码 IAFD]]（解码阶段的特征融合）。
- **输出**: 与输入同分辨率的二值分割图。

#### Figure 2: SCFNet 框架、DFC 工作原理与 IAFD 细节 / Details of the self-coordinated focusing segmentation method

![[SCFNet_fig2_framework.png]]

**说明**: (a) SCFNet 总体框架：输入为 4 种模态图像（结肠镜、放射、超声、皮肤镜），左支 4 个 DFC Block 逐级下采样（$32\times H\times W \to 64\times\frac{H}{2}\times\frac{W}{2} \to 128\times\frac{H}{4}\times\frac{W}{4} \to 256\times\frac{H}{8}\times\frac{W}{8}$），右支 IAFD Block 1–3 与 DFC Block 5–7 逐级上采样融合并输出。(b) DFC 的工作流程：输入经 GAP→FC→ReLU→FC 后分三支生成核组注意力（Softmax）、滤波器注意力（Sigmoid）、通道注意力（Sigmoid），与卷积核/滤波器逐元素相乘得到动态核与动态滤波器；另一支输入经 GCP→$9\times9$ 卷积→Sigmoid 得到 $m$ 个尺度组的空间尺度注意力，与尺度组核 $K_1\to K_m$ 组合成位置相关的自适应权重与自适应感受野，再与输入做卷积得到输出。图例标注了 DFC、IAFD、WT、IWT、FC、GAP、GCP、逐元素乘、拼接、卷积、$2\times2$ 最大池化。(c) IAFD 细节：低层输入 $X_l$（$C_n\times2H\times2W$）经 WT 分解为 LL/HL/LH/HH，高频三支拼接→GCP→$7\times7$ 卷积→Sigmoid 生成低层语义注意力，与高层分支 $1\times1$ 卷积结果相乘得 $Y_h$；高层输入 $X_h$（$C_{n+1}\times H\times W$）经 $1\times1$ 卷积→GCP→$7\times7$ 卷积→Sigmoid 生成高层语义注意力，与 LL 相乘得 $Y_l$；两者拼接→$1\times1$ 卷积得 $LL'$，再与原始高频分量的 IWT 重建输出（$C_n\times2H\times2W$）。

### 核心模块

#### 模块 1: 动态聚焦卷积 DFC（Dynamic Focusing Convolution）

**设计动机**: 模拟人类视觉中「感知模式」与「尺度调节」两种能力（§2.1）。整个 DFC 由两部分组成：

- **特征聚焦（feature focusing）**：沿用经典 [[动态卷积]]（CondConv 类）的动态权重生成思路，并进一步在**输入通道维、滤波器维与核组维**三个方向动态部署注意力，生成按输入变化的卷积核权重；
- **尺度聚焦（scale focusing）**：受人类认知中「感受野尺度调节」启发，先通过空间预感知提取尺度相关信息，再按目标尺度分布为每个空间位置选择合适的尺度组合，生成位置相关的权重与动态感受野。

**特征聚焦的具体实现**（§2.1，Eq. (1)–(4)、Eq. (6)、Fig. 2(b)）：输入特征 $X$ 先经 [[全局平均池化|GAP]] 聚合为空间全局描述子，再经全连接层与 ReLU 得到共享通道嵌入 $F_{ce}$，随后送入三条注意力分支，分别用 Sigmoid/Softmax 生成**通道注意力 CA**（输入通道维）、**滤波器注意力 FA**（输出通道维）与**核组注意力 KA**（核组维）的权重，并按核组对各基卷积核做加权求和，得到按输入动态组合的卷积核 $W^k$。

##### 公式 1: [[动态卷积|通道嵌入 F_ce]]

$$
F_{ce} = \delta\left(\operatorname{FC}\left(\operatorname{GAP}\left(X\right)\right)\right)
$$

**含义**: 将输入特征经全局平均池化压缩为通道描述子，再经全连接层和 ReLU 映射为共享的通道嵌入向量，供三条动态注意力分支使用。

**符号说明**:
- $X$: 输入特征张量（$C_{in}\times H\times W$）
- $\operatorname{GAP}$: 全局平均池化（Global Average Pooling）
- $\operatorname{FC}$: 全连接层
- $\delta$: ReLU 激活函数
- $F_{ce}$: 共享通道嵌入

##### 公式 2–4: [[注意力机制|三支动态注意力 CA / FA / KA]]

$$
CA = \sigma\left(\operatorname{FC}_{ca}\left(F_{ce}\right)\right)
$$

$$
FA = \sigma\left(\operatorname{FC}_{fa}\left(F_{ce}\right)\right)
$$

$$
KA = \operatorname{Softmax}\left(\operatorname{FC}_{ka}\left(F_{ce}\right)\right)
$$

**含义**: 由共享嵌入 $F_{ce}$ 经三个独立全连接分支生成三类动态注意力：通道注意力 $CA$、滤波器注意力 $FA$ 用 Sigmoid 归一化，核组注意力 $KA$ 用 Softmax 在核组维归一化（Fig. 2(b) 中三者形状分别为 $C_{in}\times1\times1\times1$、$C_{out}\times1\times1\times1$、$n\times1\times1\times1$）。

**符号说明**:
- $\sigma$: Sigmoid 激活函数
- $\operatorname{FC}_{ca},\operatorname{FC}_{fa},\operatorname{FC}_{ka}$: 三条分支各自的全连接层
- $CA, FA, KA$: 分别作用于输入通道、滤波器（输出通道）与核组的动态注意力权重

##### 公式 5: [[扩张卷积|尺度注意力 SA]]

$$
SA = \sigma\left(\operatorname{Conv}_{9\times9}\left(\operatorname{GCP}\left(X\right)\right)\right)
$$

**含义**: 尺度聚焦分支用全局通道池化保留空间结构并压缩通道，再用 $9\times9$ 卷积捕捉目标尺度的空间分布，经 Sigmoid 得到每个空间位置在 $m$ 个尺度组上的动态尺度注意力（Fig. 2(b) 输出形状 $m\times H\times W$）。

**符号说明**:
- $\operatorname{GCP}$: 全局通道池化（§2.1 定义为全局通道最大池化与平均池化的组合，输出 $2\times H\times W$；§2.2 中又写为 global channel pooling，见锐评）
- $\operatorname{Conv}_{9\times9}$: 核大小 $9\times9$ 的卷积
- $SA$: 尺度注意力，$SA_{ij}^k$ 表示位置 $(i,j)$ 处第 $k$ 个尺度组的权重

##### 公式 6: [[动态卷积|动态核组合 W^k]]

$$
W^{k} = \sum_{g=1}^{n_k} KA_{g}^{k} \odot FA_{g}^{k} \odot CA_{g}^{k} \odot W_{g}^{k}
$$

**含义**: 第 $k$ 个核组中，将 $n_k$ 个基卷积核按核组注意力、滤波器注意力、通道注意力逐元素加权求和，得到该组按输入动态组合的卷积核。

**符号说明**:
- $n_k$: 核组内的基核数量（论文配置 $n_k=2$）
- $W_g^k$: 第 $k$ 核组中第 $g$ 个基卷积核
- $KA_g^k, FA_g^k, CA_g^k$: 对应第 $k$ 核组、第 $g$ 基核的三支注意力权重
- $\odot$: 逐元素相乘（按广播扩展）

##### 公式 7: [[动态卷积|空间自适应权重合成 W_ij]]

$$
W_{ij} = \bigcup_{k=1}^{m}\left(SA_{ij}^{k}\cdot W^{k}\right)
$$

**含义**: 在每个空间位置 $(i,j)$，用尺度注意力 $SA_{ij}^k$ 将 $m$ 个尺度组（各含一个动态核 $W^k$）加权并「并集」组合，得到该位置的自适应卷积权重（原文用 $\cup$ 表示尺度组间的组合，具体实现方式未给出，见锐评）。

**符号说明**:
- $m$: 尺度组数量（论文配置 $m=3$）
- $SA_{ij}^k$: 位置 $(i,j)$ 对第 $k$ 尺度组的尺度注意力
- $W_{ij}$: 位置 $(i,j)$ 的合成权重

##### 公式 8: [[扩张卷积|位置自适应采样网格 R_ij]]

$$
\mathcal{R}_{ij}(x) = \bigcup_{k=1}^{m}\mathcal{N}\left(x, p_{ij}, d_k\right)
$$

**含义**: 以位置 $p_{ij}$ 为中心、以膨胀率 $d_k$ 构造第 $k$ 个尺度组的局部采样网格，再对 $m$ 个尺度组取并集，得到位置 $(i,j)$ 的动态感受野采样区域。

**符号说明**:
- $\mathcal{R}_{ij}(x)$: 位置 $(i,j)$ 的动态感受野（采样点集合）
- $\mathcal{N}(x, p_{ij}, d_k)$: 以 $p_{ij}$ 为中心、膨胀率为 $d_k$ 的局部采样网格（类似空洞卷积的采样位置）
- $p_{ij}$: 空间位置坐标（原文直接使用，未单独定义）
- $d_k$: 第 $k$ 个尺度组的膨胀率（取值未在正文/图中给出，见锐评）

##### 公式 9: [[可变形卷积|动态感受野聚合输出 y_ij]]

$$
y_{ij} = \mathcal{A}\left(W_{ij},\, \mathcal{R}_{ij}(x)\right)
$$

**含义**: 用位置相关的权重 $W_{ij}$ 在动态感受野 $\mathcal{R}_{ij}(x)$ 上做聚合运算，得到输出特征在 $(i,j)$ 处的响应。

**符号说明**:
- $\mathcal{A}$: 聚合算子（原文未具体定义，应为在采样网格上以 $W_{ij}$ 为权的卷积/加权求和）
- $y_{ij}$: 输出特征在坐标 $(i,j)$ 处的值

---

#### 模块 2: 交互注意力融合解码 IAFD（Interactive Attention Fusion Decoding）

**设计动机**: 解码融合时不是简单拼接/相加编码器与解码器特征，而是先对**低层特征**做频带分解（低频结构与高频细节），再在低层分量与高层语义之间建立**双向交互注意力**：用低层高频细节门控高层特征（$Y_h$），用高层语义注意力门控低层低频分量（$Y_l$），最后融合并重建，以「优势信息融合」的方式提高跨层级信息传递效率（§2.2、Fig. 2(c)）。

**具体实现**（§2.2，Eq. (10)–(16)）：

- 低层分支输入 $X_l$ 经 [[小波变换|Haar 小波变换]]分解为 1 个低频分量 $LL$ 与 3 个高频分量 $LH$、$HL$、$HH$；
- 三个高频分量沿通道维拼接后，经全局通道池化 + $7\times7$ 卷积 + Sigmoid 生成**低层语义注意力** $Att_l$；
- 高层分支输入 $X_h$ 先经 $1\times1$ 卷积压缩通道；一路经全局通道池化 + $7\times7$ 卷积 + Sigmoid 生成**高层语义注意力** $Att_h$，另一路与 $Att_l$ 逐元素相乘得到高层输出 $Y_h$；
- $Att_h$ 与 $LL$ 逐元素相乘得到低层输出 $Y_l$；
- 将 $Y_h$ 与 $Y_l$ 沿通道维拼接并经 $1\times1$ 卷积融合为 $LL'$，最后与原始高频分量 $LH, HL, HH$ 做逆小波变换重建输出 $Y$。

##### 公式 10: [[小波变换|Haar 小波分解]]

$$
\left(LL, LH, HL, HH\right) = \operatorname{WT}\left(X_l\right)
$$

**含义**: 对低层特征（$C_n\times2H\times2W$，通道数为 $C_n$）做 Haar 小波变换，分解为分辨率减半的低频近似子带与三个高频细节子带。

**符号说明**:
- $X_l$: 低层输入特征张量
- $\operatorname{WT}$: Haar 小波变换
- $LL$: 低频分量
- $LH, HL, HH$: 水平、垂直、对角高频分量

##### 公式 11: [[小波变换|低层语义注意力 Att_l]]

$$
Att_l = \sigma\left(\operatorname{Conv}_{7\times7}\left(\operatorname{GCP}\left(\operatorname{Concat}\left(HL, LH, HH\right)\right)\right)\right)
$$

**含义**: 将三个高频分量沿通道维拼接，经全局通道池化压缩为空间注意力图，再用 $7\times7$ 卷积整合局部上下文并 Sigmoid 归一化，得到由高频细节驱动的低层语义注意力。

**符号说明**:
- $\operatorname{Concat}$: 沿通道维拼接
- $\operatorname{GCP}$: 全局通道池化（§2.2 中表述为 global channel pooling，输出 $H\times W$ 单通道空间图）
- $\operatorname{Conv}_{7\times7}$: 核大小 $7\times7$ 的卷积
- $\sigma$: Sigmoid 激活
- $Att_l$: 低层语义注意力（$H\times W$）

##### 公式 12: [[注意力机制|高层语义注意力 Att_h]]

$$
Att_h = \sigma\left(\operatorname{Conv}_{7\times7}\left(\operatorname{GCP}\left(\operatorname{Conv}_{1\times1}\left(X_h\right)\right)\right)\right)
$$

**含义**: 高层输入先经 $1\times1$ 卷积压缩通道，再经全局通道池化与 $7\times7$ 卷积生成高层语义注意力，用于反向门控低层低频分量。

**符号说明**:
- $X_h$: 高层输入特征张量（$C_{n+1}\times H\times W$）
- $\operatorname{Conv}_{1\times1}$: $1\times1$ 卷积通道压缩
- $Att_h$: 高层语义注意力（$H\times W$）

##### 公式 13: [[交叉注意力|高层输出门控 Y_h]]

$$
Y_h = \operatorname{Conv}_{1\times1}\left(X_h\right) \odot Att_l
$$

**含义**: 高层特征经 $1\times1$ 通道压缩后，用低层高频细节生成的注意力 $Att_l$ 逐元素加权，得到高层分支输出（低频/细节引导的高层特征选择）。

**符号说明**:
- $Y_h$: 高层分支输出
- $\odot$: 逐元素相乘（空间广播）

##### 公式 14: [[交叉注意力|低层输出门控 Y_l]]

$$
Y_l = Att_h \odot LL
$$

**含义**: 用高层语义注意力 $Att_h$ 对低层低频分量 $LL$ 做逐元素加权，得到低层分支输出（语义引导的低层结构选择）。

**符号说明**:
- $Y_l$: 低层分支输出
- $LL$: 低层低频分量

##### 公式 15: [[交叉注意力|低频分量融合 LL']]

$$
LL' = \operatorname{Conv}_{1\times1}\left(\operatorname{Concat}\left(Y_h, Y_l\right)\right)
$$

**含义**: 将交互后的高低层输出沿通道维拼接，经 $1\times1$ 卷积融合并恢复通道数，得到融合后的低频分量。

**符号说明**:
- $LL'$: 融合后的低频分量（$C_n\times H\times W$）
- $\operatorname{Concat}$: 通道维拼接

##### 公式 16: [[小波变换|逆小波重建输出 Y]]

$$
Y = \operatorname{IWT}\left(LL', LH, HL, HH\right)
$$

**含义**: 用融合后的低频分量 $LL'$ 与原始高频分量做逆小波变换，重建与低层输入同分辨率（$C_n\times2H\times2W$）的输出特征。

**符号说明**:
- $\operatorname{IWT}$: 逆小波变换
- $Y$: IAFD 模块最终输出

---

## 实验

### 数据集

论文使用 **4 种成像模态、10 个数据集**，同时评测**同域（seen）分割**与**跨中心（unseen）零样本泛化**（§3.1）：

- **已见场景（seen）**：每个源域数据集按 70% 训练 / 30% 测试随机划分；
- **未见场景（unseen）**：仅用相应源域训练数据训练，测试时不做任何适配，直接在未见跨中心数据集上零样本评估。

#### Table 1: 数据集与评测协议

| 模态 | 源域训练集（70% 训练 / 30% seen 测试） | 未见目标域（unseen，零样本测试） |
|------|------------------------------------------|----------------------------------|
| 皮肤镜 Dermoscopy | ISIC2018 [5]（2,594 例，多中心） | PH2 [12]（200 例，Pedro Hispano 医院） |
| 放射 Radiology | COVID19-1 [10]（1,277 例） | COVID19-2 [16]（2,535 例，Qaem 医院） |
| 超声 Ultrasound | BUSI [14]（645 例，Baheya 医院） | STU [23]（42 例，汕头大学） |
| 结肠镜 Colonoscopy | CVC-ClinicDB [2]（612 例）+ Kvasir [9]（1,000 例） | CVC-ColonDB [18]（380 例）、ETIS [17]（196 例） |

**说明**: 论文称结肠镜未见集用于评估「分辨率引起的偏移（resolution-induced shifts）」，但未给出任何分辨率统计或分析（见锐评）。四种模态中只有结肠镜用两个源域数据集联合训练，其余每模态仅一个源域数据集（作者反馈中确认）。表格中的病例数/图像数按原文引用（原文以 "cases" 计）。

### 实现细节

- **框架**: PyTorch，单张 NVIDIA "RTX 3000 Ti" GPU（原文写法如此，型号存疑，见锐评）
- **优化器**: Adam，初始学习率 $10^{-4}$，权重衰减 $10^{-5}$
- **学习率调度**: 每 80 个 epoch 乘以 0.8，共训练 300 epoch
- **核心超参**: 尺度组数 $m=3$，核组内基核数 $n_k=2$（由数学形式直接配置）
- **输入/批大小**: 皮肤镜、放射、结肠镜缩放至 $256\times256$，批大小 16；超声 $512\times512$，批大小 6
- **损失函数**: 标准 [[Dice损失]]（无额外正则/辅助损失）
- **评价指标**: [[Dice系数|DSC（Dice Similarity Coefficient）]] 与 [[交并比|IoU（Intersection over Union）]]
- **实现补充**: 每模态分别训练一个模型（结肠镜合并两个源域训练）；模型选择/验证集、数据增强、随机种子、参数量与 FLOPs 均未报告

### 主要结果

作者对比了 9 个分割方法（UNet、R2UNet、CENet、CANet、TransUNet、DCSAUNet、M2SNet、MADGNet、DYGLNet），在 Table 1（seen）与 Table 2（unseen）中**SCFNet 全部 10 个指标均为最优**（加粗；<u>下划线</u>为次优）。作者强调：部分方法在已见场景与 SCFNet 接近，但域偏移后差距扩大——例如 MADGNet 在已见放射数据上接近 SCFNet，而在未见 COVID19-2 上 DSC 与 IoU 差距分别扩大到 10.86 与 11.52 个百分点（§3.3）。但需要注意：已见场景领先幅度很小（DSC +0.04～+1.71 pp），主要卖点在未见跨中心场景；且所有结果均为单次运行点值，无方差/显著性检验，无专门 DG 方法基线（见锐评）。

#### Table 2: 已见临床场景（seen）下的定量对比

原文 **Table 1**（§3.3）。指标单位为 %，每格依次为 DSC / IoU。

| Method | ISIC2018 DSC | ISIC2018 IoU | COVID19-1 DSC | COVID19-1 IoU | BUSI DSC | BUSI IoU | CVC-ClinicDB DSC | CVC-ClinicDB IoU | Kvasir DSC | Kvasir IoU |
|--------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| UNet [15] | 90.92 | 83.93 | 79.87 | 71.46 | 78.59 | 68.73 | 89.56 | 82.27 | 87.68 | 79.50 |
| R2UNet [1] | 89.09 | 81.14 | 64.34 | 57.69 | 74.60 | 64.88 | 75.29 | 65.37 | 76.97 | 66.07 |
| CENet [7] | 92.26 | 86.06 | 77.43 | 69.35 | 82.10 | 72.97 | 89.02 | 81.77 | 85.53 | 76.45 |
| CANet [6] | 91.68 | 85.12 | 80.04 | 71.40 | 83.35 | 74.51 | 87.63 | 79.81 | 82.14 | 71.66 |
| TransUNet [3] | 92.17 | 86.05 | 82.57 | 74.83 | 81.77 | 73.00 | 91.90 | 85.93 | <u>89.05</u> | <u>81.23</u> |
| DCSAUNet [19] | 91.41 | 84.70 | 83.42 | 76.29 | 82.04 | 73.69 | 89.67 | 82.77 | 85.04 | 75.56 |
| M2SNet [21] | 92.38 | 86.28 | 82.73 | 75.73 | 81.76 | 72.94 | 93.95 | 89.15 | 88.44 | 80.25 |
| MADGNet [13] | 91.60 | 85.12 | <u>83.72</u> | <u>76.70</u> | 82.55 | 73.61 | <u>94.75</u> | <u>90.45</u> | 88.17 | 79.88 |
| DYGLNet [22] | <u>92.54</u> | <u>86.57</u> | 78.10 | 71.60 | <u>82.67</u> | <u>75.10</u> | 90.06 | 83.29 | 87.88 | 79.76 |
| **SCFNet (Ours)** | **93.10** | **87.52** | **84.14** | **76.85** | **84.38** | **75.75** | **94.79** | **90.50** | **89.52** | **81.88** |

**说明**: 已见场景（同源域 30% 随机测试）下 SCFNet 在 5 个数据集 × 2 指标均为第一，但相对次优的 DSC 领先仅为：ISIC2018 +0.56（vs DYGLNet 92.54）、COVID19-1 +0.42（vs MADGNet 83.72）、BUSI +1.71（vs DYGLNet 82.67）、CVC-ClinicDB +0.04（vs MADGNet 94.75）、Kvasir +0.47（vs TransUNet 89.05）；IoU 领先 +0.15～+0.95 pp。域内增益有限，属边际提升。

#### Table 3: 未见临床场景（unseen）下的跨中心定量对比

原文 **Table 2**（§3.3）。指标单位为 %，每格依次为 DSC / IoU。

| Method | PH2 DSC | PH2 IoU | COVID19-2 DSC | COVID19-2 IoU | STU DSC | STU IoU | CVC-ColonDB DSC | CVC-ColonDB IoU | ETIS DSC | ETIS IoU |
|--------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| UNet [15] | 91.27 | 84.26 | 77.65 | 69.87 | 69.01 | 58.18 | 76.11 | 66.80 | 70.02 | 61.09 |
| R2UNet [1] | 91.61 | 84.77 | 65.96 | 59.31 | 75.84 | 64.44 | 60.46 | 53.73 | 65.67 | 58.23 |
| CENet [7] | 91.92 | 85.30 | 75.71 | 67.90 | 88.49 | 80.75 | 79.52 | 70.78 | 74.31 | 66.57 |
| CANet [6] | 92.44 | 86.16 | 80.04 | 72.42 | 86.32 | 77.48 | 65.72 | 55.71 | 63.72 | 54.78 |
| TransUNet [3] | 92.67 | 86.55 | <u>81.10</u> | <u>73.27</u> | <u>88.70</u> | <u>80.91</u> | 76.95 | 68.08 | 77.01 | 68.15 |
| DCSAUNet [19] | 91.11 | 84.00 | 78.86 | 71.39 | 87.45 | 79.12 | 71.15 | 61.80 | 69.73 | 62.18 |
| M2SNet [21] | 92.47 | 86.25 | 78.86 | 71.39 | 83.33 | 73.57 | 76.19 | 66.88 | 71.72 | 63.72 |
| MADGNet [13] | 92.05 | 85.48 | 74.26 | 66.11 | 86.06 | 77.02 | <u>82.15</u> | <u>73.50</u> | <u>78.21</u> | <u>69.81</u> |
| DYGLNet [22] | <u>93.23</u> | <u>87.54</u> | 74.85 | 68.38 | 88.16 | 80.21 | 78.27 | 68.92 | 70.09 | 61.52 |
| **SCFNet (ours)** | **93.31** | **87.64** | **85.12** | **77.63** | **91.24** | **84.67** | **83.09** | **74.58** | **79.98** | **71.86** |

**说明**: 未见跨中心场景下 SCFNet 在 5 个目标数据集 × 2 指标全部第一。相对次优的领先为：PH2 +0.08 DSC / +0.10 IoU（vs DYGLNet 93.23 / 87.54，几乎持平）；COVID19-2 +4.02 DSC / +4.36 IoU（vs TransUNet 81.10 / 73.27）；STU +2.54 / +3.76（vs TransUNet 88.70 / 80.91）；CVC-ColonDB +0.94 / +1.08（vs MADGNet 82.15 / 73.50）；ETIS +1.77 / +2.05（vs MADGNet 78.21 / 69.81）。相对 UNet，未见场景增益可达 +2.04～+22.23 DSC pp（STU 69.01→91.24 最大）。注意：SCFNet 自己在 PH2（93.10→93.31）、COVID19-2（84.14→85.12）、STU（84.38→91.24）上的未见分数反而高于已见分数，而在结肠镜两个未见集上明显下降（94.79→83.09 / 79.98），说明「未见域难度」在各数据集间并不可比（见锐评）。

#### 与 SOTA 对比的定性结果（Figure 3）

![[SCFNet_fig3_qualitative.png]]

**说明**: 原文 Fig. 3：多模态、已见/未见场景下 SCFNet 与 9 个方法的定性对比（列依次为 Input Image、UNet、R2UNet、CENet、CANet、TransUNet、DCSAUNet、M2SNet、MADGNet、DYGLNet、SCFNet；行按模态分为 Ultrasound、Radiology、Dermoscopy、Colonoscopy 的 Seen/Unseen 病例）。红色为假阳性（FP），绿色为假阴性（FN）。作者据此声称：多数现有方法因感知机制静态，在成像特征变化时出现明显性能退化；SCFNet 通过输入自适应感知动态调节，在跨模态和跨域分割中更稳定，能产生更接近真值的结果（§3.3）。从图中可见 SCFNet 列在多个病例上红/绿色块更少，但这只是挑选的代表性样例，无定量统计支撑。

---

## 锐评

> **判决**：⚠️ 增量组合、关键证据缺席。最值得学的是两个具体设计点——DFC 把「尺度选择」做成位置相关的多膨胀率感受野（$\mathcal{R}_{ij}(x)$ 用 $SA_{ij}^k$ 与 $W^k$ 联合决定权重与采样范围），IAFD 用 Haar 小波把低层特征拆成低频/高频并以高频细节门控高层特征、以高层语义门控低频结构（Eq. (10)–(16)）。这两点是较好的工程组合，但 **DFC 本质上是 CondConv 动态核 + 通道/滤波器/核组三支注意力 + 多扩张率尺度注意力的叠加，IAFD 是固定小波分解 + 跨层门控注意力的组合**，方法层面不是新原理。最强证据是 Table 2 的零样本跨中心结果（10/10 最优，放射 +4.02/+4.36、超声 +2.54/+3.76 DSC/IoU 领先次优 TransUNet），支持「在源域单中心/双中心训练下，该架构跨中心更稳」；但**全文没有任何模块消融、没有参数量/FLOPs/推理耗时、单次运行无方差、基线全是通用分割架构而非专门 DG 方法、「modality-agnostic」实为按模态分别训练的统一架构（无跨模态零样本）**，且公式中尺度组合与聚合算子定义不全、无代码。因此：值得借鉴其思路做改进，但**在补上组件消融、效率对比与 DG 专用基线前，不能当作可复现的 SOTA 基线**。

### 真正的新意

- **DFC（特征聚焦部分）是对 CondConv [20] 的扩展而非新机制**：CondConv 用「全局池化 → 全连接 → 专家权重」按样本组合卷积核；DFC 在此基础上把注意力拆成输入通道（CA）、滤波器/输出通道（FA）、核组（KA）三支（Eq. (1)–(4)、Eq. (6)、Fig. 2(b)），并加入一条**尺度聚焦**分支：对输入做 GCP（max + avg 通道池化，$2\times H\times W$）→ $9\times9$ 卷积 → Sigmoid，得到位置相关的多尺度组注意力 $SA$（Eq. (5)），再用 $SA_{ij}^k$ 把 $m=3$ 个尺度组的核 $W^k$ 与膨胀率 $d_k$ 的采样网格 $\mathcal{N}(x,p_{ij},d_k)$ 组合为位置相关的权重 $W_{ij}$ 与感受野 $\mathcal{R}_{ij}(x)$（Eq. (7)–(9)）。相对 CondConv 的「整图级（image-level）动态」，DFC 做到了**区域级（region-level）动态**与**权重 + 采样范围同时自适应**——这是作者反馈中强调的三点区别（空间分布感知、动态作用范围、动态粒度），也是 DFC 最有价值的增量；但「多分支动态注意力 + 多膨胀率感受野组合」在 [[可变形卷积]]、动态/条件卷积与多尺度卷积文献中均有相近思想，属于组合式创新。
- **IAFD 是小波频带分解与跨层门控注意力的组合**：用固定的 Haar 小波把低层特征分为 LL 与 LH/HL/HH（Eq. (10)），高频三支经 GCP → $7\times7$ 卷积 → Sigmoid 得 $Att_l$ 去门控高层分支（Eq. (11)、(13)），高层经 $1\times1$ 压缩 → GCP → $7\times7$ 卷积 → Sigmoid 得 $Att_h$ 去门控 LL（Eq. (12)、(14)），拼接融合后 IWT 重建（Eq. (15)–(16)）。双向门控本身合理，但小波为**固定无参变换**，论文未证明它优于普通下采样/卷积门控；且最接近的前作 MADGNet（CVPR 2024，多频率多尺度注意力、同样主打 modality-agnostic DG）在问题设定与高频注意力设计上高度相似，正文只在引言引用与表格对比，没有在方法层面明确切割（这也是 MICCAI 公开审稿中 Reviewer 3 强调的质疑）。
- **对照前作的新意边界**：正文自述 DFC 建立在经典动态卷积 [20] 之上，引用了 DADC（域与内容自适应卷积的多源 DG，[8]）却未在实验中比较；(b) 图的 GCP/Conv9×9/Softmax 结构、IAFD 的 WT/IWT 都属于常见组件组合。**判断范围**：仅基于正文与 MICCAI Open Access 公开审稿记录，未逐一核查 CondConv/MADGNet/DADC 原文（本次未读），因此「与这些前作的机制差异」中除正文自述外为我的推断。

### 最强证据

- **零样本跨中心结果（Table 2 / 原文 Table 2）是全文最硬、也最符合其主张的证据**：在同一训练协议下，SCFNet 在 5 个未见中心数据集 × 2 指标上全部第一；相对次优基线，COVID19-2 +4.02 DSC / +4.36 IoU（vs TransUNet）、STU +2.54 / +3.76（vs TransUNet）是幅度最大的两处，CVC-ColonDB +0.94 / +1.08、ETIS +1.77 / +2.05（vs MADGNet），PH2 仅 +0.08 / +0.10（基本持平）。这支持「该架构跨中心泛化优于所比较的通用分割网络」这一较窄的主张。
- **作者强调的「域偏移下差距扩大」论证**（§3.3）：MADGNet 在已见放射 COVID19-1 上仅落后 0.42/0.15 pp，而在未见 COVID19-2 上落后 10.86/11.52 pp；同样，TransUNet 在已见与未见场景均稳定靠前，SCFNet 在超声/放射未见集上优势更大。方向上与「输入自适应感知更抗域偏移」一致，但**只是相关性**：没有核权重/尺度注意力/感受野跨域变化的可视化或统计，无法证明收益来自「动态聚焦」机制而非容量更大、正则效果或骨干差异。
- **已见场景（Table 1）支持「不牺牲同域性能」**：10 个指标最优，但相对次优仅 +0.04～+1.71 DSC pp，其中 CVC-ClinicDB +0.04 DSC 与 MADGNet 基本无差异，属边际提升；已见场景的意义主要是排除「靠牺牲同域精度换泛化」。
- **定性图（Fig. 3）**：展示了 4 模态 × 已见/未见共 8 行样例，SCFNet 列 FP/FN 色块总体更少，但为挑选样例，不能替代量化。

### 关键缺口与适用边界

1. **无组件消融、无效率分析，且补充材料未提交**：主文只有两张主结果表与 Fig. 3，没有「UNet → +DFC → +IAFD → full」「w/o 尺度聚焦」「w/o 小波」「不同 m、n_k、d_k」等任何消融，也没有参数量/FLOPs/显存/推理延迟。这不是我未读到——MICCAI Open Access 页面明确标注 **Supplementary Material: Not Submitted**，且公开审稿记录中 Reviewer 1–4 全部索要消融与效率分析，Meta-review #2、#3 以「缺少不可缺少的组件级消融、缺少效率分析、方法新颖性有限、训练细节含糊」为由建议 **Reject**（Meta-review #1 建议 Accept）。作者反馈（Author Feedback）称「准备期间做过 DFC/IAFD/架构/参数-计算-性能平衡的消融与效率分析，希望会议期间分享」，但正文与补充均未提供，无法核实。因此本文只能支持「整体架构优于所比较基线」，**不能归因到 DFC 或 IAFD 任一模块**。
2. **「modality-agnostic / 域泛化」的适用边界被标题夸大**：作者反馈确认 SCFNet 是**按模态分别训练**的（结肠镜合并两个源域，其余模态各一个源域），再在同模态的已见/未见集上测试；未做跨模态零样本（如训练皮肤镜→测试超声），也未做多源域留一域（leave-one-domain-out）。也就是说「modality-agnostic」只是「统一架构、不需要模态专用先验与设计」，而非常规意义的跨模态泛化；「unseen」实际是**同模态跨中心**（结肠镜为跨数据集/分辨率差异）。此外未见集难度本身不可比：SCFNet 在 COVID19-2、STU 的分数**高于**已见测试（84.14→85.12、84.38→91.24），在结肠镜未见集却大幅下降（94.79→83.09、89.52→79.98），所以「SCFNet 保持稳定性能」「现有方法明显退化」等说法是跨不同目标集比较，不能直接用于论证域偏移幅度；对结肠镜两个未见集「resolution-induced shifts」的定性也没有任何分辨率统计支撑（它们同时是不同中心/设备的数据）。
3. **基线选择与公平性**：9 个基线中 UNet、R2UNet、CENet、CANet、TransUNet、DCSAUNet、M2SNet、DYGLNet 都是通用分割架构，只有 MADGNet 是 modality-agnostic DG 工作；正文引言引用的 DADC [8]（自适应卷积 DG）等专门 DG 方法没有进对比表，也没有任何 DG 训练策略（数据增强/风格随机化/元学习/测试时自适应）基线。论文未说明基线是否在完全相同协议下由作者重训（300 epoch、同一 70/30 划分、同一损失、同一输入分辨率）、是否做同等调参；也未做参数量匹配或「把 DFC 插入 TransUNet 等强基线」的同骨干替换实验。公平性无法核实属于**证据不足**，不是已证明不公平。
4. **公式与实现细节不足以复现**：
   - Eq. (7)/(8) 用并集符号 $\cup$ 组合 $m$ 个尺度组、Eq. (9) 的聚合算子 $\mathcal{A}$ 未定义；$p_{ij}$ 未定义；膨胀率 $d_k$ 的取值、核大小 $k$、每尺度组如何分配输出通道均未给出（只给了 $m=3$、$n_k=2$，Fig. 2(b) 画出 $3\times3$ 采样网格但未标 $d_k$）；
   - **符号冲突**：Eq. (6) 中 $k$ 索引核组（$g=1..n_k$ 求和、$W^k$），Eq. (7)/(8) 又把 $k$ 索引尺度组（$k=1..m$）并复用 $W^k$；
   - 正文称 $CA, FA, KA$ 为 "dynamic attention scalars across input channels, filters, and kernel groups"，但 Fig. 2(b) 中它们是 $C_{in}\times1\times1\times1$、$C_{out}\times1\times1\times1$、$n\times1\times1\times1$ 的向量而非标量；
   - **GCP 定义前后不一致**：§2.1 Eq. (5) 与 Fig. 2(b) 中 GCP 是「全局通道最大 + 平均池化组合」（输出 $2\times H\times W$，再经 $9\times9$ 卷积），§2.2 Eq. (11)/(12) 中却写成 "global channel pooling"（输出单通道 $H\times W$ 注意力图）；
   - 架构细节只在 Fig. 2(a) 示意：4 个编码 DFC Block（通道 32/64/128/256）、3 个 IAFD、3 个解码 DFC Block；每 Block 内部结构（DFC 卷积层数、是否含 BN/残差、Haar 小波分解层数、IWT 所用高频子带是否与 LL' 同尺度）未交代；
   - 无数据增强、验证集/模型选择、随机种子、推理/后处理、基线重训协议；无代码（Code Repository: N/A）。
5. **统计与评测细节**：全部结果为单次运行点值，无 std/置信区间/显著性检验；已见场景领先 +0.04～+1.71 pp，无法判断是否超出运行波动；未见集样本量小（STU 42 例、ETIS 196 例、PH2 200 例），个别指标的微小差距（PH2 +0.08）不具统计意义；未报告每数据集来源划分清单。
6. **写作与笔误**：
   - 硬件写作 "NVIDIA RTX 3000 Ti"——不存在该型号（可能为 RTX 3090 Ti 之误）；
   - "DSC and IoU gaps widen to 10.86% and 11.52%" 应为 **百分点（pp）** 而非 %；
   - 称对比了 "nine state-of-the-art segmentation methods"，其中把 UNet 也算作 SOTA 之一；
   - §3.1 把 CVC-ColonDB/ETIS 的偏移归结为 "resolution-induced shifts"，无依据；
   - 结论称 IAFD "decomposes semantic information"，实际是对低层**特征**做 Haar 频带分解，"semantic" 用词不准确；
   - Eq. (15) 只写了 $LL' = \operatorname{Conv}_{1\times1}(\operatorname{Concat}(Y_h, Y_l))$，而 Fig. 2(c) 中 $Y_h$ 与 $Y_l$ 的空间尺寸/通道数如何对齐需靠图推断。
7. **缺少局限性与失败分析**：无 Limitations 节（只有「future work 将面向更复杂跨域临床场景」一句），无失败案例、无外部临床数据验证，也没有对 DFC 计算开销（$9\times9$ 卷积 + 多核组动态卷积在每个 DFC Block 中）的讨论。

### 潜在改进方向

1. **补组件消融与效率表**：UNet → +DFC（仅特征聚焦 / 仅尺度聚焦）→ +IAFD（小波 vs 普通下采样/卷积门控）→ full；对 $m$、$n_k$、$d_k$、核大小 $k$、小波基与层数做敏感性分析；报告参数量/FLOPs/显存/推理延迟，并与参数量匹配的基线对比（作者反馈称已有此类分析，应公开）。
2. **把「modality-agnostic」做实**：做跨模态零样本（如皮肤镜↔肠镜、CT↔超声）或多模态联合训练 + 留一模态测试；补充多源域留一中心（leave-one-center-out）实验与专门 DG 基线（DADC、MADGNet 同类方法、数据增强/风格随机化、测试时自适应），并说明基线重训协议、做同骨干替换（把 DFC 放入 TransUNet 等强基线）以排除容量混杂。
3. **报告均值 ± 方差与显著性检验**（≥3 个随机种子），并对小样本未见集（STU 42 例等）给出置信区间；说明验证集/模型选择流程，避免测试集参与超参选择（$m=3$、$n_k=2$ 是「preliminary analyses」定的，需交代是否用过未见集）。
4. **补全形式化定义**：明确 $\mathcal{A}$、$p_{ij}$、$d_k$、$\cup$ 的具体运算（拼接/加权求和/通道分配）、$W_{ij}$ 与输出通道的对应关系，消除 Eq. (6) 与 (7)/(8) 的 $k$ 符号冲突，统一 GCP 定义（max+avg 与单池化），并给出每个 DFC/IAFD Block 的内部结构、参数量与小波层数。
5. **提供机制证据**：可视化 $SA_{ij}^k$、$\mathcal{R}_{ij}(x)$ 与动态核在不同模态/域上的变化，检验「预感知目标类型与尺度分布」是否真的发生；比较不同尺度目标（小病灶/大病灶）上的分尺度性能，把「动态聚焦带来泛化」从叙事变成可检验假设。
6. **修正主张边界**：若要保留 colonoscopy "resolution-induced shift" 的说法，需给出各数据集分辨率统计与按分辨率分层的性能；讨论结肠镜未见集大幅下降（−11.7/−14.8 DSC）的原因与失败模式；补充 Limitations。

### 可复现性评估

- [ ] 代码开源：未开源（MICCAI Open Access 页面 Code Repository: N/A，截至 2026-12-31 未检索到公开仓库；作者反馈仅称「希望会议期间分享分析」，无代码链接）
- [ ] 预训练模型：未提及权重释放
- [ ] 训练细节完整：仅部分——PyTorch、Adam、lr $10^{-4}$、weight decay $10^{-5}$、300 epochs、每 80 epoch ×0.8、$m=3$、$n_k=2$、输入 $256^2$ / $512^2$、batch 16 / 6、标准 Dice 损失、DSC/IoU；缺 $d_k$、核大小 $k$、聚合算子 $\mathcal{A}$、每 Block 结构与通道（仅 Fig. 2）、数据增强、验证集与模型选择、随机种子、参数量/FLOPs/延迟、基线重训协议、数据划分清单
- [x] 数据集可获取：10 个数据集均为公开数据集（ISIC2018、PH2、COVID19-1/2、BUSI、STU、CVC-ClinicDB、Kvasir、CVC-ColonDB、ETIS），但具体划分文件未给出；补充材料未提交

---

## 关联笔记

### 基于
- [[U-Net]]: SCFNet 采用 4 级编码 + 3 级解码的 U 形编码器-解码器骨架（§2、Fig. 2(a)）。
- [[动态卷积]]: DFC 的特征聚焦部分沿用 CondConv [20] 的动态权重生成框架，再扩展通道/滤波器/核组三支注意力与尺度聚焦（§2.1，Eq. (1)–(6)）。
- [[小波变换]]: IAFD 用 Haar 小波把低层特征分解为 LL/LH/HL/HH，最后用 IWT 重建（§2.2，Eq. (10)–(16)）。
- [[扩张卷积]]: 尺度聚焦用不同膨胀率 $d_k$ 的局部采样网格构建位置自适应感受野（Eq. (8)）。

### 对比
- [[域泛化]]: 任务定位是 modality-agnostic 医学分割的跨中心泛化，与 MADGNet（CVPR 2024）、DADC（TMI 2023）最接近，但对比表只有通用分割架构、无专门 DG 方法。
- MADGNet [13]: 同为 modality-agnostic DG + 多频率多尺度注意力，是全文最直接竞品；SCFNet 在已见 COVID19-1 仅领先 0.42/0.15 pp，在未见 COVID19-2 领先 10.86/11.52 pp（Table 1、Table 2）。
- TransUNet [3]: SCFNet 在未见放射/超声上的次优基线，分别落后 4.02/4.36 与 2.54/3.76 DSC/IoU pp（Table 2）。

### 方法相关
- [[注意力机制]]: DFC 三支动态注意力（CA/FA/KA）与 IAFD 的语义注意力门控（Eq. (2)–(4)、(11)–(14)）。
- [[交叉注意力]]: IAFD 的高层特征-低层细节双向门控（$Y_h = \operatorname{Conv}_{1\times1}(X_h)\odot Att_l$，$Y_l = Att_h \odot LL$）。
- [[全局平均池化]]: DFC 的 GAP 通道描述子与 IAFD 的 GCP 空间注意力压缩。
- [[感受野]]: DFC 尺度聚焦的动态感受野 $\mathcal{R}_{ij}(x)$ 与位置自适应权重 $W_{ij}$。
- [[可变形卷积]]: 与 $\mathcal{R}_{ij}$ 的采样-聚合思路相近，但 SCFNet 只在预设膨胀率网格上做注意力组合，不学习连续偏移。
- [[多尺度特征融合]]: 解码端 IAFD 的跨层级融合与 DFC 的多尺度组组合。
- [[频率原理]]: 小波高频子带对应边界/细节，是 IAFD 用高频分量门控高层特征的理论直觉。
- [[Dice损失]]、[[Dice系数]]、[[交并比]]: 训练目标与评测指标。
- [[跳跃连接]]: 编码器多级特征向 IAFD 解码器传递。

### 数据相关
- 10 个公开医学分割数据集：ISIC2018、PH2（皮肤镜）；COVID19-1、COVID19-2（放射 CT）；BUSI、STU（超声）；CVC-ClinicDB、Kvasir、CVC-ColonDB、ETIS（结肠镜息肉）。均为公开基准，本文未发布新数据，也未给出具体划分名单。

---

*笔记创建时间: 2026-12-31 16:55*

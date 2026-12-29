---
title: "Multi-stream and multi-scale fusion rib fracture segmentation network based on UXNet"
method_name: "M2SUXNet"
authors: [Yusi Liu, Liyuan Zhang, Zhengang Jiang]
year: 2025
venue: Quantitative Imaging in Medicine and Surgery (QIMS)
tags: [rib-fracture-segmentation, 3d-medical-segmentation, multi-scale-feature-fusion, attention-mechanism, uxnet, ct-image-analysis, medical-image-segmentation]
zotero_collection: 图像分割
image_source: local
created: 2026-12-29
---

# 论文笔记：Multi-stream and multi-scale fusion rib fracture segmentation network based on UXNet

## 锐评

> **判决**：⚠️ 增量有限、需补证。在 3D UX-Net 上叠加双尺度输入 + NAM 式通道加权融合（M2SF）和解码端双分支通道混洗注意力（EA），模块设计与消融链在主文内自洽，但 75.34% Dice 来自把 RibFrac 500 例有标注数据自行重划为 395/50/55 的 55 例测试集，不能与官方 160 例测试集结果比较；标题和摘要主打的「细长形骨折分割提升」只有可视化示例、没有分形状量化指标；只报 Dice/IoU/Precision，不报召回、FROC 或 95HD，精度高而 Dice 中等，按公式反推召回约 63%（推断）。值得借鉴的是双尺度融合与解码注意力的结构位置；不值得当作 RibFrac SOTA 复现。

### 真正的新意

- **主干沿用 3D UX-Net**：保留 [[3D UX-Net|UXNet]] Block（[[大核卷积|7×7×7 深度卷积]] + 1×1×1 深度卷积缩放 DCS + [[层归一化]] + 残差，4 阶段 × 2 块，§Methods "UXNet Block"，Fig. 2，Eq. [1]–[4]），没有改主干原理；正文那句 "M2SUXNet uses the ConvNet module to tune the hierarchical transformer" 与全文卷积架构矛盾，疑为沿用 UXNet 原文表述的笔误。
- **M2SF（编码器）**：把 32³ 与 64³ 两个尺度的输入并行送入同一编码器，各经两级 Basic Block 后分别做 [[归一化注意力模块|NAM]] 式通道加权 $sigmoid(W_\gamma(BN(F)))$，再把 32³ 分支经[[转置卷积]]上采样后与 64³ 分支相加（§Methods "Multi-stream and multi-scale fusion module"，Fig. 4，Eq. [5]–[7]）。机制上是 NAM（Liu et al., 2021，[29]）与双尺度融合的工程组合，不是新原理。
- **EA（解码器）**：每条分支把输入 Split 成 $X_1,X_2$，各自 3×3×3 卷积→拼接→[[通道混洗|channel mixing]]→最大/平均池化→拼接→Sigmoid→与 $X_1$ 逐元素相乘→再与 $X_2$ 拼接；编码器特征 $F_e$ 与解码器特征 $F_d$ 各走一条相同分支后拼接（§Methods "EA module"，Fig. 6，Eq. [8]–[11]）。该单分支结构与 Shuffle Attention（SA-Net）类模块高度相似（据公式与 Fig. 6 比对推断，未逐项核对原论文）；论文的新意在于把它放进 U-Net 跳跃连接处做双分支特征再校准。
- **损失函数**：仅 [[Dice损失]] + BCE（[[交叉熵损失]]）按 $\lambda_1=0.5,\ \lambda_2=1$ 加权（Eq. [12]），属常见组合；「解决样本不平衡」的动机与 Table 3 对比属于工程验证而非方法创新。
- **性质判断**：数据、标注、训练目标均沿用公开基准与常规做法；新意为「架构与模块的领域组合」。作者在 Discussion 声称 "introduces multi-stream and multi-scale fusion into the rib fracture segmentation task for the first time"，因未检索同期其它肋骨骨折工作，此「首次」未核实，且多尺度特征融合在医学分割中并非新思想。

### 最强证据

- **同口径消融是全文最可信的证据**（全部在同一 55 例测试集上）：Table 4 中双尺度输入优于单尺度（U+32 69.58% → U+64 70.76% → U+32+64 71.52% Dice，+1.94 pp）；M2SF 比「反卷积直接融合」的 U+32+64 再高 +1.56 pp（73.08 vs 71.52），且优于同位置的 SE（71.94）、CBAM（69.12）、ECA（69.48）。Table 5 中在 U+M2SF 上再加 EA 得 75.34% / 60.44%，比 U+M2SF 高 +2.26 pp Dice，比次优的 +SE（73.84%）高 +1.50 pp，而 +CBAM（72.47）、+ECA（70.68）反而下降。这组结果支持「在作者自己的实现与测试划分上，M2SF 与 EA 各自贡献了正向增益，且优于同位置插入的三种经典注意力」——证据强度限于此。
- **与 7 个重新训练基线的对比**（Table 6）：M2SUXNet 75.34% Dice / 60.44% IoU / 93.79% Precision 全部最高；相对最强基线 [[Swin UNETR|SwinUnetr]]（74.18% / 58.96% / 92.60%）领先 +1.16 Dice pp、+1.48 IoU pp、+1.19 Precision pp；相对 3DUXNet（71.45%）领先 +3.89 pp，相对 [[3D U-Net|3DUNet]]（70.71%）领先 +4.63 pp，相对 FracNet（71.52%）领先 +3.82 pp。作者称所有基线使用相同超参与后处理，但主文未给各基线的实现来源与调参细节。
- **损失对比**（Table 3）：Dice+BCE（75.34% / 60.44%）优于单独 Dice（74.82% / 59.77%）和 Dice+Focal（73.85% / 58.54%），增益分别 +0.52 / +1.49 Dice pp，方向与常见经验一致但幅度有限。
- 定性结果（Fig. 9、10、11、12）展示了圆形与细长形骨折在轴位/冠状/矢状面及 3D 渲染上的对比，可作为直观示例，但不能当作分形状量化证据（见下）。

### 关键缺口与适用边界

1. **评测划分与官方不可比**：原文称使用 RibFrac（420 train / 80 val / 160 test），但因 "unannotated test set samples cannot be used to calculate prediction accuracy, 160 samples were removed"，把剩余 500 例重新划分为 395/50/55（Table 1）。这意味着：(a) 报告的 75.34% 是自定 55 例测试集结果，不能与官方 160 例测试集上 FracNet+（Dice 67.22 / IoU 50.02 / FROC 84.29）等官方口径数字同表排名，也不能与 [[SA-FracNet]] 自定 80/40 例结果直接比较；(b) 正文未说明划分方式（随机/分层/病例级）与随机种子；(c) Table 1 中测试集只有 55 例（占 500 例的 11%）却含 885 个骨折（占 4,423 个骨折的 20%），均值 16.1 个/例，约为训练集 7.84 个/例的 2.05 倍、验证集 8.84 个/例的 1.82 倍——若按病例随机划分出现这种不均衡的概率极低（推断），提示测试集可能被按骨折数挑选或划分并非随机，会系统性抬高汇总 Dice/IoU/Precision。这是「证据不足以支持 SOTA」而非「已证明无效」。
2. **「细长形骨折」主张只有定性图**：Abstract、贡献 (IV)、Discussion、Conclusion 均强调 "effectively improve the segmentation performance of elongated rib fractures"，但全文没有定义什么是 rounded / elongated（长宽比？体积？长度阈值？）、没有分形状样本数，也没有分形状 Dice/IoU 表；Fig. 9–12 仅各展示 1–2 个圆/细长病例。优势仅由作者挑选的可视化案例支撑，无法排除挑选偏差。
3. **指标选择不完整，召回率缺位**：只报告 Dice、IoU、Precision（Eq. [13]–[15]），未报告 Recall/Sensitivity、FROC、不同 FP 阈值敏感度、Avg FP/scan、95HD，而 RibFrac 挑战赛的标准评测以 FROC/敏感度与病灶级指标为主。若 Dice 与 Precision 来自同一体素混淆计数，由 $Dice=\frac{2PR}{P+R}$ 反推 $R=\frac{P\cdot Dice}{2P-Dice}\approx62.96\%$（推断，原文未报告；若按病灶级或其他口径计算则不严格成立）。高 Precision（93.79%）掩盖了相对低的召回，正文也没有讨论阈值、后处理或 PR 权衡。此外，Eq. [13]/[14] 把 3D 分割写成 "set of pixels"，Eq. [15] 又把 TP/FP 说成 "number of samples"，未说明指标是逐病例平均、按体素汇总还是按病灶计算，也未说明测试时是在整幅 CT 上滑窗推理还是仅在骨折周围 patch 上评估——后者会显著改变数值。
4. **实现细节不足以复现**：Table 2 仅给出 SGD、batch size 6、650 epoch、最大学习率 1e−1（首 epoch 从 1e−5 线性升到 0.1）、水平翻转、CUDA 11.7、Python 3.9、fastai；缺少 GPU 型号、训练/推理耗时、参数量与 FLOPs（Discussion 只定性承认 "many parameters and high video memory requirements"）、CT 预处理（HU 窗、重采样/归一化）、32³ 与 64³ patch 的采样与中心策略、正负样本比例、推理滑窗/后处理/阈值、损失中 $L_{BCE}$/$L_{Dice}$ 的具体定义与 ε、随机种子与重复次数。全部结果只报单次运行点值，无 std/置信区间/显著性检验，Table 6 中 +1.16 Dice pp 的领先是否超出运行波动尚未核实。正文未提供代码、权重或项目主页（未检索外部仓库）。
5. **方法与符号的一致性缺口**：
   - M2SF 小节称借鉴 NAM 的 "sparse weight penalty"，但总损失 Eq. [12] 只有 BCE + Dice，没有任何 BN 缩放因子的稀疏正则项；Eq. [5]/[6] 中的 $W_\gamma$ 被文字称为 "weight penalty"，Fig. 4 则画成 BN 后逐通道权重 $w_0,w_1,\ldots$ 与特征相乘，符号含义未严格对应。
   - 原文称 "the scaling factor is simply the variance of BN"，但 BN 的可学习缩放因子 $\gamma$ 不是方差，这一解释不准确。
   - EA 正文说对每个部分做 "3×3 convolution"，Fig. 6 为 3×3×3（3D 更合理）；Eq. [8]/[9] 的 $maxp()/avgp()$ 未给核大小/步长，文字称 "adaptive ... pooling"，Fig. 6 又把 $Y_1,Y_2$ 画成三维特征块（若为全局自适应池化则应为通道向量），无法判断是通道注意力还是局部空间注意力。
   - Fig. 6 显示两条分支输出最终 Concat 成 $F$，但 Eq. [11] 只写到 $F'_e=concat(Y,X_2)$，没有 $F=concat(F'_e,F'_d)$ 的公式，也未说明编码器/解码器特征 $F_e,F_d$ 空间分辨率不同如何对齐；Fig. 1 中 UP Block 自带 Deconv 2×2×2，同时又单独画了 Transpose Conv 箭头送入 EA，二者在解码流程中的分工正文未交代清楚。
6. **基线公平性与泛化**：基线均为作者重训，未说明是否做过与 M2SUXNet 对等的调参，也没有参数量/显存/推理时间对比；Transformer 类基线（SwinUNETR、nnFormer）通常使用不同输入尺寸与预训练设定，按 "same hyperparameter configuration" 直接套用未必是它们的最佳配置。作者在 Discussion 承认缺少「固定器械骨折」等复杂临床病例，公开数据之外的泛化未验证（仅声明，无实验）。
7. **写作与数值一致性小问题**：Abstract 与 Table 6 Precision 为 93.79%，Conclusion 写成 93.80%；Table 4 正文把 CBAM 简写成 "CA"；Methods 把 "axial, coronal, and coronal planes" 重复写错（应为 sagittal）；小节标题 "Feature integration truncation" 应为 "stage"；"deep convolution" 与 depthwise convolution 混用；"circular" 与 "rounded" 混用。

### 潜在改进方向

1. 在 RibFrac 官方 160 例测试集（或至少公开固定划分）上用官方指标（FROC、@0.5/1/2/4/8 FP 敏感度、Avg FP、Dice、IoU、95HD）复评，并报告多随机种子均值 ± 方差；明确病例级划分清单，检查训练/验证/测试骨折数分布。
2. 定义并量化 rounded vs elongated（长宽比/体积/长度阈值），给出各形状子集的 Dice、IoU、Recall 和病灶检出率，把「细长形提升」从可视化变成可检验假设。
3. 补报 Recall/Sensitivity、PR 曲线、阈值与后处理，说明 Dice/IoU/Precision 的统计口径（体素汇总 vs 病例平均 vs 病灶级）及测试推理方式（全 CT vs 病灶 patch）。
4. 补齐可复现信息：代码/权重、预处理、patch 采样、推理流程、参数量、FLOPs、显存、训练与推理时间、损失定义；做参数匹配的基线对比。
5. 修正 M2SF/EA 的符号与图示不一致（$W_\gamma$/γ、是否使用稀疏惩罚、EA 池化方式与双分支分辨率对齐、UP Block 与 Transpose Conv 的分工），并对 NAM 权重、单/双尺度、单/双分支分别做消融。
6. 在跨设备/跨人群或作者提到的固定器械病例上做外部验证，回应泛化性质疑。

### 可复现性评估

- [ ] 代码开源：正文未提供代码、权重或项目主页（未检索外部仓库）
- [ ] 预训练模型：未提及
- [ ] 训练细节完整：仅部分（SGD、batch 6、650 epoch、最大学习率 1e−1、水平翻转、fastai、CUDA 11.7、Python 3.9）；缺 GPU、预处理、patch 采样、推理与后处理、损失定义、随机种子、数据划分方式
- [x] 数据集可获取：RibFrac 公开，但本文 395/50/55 自定划分名单未给出

---

## 元信息

| 项目 | 内容 |
|------|------|
| 机构 | 长春理工大学计算机科学技术学院（School of Computer Science and Technology, Changchun University of Science and Technology） |
| 日期 | QIMS 2025;15(1):230-248（收稿 2024-07-03；录用 2024-10-28；在线 2024-12-30） |
| 项目主页 | 正文未提供 |
| 对比基线 | 3DUNet、AttUNet、FracNet、SwinUnetr、Unetr、3DUXNet、nnFormer；消融对比 CBAM、SE、ECA、单/双尺度与 Dice/Focal/BCE 损失 |
| 链接 | [DOI: 10.21037/qims-24-1356](https://doi.org/10.21037/qims-24-1356) ｜ 本地 PDF：`/Users/codecat/work/imedway/ribfrac/papers/qims-15-01-230.pdf` |
| 阅读范围 | 本地 PDF 全文 19 页：正文、Fig. 1–12、Table 1–6、Eq. [1]–[15]、References 1–37；无补充材料 |

---

## 一句话总结

> 基于 3D UX-Net，用双尺度并行+NAM 式通道加权融合（M2SF）与解码端双分支通道混洗注意力（EA），在 RibFrac 自行重划的 55 例测试集上报 Dice 75.34%、IoU 60.44%、Precision 93.79%。

---

## 核心贡献

1. **多流多尺度分割架构 M2SUXNet**：以 3D UX-Net 为主干，编码器引入 32³/64³ 双尺度并行流，解码器以 EA 模块融合编码器与解码器特征（§Methods，Fig. 1）。
2. **编码器多尺度注意力结构 M2SF**：借鉴 [[归一化注意力模块|NAM]] 用 BN 缩放因子度量通道重要性，对两个尺度的特征分别做通道加权，再经转置卷积上采样 32³ 分支并与 64³ 分支相加，实现全局与局部信息的融合（§Methods "Multi-stream and multi-scale fusion module"，Fig. 4，Eq. [5]–[7]）。
3. **解码器高效注意力模块 EA**：双分支（编码器特征 $F_e$、解码器特征 $F_d$），每分支做通道分组卷积、通道混洗与最大/平均池化注意力，再拼接两组增强特征（§Methods "EA module"，Fig. 6，Eq. [8]–[11]）。
4. **面向细长形肋骨骨折的分割性能主张**：作者称通过多尺度融合与双重注意力有效改善细长形骨折分割（§Results、§Discussion、§Conclusions）；该主张在文中仅由可视化结果支撑，见「锐评」。

---

## 问题背景

### 要解决的问题
肋骨骨折占胸部损伤的 40–80%，CT 是主要诊断手段，但阅片存在漏诊；肋骨大小不一、位置不固定、形状不规则，骨折（尤其是细长形/条状骨折）的分割仍然困难（§Introduction）。本文目标是提高 CT 中肋骨骨折、特别是细长形骨折的分割精度。

### 现有方法的局限
- 传统方法依赖手工特征与规则驱动，需要医生经验与人工干预，自动化与精度有限。
- 现有肋骨骨折研究多集中在**检测**，分割工作较少；FracNet [24] 把检测形式化为 3D 分割并用滑窗采样减少非肋骨区域计算，但仍以常规单尺度方式处理所有骨折。
- Jin et al. 与 Gao et al. [25] 指出细长形骨折比圆形骨折更难准确分割；作者认为现有分割研究用同一尺度归一化所有骨折，忽略局部细节，而多尺度融合可在保留全局上下文的同时处理局部细节（§Introduction）。
- 注意力机制（CBAM、SE、ECA 等）可提升特征提取效率，但作者认为它们在处理复杂骨折形态（尤其细长形）时仍有不足（§Results 消融讨论）。

### 本文的动机
- 用 32³ 与 64³ 两种输入尺度同时编码，捕获不同尺度的骨折边缘与语义信息。
- 用 NAM 式的 BN 尺度因子加权区分通道重要性，抑制信息量低的通道。
- 解码阶段用 EA 对来自编码器和解码器的低/高层特征先做注意力校准再融合，以强化微小细节、抑制噪声，适配不同骨折形态。

---

## 方法详解

### 模型架构

M2SUXNet 是**以 3D UX-Net 为主干的多流多尺度 U 形编码-解码网络**（Fig. 1）：

- **输入**：同一肋骨骨折 CT 区域的两种尺度体积 $32\times32\times32$ 与 $64\times64\times64$（Implementation details；原文未说明 patch 采样方式）。
- **编码器**：4 个阶段，每阶段含 UXNet Block（2 个大核卷积块，全网络共 $L=8$ 层）+ 步长 2 的 $2\times2\times2$ 下采样；各阶段通道数为 48 / 96 / 192 / 384（Fig. 1）。
- **多尺度融合（M2SF）**：每个编码阶段的输出（阶段 0 为 $H\times W\times Z\times1$，阶段 1–4 为 $H/2\times W/2\times Z/2\times48$、$H/4\times W/4\times Z/4\times96$、$H/8\times W/8\times Z/8\times192$、$H/16\times W/16\times Z/16\times384$）经两条并行 Basic Block 支路后送入 M2SF，输出尺寸为 $64^3\times48$、$32^3\times96$、$16^3\times192$、$8^3\times384$、$4^3\times768$ 的多尺度特征。
- **解码器**：自底向上，最低层 $4^3\times768$ 隐藏特征经蓝色箭头所示 [[转置卷积]] 上采样送入上一层 EA，与同层 M2SF 特征通过 EA 的双分支（$F_e$、$F_d$）融合，再经 UP Block 输出同层尺寸的隐藏特征；逐层上采至 $64^3\times48$，最后经一个 Basic Block 输出预测体积。
- **核心模块**：[[3D UX-Net|UXNet Block]]、M2SF（多流多尺度融合）、[[注意力机制|EA（efficient attention）]]、Basic Block、UP Block。
- **输出**：与 $64\times64\times64$ 输入对应的骨折分割结果。

#### Figure 1: The overall framework of M2SUXNet / M2SUXNet 总体框架

![[M2SUXNet_fig1_framework.png]]

**说明**：左侧为 3D UX-Net 编码器 4 个阶段（UXNet Block + Downsampling，通道 48/96/192/384，空间尺寸逐级 $H/2,W/2,Z/2$ 至 $H/16,W/16,Z/16$）；每个阶段输出分两路 Basic Block 进入 M2SF，生成 $64^3\times48$、$32^3\times96$、$16^3\times192$、$8^3\times384$、$4^3\times768$ 特征；右侧解码器由 EA、UP Block 与蓝色箭头表示的 Transpose Conv 逐级融合上采样，最终经 Basic Block 输出。注：Fig. 1 中 UP Block（本身含 Deconv 2×2×2，见 Fig. 5）与单独标注的 Transpose Conv 箭头在解码流程中如何分工，正文未明确说明。

### 核心模块

#### 模块 1：3D UXNet Block（§Methods "UXNet Block"，Fig. 2，Eq. [1]–[4]）

**设计动机**：以较少参数高效提取 3D 体积特征；用大核 [[深度可分离卷积|深度卷积]]替代传统 3×3×3 卷积扩大感受野，用 1×1×1 卷积在通道维缩放特征，模仿层次化 Transformer 的多尺度表征。

**具体实现**：
- 每个块由 **DWC（depthwise weighted convolution，7×7×7 深度卷积）** + [[层归一化|Layer Norm]] + 残差，以及 **DCS（depthwise convolutional scaling，1×1×1 深度卷积缩放）** + Layer Norm + 残差组成（Fig. 2）。
- DCS 可将特征通道数放大至输入通道的 4 倍而不显著增加参数，减少通道间冗余；阶段间用卷积核 $2\times2\times2$、步长 2 的标准卷积交换通道信息并下采样。
- 4 个阶段 × 2 个大核卷积块 = $L=8$ 层。

##### 公式 1: UXNet Block 中 DWC 子层（[[3D UX-Net|大核深度卷积]]）

$$
z^{l} = DWC\left(LN\left(z^{l-1}\right)\right) + z^{l-1}
$$

**含义**：第 $l$ 层先对上一子层输出做 Layer Norm，再经 7×7×7 深度卷积并加残差，得到 DWC 子层输出 $z^l$。

**符号说明**：
- $z^{l-1}, z^{l}$：第 $l-1$ 与第 $l$ 子层（DWC 子层）的输出
- $DWC(\cdot)$：深度卷积（对每个通道独立施加卷积核）
- $LN(\cdot)$：[[层归一化]]

##### 公式 2: UXNet Block 中 DCS 子层

$$
z'^{l} = DCS\left(LN\left(z^{l}\right)\right) + z^{l}
$$

**含义**：对 DWC 子层输出 $z^l$ 做 Layer Norm 与 1×1×1 深度卷积缩放并加残差，得到 DCS 子层输出 $z'^l$。

**符号说明**：
- $z'^{l}$：第 $l$ 子层中 DCS 层的输出
- $DCS(\cdot)$：深度卷积缩放（1×1×1，调整通道维度）

##### 公式 3: 下一子层的 DWC 输出

$$
z^{l+1} = DWC\left(LN\left(z'^{l}\right)\right) + z'^{l}
$$

**含义**：将 DCS 子层输出 $z'^l$ 送入下一子层的 DWC 分支。

**符号说明**：
- $z^{l+1}$：第 $l+1$ 子层（DWC 子层）的输出

##### 公式 4: 下一子层的 DCS 输出

$$
z'^{l+1} = DCS\left(LN\left(z^{l+1}\right)\right) + z^{l+1}
$$

**含义**：第 $l+1$ 子层 DCS 分支输出，完成一个「DWC→DCS」残差单元。

**符号说明**：
- $z'^{l+1}$：第 $l+1$ 子层 DCS 输出

> 原论文对 Eq. [1]–[4] 的符号说明把 $z^l,z^{l+1}$ 称为 "outputs of the deep convolutional layers at layer (l) and (l+1)"、把 $z'^l,z'^{l+1}$ 称为 "outputs of the depth convolutional scaling layers"，按公式结构即 DWC/DCS 两类子层的交替输出；"deep convolution" 实为 depthwise convolution 的笔误。

#### 模块 2：Basic Block（§Methods "Basic Block"，Fig. 3）

**具体实现**：两个串联的 `Conv + BN + ReLU`（二维/三维卷积未注，按 3D 任务应为 3D 卷积），用于 M2SF 前的双路特征提取和网络最终输出前的精修。BN 加速收敛并提升稳定性，ReLU 引入非线性。

#### Figure 2: The basic structure of UXNet Block / UXNet Block 基本结构

![[M2SUXNet_fig2_uxnet_block.png]]

**说明**：左侧为 DWC 残差单元（Layer Norm → DWC 7×7×7 → ⊕ 残差），右侧为 DCS 残差单元（Layer Norm → DCS 1×1×1 → ⊕ 残差），虚线表示两个单元依次串联组成完整 UXNet Block；对应 Eq. [1]–[4]。

#### Figure 3: The basic structure of Basic Block / Basic Block 基本结构

![[M2SUXNet_fig3_basic_block.png]]

**说明**：两个 `Conv + BN + ReLU` 串联。

#### 模块 3：多流多尺度融合模块 M2SF（§Methods "Multi-stream and multi-scale fusion module"，Fig. 4，Eq. [5]–[7]）

**设计动机**：作者援引 [[归一化注意力模块|NAM]] 的思想——BN 的缩放因子反映通道信息变化幅度，信息越丰富/变化越大的通道越重要——用其区分通道重要性，并把 32³ 与 64³ 两个尺度的特征融合，以同时获得全局语义与局部细节。

**具体实现**：
- **双并行路径**：$64^3$ 与 $32^3$ 输入各经两条 Basic Block 提取特征 $F_{64}$、$F_{32}$。
- **通道加权**：每个分支按 Eq. [5]/[6] 计算 $sigmoid(W_\gamma(BN(F)))$，其中 Fig. 4 将 BN 后逐通道权重 $w_0,w_1,\ldots$ 与特征逐元素相乘，再经 Sigmoid 得到加权特征 $F_{out\_32}$、$F_{out\_64}$；原文文字把 $r$ 称为各通道的 scaling factor、$W_\gamma$ 称为 weight penalty。
- **跨尺度融合**：$F_{out\_32}$ 经 [[转置卷积]]（Trans）上采样到 64³ 后与 $F_{out\_64}$ 相加，得 $F_{out}$（Eq. [7]）。

##### 公式 5: 32³ 分支通道加权（[[归一化注意力模块|NAM 式通道注意力]]）

$$
F_{out\_32} = sigmoid\left(W_\gamma\left(BN\left(F_{32}\right)\right)\right)
$$

**含义**：对 32³ 尺度特征做批归一化与通道权重变换后经 Sigmoid，得到 0–1 的通道权重映射（原文式样）。

**符号说明**：
- $F_{32}$：32×32×32 尺度的输入特征
- $BN(\cdot)$：[[批归一化]]
- $W_\gamma$：原文称 "weight penalty"，对应 Fig. 4 中 BN 后逐通道权重 $w_0,w_1,\ldots$（结合 NAM，应为 BN 缩放因子 $\gamma$ 的权重化形式）
- $sigmoid(\cdot)$：Sigmoid 激活
- $F_{out\_32}$：32³ 尺度输出特征

##### 公式 6: 64³ 分支通道加权

$$
F_{out\_64} = sigmoid\left(W_\gamma\left(BN\left(F_{64}\right)\right)\right)
$$

**含义**：对 64³ 尺度特征做同样的通道加权。

**符号说明**：
- $F_{64}$：64×64×64 尺度的输入特征
- $F_{out\_64}$：64³ 尺度输出特征
- 其余符号同 Eq. [5]

##### 公式 7: 双尺度融合输出

$$
F_{out} = Trans\left(F_{out\_32}\right) + F_{out\_64}
$$

**含义**：把 32³ 分支特征经转置卷积上采样到 64³ 后，与 64³ 分支加权特征逐元素相加。

**符号说明**：
- $Trans(\cdot)$：转置卷积/反卷积，用于上采样
- $F_{out}$：M2SF 的最终输出特征

> 需核对点：(1) 正文说 NAM "uses a sparse weight penalty"，但总损失 Eq. [12] 没有稀疏惩罚项，$W_\gamma$ 是否含 L1 正则未交代；(2) 正文称 "the scaling factor is simply the variance of BN"，BN 的可学习缩放因子 $\gamma$ 并非方差，该解释不准确；(3) Eq. [5]/[6] 中的 $r$ 未出现在公式里；原式 $W_\gamma(BN(\cdot))$ 是逐通道相乘还是卷积，仅凭公式与 Fig. 4 存在歧义。

#### Figure 4: The basic structure of the multi-scale attention fusion module / 多尺度注意力融合模块结构

![[M2SUXNet_fig4_m2sf.png]]

**说明**：上支路 64×64×64×C 与下支路 32×32×32×C 分别经 Batch Norm → 通道权重（$w_0,w_1,\ldots$）相乘 → Sigmoid；下支路再经 Transposed conv 上采样，与上支路相加得到 64×64×64×C 输出，对应 Eq. [5]–[7]。

#### 模块 4：UP Block（§Methods "UP Block"，Fig. 5）

**具体实现**：两个 `Conv + BN + ReLU` 串联后接 `Deconv 2×2×2` 上采样，用于恢复空间尺寸并学习解码特征；原文称 "UP Block learns features and adapts to attention mechanisms"。

#### Figure 5: The basic structure of UP Block / UP Block 基本结构

![[M2SUXNet_fig5_up_block.png]]

**说明**：`Conv + BN + ReLU` ×2 → `Deconv 2×2×2`。

#### 模块 5：高效注意力模块 EA（§Methods "EA module"，Fig. 6，Eq. [8]–[11]）

**设计动机**：在解码阶段对低层（编码器）与高层（解码器）特征先做注意力校准再融合，强化微小骨折细节、抑制噪声，并适配不同骨折形状。

**具体实现**（单分支，以 $F_e$ 或 $F_d$ 为输入）：
1. **Split & 分支卷积**：输入特征沿通道分为 $X_1,X_2$，各做 $3\times3\times3$ 卷积（正文写 "3×3"），再拼接成 $X$。
2. **通道混洗**：对拼接后的 $X$ 做 [[通道混洗|channel mixing / channel shuffling]]，使两组通道信息交互。
3. **双池化注意力**：分别经最大池化与平均池化得 $Y_1,Y_2$（Eq. [8]/[9]），拼接后经 Sigmoid 得权重图，再与原始 $X_1$ 逐元素相乘得增强特征 $Y$（Eq. [10]）。
4. **分支输出**：把 $Y$ 与原始 $X_2$ 拼接得 $F'_e$（编码器分支）或 $F'_d$（解码器分支）（Eq. [11]）。
5. **双分支融合**：Fig. 6 显示将 $F'_e$ 与 $F'_d$ 再拼接得最终输出 $F$；正文未给这一步的公式，也未说明两分支空间分辨率如何对齐。

##### 公式 8: 最大池化分支

$$
Y_1 = maxp\left(X\right)
$$

**含义**：对通道混洗后的特征 $X$ 做最大池化提取显著响应。

**符号说明**：
- $X$：经 $X_1,X_2$ 卷积、拼接与通道混洗后的特征
- $maxp(\cdot)$：最大池化（原文未给核大小/是否全局，文字称 adaptive max pooling）

##### 公式 9: 平均池化分支

$$
Y_2 = avgp\left(X\right)
$$

**含义**：对 $X$ 做平均池化提取区域平均响应。

**符号说明**：
- $avgp(\cdot)$：平均池化（原文文字称 adaptive average pooling；核大小未说明）
- $Y_2$：平均池化输出

##### 公式 10: 注意力加权

$$
Y = mul\left(sigmoid\left(concat\left(Y_1,Y_2\right)\right), X_1\right)
$$

**含义**：把最大/平均池化结果拼接后经 Sigmoid 映射到 0–1，再与原始特征 $X_1$ 逐元素相乘，得到增强特征 $Y$。

**符号说明**：
- $concat(\cdot,\cdot)$：特征拼接
- $sigmoid(\cdot)$：Sigmoid 激活
- $mul(\cdot,\cdot)$：逐元素相乘
- $X_1$：Split 后的第一组原始特征（来自跳连）
- $Y$：单分支增强后的特征子图

##### 公式 11: 单分支输出

$$
F'_e = concat\left(Y, X_2\right)
$$

**含义**：把增强特征 $Y$ 与未参与注意力的原始特征 $X_2$ 拼接，得到编码器分支输出 $F'_e$（解码器分支 $F'_d$ 同理）。

**符号说明**：
- $X_2$：Split 后的第二组原始特征
- $F'_e$：编码器分支（$F_e$）经 EA 后的输出；对应地 $F'_d$ 为解码器分支输出

#### Figure 6: The basic structure of the efficient attention module / EA 模块结构

![[M2SUXNet_fig6_ea_module.png]]

**说明**：上下两条结构相同的支路分别处理编码器特征 $F_e$ 与解码器特征 $F_d$；每条支路：Split → $X_1,X_2$ 各 3×3×3 卷积 → Concat → Channel mixing → MaxPooling/AvgPooling → Concat → Sigmoid → 与 $X_1$ 相乘得 $Y_e/Y_d$ → 与 $X_2$ 拼接得 $F'_e/F'_d$；最后 Concat 两分支输出得 $F$。注：正文未给最终 $F=concat(F'_e,F'_d)$ 的公式，Fig. 1 与 Fig. 6 对 UP Block/Transpose Conv 与 EA 先后顺序的示意也需对照代码核实。

#### 模块 6：损失函数（§Methods "Loss function"，Eq. [12]）

**设计动机**：肋骨骨折前景体积极小、正负样本极不平衡；Dice 损失关注区域重叠、对类别不平衡较稳，BCE 提供逐体素早期梯度、加速收敛，两者互补。

##### 公式 12: 联合损失函数（BCE + Dice）

$$
L = \lambda_1 L_{BCE}\left(P,G\right) + \lambda_2 L_{Dice}\left(P,G\right)
$$

**含义**：分类损失 BCE With Logits Loss 与分割损失 Dice Loss 的加权和。

**符号说明**：
- $L_{BCE}$：BCE With Logits Loss（二分类交叉熵 + logits）
- $L_{Dice}$：[[Dice损失]]
- $P$：预测图像；$G$：真实标注
- $\lambda_1$：BCE 权重，取 0.5
- $\lambda_2$：Dice 权重，取 1

> 原文未给出 $L_{BCE}$ 与 $L_{Dice}$ 的具体展开式（如是否含 ε、如何对体素求和/平均）。

---

## 实验

### 数据集

实验数据为 MICCAI 2020 RibFrac Challenge 公开数据集：原始划分 420 训练 / 80 验证 / 160 测试（§Dataset）。作者以 "unannotated test set samples cannot be used to calculate prediction accuracy" 为由**丢弃 160 例官方测试**，将剩余 500 例划分为 395/50/55 的训练/验证/测试（Table 1）。CT 由多名不同经验放射科医生标注；数据扩增仅使用水平翻转（考虑骨折可能出现在左侧或右侧）。

#### Figure 7: Example image of 3D rib CT data / 3D 肋骨 CT 数据示例

![[M2SUXNet_fig7_ct_example.png]]

**说明**：左侧为 3D 肋骨 CT 体积渲染，右侧 (A) 轴位、(B) 冠状位、(C) 矢状位切片，红色区域为标注的肋骨骨折。原文称三视图分别对应 axial、coronal、sagittal（正文误写为 "axial, coronal, and coronal planes"）。

#### Figure 8: Schematic representation of rib fractures of different shapes / 不同形状肋骨骨折示意

![[M2SUXNet_fig8_fracture_shapes.png]]

**说明**：上行为 rounded shape（圆形/块状骨折），下行为 elongated shape（细长条状骨折）；每行依次为轴位、冠状位、矢状位切片与 3D 可视化（红色为骨折区域）。该图给出 two morphological categories 的直观示例，但全文未给形状的量化定义。

##### Table 1: Detailed dataset distribution, number of samples, and number of fractures included

| Dataset | Sample size | Number of fractures |
|---------|------------:|--------------------:|
| Training set | 395 | 3,096 |
| Validation set | 50 | 442 |
| Testing set | 55 | 885 |

**说明**：395/50/55 共 500 例，4423 个骨折。⚠️ 测试集仅占 11% 的病例却占 20% 的骨折（均值 16.09 个/例，训练 7.84、验证 8.84 个/例），划分方式与随机种子正文未交代；这使结果既不能与 RibFrac 官方 160 例测试集比较，也可能因测试集骨折密度高而抬高汇总指标。

### 实现细节

- **训练配置**（Table 2）：SGD 优化器，batch size 6，epoch 650，最大学习率 $1\times10^{-1}$；首 epoch 内学习率从 $1\times10^{-5}$ 线性升至 0.1，随后逐渐下降并趋稳（原文描述）。
- **数据扩增**：水平翻转（§Implementation details）。
- **环境**：CUDA Toolkit 11.7，Python 3.9，fastai 深度学习框架；GPU 型号未给出。
- **输入/预处理**：两个尺度 $32\times32\times32$ 与 $64\times64\times64$ 送入编码器；CT 窗宽窗位、HU 归一化、重采样、patch 采样策略与测试推理方式均未说明。

##### Table 2: Experiment environment and configuration parameters

| Parameters | Details |
|------------|---------|
| Optimizer | SGD |
| Data augmentation | Horizontal flipping |
| CUDA | 11.7 |
| Python | 3.9 |
| Deep learning framework | Fastai |
| Maximum learning rate | 1e−1 |
| Epoch | 650 |
| Batch size | 6 |

**说明**：缺少 GPU 型号、权重衰减/动量/学习率调度细节、随机种子、参数量与训练耗时。

### 评价指标

作者使用 Dice 系数、IoU 与 Precision 评价骨折分割（Eq. [13]–[15]）。

##### 公式 13: [[Dice系数]]

$$
Dice = \frac{2\left|A\cap B\right|}{\left|A\right|+\left|B\right|}
$$

**含义**：预测二值体积 $A$ 与真实二值体积 $B$ 的重叠度，取值 0–1 后乘 100 以百分数报告。

**符号说明**：
- $A$：预测结果二值化后的像素/体素集合
- $B$：真实标注二值化后的像素/体素集合
- $|A|,|B|$：集合元素个数

##### 公式 14: 交并比 [[交并比|IoU]]

$$
IoU = \frac{\left|A\cap B\right|}{\left|A\cup B\right|}
$$

**含义**：预测与真值的交集比并集。

**符号说明**：
- $A,B$：同 Eq. [13]

##### 公式 15: [[精确率|Precision]]

$$
Precision = \frac{TP}{TP + FP}
$$

**含义**：模型预测为骨折的区域中真正为骨折的比例。

**符号说明**：
- $TP$：正确预测为正类的样本数
- $FP$：错误预测为正类的样本数

> 指标口径问题：Eq. [13]/[14] 对 3D 数据仍写 "pixels"，Eq. [15] 的 TP/FP 写 "number of samples"；未说明是按病例平均、全体素汇总还是按病灶计算，也未报告 Recall/Sensitivity、FROC、FP/scan、95HD。

### 主要结果

#### 1. 定性分割示例（Fig. 9）

作者首先展示 M2SUXNet 在测试集上圆形与细长形骨折的预测可视化，称模型「能有效解决细长形肋骨骨折分割精度低的问题」；但 Fig. 9 仅展示 2 个 rounded 与 2 个 elongated 病例，无对应定量指标。

#### Figure 9: Visualization of M2SUXNet segmentation results for circular and elongated bar rib fractures in the test set / 测试集分割结果可视化

![[M2SUXNet_fig9_segmentation_results.png]]

**说明**：四行依次为 Rounded shape 1/2、Elongated shape 1/2；前三列为轴位/冠状位/矢状位（红框为真实标注，绿色为预测），后两列为 3D Ground truth（红）与 Prediction（绿）。可见细长形病例预测轮廓与真值大体吻合，但存在局部边界偏差（如 Elongated shape 1 轴位两端、Elongated shape 2 冠状位中段）。

#### 2. 损失函数消融（Table 3）

##### Table 3: Comparing the segmentation performance of different loss functions on the test set

| Loss function | Dice | IoU |
|---------------|-----:|----:|
| Dice Loss | 74.82% | 59.77% |
| Dice Loss + Focal Loss | 73.85% | 58.54% |
| **Dice Loss + BCE Loss (Ours)** | **75.34%** | **60.44%** |

**说明**：Dice+BCE 最优，比仅 Dice 高 +0.52 Dice pp / +0.67 IoU pp，比 Dice+Focal 高 +1.49 / +1.90 pp。作者解释：Dice 已缓解分割的类别不平衡，Focal 作用重叠且早期梯度波动大；BCE 提供逐体素稳定梯度。注意：该消融只在 M2SUXNet 最终结构上比较损失，未与「单独 BCE」对照。

#### 3. 编码器特征提取阶段消融：多尺度与 M2SF（Table 4，Fig. 10）

定义（§Results）：U 为使用联合损失的 UXNet 网络；U+32 仅输入 32³ 图像；U+64 仅输入 64³；U+32+64 通过反卷积组合两尺度；U+32+64+CBAM/SE/ECA 在 U+32+64 基础上分别替换/加入对应注意力模块；U+32+64+M2SF 加入 M2SF。

##### Table 4: Comparing the segmentation performance of different architectures on the test set（特征提取阶段）

| Model | Dice | IoU |
|-------|-----:|----:|
| U+32 | 69.58% | 53.35% |
| U+64 | 70.76% | 54.75% |
| U+32+64 | 71.52% | 55.67% |
| U+32+64+CBAM | 69.12% | 52.81% |
| U+32+64+SE | 71.94% | 56.18% |
| U+32+64+ECA | 69.48% | 53.23% |
| **U+32+64+M2SF**（正文简称 U+M2SF） | **73.08%** | **57.58%** |

**说明**：多尺度输入本身带来 +1.94 Dice pp（71.52 vs 69.58）；M2SF 比反卷积融合基线 U+32+64 再 +1.56 pp，比同位置最好的 SE（71.94%）高 +1.14 pp；CBAM、ECA 反而低于 U+32+64。作者认为 SE 仅通道加权、CBAM/ECA 对复杂骨折细节处理不足，而 M2SF 通过归一化与通道权重评估跨尺度关系，对细长形更有效（定性解释，无机制量化分析）。

#### Figure 10: Visualization of the ablation experiment（编码器/多尺度消融）

![[M2SUXNet_fig10_ablation_m2sf.png]]

**说明**：(A) rounded shape、(B) elongated shape 两列病例；行依次为 Original image、U+M²SF、U+32、U+32+64、U+64、U+32+64+ECA、U+32+64+SE、U+32+64+CBAM；三视图红框为真值、绿色为预测。用于说明 U+32 因尺度太小特征不足、U+M²SF 在两种形态上轮廓最贴近真值，但为个别病例定性展示。

#### 4. 解码器特征融合阶段消融：EA（Table 5，Fig. 11）

##### Table 5: Comparing the segmentation performance of different architectures on the test set（特征融合阶段）

| Model | Dice | IoU |
|-------|-----:|----:|
| U+M2SF | 73.08% | 57.58% |
| U+M2SF+CBAM | 72.47% | 56.83% |
| U+M2SF+SE | 73.84% | 58.53% |
| U+M2SF+ECA | 70.68% | 54.66% |
| **U+M2SF+EA**（M2SUXNet） | **75.34%** | **60.44%** |

**说明**：EA 比 U+M2SF 高 +2.26 Dice pp、比 SE 版本高 +1.50 pp；ECA 版本下降 −2.40 pp、CBAM 版本下降 −0.61 pp。作者认为 ECA 过于全局、CBAM 过度调整导致局部特征被平滑，EA 通过分支卷积与通道注意力更好适配不同骨折形态（作者解释，无消融验证）。

#### Figure 11: Visualization of the ablation experiment（解码器/EA 消融）

![[M2SUXNet_fig11_ablation_ea.png]]

**说明**：(A) rounded shape、(B) elongated shape；行依次为 Original image、U+M²SF+EA、U+M²SF+SE、U+M²SF、U+M²SF+CBAM、U+M²SF+ECA。展示 U+M²SF+EA 在两种形态上边界更贴合，其余模块在 elongated 上存在欠分割或边界外扩（个别病例定性展示）。

#### 5. 与 7 个分割网络的对比（Table 6，Fig. 12）

全部基线以相同超参数配置和后处理策略重新训练（§Comparative experiment）。

##### Table 6: Comparing the segmentation performance of different networks on the test set

| Method | Dice | IoU | Precision |
|--------|-----:|----:|----------:|
| 3DUNet (2015) | 70.71% | 54.69% | 89.69% |
| AttUNet (2018) | 70.03% | 53.88% | 89.24% |
| FracNet (2020) | 71.52% | 55.67% | 90.90% |
| SwinUnetr (2021) | 74.18% | 58.96% | 92.60% |
| Unetr (2022) | 70.68% | 54.66% | 91.05% |
| 3DUXNet (2023) | 71.45% | 55.58% | 90.68% |
| nnFormer (2023) | 72.87% | 57.32% | 91.51% |
| **M2SUXNet** | **75.34%** | **60.44%** | **93.79%** |

**说明**：M2SUXNet 在三项指标上均为最高，相对次优 [[Swin UNETR|SwinUnetr]] 领先 +1.16 Dice pp / +1.48 IoU pp / +1.19 Precision pp；相对 [[3D U-Net|3DUNet]]（70.71%）、AttUNet（70.03%）、Unetr（70.68%）分别领先 +4.63 / +5.31 / +4.66 Dice pp；相对本文主干 3DUXNet（71.45%）领先 +3.89 Dice pp。注：表中 Unetr (2022) 的 Dice/IoU（70.68%/54.66%）与 Table 5 中 U+M2SF+ECA 完全相同，属巧合还是排表误差无法从正文判断（未核实）；另外 3DUXNet 作为本文主干基线仅 71.45%，低于 U+32+64（71.52%），说明基线实现/训练配置的影响不可忽略。

#### Figure 12: Visualization of the comparison experiment / 对比实验可视化

![[M2SUXNet_fig12_comparison.png]]

**说明**：(A) rounded shape、(B) elongated shape；行依次为 Original image、FracNet、3DUNet、AttUNet、Unetr、SwinUnetr、3DUXNet、nnFormer、Ours。作者据此称 SwinUnetr 对圆形骨折较好但细长形不足、nnFormer/3DUXNet 全局建模好但局部细节不足、Ours 在两类形态上最均衡；仍属个别病例定性展示。

---

## 关联笔记

### 基于
- [[3D UX-Net]]: 本文主干网络，保留其 UXNet Block 与大核深度卷积
- [[归一化注意力模块]]: M2SF 的通道重要性加权思想来源（文献 [29]）

### 对比
- [[SA-FracNet]]: 同为 RibFrac 上的肋骨骨折检测/分割工作，但使用自定 80/40 例划分与对比学习+SDM 路线
- [[Swin UNETR]]: Table 6 最强基线（74.18% Dice）
- [[3D U-Net]]: Table 6 最弱基线之一（70.71% Dice）
- FracNet（Jin et al., EBioMedicine 2020）: RibFrac 原始 3D 分割基线，本文重训得 71.52% Dice
- nnFormer、3DUXNet、AttUNet、Unetr: Table 6 其它重训基线

### 方法相关
- [[多尺度特征融合]]: M2SF 的核心目标
- [[注意力机制]]: EA 与对比模块 CBAM/SE/ECA 所属范畴
- [[通道混洗]]: EA 中的 Channel mixing 操作
- [[大核卷积]]: UXNet Block 的 7×7×7 DWC
- [[深度可分离卷积]]: DWC + DCS 的组合
- [[批归一化]]: M2SF 通道权重与 Basic/UP Block 中使用
- [[层归一化]]: UXNet Block 中使用
- [[转置卷积]]: M2SF 跨尺度上采样与 UP Block 中 Deconv
- [[Dice损失]]、[[交叉熵损失]]、[[Focal Loss]]: 损失函数对比
- [[Dice系数]]、[[交并比]]、[[精确率]]: 评价指标

### 数据相关
- [[RibFrac]]: 公开肋骨骨折 CT 数据集；本文使用其 500 例有标注数据并自行重划 395/50/55

---

## 速查卡片

> [!summary] Multi-stream and multi-scale fusion rib fracture segmentation network based on UXNet（M2SUXNet）
> - **核心**: 在 3D UX-Net 上做 32³/64³ 双尺度并行编码 + M2SF 通道加权融合，解码端用双分支 EA 注意力融合编码器/解码器特征
> - **方法**: UXNet Block（DWC 7³ + DCS 1³ + LN + 残差）+ Basic Block + M2SF（NAM 式 BN 通道权重 + 转置卷积跨尺度相加）+ EA（Split→3³卷积→通道混洗→max/avg 池化→Sigmoid 加权）+ BCE(0.5)+Dice(1)
> - **结果**: 自划 55 例 RibFrac 测试集上 Dice 75.34%、IoU 60.44%、Precision 93.79%；消融中 M2SF +1.56 pp、EA +2.26 pp；领先最强基线 SwinUnetr +1.16 Dice pp
> - **判决**: ⚠️ 增量有限、需补证——自定划分不可与官方 160 例测试集比较，细长形骨折主张只有定性图，缺 Recall/FROC/95HD 与方差；结构与消融链值得借鉴，不宜当 SOTA 复现
> - **代码**: 正文未提供

---

*笔记创建时间: 2026-12-29*

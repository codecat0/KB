---
title: "Deep Rib Fracture Instance Segmentation and Classification from CT on the RibFrac Challenge"
method_name: "RibFrac Challenge"
authors: [Jiancheng Yang, Rui Shi, Liang Jin, Xiaoyang Huang, Kaiming Kuang, Donglai Wei, Shixuan Gu, Jianying Liu, Pengfei Liu, Zhizhong Chai, Yongjie Xiao, Hao Chen, Liming Xu, Bang Du, Xiangyi Yan, Hao Tang, Adam Alessio, Gregory Holste, Jiapeng Zhang, Xiaoming Wang, Jianye He, Lixuan Che, Hanspeter Pfister, Ming Li, Bingbing Ni]
year: 2024
venue: arXiv (eess.IV, MICCAI 2020 RibFrac Challenge 总结论文)
tags: [rib-fracture-detection, benchmark, challenge-report, 3d-instance-segmentation, medical-image-analysis, classification, rib-segmentation]
zotero_collection: 图像分割
image_source: online
arxiv_html: https://arxiv.org/html/2402.09372v1
created: 2026-12-29
---

## 锐评

> **判决**：👀 值得精读（作为 [[RibFrac]] 基准与评测口径的权威参考），但方法层面属稳健的模块组合而非新原理。真正值得学的是「点云肋骨分割 → 体素骨折分割」的特征级融合验证（[[点体素融合]]，Table IV）和一套可复用的检测/分类双赛道评测协议；若要做「SOTA 方法」复现，FracNet+ 的训练细节缺失、无置信区间，增量不如其基准价值。

### 真正的新意

- **基准与评测协议（本文主体贡献）**：首个把肋骨骨折诊断形式化为机器学习问题的公开挑战赛（MICCAI 2020 卫星事件），给出 660 例 CT、5,304 个骨折实例的体素级掩膜与 4 类诊断标签（BK/ND/DP/SG），并定义两赛道：
  - 检测（3D 实例分割）用 [[FROC]] 评估，命中判据为与任一标注的 [[交并比|IoU]] ≥ 0.2（§III-B1、Fig. 3），排名指标为 FP=0.5/1/2/4/8 的平均敏感度；
  - 分类用 5×6 混淆矩阵的 macro-[[F1分数|F1]]，分 Overall / Target-Aware / Prediction-Aware 三档（§III-B2、Fig. 4）。
- **方法（FracNet+，独立贡献）**：相对前作 [[FracNet]] 有两点扩展——① 把点云肋骨分割 [[RibSeg]] 先验接入体素骨折分割网络，先做「朴素集成」（替换形态学提骨），再做**点-体素特征融合**：在多个解码阶段把点分支特征体素化后以 1×1×1 卷积映射并与体素特征相加（§IV-B2）；② 把体素分支换成在 [[TotalSegmentator]] 上大规模预训练的 [[STUNet|STUNet Base]]（R=128，全模型微调，§IV-B3）。两者均为已有组件的领域特定组合，没有新损失或新架构原理。
- **判断范围**：仅依据正文、附录 A/B（挑战方案摘要）与参考文献；未核查 Zenodo 挑战设计文档 [63]、方案归档 [74] 与挑战代码仓库。

### 最强证据

- **Table IV 的累积消融（内部方法，同一测试集 160 例）**：FracNet 80.16 → 朴素 RibSeg 81.69（Avg FP 6.21→4.91，但 Max Sens 90.28→89.65 未升）→ RibSeg 特征融合 83.27（Max Sens 91.29、Avg FP 4.34）→ STUNet 随机初始化 80.81 / 预训练 81.59 → **FracNet+ 84.29**（Max Sens 92.17、Avg FP 4.22、IoU 50.02、Dice 67.22）。这条证据链支持作者的结论：仅换骨干/加预训练不如接入肋骨分割（尤其特征融合）有效（§V-E）。该消融是全文最干净的对照。
- **检测赛道结果（Table III）**：DT1 FROC 82.98（Max Sens 89.80）、DT2 81.14；对照人类读者 R1 79.1% @ 1.005 FP/scan、R2 75.9% @ 0.690 FP/scan（§V-B、Fig. 8），top 方案在给定 FP 水平下「可比甚至更好」——这一主张由 §V-B 与 Fig. 8 直接支持，但人类数据引自 [36] 的独立 observer study（2 名读者），且与 Table IV 的 FP 数值不一致（见缺口 5）。
- **分类赛道的强负结果（Table VI）**：最佳 Overall macro-F1 仅 0.3038（UCIrvine），SG 类 F1 仅 0.069–0.078、BK 类 0.0–0.206；作者依据 Fig. 10/11 的几何分析把原因归于局部 patch 无法判断「同一肋骨 ≥2 处骨折」（SG 定义）与类别/尺寸分布（§VI-C）。这是把「不可用」写进结论的诚实基准论文，值得引用。

### 关键缺口与适用边界

1. **评测口径偏宽松，排名有「高多报」空间**：命中只需 IoU ≥ 0.2；FROC 只看 FP ≤ 8 的敏感度均值，而「Avg FP」是不阈值化全部预测的均值、不参与排名。DT1 的 Avg FP 17.73 为全赛道最高仍排第一（Table III），Table IV 中 FracNet+ 的 Avg FP 4.22 也远高于人类 R1 1.22 / R2 0.86。因此「可比/超越人类」仅成立在「敏感度 @ 相同 FP 水平」这一口径下，不是整体优于人类。
2. **单中心数据**：华东医院回顾性采集、两台 CT（GE Revolution CT 与 Siemens Somatom Definition Flash），官方测试集无多中心外部验证（作者在 §VII 将其列为未来方向）。人类对照仅 2 名读者、数据来自 2020 年研究 [36]。
3. **标注与排除口径**：5 名放射科医师标注，采用 human-in-the-loop，用一个 FracNet 式模型补漏（作者估计初始漏标约 20%，§III-A2）；未报告标注者间一致性/掩膜噪声分析；模型预测的未标注候选由 E 医师确认后加入（具体用在哪个划分未交代，「no data leakage」只是一句断言）。分类评测排除了 UN 类：全集 2,984/5,304（56.3%）、测试集 409/882（46.4%）被排除，分类评测实际只覆盖 473/882 = 53.6% 的测试骨折，且 SG 测试仅 50 例，统计效力有限。
4. **FracNet+ 证据强度**：Table IV 为单次数值，无置信区间、多种子方差或显著性检验；且作者即挑战赛组织方、拥有数据全部访问权限（论文在 §V-E 自己承认对比不完全公平，故分表呈现）。另外 §IV-B3 明确说 TotalSegmentator 的肋骨标签来自在 RibFrac 上用 RibSeg 训练的模型——预训练「知识」与评测数据同源，是否高估了预训练收益需核实（TotalSegmentator 病例是否与 RibFrac 重叠本文未讨论）。
5. **正文与表格不一致（核查发现）**：
   - 人类 FP：§V-B 正文写 R1 1.005 / R2 0.690 per scan，Table IV 写 R1 1.22 / R2 0.86；
   - §V-A 称「only one solution utilizes the ImageNet pretraining」，但 Table II 中 DT1 与 DT2 均标注 ImageNet。
6. **方法细节缺失**：FracNet+ 未给优化器、学习率、batch size、训练轮数、硬件、参数量与推理耗时；正文也未给出 FracNet+ 代码/权重链接（仅给出评测代码与挑战方案 Zenodo [74]）。挑战方案的附录描述为摘要级，多为私有实现、无代码。
7. **分类结果的可归因性**：作者已指出三个 F1 都受检测性能影响；分类赛道全部使用局部 patch，而 SG 定义依赖同一根肋骨的多个骨折位置，任务设定本身与模型输入不匹配——这是「任务定义未给足信息」，不是单纯模型弱（§VI-C1）。

### 潜在改进方向

1. 在独立多中心集上复评并报告多种子均值±方差 / 置信区间；核实并披露 TotalSegmentator 与 RibFrac 的病例重叠。
2. 分类：引入全肋全局上下文（肋骨中心线、整肋展开、多病灶关系）以支持 SG；报告标注者间一致性；对 UN 排除策略做敏感性分析并考虑 oracle 检测（GT 框）上的分类上界。
3. 评测：对 IoU 命中阈值（0.2/0.3/0.5）做敏感性分析，给出固定 operating point 的敏感度/特异度；把 Avg FP 纳入排名约束或扩展 FP 上限，避免高 FP 方案靠置信度排序取得高 FROC。
4. 公开 FracNet+ 训练代码与权重；按作者自述尝试加入多阶段 [[假阳性抑制|FPR]] 与模型集成，缩小与挑战赛前列方案的 Avg FP 差距。

### 可复现性评估

- [x] 代码开源：评测代码公开（https://github.com/M3DV/RibFrac-Challenge）；FracNet+ 方法代码未在正文提供；挑战方案详见 Zenodo [74]
- [ ] 预训练模型：FracNet+ 权重未发布；其 STUNet 基座权重来自公开的 TotalSegmentator 预训练
- [ ] 训练细节完整：仅给出 PointNet++ 30,000 点、STUNet Base（R=128）、CE+Dice、双分支联合训练、随机采样；缺优化器/学习率/batch/epoch/硬件
- [x] 数据集可获取：[[RibFrac]] 公开（grand-challenge 注册），测试集标签隐藏

---

## 元信息

| 项目 | 内容 |
|------|------|
| 机构 | 上海交通大学（Jiancheng Yang, Rui Shi, Xiaoyang Huang, Bingbing Ni）；复旦大学附属华东医院/华山医院放射科（Liang Jin, Ming Li）；点医科技 & UCSD（Kaiming Kuang）；Boston College（Donglai Wei）；Harvard University（Shixuan Gu, Hanspeter Pfister）；惠影医疗（Jianying Liu, Pengfei Liu）；ImsightMed（Zhizhong Chai, Yongjie Xiao）；香港科技大学（Hao Chen）；浙江大学（Liming Xu, Bang Du）；UC Irvine（Xiangyi Yan, Hao Tang）；Michigan State University（Adam Alessio）；UT Austin & MSU（Gregory Holste）；上海理工大学（Jiapeng Zhang, Xiaoming Wang）；深兰科技（Jianye He, Lixuan Che） |
| 日期 | 2024-02-14（arXiv v1）；MICCAI 2020 RibFrac Challenge 总结论文（CC BY 4.0） |
| 项目主页 | https://ribfrac.grand-challenge.org/ ｜ 设计文档 https://doi.org/10.5281/zenodo.3715934 |
| 对比基线 | [[FracNet]]（Jin et al., EBioMedicine 2020）；3D FCN、3D DeepLab |
| 链接 | [arXiv](https://arxiv.org/abs/2402.09372) / [HTML](https://arxiv.org/html/2402.09372v1) / [评测代码](https://github.com/M3DV/RibFrac-Challenge) / [挑战方案归档](https://doi.org/10.5281/zenodo.10658441) |
| 阅读范围 | 全文：§I–VII、附录 A/B（挑战方案摘要）、Fig. 1–11、Table I–VI、式 (1)–(2)（来源 arXiv:2402.09372v1 HTML） |

---

## 一句话总结

> 发布 RibFrac 挑战赛基准（660 例 CT、5,304 个肋骨骨折）与检测/分类评测协议，汇总赛道结果并给出 FracNet+ 内部方案；检测已达专家水平，分类仍不可用。

---

## 核心贡献

1. **形式化研究问题与基准**：首个把肋骨骨折诊断形式化为机器学习问题的公开挑战赛（MICCAI 2020），设计检测（3D 实例分割，FROC 评估）与分类（F1 评估）两条赛道。
2. **大规模标注数据**：660 例 CT、5,304 个骨折实例的体素级实例掩膜与 4 类诊断标签（BK/ND/DP/SG），是最大的公开实例级肋骨骨折数据集。
3. **社区影响与持续评测**：官方赛期评估 243 次提交，截至 2023-12 注册用户超 1,200；赛后持续作为在线基准。
4. **FracNet+ 内部方法**：在 FracNet 基础上融合 [[RibSeg]] 点云肋骨分割与预训练 [[STUNet]]，取得有竞争力的检测与分割结果（FROC 84.29 / Max Sens 92.17 / Dice 67.22）。

---

## 问题背景

### 要解决的问题

肋骨骨折常见且可能提示严重创伤，但多排 CT 图像量大、肋骨走行斜跨多个层面、形态复杂，逐层逐肋阅读耗时且易漏诊——文献报道 CT 上漏诊率可达 20.7%（§I）。同时缺少大规模带实例级标注的公开数据集与统一评测基准，阻碍算法研发与临床验证。

### 现有方法的局限

- 既有研究多基于小样本私有数据、模型未公开、缺详细标注协议与严格验证（§II-A）。
- 传统肋骨展开（rib unfolding）等 2D 化方法依赖肋骨中心线，把 3D 压成 2D 堆叠易引入漏检（§IV-A）。
- 缺少统一的实例级检测/分类 benchmark 与公开评测。

### 本文的动机

提供大规模实例级标注数据集 + 统一评测协议（检测用 FROC、分类用 F1）推动领域发展；同时在 FracNet 基础上验证「肋骨解剖先验（点云肋骨分割）+ 大规模医学预训练」对骨折检测的价值。

---

## 方法详解

### 模型架构

FracNet+ 采用 **双分支（点云 + 体素）联合架构**（§IV-B/C）：

- **输入**：全 3D CT 体数据（经 200 HU 阈值过滤骨体素并随机下采样为点云）+ 从肋骨区域裁剪的 3D CT patch（$1\times R\times R\times R$，$R=128$）
- **点分支 Backbone**：[[PointNet++]]，输入 30,000 点，映射 $N\times 3 \to N\times 1$，输出每个点是否属于肋骨
- **体素分支 Backbone**：预训练 [[STUNet|STUNet Base]]（UNet 式），输入输出 $1\times R\times R\times R$，逐体素输出骨折分割分数
- **核心模块**：[[RibSeg]] 点云肋骨分割 + [[点体素融合]]（多阶段特征融合）+ [[TotalSegmentator]] 预训练
- **输出**：骨折体素级分割图 → 阈值 0.1 二值化 + [[连通域分析]] → 检测 proposal，置信度为分量内原始分割分数均值

**Figure 5: Overview of FracNet+ / FracNet+ 框架**

![Figure 5](https://arxiv.org/html/2402.09372v1/fracnetp_file.png)

**说明**：双分支架构——上支为点云肋骨分割网络 RibSeg（二值化下采样点云 → 肋骨预测），下支为体素骨折分割网络（预训练 STUNet，输入肋骨区域裁剪的 3D CT）；RibSeg 的体素化点特征与体素骨折预测在多个阶段融合。

### 核心模块

#### 模块 1: RibFrac Challenge 基准与评测设计（数据集 / 标注 / 评测）

**设计动机**：用统一的数据划分、标注流程与指标口径，把肋骨骨折检测/分类转为可比较的机器学习问题（§III）。

**总体设计**（§I、§III）：挑战赛分为检测与分类两条赛道，见下图。

**Figure 1: Two tracks in the RibFrac Challenge / 挑战赛两条赛道**

![Figure 1](https://arxiv.org/html/2402.09372v1/track_illustration_file.png)

**说明**：检测赛道提交每个骨折的 3D 实例分割掩膜（红色区域），分类赛道提交每个骨折的诊断类型（buckle / non-displaced / displaced / segmental）。

**数据**（§III-A1）：660 例胸腹 CT，来自两台设备（GE Revolution CT 16 cm 宽体探测器；Siemens Somatom Definition Flash 第二代双源 CT），复旦大学附属华东医院回顾性采集、伦理审批（NO.2019K146，豁免知情同意）；DICOM → NIfTI；划分为训练 420 / 验证 80 / 测试 160（测试标签隐藏）。

**Table I: RibFrac dataset subsets and fracture categories / 数据划分与骨折类别统计**

| Subset | Patients | Fractures | BK | ND | DP | SG | UN |
|---|---|---|---|---|---|---|---|
| Training | 420 | 3,987 | 618 | 567 | 291 | 179 | 2,332 |
| Validation | 80 | 435 | 69 | 63 | 30 | 30 | 243 |
| Test | 160 | 882 | 151 | 188 | 84 | 50 | 409 |
| Total | 660 | 5,304 | 838 | 818 | 405 | 259 | 2,984 |

**表格说明**：四类骨折 BK（buckle）、ND（non-displaced）、DP（displaced）、SG（segmental）；无法分型者标为 UN，评测时排除（占总数 56.3%、测试集 46.4%）。

**Figure 2: RibFrac dataset statistics and samples / 数据集统计与样例**

![Figure 2](https://arxiv.org/html/2402.09372v1/ribfrac_dataset_illustration_file.png)

**说明**：A 为每例扫描层数、每例骨折数、单个骨折体积的分布直方图；B 为 4 类骨折样例（3D 体渲染 + 轴/冠/矢状面 2D 切片及人工标注的体素掩膜）。

**标注**（§III-A2）：5 名放射科医师 A（3–5 年）、B（10–20 年）、C（5 年）、D（5 年）、E（20 年）；A/B 在检查后 48 小时内初读，C/D 据报告在 3D Slicer 4.8.1 逐体素标注 VOI，E 复核；human-in-the-loop 用 FracNet 式模型预测候选区域补漏（估计约 20% 初始漏标），E 确认后加入；作者声明无数据泄漏。

**分类标签**：BK（buckle，不完全骨折、局部隆起）、ND（nondisplaced，无移位）、DP（displaced，皮质中断+移位）、SG（segmental，同一肋骨 ≥2 处独立完全骨折，3 个及以上连续肋受累增加连枷胸风险）；无法分型者记为 UN，评测时排除。

**检测评测**（§III-B1）：FROC 分析；预测与任一标注 [[交并比|IoU]] ≥ 0.2 记为命中（不设置信度阈值时的 TP），否则记 FN/FP；每个 proposal 带预测置信度 Conf，按 FP 水平选 Conf 阈值；排名指标 = FP 水平 {0.5, 1, 2, 4, 8} 下敏感度的平均值；辅助报告 Max Sensitivity、Avg FP；IoU/Dice 仅作分割参考、不用于排名（因为临床更看重检测）。

**Figure 3: Detection hit in the FROC / FROC 命中的定义**

![Figure 3](https://arxiv.org/html/2402.09372v1/froc_illustration_file.png)

**说明**：当检测 proposal 与任一标注的 [[交并比|IoU]] ≥ 0.2 时记为命中（蓝色）；橙色/黄色为未被检出的标注（FN），绿色为不存在的预测（FP）。细长骨折的 IoU 易波动，故阈值取 0.2。

**分类评测**（§III-B2）：5 行预测（BK/ND/DP/SG/FN）× 6 列真值（BK/ND/DP/SG/FP/UN，UN 忽略）混淆矩阵，macro-F1；Overall F1（端到端，排名用）、Target-Aware F1（排除 FP，基于分类标注）、Prediction-Aware F1（基于分类预测，排除 FP 与 FN）。

**Figure 4: Classification confusion matrix and three F1 scores / 分类混淆矩阵与三种 F1**

![Figure 4](https://arxiv.org/html/2402.09372v1/f1_illustration_file.svg)

**说明**：5 行（预测 BK/ND/DP/SG/FN）× 6 列（真值 BK/ND/DP/SG/FP/UN）混淆矩阵；Overall F1（蓝）端到端评测、Target-Aware F1（橙）排除 FP、Prediction-Aware F1（绿）排除 FP 与 FN。

**赛制**（§III-C）：Phase 1 提供训练/验证图像与标签；Phase 2 放出测试图像、两周提交窗口、仅可见排名指标。官方赛期共评估 243 次提交，邀请 7 支有效方案参与总结（检测 6 队 + 分类 4 队，其中 3 队重叠）。

#### 模块 2: FracNet 内部基线（预处理 → 滑窗 → 后处理）

- **预处理**：用[[数学形态学]]操作（阈值化 + 滤波）提取骨区域，保留原始薄层 CT 层厚；体素强度调至骨窗（level=450, width=1100）并归一化到 $[-1, 1]$（§IV-A）。
- **[[滑动窗口推理|滑窗预测]]**：3D UNet 以 $R\times R\times R$ patch、$0.75R$ 步长滑窗，重叠区取最大值组装。
- **后处理**：剔除 < 200 体素的预测；去除原始分割中的脊柱区域；阈值 0.1 二值化 + 连通域得检测 proposal，置信度取分量内原始分数的均值。

#### 模块 3: RibSeg 点云肋骨分割与朴素集成

- 动机：肋骨只占 3D 体素 < 0.5%，且骨在 CT 上 HU 高；将 >200 HU 的骨体素二值化、随机下采样成点集，用点云网络分割肋骨（§IV-B1）。
- 速度与精度：30K 点可在 <1 s 内完成肋骨分割，而滑窗 nnUNet 需 >70 s 且精度更低（引 [38]）。
- **朴素集成**：用 RibSeg 的精确肋骨提取替换 FracNet 的形态学提骨步骤，再在预测肋骨周围滑窗预测骨折。

#### 模块 4: 点-体素特征融合（FracNet+ 核心）

**设计动机**：点分支在全 CT 上计算，其高层特征携带超出局部 patch 的全局上下文与肋骨先验；体素分支只有局部 patch 上下文，二者互补（§IV-B2）。

**具体实现**：

- 从点分支输出前一层的特征中裁剪 $F_p \in \mathbb{R}^{M\times C_p}$，$M$ 为裁剪点数量、$C_p$ 为特征通道；
- 在体素分支的多个阶段，把 $F_p$ [[点体素融合|体素化]]为 $F'_p \in \mathbb{R}^{C_p\times r\times r\times r}$（落入同一体素网格的特征池化，可微操作，参考 Point-Voxel CNN [69]）；
- 用 $1\times 1\times 1$ 卷积把通道映射到 $C_v$，再与体素特征 $F_v$ 逐元素相加得到 $F'_v$（式 (1)–(2)）。

**公式 1: [[点体素融合|点特征体素化]]**

$$
F'_{p}=\textit{Voxelization}(F_{p})\in\mathbb{R}^{C_{p}\times r\times r\times r}
$$

**含义**：把点分支裁剪出的点级特征按空间位置池化到体素分支当前阶段的 $r\times r\times r$ 网格中，形成与体素特征对齐的稠密特征。

**符号说明**：

- $F_{p}\in\mathbb{R}^{M\times C_{p}}$：点分支裁剪的特征（$M$ 为裁剪点云点数，$C_{p}$ 为特征通道数）
- $\textit{Voxelization}(\cdot)$：体素化操作，落入同一体素的点特征池化为一个特征（可微）
- $r\times r\times r$：体素分支当前阶段的特征网格尺寸
- $F'_{p}\in\mathbb{R}^{C_{p}\times r\times r\times r}$：体素化后的点特征

**公式 2: [[点体素融合|点-体素特征融合]]**

$$
F'_{v}=F_{v}+\textit{Conv}(F'_{p})\in\mathbb{R}^{C_{v}\times r\times r\times r}
$$

**含义**：用 $1\times 1\times 1$ 卷积把体素化点特征通道数从 $C_p$ 映射到 $C_v$ 后，与体素分支特征 $F_v$ 逐元素相加，完成跨分支特征融合。

**符号说明**：

- $F_{v}\in\mathbb{R}^{C_{v}\times r\times r\times r}$：体素分支某一阶段的特征
- $\textit{Conv}(\cdot)$：$1\times 1\times 1$ 卷积
- $F'_{v}\in\mathbb{R}^{C_{v}\times r\times r\times r}$：融合后的体素特征

#### 模块 5: 大规模预训练模型 STUNet

- 采用在 [[TotalSegmentator]]（104 个解剖结构，含肋骨）上预训练的 STUNet Base（R=128），全模型微调（§IV-B3、IV-C）。
- 作者特别说明：TotalSegmentator 的肋骨标签来自在 RibFrac 上用 RibSeg 标签训练的模型 [37, 38]。
- 收益：相对随机初始化，预训练主要提升敏感度（Max Sens 90.83→91.76），对 Avg FP 压制有限（5.89→5.32，Table IV）。

#### 训练与推理（§IV-C）

- **联合训练**：点分支随机点采样；体素分支从肋骨区域随机裁剪窗口；两分支分别用 [[交叉熵损失]] + [[Dice损失]]（肋骨/骨折分割真值）；除随机采样外无额外数据增广。
- **推理**：先跑点分支分割肋骨并缓存末层特征 → 在预测肋骨分割上采样中心坐标，使滑窗覆盖整条肋骨 → 窗口内做点-体素融合并预测骨折分割。

---

## 实验

### 数据集

| 数据集 | 规模 | 特点 | 用途 |
|--------|------|------|------|
| RibFrac（本文基准） | 660 例 CT / 5,304 个骨折；train 420 / val 80 / test 160 | 华东医院回顾性、2 台 CT 设备；体素级实例掩膜 + BK/ND/DP/SG/UN 标签；测试标签隐藏 | 训练 / 验证 / 官方在线测试 |
| TotalSegmentator（预训练） | 104 个解剖结构（含肋骨） | 仅用于 STUNet 预训练初始化 | FracNet+ 体素分支预训练 |
| RibSeg（肋骨分割） | 基于 RibFrac 数据 | 点云肋骨分割/中心线基准 | FracNet+ 点分支 |
| 人类读者对照（[36] observer study） | 2 名放射科医师（R1/R2） | 独立阅读 RibFrac 测试集 | 人类性能上界参照 |

### 实现细节

- **Backbone**：点分支 PointNet++（30,000 点）；体素分支 STUNet Base（R=128），TotalSegmentator 预训练 + 全模型微调（§IV-C）。
- **损失**：交叉熵 + Dice（两分支各自任务）；无额外数据增广（仅随机点采样 / 随机窗口裁剪）。
- **训练方式**：两分支联合训练。
- **未报告**：优化器、学习率、batch size、训练轮数、硬件 GPU、参数量、推理耗时。
- **挑战赛方案**（附录 A/B）：多数使用 U-Net/ResUNet 类骨干 + CE/Dice 损失；后处理多含面积/体积阈值与连通域；FPR 由独立模块或两阶段训练实现。具体超参见 Zenodo [74]。

### 检测赛道：方案与结果

论文 §V-A/§V-B 汇总 6 支参赛队（DT1–DT6）与赛后匿名提交（A1–A3）的检测方案与结果。

**Table II: Solution summary in the detection track / 检测赛道方案汇总**

| Team | 2.5D / 3D | Pretraining | FPR / MS | Backbone | Input Resolution | Data Augmentation | Loss | Remarks |
|---|---|---|---|---|---|---|---|---|
| lungseg2020 (DT1) | 2.5D | ImageNet | Yes | ResNet50 [42] | 800×800×15 | Random flip | Same as Mask R-CNN [65] (smooth L1, cross-entropy) | ImageNet pretraining |
| DCC (DT2) | Hybrid | ImageNet | Yes | ResNet50 [42], ResNet101 [42], HRNet32 [66] | 1,024×1,024×3, 128×128×32 | Random rotation and flip | Cross-entropy, smooth L1, Dice | ImageNet pretraining, Cascade |
| FakeDoctor (DT3) | 3D | No | Yes | 3D ResUNet [67] | 256×256×256 | Random rotation | Cross-entropy, Dice | Model ensemble |
| UCIrvine (DT4) | 3D | No | No | 3D UNet [68] | 64×64×64 | Random flip, rotation, scaling and transition | Cross-entropy, Dice | Model ensemble |
| MIDILab (DT5) | 3D | No | No | 3D ResUNet [67] | 192×192×192 | None | Cross-entropy, Dice | Model ensemble |
| CCCCS (DT6) | 2.5D | No | No | 2D UNet [68] | 1,024×1,024 | None | Dice | Preconditioning operations to extract the ribs |

**表格说明**：6 支检测队中 3 支 3D、2 支 2.5D、1 支 Hybrid；除 DCC 使用 ImageNet 预训练（表中 DT1 也标 ImageNet，与 §V-A「仅一支」的文字不一致）外均无预训练；FPR/MS 指假阳性抑制/多阶段。各队方法细节见附录 A（DT1 2.5D Mask R-CNN+FPN+ResNet50、相邻 15 层输入；DT2 2D 检测+3D UNet 级联；DT3 ResUNet+VGG 分类；DT4 双 3D UNet 集成、阈值 0.35；DT5 残差 3D UNet 集成+形态学闭运算、剔除 <512 mm³；DT6 2D 残差 UNet+混合空洞卷积+两阶段 GDL→Tversky）。

**Table III: Rib fracture detection results on the RibFrac test set / 检测赛道结果**

| Method | 0.5↑ | 1↑ | 2↑ | 4↑ | 8↑ | Avg↑ | Max Sensitivity↑ | Avg FP↓ | IoU↑ | Dice↑ |
|---|---|---|---|---|---|---|---|---|---|---|
| **Challenge Results** | | | | | | | | | | |
| lungseg2020 (DT1) | 75.06 | 79.74 | 84.34 | 87.06 | 88.72 | 82.98 | 89.80 | 17.73 | 44.04 | 61.15 |
| DCC (DT2) | 72.11 | 76.83 | 82.10 | 86.67 | 87.98 | 81.14 | 87.98 | 7.18 | 45.86 | 62.89 |
| FakeDoctor (DT3) | 56.74 | 75.01 | 80.69 | 84.36 | 84.81 | 76.32 | 84.81 | 5.84 | 47.32 | 64.24 |
| UCIrvine (DT4) | 67.30 | 73.08 | 76.30 | 77.10 | 77.66 | 74.29 | 77.66 | 5.02 | 36.52 | 53.50 |
| MIDILab (DT5) | 60.09 | 65.01 | 68.48 | 69.84 | 69.84 | 66.65 | 69.84 | 2.97 | 41.07 | 58.23 |
| CCCCS (DT6) | 53.29 | 61.19 | 67.57 | 72.25 | 76.00 | 66.06 | 80.61 | 29.10 | 23.15 | 37.60 |
| **Post-Challenge Results** | | | | | | | | | | |
| A1 | 78.92 | 83.98 | 85.13 | 88.44 | 90.94 | 85.48 | 92.91 | 12.11 | 42.57 | 59.71 |
| A2 | 76.38 | 83.49 | 86.90 | 90.25 | 91.32 | 85.67 | 92.06 | 12.43 | 31.23 | 47.60 |
| A3 | 69.77 | 80.68 | 84.58 | 84.81 | 84.81 | 80.93 | 84.81 | 2.37 | 52.68 | 69.01 |

**表格说明**：指标单位 %（FP 级别 0.5/1/2/4/8 下的敏感度、Avg 为排名指标、Max Sensitivity、Avg FP 每例假阳性数、IoU/Dice 为分割参考）。检测赛道：DT1 综合 FROC 最高（82.98）且 Max Sensitivity 最高，但 Avg FP 17.73 全赛道最高；DT5 Avg FP 最低（2.97）但敏感度低；DT3 分割 IoU/Dice 最高（47.32/64.24）但 FROC 不高（置信度校准问题）。赛后 A1/A2 在低 FP（0.5）分别达到 78.92/76.38，A2 在 FP=4 更高（90.25）；A3 Avg FP 2.37、IoU 52.68/Dice 69.01 为全场最高水平的分割。

**Figure 8: Top solutions vs human experts / 前沿方案与人类专家对比**

![Figure 8](https://arxiv.org/html/2402.09372v1/froc_comparison_file.png)

**说明**：各方案 FROC 曲线（虚线）与人类专家（三角；R1、R2 的独立 observer study [36] 数据）。在给定 FP 水平下前两名方案与人类专家相当或更优。

### 检测结果分析

**Figure 6: Statistics of detection confidence / 检测置信度统计**

![Figure 6](https://arxiv.org/html/2402.09372v1/detection_iou_conf_file.png)

**说明**：(a) 每个预测的检测 IoU 与置信度散点图；(b) 无置信度阈值下 TP 的置信度分布；(c) FN 置信度分布；(d) FP 置信度分布。多数方案置信度校准良好（TP 高、FN/FP 低）；DT3 例外——TP 与 FP 置信度都高且难区分，解释了其分割指标高但 FROC 低。

**Figure 7: Statistics of segmentation performance / 分割 IoU 分布**

![Figure 7](https://arxiv.org/html/2402.09372v1/seg_iou_file.png)

**说明**：分割 IoU 箱线图（左：含 FP；右：不含 FP）。含 FP 时 DT1 与 DT6 的 IoU 明显偏低（FP 多）；剔除 FP 后，冠军方案的 IoU 表现良好，说明其优先级是拉满敏感度再通过 FPR 压低 FP 置信度。

**Figure 9: Segmentation performance per category / 各类别分割表现与可视化**

![Figure 9](https://arxiv.org/html/2402.09372v1/seg_vis_file.png)

**说明**：剔除检测 FP 后各方案在四类骨折上的分割 IoU 箱线图 + 两个代表性病例的可视化（GT 红、预测蓝）。buckle 骨折的分割 IoU 总体低于非移位骨折。

**分析要点**：多数方案 TP 置信度高、FN/FP 低；DT3 置信度未校准（TP/FP 都高），解释了高分割指标低 FROC。分割 IoU 含 FP 时被低 IoU 的误报拉低（DT1/DT6），剔除 FP 后优胜方案分割良好——即「高敏感度 + 置信度排序」策略在 FROC 口径下占优。buckle 骨折的分割 IoU 总体低于非移位骨折。

### 内部方法与消融（FracNet+）

**Table IV: Internal rib fracture detection methods / 内部方法与消融**

| Method | 0.5↑ | 1↑ | 2↑ | 4↑ | 8↑ | Avg↑ | Max Sensitivity↑ | Avg FP↓ | IoU↑ | Dice↑ |
|---|---|---|---|---|---|---|---|---|---|---|
| **Internal Baselines** | | | | | | | | | | |
| 3D FCN [75] | 59.58 | 69.10 | 76.03 | 82.71 | 85.18 | 74.52 | 85.18 | 7.96 | 40.37 | 58.49 |
| 3D DeepLab [76] | 63.38 | 71.90 | 79.13 | 86.51 | 88.68 | 77.92 | 88.68 | 7.05 | 41.57 | 60.99 |
| FracNet [36] | 65.68 | 74.40 | 81.63 | 88.81 | 90.28 | 80.16 | 90.28 | 6.21 | 46.87 | 63.79 |
| **Extending FracNet to FracNet+** | | | | | | | | | | |
| FracNet w/ RibSeg (Naive) [37, 38] | 69.90 | 75.96 | 82.52 | 89.50 | 90.58 | 81.69 | 89.65 | 4.91 | 48.69 | 65.77 |
| FracNet w/ RibSeg (Fusion) [37, 38] | 73.56 | 78.22 | 83.86 | 89.92 | 90.77 | 83.27 | 91.29 | 4.34 | 49.59 | 66.81 |
| FracNet w/ STUNet (Random) [39] | 66.20 | 75.04 | 82.40 | 89.46 | 90.94 | 80.81 | 90.83 | 5.89 | 47.15 | 64.10 |
| FracNet w/ STUNet (Pretrained) [39] | 67.42 | 76.05 | 83.17 | 90.14 | 91.17 | 81.59 | 92.17 | 5.32 | 47.72 | 64.72 |
| **FracNet+** | **75.67** | **79.22** | **84.32** | **90.82** | **91.43** | **84.29** | **92.17** | **4.22** | **50.02** | **67.22** |
| **Comparing with Human Experts** | | | | | | | | | | |
| R1 | - | - | - | - | - | - | 79.12 | 1.22 | 46.62 | 63.55 |
| R2 | - | - | - | - | - | - | 75.87 | 0.86 | 35.93 | 52.32 |

**表格说明 / 关键发现**：同一测试集（160 例，比 [36] 多 40 例，因此 FracNet 数值与原论文不同）上的逐步消融：RibSeg 朴素集成主要降 FP（81.69，Max Sens 反而降到 89.65）；点-体素特征融合（83.27，Max Sens 91.29）显著优于朴素集成；STUNet 仅换骨干/预训练提升有限（80.81 / 81.59）；三者合并的 FracNet+ 最好（84.29，Dice 67.22），超过人类 R1/R2 的敏感度与分割，但 Avg FP（4.22）高于人类（1.22 / 0.86）。所有内部方法均为 one-stage、以分割区域平均置信度为 proposal 置信度。

### 分类赛道：方案与结果

**Table V: Solution summary in the classification track / 分类赛道方案汇总**

| Team | 2.5D / 3D | Pretraining | Backbone | Input Resolution | Data Augmentation | Loss | Remarks |
|---|---|---|---|---|---|---|---|
| UCIrvine (CT1) | 3D | No | NoduleNet [77] | 64×64×64 | Random flip, rotation, scaling and transition | Cross-entropy, Dice | Segmentation before classification |
| DCC (CT2) | 3D | Med3D [78] | ResNet50 [42] | 96×96×24 | Random rotation and flip | Cross-entropy | Dilated convolutions [79], auto context [80] |
| DeepBlueAI (CT3) | 3D | No | Custom CNN | 64×64×64 | None | Cross-entropy, Dice | Segmentation before classification, SE [81] |
| CCCCS (CT4) | 3D | No | ResNet18 [42] | 128×128×64 | None | Cross-entropy | Class-weighted loss |

**表格说明**：均为 3D 网络，除 DCC 用 Med3D 预训练外均无预训练；输入分辨率 64³–128×128×64。附录 B 细节：CT1 用 3D UNet（BCE）分割、阈值 0.95、NoduleNet 骨干+3 FC+dropout、log 变换；CT2 3D ResNet-50+空洞卷积+auto-context（CT 与分割掩膜拼接）；CT3 DeepMedic 双通路+3D 全连接 CRF；CT4 3D ResNet-18+类别加权交叉熵（权重为类样本数归一化倒数）。

**Table VI: Rib fracture classification results / 分类赛道结果**

| Method | Metric | BK↑ | DP↑ | ND↑ | SG↑ | Avg↑ |
|---|---|---|---|---|---|---|
| UCIrvine | Prediction-Aware F1 | 0.3514 | 0.5503 | 0.5324 | 0.0833 | 0.3793 |
| UCIrvine | Target-Aware F1 | 0.2114 | 0.5041 | 0.4744 | 0.0714 | 0.3153 |
| UCIrvine | Overall F1 | 0.2063 | 0.4844 | 0.4554 | 0.0690 | **0.3038** |
| DCC | Prediction-Aware F1 | 0.3478 | 0.4869 | 0.5249 | 0.0784 | 0.3595 |
| DCC | Target-Aware F1 | 0.2697 | 0.4693 | 0.4969 | 0.0741 | 0.3275 |
| DCC | Overall F1 | 0.1791 | 0.3790 | 0.3980 | 0.0678 | 0.2560 |
| DeepBlueAI | Prediction-Aware F1 | 0.2500 | 0.6839 | 0.6099 | 0.2500 | 0.4485 |
| DeepBlueAI | Target-Aware F1 | 0.0597 | 0.5550 | 0.4433 | 0.0976 | 0.2889 |
| DeepBlueAI | Overall F1 | 0.0377 | 0.4309 | 0.3857 | 0.0784 | 0.2332 |
| CCCCS | Prediction-Aware F1 | 0.0000 | 0.4356 | 0.7424 | 0.0690 | 0.3117 |
| CCCCS | Target-Aware F1 | 0.0000 | 0.3929 | 0.7143 | 0.0625 | 0.2924 |
| CCCCS | Overall F1 | 0.0000 | 0.2619 | 0.5782 | 0.0625 | 0.2257 |

**表格说明**：按类别与三档 F1 报告（列为 BK、DP、ND、SG 与宏平均 Avg）。DP/ND 相对容易区分，BK 较难，**SG 极差（F1 ~0.06–0.10，预测导向最高 0.25）**；最好的 Overall macro-F1 为 0.3038（UCIrvine，排名指标），总体仅优于随机猜测，远未达到临床应用。

### 分类困难分析

**Figure 10: Examples of rib fracture instances / 骨折实例样例**

![Figure 10](https://arxiv.org/html/2402.09372v1/fig/geometric_difficulty_file.png)

**说明**：每个样例中心裁剪为 $64\times 64\times 64$ 体块，展示方向、形状、外观的显著差异（CNN 对旋转敏感），且体块中不可避免地混入多根肋骨造成背景噪声。

**Figure 11: Size statistics per category / 各类别尺寸分布**

![Figure 11](https://arxiv.org/html/2402.09372v1/shape_variance_file.png)

**说明**：四类骨折的体积（左上）、深度（右上）、高度（左下）、宽度（右下）直方图；类间尺寸差异大且分布互相重叠，进一步加大分类难度。

**分析要点**（§VI-C）：BK 为不完全骨折、隆起表现易漏；DP/ND 为完全骨折且区别在于有无移位，较易区分；SG 定义依赖同一肋骨的 ≥2 处骨折，而所有方案只输入局部 patch，无法判断——导致 SG 的 F1 极低。类别不平衡（Table I）与 3D patch 的方向/形状/外观差异、多肋混入、尺寸分布重叠（Fig. 10、Fig. 11）进一步加大难度。

---

## 关联笔记

### 基于

- [[FracNet]]: 内部基线，FracNet+ 在其骨窗预处理、滑窗推理、后处理流程上扩展。
- [[RibSeg]]: 点云肋骨分割数据集与方法，FracNet+ 点分支的来源与融合先验。
- [[STUNet]] / [[TotalSegmentator]]: 体素分支的预训练骨干与预训练数据（肋标签与 RibFrac 同源，见锐评）。
- [[PointNet++]]: 点分支骨干。

### 对比

- [[SA-FracNet]]: 同为 RibFrac 上的骨折检测/分割框架（对比学习预训练 + SDM 多任务），评测口径与划分不同，数值不可直比。
- [[M2SUXNet]]: RibFrac 自划 55 例测试集的分割方法，OCIO 不同不可直比。
- [[MAPNet]]: 多角度正交投影的私有数据方法，任务设定不同。
- [[RF-DTR]]: 多阶段 DCT token 回归分割，在 RibFrac/GTRefined 上报值。

### 方法相关

- [[点体素融合]]: FracNet+ 核心融合模块。
- [[FROC]]: 检测赛道排名指标。
- [[F1分数]]: 分类赛道评测指标。
- [[假阳性抑制]]: 检测赛道多方案采用的关键环节。
- [[3D U-Net]] / [[3D ResU-Net]] / [[U-Net]]: 挑战方案常见骨干。
- [[滑动窗口推理]] / [[数学形态学]] / [[连通域分析]]: FracNet 预处理与后处理组件。
- [[交并比]] / [[Dice系数]] / [[Dice损失]] / [[交叉熵损失]] / [[特征金字塔网络]] / [[注意力机制]] / [[跳跃连接]] / [[敏感度与特异度]] / [[精确率]]: 评测与网络组件。

### 数据相关

- [[RibFrac]]: 本文发布的挑战赛数据集与基准（官方划分、FROC 协议、原始标注版本）。

---

## 速查卡片

> [!summary] Deep Rib Fracture Instance Segmentation and Classification from CT on the RibFrac Challenge
> - **核心**: RibFrac 挑战赛基准（660 例 CT / 5,304 个肋骨骨折）+ 检测/分类双赛道评测协议；独立贡献 FracNet+
> - **方法**: FracNet+ = 点云肋骨分割 RibSeg（PointNet++）+ 点-体素特征融合 + TotalSegmentator 预训练 STUNet Base
> - **结果**: 检测 DT1 FROC 82.98（人类 79.1% @ 1.005 FP）；FracNet+ FROC 84.29 / Max Sens 92.17 / Dice 67.22；分类最佳 Overall macro-F1 0.3038（SG ~0.07，远不可用）
> - **判决**: 👀 基准与评测口径必读；方法增量有限但「肋骨先验特征融合」思路可借鉴；注意单中心数据、宽松命中阈值与标注排除口径
> - **代码**: 评测代码 https://github.com/M3DV/RibFrac-Challenge ｜ 挑战方案 https://doi.org/10.5281/zenodo.10658441

---

*笔记创建时间: 2026-12-29*

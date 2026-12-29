---
title: "RF-DTR: A Multi-Stage DCT Token Regression Network for Progressive Rib Fracture Mask Refinement"
method_name: "RF-DTR"
authors: [ShouYu Chen, Liang Hu, JunTao Wang, Usman Naseem, ZhongYuan Lai, Qi Zhang]
year: 2025
venue: IJCAI 2025 (Special Track on AI4Tech)
tags: [rib-fracture-detection, 3d-medical-segmentation, frequency-domain-learning, discrete-cosine-transform, token-regression, mahalanobis-regularization, progressive-refinement]
zotero_collection: 图像分割
image_source: local
created: 2026-12-29
---
## 锐评

> **判决**：👀 值得借鉴但需补证。真正值得学的是把「掩膜在 3D [[离散余弦变换|DCT]] token 空间做回归」这件事做成一套可训练的完整管线：8³ patch 的 [[DCT Tokenizer]]、[[Regressor-After-Gating|RAG 门控回归]]、按频带解相关并做尺度归一的 [[马氏距离正则化|Mahalanobis 正则损失]]，以及用 [[跨阶段惩罚]] 把 4 个 ViT 阶段串成渐进精炼。Figure 4 的「不加正则时误差向高频集中」诊断图与 Table 4–7 的验证集消融是全文最扎实的证据；但主文宣称的 SOTA 只相对于作者自行 3D 改造的通用基线成立，未纳入 2022–2024 年的肋骨骨折专用方法（连 Related Work 点名的 [[SA-FracNet]] 都没有比），且数据划分/评测协议未交代、效率叙述与自己的 Table 2 矛盾、无代码。可作为「频域 token 回归 + 频带加权回归损失」的方法参考与复现起点，不能直接当作肋骨骨折分割 SOTA 引用。

### 真正的新意

- **把 2D 的 DCT 掩膜 token 回归搬到 3D 胸 CT**（§3.2–3.3，Fig. 2）：沿袭 [[DCT-Mask]]（CVPR 2021）与 [[PatchDCT]]（ICLR 2022）把实例掩膜编码成紧凑 DCT 向量的思路，但做了三点 3D 化改造——① 体数据 $V$ 与掩膜 $M$ 共用同一个 [[DCT Tokenizer]]（非重叠 $8^3$ patch，$B=8$ 与 3D [[Vision Transformer]] 的 patch 尺寸对齐，使输入 DCT 张量可无缝送入 ViT 投影层，Eq. (1)）；② 用 DCT 直流分量 DCC 给 patch 打 0/1/2 三态门控标签（沿用 PatchDCT 的阈值规则）；③ 任务重组为「先门控、后回归」的 [[Regressor-After-Gating|RAG]]：每个阶段先预测门控状态 $\hat{G}^l$，再对 patch 预测 512 维 DCT 掩膜 token $\hat{\mathcal{F}}^l_M$，回归损失只作用在预测为「部分骨折」的 patch 上（Eq. (3)–(5)）。
- **Mahalanobis 正则回归损失**（§3.3，Eq. (6)–(9)）：针对「[[频率原理]] 下网络偏心低频、L1 回归损失在高频分量上失衡」的问题（Fig. 4(a)），把 L1 换成可学习的白化度量 $(\hat{v}-v)^\top \Sigma^{-1}(\hat{v}-v)$，用 $\Sigma^{-1}=Q\Lambda Q^{-1}$ 同时完成频率间尺度归一（$\Lambda$）与去相关（$Q$），再用 stop-gradient 的自适应权重 $w_i = \mathrm{sg}(|\Delta F_i|/\max\Delta F)$ 把误差大的频率分量压住。相对 PatchDCT/DCT-Mask 只用 L1（论文 §2.3 原话），这是本文最实打实的新增模块。
- **统一跨阶段惩罚**（§3.3，Eq. (10)–(13)）：$d^l$ 为第 $l$ 阶段预测与真值的不确定性/差距，$\psi^l=\max(0,\,d^l-\mathrm{sg}(d^{l-1}))$ 只在「深层不如浅层」时产生惩罚，同时对门控（交叉熵）与回归（$D_M$）两个分支生效；4 个阶段共享同一套 RAG 权重（§3.3）。
- **判断范围**：机制层面是已有组件（DCT tokenizer、ViT 多尺度特征、Mahalanobis 度量学习、stop-gradient 一致性惩罚）的领域组合，并非新原理；新意在 3D 频域 token 化与面向频率不均衡的损失设计。前作与实现细节只依据正文，未核查补充材料 §A–§D 与代码（无公开链接）。

### 最强证据

- **主结果（Table 1、Table 3）**：在两个数据集、检测（Se./Sp./F1）与分割（IoU/Dice）全部 10 个指标上均为最优。官方 RibFrac 上 F1 0.699 vs 次优 PatchDCT 0.626（+7.3pt）、Dice 0.760 vs 次优 DCTNet 0.741（+1.9pt）；RibFrac-GTRefined 上 F1 0.714 vs PatchDCT 0.630（+8.4pt）、Dice 0.787 vs PatchDCT 0.767（+2.0pt）。分割 Dice 领先幅度（约 +2pt）小于检测 F1 领先幅度，且全部来自作者自述划分与自实现基线（§4.2 明言 DCTNet/DCT-Mask/PatchDCT 是作者做 3D 适配）。
- **最有说服力的机制证据是 Fig. 4 + Table 5**：编码器为 Transformer-CNN 混合结构时，不加正则的朴素 DCT 回归在训练中误差逐渐向高频段集中（Fig. 4(a)），加马氏正则后误差在 0–512 个 DCT 频率分量上分布均衡（Fig. 4(b)）；验证集 F1 0.674→0.693、Dice 0.701→0.746（Table 5，Min-Max 权重）。这直接支撑「频域正则改善高频学习」的核心主张，比主表数字更难被基线复现质量扭曲。
- **受控的域组合实验（Table 4）**：在同一模型内比较输入/输出域，S→S 0.513/0.524（F1/Dice）vs F-8-Norm→F-8-RAG 0.671/0.702，约 +15.8 F1 / +17.8 Dice；而空间输入 + DCT 输出若只用 L1（S→F-8）崩到 0.303/0.302，加上 RAG 后回到 0.653/0.691——说明「DCT token 输出必须配门控/RAG 与合适损失」而非单纯换输出空间就有效。
- **多阶段与惩罚（Table 6、Table 7）**：4 阶段共享权重下最优配置 2,3,4 阶段（0.693/0.751）略优于全 4 阶段（0.690/0.747）；跨阶段惩罚同时作用于门控与回归时 0.693/0.751→0.708/0.770（Dice +1.9pt），单独惩罚回归、单独惩罚门控效果更弱。作者也如实承认阶段数增益非单调。

### 关键缺口与适用边界

1. **SOTA 主张的基线覆盖不足，且关键基线为自实现**：对比集合只有 FracNet、UNETR、UNETR++（通用 3D 分割骨干）与 DCTNet、DCT-Mask、PatchDCT（频域/掩膜 token 方法），没有 CCE-Net（2022）、[[SA-FracNet]]（TMM 2023）、[[MAPNet]] 等肋骨骨折专用工作——尽管 §2.1 点名了 SA-FracNet 和 CCE-Net。DCT-Mask 的 Dice 仅 0.339 / F1 0.301，显著弱于其它所有方法，很可能是作者 3D 重实现未调好；这让「噪声域方法普遍优于空间域方法（除 DCT-Mask）」与「Ours vs F 族」的差距都建立在一个偏弱的参照上。这是**证据不足**，不是已证伪；若作者能证明是 3D 适配的固有问题则另当别论，主文未给依据（§4.2 只指向补充 §C）。
2. **评测口径与数据划分未交代**（§4.1–4.2）：主文只说使用公开 RibFrac 数据集，没有写 train/val/test 样本数；Table 4–7 用「validation set」，Table 1–3 只写「RibFrac」与「RibFrac-GTRefined」，是否为官方 160 例 test 无法确认。GTRefined 是作者用 RibSeg v2 肋标注重构的自建版本（§D，本次未读），既改训练也改评测，与其它论文（如 [[SA-FracNet]] 的 80 例子划分、[[M2SUXNet]] 的 55 例自划集、官方 160 例）自报 Dice 不能直接排名；且「more challenging RibFrac-GTRefined」的说法与表中数值相悖——GTRefined 让 PatchDCT 的 Dice 从 0.694 升到 0.767、Ours 从 0.760 升到 0.787（FracNet/UNETR/UNETR++ 基本不变），更像是修正标注抬升了频域 token 回归方法的天花板而非难度更高（与概念笔记 [[RibFrac]] 中「标注版本导致 Dice 不可跨论文比较」一致）。
3. **效率叙述与 Table 2 自相矛盾**（§4.3 末段）：正文称「encoder-only 架构与共享 DTR 显著降低参数量」，但 Table 2 中 Ours 参数量 21.50M 是六个方法里最大的（UNETR 19.50M、PatchDCT 20.60M、UNETR++ 9.06M、FracNet 1.40M）；FLOPs 17.50B 只比 UNETR/DCTNet（27.62B）和 PatchDCT（27.76B）低，与 UNETR++ 的 17.49B 持平。可以说比 UNETR/DCTNet 类基线省算力，但「降参数量」不被本文数据支持。
4. **「模仿临床标注 / 提升可解释性」是叙事而非被测量的性质**：Fig. 5 只展示早/中/晚训练期各阶段掩膜的定性变化，没有阶段间 IoU 单调性的定量统计，也没有与放射科医生标注流程/阅读时间的对照；Table 6 中全 4 阶段反低于 2,3,4 阶段，与「逐级更精细」的线性叙事有出入。跨阶段惩罚约束的是深层 $d^l \le d^{l-1}$，本质上是深浅一致性正则，不等于可解释性。
5. **消融不完整 / 记号含混**：Table 5–7 是在验证集上分别对损失、阶段数、惩罚分支做的消融，但没有一个「最终配置逐项去掉模块」的总表；Table 4 与最终模型的关系（哪些是 F-8-Norm/F-8-RAG 的最终选择）要看补充。公式上：Eq. (9) 写作 $w^\top \Lambda$（按 Eq. (8) $w$ 是逐分量权重，应为 $\operatorname{diag}(w)\Lambda$ 或 $w\odot\Lambda$ 的形式）；Eq. (8) 的 $\max(\Delta F)$ 未写明是 $\max_i|\Delta F_i|$；Eq. (5) 中 $\hat{\mathcal{G}}_{\mathrm{PF}}$ 的集合定义原文写作 $\{p \mid \hat{G}^l_p = 1,\, G^l_p \in \hat{\mathcal{G}}^l\}$，符号含混；DCT-II 归一化约定与门控阈值 $B^2/\sqrt{2}$ 的来历指向补充 §B，本次未核实。这些属于写作/记号问题，不改变方法核心，但会影响复现。
6. **缺少方差与开源**：全文单一数值，无随机种子重复、无显著性检验；无代码/权重/数据划分链接（检索 IJCAI 页面与标题未找到 GitHub/arXiv 版本）；硬件、推理耗时未报告。复现只能依赖补充材料。

### 潜在改进方向

1. 在官方 RibFrac 160 例 test 上与 FracNet、[[SA-FracNet]]、CCE-Net 等肋骨专用方法按同一评测协议复评，并公开代码、权重与 GTRefined 构建脚本。
2. 拆解 GTRefined 的增益来源（标注修正 vs 评测口径），给出标注版本 × 划分的敏感性分析；报告多随机种子均值/方差。
3. 给最终配置补一张逐项消融总表：w/o DCT tokenizer、w/o RAG、w/o 马氏正则、w/o 跨阶段惩罚、w/o 共享权重，并把 Table 4 的 F-8/F-16 选择过程与最终配置对齐。
4. 修正损失记号（$w\odot\Lambda$ 或 $\operatorname{diag}(w)\Lambda$），并给出 $\Sigma$ 的参数化方式（如 Cholesky 保证 SPD）与不同自适应权重、L1/smooth-L1 的公平对比。
5. 把可解释性主张变成可检验指标：阶段间 IoU/置信度单调性、与放射科医生逐级标注过程的对照研究。
6. 明确推理 stride、显存/推理耗时，与 UNETR++ 等轻量模型做公平效率比较。

### 可复现性评估

- [ ] 代码开源：正文无代码/项目主页链接，公开检索未找到实现
- [x] 预训练模型：明确为随机初始化训练 200 轮，无外部预训练权重依赖
- [x] 训练细节完整（主文）：64³ patch、骨窗 W=1200/L=400 HU、min-max 到 [-1,1]、spacing 0.6³、AdamW、lr 1e-4、batch 4 × 梯度累积 2、200 epochs、$\alpha=0.3,\beta=0.1$、每例 8 patch（4 骨折 + 4 健康，对称区与脊柱采样）；ViT 宽度/$d_{model}$、硬件与数据划分指向补充 §C（未读）
- [x] 数据集可获取：RibFrac 公开可下载；RibFrac-GTRefined 需按补充 §D 自行构建，主文未说明是否发布

---

## 元信息

| 项目 | 内容 |
|------|------|
| 机构 | 同济大学（ShouYu Chen, Liang Hu, JunTao Wang, Qi Zhang）；麦考瑞大学（Usman Naseem）；上海 Ballsnow Intelligent Technology Co. Ltd（ZhongYuan Lai） |
| 日期 | IJCAI-25（2025 年 8 月），Special Track on AI4Tech，pp. 9149–9157 |
| 通讯作者 | Liang Hu（lianghu@tongji.edu.cn） |
| 项目主页 | 正文未提供 |
| 对比基线 | [[FracNet]]、[[UNETR]]、[[UNETR++]]、[[DCTNet]]、[[DCT-Mask]]、[[PatchDCT]] |
| 链接 | [IJCAI Proceedings PDF](https://ijcai.org/proceedings/2025/1017.pdf) ｜ [Proceedings 页面](https://ijcai.org/proceedings/2025/1017) |
| 阅读范围 | 正文 9 页全部（Abstract、§1–§5、Fig. 1–5、Table 1–7、Eq. (1)–(14)）；补充材料（§A–§D、Fig. S1）未获取、未阅读 |

---

## 一句话总结

> 把 3D CT 子体积与骨折掩膜都转成 DCT token，用四阶段 ViT 特征做「门控→token 回归」并配马氏正则损失与跨阶段惩罚，逐级精炼肋骨骨折分割掩膜。

---

## 核心贡献

1. **频域诊断**：用 [[UMAP]] 对比体素特征与 DCT 特征的类别可分性（Fig. 1），并指出已有肋骨骨折模型存在「高频学习不足」的问题（Fig. 4(a)）。
2. **仅编码器的 DCT token 回归网络**：提出完全在频域运行的 encoder-only 框架（[[DCT Tokenizer]] + 多阶段 RAG），把骨折实例分割重新表述为 patch 级 DCT token 回归。
3. **Mahalanobis 正则化**：用可学习白化度量替代 L1，做频率间尺度归一与去相关，并以 stop-gradient 自适应权重关注高频误差。
4. **统一跨阶段惩罚**：以 stop-gradient 条件惩罚约束相邻阶段的 gating 与 regressor，使深层阶段预测更准，并声称提升决策透明度。
5. **实验验证**：在 RibFrac 与自建的 RibFrac-GTRefined 上，检测与分割指标全面超过所比较的空间域/频域基线。

---

## 问题背景

### 要解决的问题
肋骨骨折病灶「小、空心、几何不规则」，在 3D CT 体数据中占比极小、正样本稀疏；任务被形式化为滑动窗口下的 3D 实例分割：训练集 $\mathcal{D}=\{(\mathcal{V}_i, \mathcal{M}_i)\}_{i=1}^N$，$\mathcal{V}_i \in \mathbb{R}^{D\times H\times W}$ 为 CT 子体积，$\mathcal{M}_i \in \{0,1\}^{D\times H\times W}$ 为体素级骨折掩膜；推理时输入 $\mathcal{V}_i$ 输出逐体素骨折概率掩膜 $\hat{\mathcal{M}}_i$（§3.1，Fig. 2(a)）。

### 现有方法的局限
- 以 FracNet 为代表的体素/空间域方法（滑窗 + [[3D U-Net]] 变体 patch-wise 学习）没有利用骨折在频域上的特性。
- 深度网络（DNN/CNN/Transformer）对高频信息不敏感（[[频率原理]]，§1、§2.2），而 CT 中的细微结构主要体现为高频信号；Fig. 3(a) 与 Fig. 4(a) 从经验上展示了这一点。
- 生成式单类异常检测可能高保真重建 OOD 样本导致漏检；语义分割方法对空间细节的捕捉有限（§1）。
- 已把掩膜编码为 DCT 向量的 DCT-Mask / PatchDCT 只依赖 L1 损失，忽略了频域的尺度与相关性等性质（§2.3）。

### 本文的动机
- Fig. 1 的经验分析显示：完整 DCT 特征比体素特征更能区分正常与骨折样本，且 DCT 频谱的三个子频段可分性各不相同，因此应按频率感知建模。
- 临床医生手工勾画小/空心骨折是「逐轮精炼」的过程；作者希望网络的多阶段输出与跨阶段惩罚能复现这种渐进式标注流程，从而兼顾质量与可解释性。

**Figure 1: UMAP 可视化——频域特征比体素特征更可分**

![[RF-DTR_fig1_umap_frequency_separability.png]]

**说明**: 左上为带绿色骨折标注的 CT 切片；右上两幅分别为「Complete Voxel Fea.」与「Complete DCT Fea.」的 UMAP 散点（蓝=Normal，红=Fracture）。下方将完整 DCT 频谱按频率分为 1st / 2nd / 3rd Segment 三段分别做 UMAP：三个子频谱的可分性不同，高频段（3rd Segment）的骨折/正常分离更明显。作者据此提出频率感知建模的动机（细节在补充 §A）。

---

## 方法详解

### 模型架构

RF-DTR（Rib Fracture DCT Token Regression）采用 **encoder-only + 多阶段 token 回归** 架构（Fig. 2(a)）：

- **输入**：滑动窗口裁出的 3D CT 子体积 $\mathcal{V} \in \mathbb{R}^{64\times 64\times 64}$（骨窗归一化后）
- **Token 化**：[[DCT Tokenizer]] 把 $\mathcal{V}$ 与掩膜 $\mathcal{M}$ 各自切成非重叠 $8^3$ patch 并做 3D [[离散余弦变换|DCT-II]]，得到频域张量 $\mathcal{F}_V$（输入）与 $\mathcal{F}_M$（回归目标）
- **Backbone**：通用 3D [[Vision Transformer]] 编码器（4 个阶段），输出逐阶段层级特征 $\mathbf{h}^1,\mathbf{h}^2,\mathbf{h}^3,\mathbf{h}^4 = \mathrm{ViT}(\mathcal{F}_V)$，$\mathbf{h}^l \in \mathbb{R}^{B^3 \times d_{model}}$，$B^3 = 512$ 个 token
- **核心模块**：每个阶段接一个共享权重的 **DCT Token Regressor**（[[Regressor-After-Gating|RAG 机制]]：S-Conv3D 提特征 → Gating 头预测三态标签 $\hat{\mathcal{G}}^l$ → Regressor 头预测 patch 的 DCT token $\hat{\mathcal{F}}^l_M$）
- **训练目标**：门控交叉熵 $\mathcal{L}_{Gat}$ + 马氏正则回归损失 $\mathcal{L}_M$ + 跨阶段惩罚 $\Psi$
- **输出**：预测的 DCT 掩膜 token 经逆变换（Fig. 2(b) 中 "Recon. / iDCT"）重建为 3D 骨折掩膜
- **总参数**：21.50 M；FLOPs 17.50 B（Table 2）

**Figure 2: 方法总览（四部分）**

![[RF-DTR_fig2_framework.png]]

**说明**:
- **(a) Encoder-only Frequency Token Regression Network**: 3D 子体积 → [[DCT Tokenizer]] 得频域 token → General Vision Encoder 的 4 个阶段输出 $\mathbf{h}^1..\mathbf{h}^4$ → 每阶段接共享的 DCT Token Regressor 输出 $\hat{\tau}^1..\hat{\tau}^4$（示意为渐进清晰的掩膜）。
- **(b) DCT Token Regressor**: $\mathbf{h}^l$ → Reshape → S-Conv3D → [[Regressor-After-Gating|RAG]]：Gating 输出 $\hat{\mathcal{G}}^*$，Regressor 输出 DCT tokens $\hat{\mathcal{F}}^*_M$；下方示意 [[马氏距离正则化]] 与经 SG 阻断后 iDCT 重建（Recon.）。
- **(c) DCT Tokenizer**: CT/Mask Patches → DCT → DCT Tensors（$8\times 8$ 网格示意）→ Flatten 成 DCT Tokens $\mathcal{F}$，经 Labeler 由 DCC 生成门控标签（"Gat. Labels"，如 01011101）。
- **(d) Unified Cross-Stage Penalty**: 三行公式即 Eq. (10)–(13) 的示意版本（$d^l = f_{Unc}(\hat{\tau}^l,\tau)-\mathrm{SG}(f_{Unc}(\hat{\tau}^{l-1},\tau))$，$\psi^l$ 条件非负，$\Psi=\sum_{l=2}^L\psi^l/(L-1)$）。

### 核心模块

#### 模块 1: [[DCT Tokenizer]]（§3.2，Fig. 2(c)，Eq. (1)）

**设计动机**：借鉴 JPEG 压缩标准与 DCT-Mask/PatchDCT，把空间 patch 投影到频域；$B=8$ 与 3D ViT 的 patch 尺寸一致，使 DCT 张量无需改结构即可送入 ViT 投影层，并使任务变成 patch 级回归。

**具体实现**：
- 对 $t \in \{\mathcal{V}, \mathcal{M}\}$，先沿三个维度切成不重叠 patch：$\mathcal{B}_t = \mathrm{Patchify}(t)$（Eq. (1)），$B=8$。
- 每个 patch 做 DCT-II 编码：$\mathcal{F}_t = \mathrm{DCT\text{-}II}(\mathcal{B}_t)$（细节在补充 §B）。
- 回归目标为逐 patch 的 DCT 掩膜 token $\mathcal{F}_M = \{\mathcal{F}_{M,p}\}_p$，$p=(x,y,z)$ 为三个轴的 patch 索引。

**门控标签定义**（沿用 PatchDCT）：每个 patch 标为状态 0/1/2（无骨折 / 部分骨折 / 完全骨折），由 DCT 张量的直流分量 DCC（反映整体强度）判定：DCC 为 0 → 状态 0；DCC 为 $B^2/\sqrt{2}$ → 状态 2；其余 → 状态 1。所有 patch 的状态集合记为 $\mathcal{G}=\{\mathcal{G}_p\}_p$。

##### 公式1: [[DCT Tokenizer|体数据/掩膜的 Patch 化]]

$$
\mathcal{B}_t = \operatorname{Patchify}(t) \in \mathbb{R}^{\frac{D}{B}\times\frac{H}{B}\times\frac{W}{B}\times B\times B\times B}, \quad t \in \{\mathcal{V}, \mathcal{M}\}
$$

**含义**: 把 3D 子体积或掩膜沿三个轴切成非重叠立方 patch，随后每个 patch 做 DCT-II 得到 $\mathcal{F}_t=\operatorname{DCT\text{-}II}(\mathcal{B}_t)$。

**符号说明**:
- $D,H,W$: 子体积三个方向的体素尺寸（实验为 $64^3$）
- $B$: patch 边长，设为 8（与 JPEG 标准及 3D ViT patch 尺寸对齐）

#### 模块 2: 多阶段 Token 预测与 [[Regressor-After-Gating|RAG]]（§3.3，Fig. 2(b)，Eq. (2)–(5)）

**设计动机**：单用最深特征 $\mathbf{h}^4$ 预测会导致复杂边界处模糊，因此用多阶段共享权重模块逐级预测，让深层特征成为浅层的条件编码。

**具体实现**：
- 每阶段先把 $\mathbf{h}^l$ 变形回空间维度：$\bar{\mathbf{h}}^l = \mathrm{Reshape}(\mathbf{h}^l) \in \mathbb{R}^{d_{model}\times B\times B\times B}$（Eq. (2)）。
- 用堆叠 3D 卷积（S-Conv3D）提特征：$\mathbf{h}^l_{share} = \mathrm{S\text{-}Conv3D}(\bar{\mathbf{h}}^l)$。
- RAG 分两步：门控头 $\hat{\mathcal{G}}^l = \mathrm{Conv3D}(\mathbf{h}^l_{share}) \in \mathbb{R}^{\frac{D}{B}\times\frac{H}{B}\times\frac{W}{B}}$（Eq. (3)）；回归头 $\hat{\mathcal{F}}^l_M = \mathrm{Conv3D}(\mathbf{h}^l_{share}) \in \mathbb{R}^{\frac{D}{B}\times\frac{H}{B}\times\frac{W}{B}\times B^3}$（Eq. (4)），最后一维是被展平的 $B^3$ 维 DCT token。
- 单阶段损失（Eq. (5)）：门控交叉熵在全部 patch 上平均；回归损失只在被预测为部分骨折的 patch 集合 $\hat{\mathcal{G}}_{\mathrm{PF}}$ 上平均。
- **共享权重**：4 个阶段的 RAG 模块共享权重，因为各阶段特征 $\mathbf{h}^l$ 具有相同空间尺度与相同回归目标。

##### 公式2: [[Regressor-After-Gating|层级特征的空间还原]]

$$
\bar{\mathbf{h}}^l = \operatorname{Reshape}(\mathbf{h}^l) \in \mathbb{R}^{d_{model}\times B\times B\times B}
$$

**含义**: 把第 $l$ 阶段 ViT 输出的 token 序列还原为 3D 空间特征图，以便用 3D 卷积回归。

**符号说明**:
- $\mathbf{h}^l \in \mathbb{R}^{B^3\times d_{model}}$: 第 $l$ 阶段 ViT 隐藏特征，$l\in\{1,2,3,4\}$
- $d_{model}$: ViT patch 向量维度

##### 公式3: [[Regressor-After-Gating|门控输出]]

$$
\hat{\mathcal{G}}^l = \operatorname{Conv3D}(\mathbf{h}^l_{share}) \in \mathbb{R}^{\frac{D}{B}\times\frac{H}{B}\times\frac{W}{B}}
$$

**含义**: 对提特征后的 $\mathbf{h}^l_{share}=\operatorname{S\text{-}Conv3D}(\bar{\mathbf{h}}^l)$ 用 3D 卷积预测每个 patch 的三态门控标签。

**符号说明**:
- $\mathbf{h}^l_{share}$: 堆叠 3D 卷积（S-Conv3D）提取的共享特征
- $\hat{\mathcal{G}}^l$: 第 $l$ 阶段门控预测（patch 粒度）

##### 公式4: [[Regressor-After-Gating|DCT 掩膜 token 输出]]

$$
\hat{\mathcal{F}}^l_M = \operatorname{Conv3D}(\mathbf{h}^l_{share}) \in \mathbb{R}^{\frac{D}{B}\times\frac{H}{B}\times\frac{W}{B}\times B^3}
$$

**含义**: 对每个 patch 回归出 $B^3$ 维 DCT 掩膜 token（最后一维为展平的立方 DCT 结构）。

**符号说明**:
- $\hat{\mathcal{F}}^l_M$: 第 $l$ 阶段预测的 DCT 掩膜 token 张量
- $B^3$: 单个 $B\times B\times B$ patch 的 DCT 系数个数（$B=8$ 时为 512）

##### 公式5: 单阶段层级损失

$$
\mathcal{L}^l = \frac{\sum_p \mathcal{L}_{\mathrm{Gat}}(\hat{G}^l_p, G_p)}{|\mathcal{G}|} + \frac{\sum_{p \in \hat{\mathcal{G}}_{\mathrm{PF}}} \mathcal{L}_{\mathrm{Reg}}(\hat{v}^l_p, v_p)}{|\hat{\mathcal{G}}_{\mathrm{PF}}|}
$$

**含义**: 门控损失在全部 patch 上平均；回归损失只在预测为部分骨折的 patch 上平均。

**符号说明**:
- $\mathcal{L}_{\mathrm{Gat}}$: 门控交叉熵损失
- $\mathcal{L}_{\mathrm{Reg}}$: 回归损失（由后文马氏正则损失实例化）
- $\hat{v}^l_p = \operatorname{vec}(\hat{\mathcal{F}}^l_p)$、$v_p = \operatorname{vec}(\mathcal{F}_p)$: patch $p$ 上展平后的预测/真值 DCT token
- $\hat{\mathcal{G}}_{\mathrm{PF}}$: 被判为部分骨折的 patch 索引集合（原文定义符号含混，见锐评）

#### 模块 3: [[马氏距离正则化|Mahalanobis 正则回归损失]]（§3.3，Eq. (6)–(9)）

**设计动机**：Fig. 4(a) 表明朴素 Transformer-CNN 混合结构对低频信号过度敏感，L1 回归损失在高频分量上失衡；需要同时做频率间尺度归一与特征去相关。

**具体实现**：
- 用可学习的对称正定矩阵 $\Sigma \in \mathbb{R}^{B^3\times B^3}$ 定义马氏距离（Eq. (6)）。
- 对其逆做分解 $\Sigma^{-1}=\mathbf{Q}\Lambda\mathbf{Q}^{-1}$（Eq. (7)）：$\mathbf{Q}$ 正交（旋转），$\Lambda$ 对角（缩放）。
- 把预测-真值差异 $\Delta v=\hat{v}^l_p-v_p$ 投影到正定锥：$\Delta F = \Delta v^\top \mathbf{Q}$；用 stop-gradient 构造自适应权重 $w_i=\mathrm{sg}(|\Delta F_i|/\max(\Delta F))$（Eq. (8)）。
- 得到马氏正则损失（Eq. (9)，$l$ 与 $p$ 省略）；文中称其兼顾尺度归一与去相关，缓冲 L1 在频率敏感任务上的局限。

##### 公式6: [[马氏距离正则化|马氏距离]]

$$
D_M(\hat{v}^l_p, v_p) = \sqrt{(\hat{v}^l_p - v_p)^{\top}\Sigma^{-1}(\hat{v}^l_p - v_p)}
$$

**含义**: 在学习到的度量 $\Sigma^{-1}$ 下衡量预测与真值 DCT token 的差距，取代 L1。

**符号说明**:
- $\Sigma \in \mathbb{R}^{B^3\times B^3}$: 可学习的对称正定矩阵

##### 公式7: [[马氏距离正则化|逆协方差分解]]

$$
\mathbf{Q}\Lambda\mathbf{Q}^{-1} = \Sigma^{-1}
$$

**含义**: 把 $\Sigma^{-1}$ 分解为正交旋转 $\mathbf{Q}$ 与对角缩放 $\Lambda$，使损失可分开做去相关与尺度归一。

**符号说明**:
- $\mathbf{Q} \in \mathbb{R}^{B^3\times B^3}$: 正交矩阵（旋转）
- $\Lambda$: 对角矩阵（缩放）

##### 公式8: 自适应频率权重

$$
w_i = \operatorname{sg}\!\left(\frac{|\Delta F_i|}{\max(\Delta F)}\right), \quad i \in [1, B^3]
$$

**含义**: 按投影后各频率分量误差的相对大小生成权重，stop-gradient 不回传梯度；误差大的分量权重更大。

**符号说明**:
- $\Delta F = \Delta v^{\top}\mathbf{Q}$: 投影到正定锥后的 token 差异，$\Delta v = \hat{v}^l_p - v_p$
- $\operatorname{sg}(\cdot)$: [[停止梯度]] 操作

##### 公式9: [[马氏距离正则化|马氏正则回归损失]]

$$
\mathcal{L}_M(\hat{v}, v) = \sqrt{\Delta v^{\top}\mathbf{Q}\left(w^{\top}\Lambda\right)\mathbf{Q}^{-1}\Delta v}
$$

**含义**: 把自适应权重与尺度/旋转分解结合后的最终回归损失（原文省略 $l,p$）。

**符号说明**:
- $w$: Eq. (8) 的自适应权重向量（原文写作 $w^\top\Lambda$，逐频率加权含义见锐评）

**Figure 4: 马氏正则对 DCT 频域误差分布的影响**

![[RF-DTR_fig4_mahalanobis_frequency_error.png]]

**说明**: 横轴为骨折掩膜的 DCT 频率分量（0→500，从低频到高频），纵轴为 epoch（约 0–90），颜色为归一化误差。(a) 无正则（Naive DCT）时误差在训练中逐渐集中到高频分量；(b) 加马氏正则后误差分布在整个频带上更均衡、更稳定。

#### 模块 4: [[跨阶段惩罚]]（§3.3，Fig. 2(d)，Eq. (10)–(14)）

**设计动机**：约束深层阶段输出比浅层更准确，鼓励渐进式精炼，并与医生逐级标注的过程对应。

**具体实现**：
- 不确定性函数 $f_{Unc}$ 度量各阶段预测与共享真值的差距（Eq. (10)）：对回归器实例化为 $D_M$（Eq. (6)），对门控器实例化为交叉熵。
- 相邻阶段惩罚（Eq. (11)）：只有当 $d^l_p > d^{l-1}_p$ 时罚 $d^l_p - \mathrm{sg}(d^{l-1}_p)$，否则为 0——即浅层用 stop-gradient，只推动深层改进。
- 阶段 $l \ge 2$ 的回归惩罚在「连续两阶段都判为部分骨折」的 patch 集合 $\mathcal{G}^+$ 上平均（Eq. (12)）；门控惩罚 $\psi^l_{\mathcal{G}}$ 在全 patch 上用交叉熵类似计算。
- 总惩罚为所有阶段与两分支的平均之和（Eq. (13)）；总损失 $\mathcal{L}_{\mathrm{Overall}}=\mathcal{L}_{\mathrm{Gat}}+\alpha\mathcal{L}_M+\beta\Psi$（Eq. (14)），$\alpha=0.3,\beta=0.1$。

##### 公式10: [[跨阶段惩罚|阶段不确定性]]

$$
d^l_p = f_{\mathrm{Unc}}(\hat{\tau}^l_p, \tau_p), \quad \tau \in \{\mathcal{G}, \mathcal{F}_M\}
$$

**含义**: 度量第 $l$ 阶段在位置 $p$ 的预测与共享真值之间的差距，同时适用于门控与回归。

**符号说明**:
- $f_{\mathrm{Unc}}$: 不确定性函数；回归用 $D_M$（Eq. (6)），门控用交叉熵
- $\hat{\tau}^l_p, \tau_p$: 预测值与真值

##### 公式11: [[跨阶段惩罚|相邻阶段条件惩罚]]

$$
\psi^l_p = \begin{cases} d^l_p - \operatorname{sg}(d^{l-1}_p), & \text{if } d^l_p > d^{l-1}_p \\ 0, & \text{otherwise} \end{cases}
$$

**含义**: 只有深层阶段误差比浅层大时才产生惩罚，且浅层项不接收梯度。

**符号说明**:
- $d^{l-1}_p$: 上一阶段差距，被 stop-gradient 隔离

##### 公式12: [[跨阶段惩罚|阶段回归惩罚]]

$$
\psi^l_{\mathcal{M}} = \frac{\sum_{p\in\mathcal{G}^+}\psi^l_{\mathcal{M},p}}{|\mathcal{G}^+|}
$$

**含义**: 回归分支在第 $l$ 阶段的惩罚项，在连续两阶段均判为部分骨折的 patch 集合 $\mathcal{G}^+$ 上平均。

**符号说明**:
- $\mathcal{G}^+$: 连续两阶段均预测为部分骨折的有效位置集合，$|\mathcal{G}^+|$ 为其基数

##### 公式13: [[跨阶段惩罚|总跨阶段惩罚]]

$$
\Psi = \frac{1}{L-1}\sum_{l=2}^{L}\left(\psi^l_{\mathcal{G}} + \psi^l_{\mathcal{M}}\right)
$$

**含义**: 对所有相邻阶段（$l\ge 2$）的门控惩罚与回归惩罚求和后取平均。

**符号说明**:
- $L$: 阶段总数（实验为 4）
- $\psi^l_{\mathcal{G}}$: 门控分支的对应惩罚（全 patch 交叉熵）

##### 公式14: 总体损失

$$
\mathcal{L}_{\mathrm{Overall}} = \mathcal{L}_{\mathrm{Gat}} + \alpha\mathcal{L}_M + \beta\Psi
$$

**含义**: 门控交叉熵 + 马氏正则回归 + 跨阶段惩罚的组合目标。

**符号说明**:
- $\alpha,\beta$: 权重系数，实验取 $\alpha=0.3,\beta=0.1$
- $\mathcal{L}_{\mathrm{Gat}}$: 门控交叉熵损失；$\mathcal{L}_M$: 马氏正则回归损失；$\Psi$: 跨阶段惩罚

---

## 实验

### 数据集

| 数据集 | 规模 | 特点 | 用途 |
|--------|------|------|------|
| [[RibFrac]] | 公开 RibFrac Challenge 数据集（主文未给划分样本数） | 原始肋骨骨折标注较粗、空心/小病灶为主；官方划分 train 420 / val 80 / test 160（概念笔记口径，本文未写） | 训练/验证/测试（Table 1–3） |
| [[RibFrac-GTRefined]] | 作者用 RibSeg v2 肋骨标注修正 RibFrac 后自建（补充 §D） | 降低标注噪声、更好反映真实临床骨折形态 | 训练/验证/测试（Table 1–3） |

预处理（§4.1）：滑窗 patch 尺寸 $64\times 64\times 64$（沿袭 FracNet）；骨窗归一化 window width = 1200 HU、window level = 400 HU；CT 强度 min-max 线性缩放到 $[-1,1]$；训练 patch 空间增广（随机扰动、翻转、轴置换）；spacing 统一设为 $(0.6,0.6,0.6)$（体素 0.6³ mm³）。

### 实现细节

- **架构**：DCT token regressor + 4 阶段 ViT encoder（随机初始化）
- **优化器**：AdamW，学习率 $1\times10^{-4}$，训练 200 epochs
- **Batch Size**：4，梯度累积因子 2
- **损失权重**：$\alpha=0.3$，$\beta=0.1$
- **采样**：每例采 8 个 patch，正负平衡；骨折 patch 围绕病灶质心抽取，健康 patch 从与骨折位置对称的区域及脊柱抽取
- **推理**：验证/测试使用固定步长的[[滑动窗口推理]]（步长数值在补充）
- **指标**：检测用 Se./Sp./F1（沿用 FracNet 流程）；分割用 IoU / Dice；效率用 FLOPs
- **硬件**：主文未报告
- **公平性说明**：DCTNet、DCT-Mask、PatchDCT 原本为 2D 方法，作者自行做了 3D 适配（§4.2，细节在补充 §C）

### 主要结果（§4.3）

- 检测：两个数据集 F1 最优（0.699 / 0.714），GTRefined 上领先 PatchDCT +8.4pt。
- 分割：IoU/Dice 全最优（RibFrac 0.613/0.760，GTRefined 0.649/0.787）。
- 计算复杂度：FLOPs 17.50B 与 UNETR++ 持平，低于 UNETR/DCTNet/PatchDCT；参数量 21.50M 最大。
- 作者结论：「频域方法（除 DCT-Mask）普遍比空间域方法 F1 高」；在 GTRefined 上差距拉大，说明方法对复杂解剖更鲁棒。

**Table 1: 检测定量对比（RibFrac / RibFrac-GTRefined）**

| Family | Method | RibFrac Se. (↑) | Sp. (↑) | F1 (↑) | RibFrac-GTRefined Se. (↑) | Sp. (↑) | F1 (↑) |
|--------|--------|-----------------|---------|--------|----------------------------|---------|--------|
| 𝒮 | [[FracNet]] | 0.820 | 0.901 | 0.580 | 0.780 | 0.892 | 0.473 |
| 𝒮 | [[UNETR]] | 0.861 | 0.969 | 0.610 | 0.853 | 0.971 | 0.513 |
| 𝒮 | [[UNETR++]] | 0.864 | 0.903 | 0.609 | 0.831 | 0.912 | 0.526 |
| ℱ | [[DCTNet]] | 0.860 | 0.973 | 0.614 | 0.855 | 0.930 | 0.516 |
| ℱ | [[DCT-Mask]] | 0.579 | 0.999 | 0.312 | 0.580 | 0.998 | 0.301 |
| ℱ | [[PatchDCT]] | 0.855 | 0.967 | 0.626 | 0.841 | 0.932 | 0.630 |
| — | **Ours** | **0.876** | **0.981** | **0.699** | **0.881** | **0.982** | **0.714** |

**说明**: 𝒮 空间域模型，ℱ 频域模型；加粗为最优，下划线为次优（RibFrac 次优：Se. UNETR++ 0.864、Sp. DCTNet 0.973、F1 PatchDCT 0.626；GTRefined 次优：Se. DCTNet 0.855、Sp. UNETR 0.971、F1 PatchDCT 0.630）。「Se. / Sp.」即 [[敏感度与特异度]]。Ours 的检测 F1 领先幅度远大于 Se./Sp. 的提升，主要来自精确率端的改善。频域方法除 DCT-Mask 外整体高于空间域方法。

**Table 2: 模型大小与计算复杂度对比**

| Method | # Param. (M) (↓) | FLOPs (B) (↓) |
|--------|------------------|---------------|
| FracNet | **1.40** | 94.87 |
| UNETR | 19.50 | 27.62 |
| UNETR++ | **9.06** | **17.49** |
| DCTNet | 19.50 | 27.62 |
| PatchDCT | 20.60 | 27.76 |
| Ours | 21.50 | 17.50 |

**说明**: 原文加粗项为 FracNet 的参数 1.40 M、UNETR++ 的参数 9.06 M 与 FLOPs 17.49 B（Ours 的 17.50 B 为次优/下划线）。注意 Ours 参数量是六个方法中最大的，FLOPs 与 UNETR++ 几乎持平。

**Table 3: 分割定量对比（RibFrac / RibFrac-GTRefined）**

| Family | Method | RibFrac IoU (↑) | Dice (↑) | RibFrac-GTRefined IoU (↑) | Dice (↑) |
|--------|--------|-----------------|----------|---------------------------|----------|
| 𝒮 | FracNet | 0.532 | 0.695 | 0.531 | 0.694 |
| 𝒮 | UNETR | 0.583 | 0.737 | 0.576 | 0.731 |
| 𝒮 | UNETR++ | 0.584 | 0.738 | 0.581 | 0.735 |
| ℱ | DCTNet | 0.589 | 0.741 | 0.592 | 0.743 |
| ℱ | DCT-Mask | 0.204 | 0.339 | 0.205 | 0.340 |
| ℱ | PatchDCT | 0.531 | 0.694 | 0.622 | 0.767 |
| — | **Ours** | **0.613** | **0.760** | **0.649** | **0.787** |

**说明**: 指标为 [[交并比|IoU]] 与 [[Dice系数]]。次优为 RibFrac 的 DCTNet（IoU 0.589 / Dice 0.741）与 GTRefined 的 PatchDCT（IoU 0.622 / Dice 0.767）。PatchDCT 在 GTRefined 上 Dice 提升 +7.3pt，而空间域方法基本不变。

### 可视化结果（§4.4）

- Fig. 3：Ours 在空心/小骨折上的分割轮廓更接近 GT，UNETR/DCTNet 边缘模糊或漏检，DCT-Mask 基本无输出。
- Fig. 5：早期训练阶段输出块状噪声多，后期阶段输出逐级清晰；作者称这与临床医生逐轮精炼标注的过程相似。

**Figure 3: RibFrac-GTRefined 上的分割定性对比**

![[RF-DTR_fig3_segmentation_results.png]]

**说明**: 3 行样本 × 6 列：(a) CT Image、(b) UNETR、(c) DCTNet、(d) DCT-Mask、(e) Ours、(f) GT Mask。作者指出 Ours 在识别小而空心的肋骨骨折上更准确；DCT-Mask 的预测基本全黑/几乎无检出，与 Table 1/3 的异常低分一致。

**Figure 5: 多阶段渐进精炼的可视化**

![[RF-DTR_fig5_progressive_refinement.png]]

**说明**: 每个大列（Early / Mid / Late 训练阶段）含 3 行样本 × 4 个 CT 病灶示例；从上到下依次为 CT Image、Stage 1–4 预测掩膜、GT Mask。早期训练的阶段输出呈块状/散乱，训练后期各阶段输出逐渐成形，深阶段更接近 GT；作者用此说明模型具备类似医生逐级勾画的迭代精炼能力（定性展示，无定量统计）。

### 消融实验（§4.5）

1. **输入/输出域（Table 4）**：DCT 输入优于体素；DCT 输出 + L1 很差，必须配 RAG；F-8-Norm → F-16-RAG 最优。
2. **马氏正则（Table 5）**：Min-Max 自适应权重优于 Softmax 与 L1。
3. **阶段数（Table 6）**：2,3,4 阶段最优，全 4 阶段略降。
4. **跨阶段惩罚（Table 7）**：同时惩罚 Cls. 与 Reg. 最优。

**Table 4: 输入/输出域的消融（验证集）**

| Input | Output | F1 (↑) | Dice (↑) |
|-------|--------|--------|----------|
| 𝒮 | 𝒮 | 0.513 | 0.524 |
| ℱ-8 | 𝒮 | 0.511 | 0.532 |
| ℱ-16 | 𝒮 | 0.515 | 0.533 |
| ℱ-8-Norm | 𝒮 | 0.535 | 0.554 |
| ℱ-16-Norm | 𝒮 | 0.531 | 0.539 |
| 𝒮 | ℱ-8 | 0.303 | 0.302 |
| 𝒮 | ℱ-16 | 0.304 | 0.323 |
| 𝒮 | ℱ-8-RAG | 0.653 | 0.691 |
| 𝒮 | ℱ-16-RAG | 0.643 | 0.680 |
| ℱ-8-Norm | ℱ-8-RAG | 0.671 | 0.702 |
| ℱ-16-Norm | ℱ-8-RAG | 0.669 | 0.701 |
| ℱ-8-Norm | ℱ-16-RAG | **0.673** | **0.702** |
| ℱ-16-Norm | ℱ-16-RAG | 0.652 | 0.609 |

**说明**: 𝒮 空间域，ℱ 频域；Norm 指在 DCT token 后加 [[批归一化]]；RAG 即 Regressor-After-Gating；8/16 为 patch 大小。结论：DCT 输入全面优于体素输入；把掩膜换成 DCT 输出若只用 L1 反而显著掉点，加入 RAG 后恢复并大幅提升；F-16 输入不比 F-8 好。加粗为最优项。

**Table 5: 马氏正则化 vs 标准 L1 损失**

| Loss Function | F1 (↑) | Dice (↑) |
|---------------|--------|----------|
| L1 | 0.674 | 0.701 |
| L1𝒜(Min-Max Norm) | **0.693** | **0.746** |
| L1𝒜(Softmax Norm) | 0.681 | 0.742 |

**说明**: 比较 L1 与加入马氏正则（原文记作 𝒜，即 Mahalanobis 正则）的两种自适应权重策略：Min-Max 归一化权重最优（F1 +1.9pt、Dice +4.5pt），Softmax 归一化次之。

**Table 6: 层级阶段数量的消融**

| Stages | F1 (↑) | Dice (↑) |
|--------|--------|----------|
| 4 | 0.681 | 0.740 |
| 3,4 | 0.687 | 0.744 |
| 2,3,4 | **0.693** | **0.751** |
| 1,2,3,4 | 0.690 | 0.747 |

**说明**: 仅用最深层（"4"）最差；加入浅层后上升，但在 2,3,4 达到峰值后全 4 阶段略降——阶段数与性能呈非单调关系；任何层级组合都优于非层级配置。

**Table 7: 跨阶段惩罚对门控/回归分支的消融**

| Cls. | Reg. | F1 (↑) | Dice (↑) |
|------|------|--------|----------|
| | | 0.693 | 0.751 |
| ✓ | | 0.696 | 0.753 |
| | ✓ | 0.702 | 0.749 |
| ✓ | ✓ | **0.708** | **0.770** |

**说明**: 在 4 阶段层级模型中分别只惩罚门控（Cls.）、只惩罚回归（Reg.）与两者同时惩罚。同时惩罚最高（Dice 0.751→0.770，+1.9pt），说明联合优化门控与回归模块更有效。

---

## 关联笔记

### 基于
- [[PatchDCT]]: 2D 掩膜 DCT token 回归与三态门控标签（DCC 阈值）的直接前身
- [[DCT-Mask]]: 把实例掩膜编码为 DCT 向量的思想来源
- [[UNETR]]: 3D ViT 分割骨干的代表工作
- [[FracNet]]: RibFrac 滑窗 3D U-Net 基线、评测流程与 $64^3$ patch 设定
- [[Vision Transformer]]: 4 阶段层级编码器

### 对比
- [[FracNet]]、[[UNETR]]、[[UNETR++]]: 空间域基线
- [[DCTNet]]、[[DCT-Mask]]、[[PatchDCT]]: 频域基线（作者 3D 适配）
- [[SA-FracNet]]: 同领域肋骨骨折形状感知方法，未在本文实验中对比
- [[MAPNet]]、[[M2SUXNet]]: 同类肋骨骨折检测/分割论文笔记，可对照评测口径

### 方法相关
- [[离散余弦变换]]: 频域变换基础
- [[DCT Tokenizer]]: 3D patch 化 DCT token 模块
- [[频率原理]]: 神经网络偏心低频的理论依据
- [[Regressor-After-Gating|RAG]]: 门控-回归串联机制
- [[马氏距离正则化]]: 频带去相关/尺度归一的回归损失
- [[跨阶段惩罚]]: 阶段间条件一致性正则
- [[停止梯度]]: 自适应权重与跨阶段惩罚中的操作算子
- [[批归一化]]: Table 4 中 Norm 配置

### 数据/任务相关
- [[RibFrac]]: 公开基准数据集
- [[RibFrac-GTRefined]]: 作者基于 RibSeg v2 标注修正的评测版本

---

## 速查卡片

> [!summary] RF-DTR: A Multi-Stage DCT Token Regression Network for Progressive Rib Fracture Mask Refinement
> - **核心**: 把 3D CT 子体积与骨折掩膜都编码为 $8^3$ patch 的 3D DCT token，用四阶段 ViT 做门控 + token 回归，并用马氏正则和跨阶段惩罚逐级精炼掩膜
> - **方法**: DCT Tokenizer + RAG（Gating→Regressor 共享权重）+ Mahalanobis 正则回归损失（Eq. 6–9）+ 统一跨阶段惩罚（Eq. 10–13）
> - **结果**: RibFrac Dice 0.760 / F1 0.699；RibFrac-GTRefined Dice 0.787 / F1 0.714；FLOPs 17.50B、参数量 21.50M
> - **判决**: 👀 频域 token 回归与频带均衡损失值得借鉴；SOTA 主张仅相对于作者自实现的通用基线成立，评测划分未交代且未对比肋骨专用方法，引用需谨慎
> - **代码**: 正文未提供

---

*笔记创建时间: 2026-12-29 14:55（2026-12-29 重组：关键公式与图表内嵌至动机、方法与实验章节）*

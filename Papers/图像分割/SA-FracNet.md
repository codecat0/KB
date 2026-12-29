---
title: "A Robust Shape-Aware Rib Fracture Detection and Segmentation Framework With Contrastive Learning"
method_name: "SA-FracNet"
authors: [Zheng Cao, Liming Xu, Danny Z. Chen, Honghao Gao, Jian Wu]
year: 2023
venue: IEEE Transactions on Multimedia (TMM)
tags: [rib-fracture-detection, 3d-medical-segmentation, contrastive-learning, self-supervised-learning, shape-aware-learning, signed-distance-map, medical-image-analysis]
zotero_collection: 图像分割
image_source: local
created: 2026-12-28
---

# 论文笔记：A Robust Shape-Aware Rib Fracture Detection and Segmentation Framework With Contrastive Learning

## 锐评

> **判决**：👀 值得借鉴但需补证。三段式设计（无标签 [[像素级对比学习]] 预训练 → 3D 检测 → SDM 形状感知多任务分割）有扎实的领域工程细节，尤其是「[[肋骨区域重叠采样]]」与「镜像负样本」很值得复现；但论文所称 state-of-the-art 只在其自定的 80 例公开划分与 40 例私有集、且基线由作者同骨干复现的前提下成立，消融全部放在未随正文的补充材料，主文无法把收益归因到单个模块，也不能与 RibFrac 官方 160 例测试集结果直接比较。

### 真正的新意

- **预训练**：把 PixPro [18] 式的像素级对比学习搬到 3D 胸部 CT，并针对肋骨「细长、倾斜、体积极小」设计重叠区域采样：先用 HU ∈ [400, 1000] 的肋骨先验阈值找到含肋骨区域 $\chi^+$，再随机偏移中心得到 $\chi^-$，把重叠比例限制在 $[0.7, 0.9]$（§III-A1、Fig. 2、Algorithm 1）。编码端沿用 [[MoCo-v2]] [34] 的动量编码器框架，用 3D [[ResNeXt]] 并把每段残差输出通道压到 {32, 64, 128, 256} 以适配单通道 CT。
- **检测**：预训练权重初始化 [[3D RetinaNet]] [47] 的 ResNeXt-50 骨干；每个标注骨折框取关于矢状面的对称坐标 $(512-x_0, y_0, z_0)$ 作为无标签负样本中心，以 1:1 正负比构造「正常肋骨 vs 骨折肋骨」样本（§III-B，见 [[难负样本采样]]）。
- **分割**：借 Li et al. [48] 的 [[符号距离图|SDM]] 形状感知辅助任务，用 3D ResUNet 双分支（分割图 + SDM），配合 $\alpha$ 从 0 线性升到 0.5 的 warmup、检测框中心抖动采样（dithering，≤ 5 像素）与 1.2× 检测框裁剪（§III-C）。
- **性质判断**：机制层面均为已有组件的领域组合，不是新原理；新意在「按肋骨的 HU 分布、左右对称性、形状边界」做的具体适配。判断范围仅限正文与所引前作，未核查补充材料与代码。

### 最强证据

- **检测（Table I / Table II）**：在「同 ResNeXt 骨干 + 同后处理」的复现条件下，SA-FracNet 在公开 80 例与私有 40 例上的全部 5 个 FP 阈值、FROC、Recall 均为最优。公开集 FROC 83.51 vs 次优 3D RetinaNet 80.95，Recall 92.64 vs 89.61，Avg FP 5.98 vs 8.43；私有集 FROC 81.81 vs 74.83，Recall 91.24 vs 84.79，Avg FP 6.53（最低）。私有集上其它方法 Recall 相对下降约 6%–13%，SA-FracNet 仅从 92.64 降到 91.24——这是支持「[[自监督预训练]] 提升鲁棒性」最直接的证据（§IV-A）。
- **分割（Table III）**：公开/私有 Dice 75.46 / 77.14、95HD 7.16 / 6.88，两项指标均为最优；但相对最强基线 3D DUnet 的领先仅 +1.38 / +1.93 Dice 个百分点、95HD −1.17 / −1.08，是方向一致但幅度有限。
- **一个需要注意的细节**：Table I 把 Avg FP 的 5.98 也加粗为最优，但 Jin et al. [12] 的 Avg FP = 5.28 更低；正文「maximum false positive prediction of less than 6」也回避了它不是最低这一点（不过 Jin et al. 的 Recall 90.69 低于 SA-FracNet 的 92.64）。

### 关键缺口与适用边界

1. **评测口径未对齐官方测试集**：主文称 "public test set (80 samples)"，按 RibFrac 官方划分（train 420 / val 80 / test 160）更可能是 80 例验证集——属于 Level B 证据，不是 160 例官方测试集（§IV 未给划分细节，指向补充 S.II；本次未读补充）。其 92.64% / Dice 75.46 不能与官方测试集上 FracNet+ 的 FROC 84.29 / Sens 92.17 / Dice 67.22 或其它自报数值做同一排名；另外 80 例若参与过调参/模型选择，报告值可能偏乐观（推断）。
2. **主文没有消融**：作者称消融与分析在补充 S.VII（§IV 开头），主文没有对预训练、重叠采样、镜像负样本、SDM、dithering、面积阈值后处理的单独消融。因此本文能证明的是「三阶段整体在同一套复现实验里优于基线」，不能证明「收益来自哪个模块」——这是证据不足，不是已证明无效（补充中是否有消融尚未核实）。
3. **分割评测协议未交代**：所有分割模型都基于 SA-FracNet 的检测框（§IV-B），但 Dice/95HD 是病灶级还是全图、是否只在真阳性检测上计算、使用原始 RibFrac 标注还是修正标注（2023 年工作应早于 GTRefined）均不在主文，需查补充 S.III/S.IV；这直接决定与其它论文数值能否对比。
4. **公式、文本、伪代码存在不一致**（详见「方法详解」模块 1 的 Eq. (1)–(3)、Algorithm 1 与模块 3 的 Eq. (4)–(9)）：
   - §III-A2 正文说「距离大于 $\lambda$ 判为正样本」，而 Eq. (1) 写 $d(i,j)\le\lambda$ 为 1，两者矛盾，且正文未给出 $\lambda$ 数值；
   - Eq. (2) 把 Algorithm 1 中表示两个采样块的 $\chi^+/\chi^-$ 复用来表示正/负像素集合，且未说明是否排除锚点 $i$ 自身；
   - Algorithm 1 的 `iter` 没有自增（按字面会死循环），`d ≥ ω` 把中心坐标与平均灰度阈值混写，重叠比例条件写成 `χ+ ∩ χ− ≤ [0.7, 0.9]`，算法名 "Rib Region Coupling Sampling" 与正文 "overlapped rib region sampling" 也不一致；
   - Eq. (5) 称 SDM 归一化到 $[-1,1]$，但只给了 tanh 输出层，未给距离的缩放常数。
5. **数据与成本细节缺席主文**：未标注预训练 CT 的数量/来源/是否与下游训练集重叠、私有 40 例的来源与是否同院采集（作者单位含浙大二院，可能同院但需核实补充）、超参/硬件/训练与推理耗时/参数量均未见（指向 S.II–S.IV）。私有集上 SA-FracNet 的分割 Dice 反而高于公开集（77.14 vs 75.46），提示两集难度或标注口径不同；「robustness / generalization」目前仅限 40 例小样本验证，不足以支持跨设备、跨人群泛化。
6. **方法自身边界**：镜像负样本假设 512×512 矩阵且人体中线在 $x=256$，未说明体位偏移校正；分割输入重采样到 $48^3$，对极微小骨折的信息保留没有分辨率敏感性分析；对比预训练依赖 HU 阈值找含肋骨区域，但 $\omega$、$d_{\max}$、$k$、$\lambda$ 等关键采样参数未在正文给出。

### 潜在改进方向

1. 在 RibFrac 官方 160 例测试集上按官方指标与划分复评，并报告多随机种子的均值 ± 方差。
2. 把消融放进主文：w/o 预训练、w/o 重叠采样、w/o 镜像负样本、w/o SDM、w/o dithering、w/o 面积阈值后处理，逐项量化 FROC / Dice / 95HD 变化。
3. 用解剖先验替代简单镜像（肋骨中心线、点云、RibSeg 分割）或先做体位校正，换取更可靠的难负样本。
4. 明确并统一分割评测协议（病灶级/全图、TP 条件、标注版本、GTRefined 敏感性）。
5. 释放预训练数据清单、代码与权重，并报告参数量、FLOPs 与推理时间。

### 可复现性评估

- [ ] 代码开源：正文未给出代码或项目主页链接（未检索外部仓库）
- [ ] 预训练模型：未提及权重释放
- [ ] 训练细节完整：主文未给出优化器、学习率、batch size、epoch、硬件、数据划分与指标定义，均指向补充 S.I–S.VII（本次未获取）
- [x] 数据集可获取：RibFrac 公开；私有 40 例不可得

---

## 元信息

| 项目 | 内容 |
|------|------|
| 机构 | 浙江大学计算机科学与技术学院（Zheng Cao, Liming Xu）；圣母大学计算机科学与工程系（Danny Z. Chen）；上海大学计算机工程与科学学院（Honghao Gao）；浙江大学医学院附属第二医院、公共卫生学院（Jian Wu） |
| 日期 | IEEE TMM Vol. 25, 2023（收稿 2022-07-13；录用 2023-03-15；在线 2023-04-04；页码 1584–1591） |
| 项目主页 | 正文未提供 |
| 对比基线 | 检测：Zhou et al. [9]、FracNet（Jin et al. [12]）、Mask R-CNN [49]、FCOS [50]、RetinaNet [47]、3D RetinaNet [47]；分割：Jin et al. [12]、Mask R-CNN [49]、3D AttUnet [11]、3D Unet [11]、3D DUnet [51] |
| 链接 | [DOI: 10.1109/TMM.2023.3263074](https://doi.org/10.1109/TMM.2023.3263074) ｜ 本地 PDF：`/Users/codecat/work/imedway/ribfrac/papers/A_Robust_Shape-Aware_Rib_Fracture_Detection_and_Segmentation_Framework_With_Contrastive_Learning.pdf` |
| 阅读范围 | 正文 8 页全部（Fig. 1–2、Table I–III、Eq. (1)–(9)、Algorithm 1）；补充材料 S.I–S.VII 未获取、未阅读 |

---

## 一句话总结

> 用无标注胸部 CT 的像素级对比预训练初始化 3D RetinaNet 做骨折检测，再以 SDM 辅助多任务分割骨折灶，在 RibFrac 80/40 例自定划分上报 SOTA 结果。

---

## 核心贡献

1. **无标注 3D CT 像素级对比学习预训练**：设计肋骨区域重叠采样（HU 先验 + 重叠比例约束）与基于 3D 空间距离的正负像素对，3D ResNeXt-50 + MoCo-v2 式动量编码器预训练。
2. **骨折形状感知的多任务分割**：3D ResUNet 同时预测分割图与 SDM，以 FSA loss（分割损失 + $\alpha\cdot$ SDM MSE）约束边界，并加入检测框抖动采样与两级假阳性抑制。
3. **RibFrac 与私有数据上的鲁棒检测/分割**：公开 80 例 FROC 83.51 / Recall 92.64 / Dice 75.46；私有 40 例 FROC 81.81 / Recall 91.24 / Dice 77.14，报告为同类最优（口径见锐评）。

---

## 问题背景

### 要解决的问题
CT 3D 图像中肋骨骨折微小、模糊且体积占比极小，人工阅片耗时、易漏诊；需要自动、准确的肋骨骨折检测与分割方法（§I）。

### 现有方法的局限
- 传统方法先展开弯曲肋骨再做分类，依赖手工特征（展开肋骨特征），不通用（§I、§II-A）。
- 深度学习方法依赖标注的质量与数量，而合格标注难以大量获取（§I）。
- 2D 检测丢失 3D 空间上下文；单阶段检测器误报多，两阶段方法重召回受限（§I、§IV-A）。
- 现有对比学习方法多基于全局表示，难以刻画肋骨细长、倾斜的局部形状（§I、§II-B）。

### 本文的动机
- 用海量无标注 CT 做像素级对比学习，学习空间一致性与肋骨形状分布，从而缓解标注稀缺并提升下游检测（§III-A）。
- 检测阶段利用肋骨左右对称先验构造负样本，压低假阳性（§III-B）。
- 分割阶段用 SDM 辅助任务提供形状/边界感知，提升骨折灶边界分割精度（§III-C）。

---

## 方法详解

### 模型架构

SA-FracNet 是**三阶段级联**框架（Fig. 1）：

- **阶段 A（预训练，无标注 CT）**：重叠采样 → 双分支编码器（regular encoder 3D ResNeXt + [[动量编码器]]，各接投影头）→ 逐像素 [[InfoNCE损失]] $\mathcal{L}_{\text{PIX}}$ → 权重初始化下一阶段。
- **阶段 B（检测微调，有标注 CT）**：预训练编码器权重初始化 [[3D RetinaNet]] 的 ResNeXt-50 主干 → [[特征金字塔网络]] 多尺度特征 → 每点框分类 + 框回归 → 滑窗推理与框合并 → 输出骨折检测框。
- **阶段 C（分割，检测结果驱动）**：检测框抖动采样 → 重采样到 $48^3$ → 3D ResUNet 编码-解码双分支（语义分割图 / [[符号距离图|SDM]]）→ FSA loss → 置信度融合与假阳性抑制 → 输出骨折灶 3D 掩膜。
- **输出**：3D 骨折检测框 + 骨折灶分割结果。

#### Figure 1: Schematic view of SA-FracNet / SA-FracNet 三阶段框架

![[SA-FracNet_fig1_framework.jpg]]

**说明**：SA-FracNet 整体架构，包含 (a) 像素级对比学习预训练模型（Unlabeled CT → 重叠采样/增强 → Momentum Encoder $F_m$ 与 Encoder $F$ → Projection → $f_2$、$f_1$ → Negative Sample Queue 与 $\mathcal{L}_{\text{PIX}}$，以及动量更新 Momentum Update）、(b) 下游骨折检测模型（Labeled CT → 采样 patch → ResNeXt Backbone（Initialized Weights 来自 $F(\cdot)$）→ Detection Network → 骨折检测结果 Fracture Detection Result）、(c) 骨折形状感知多任务分割网络（Fracture Detected CT → Sampling → Encoder-Decoder 多任务分割模型 → Semantic Segmentation Branch 用 $\mathcal{L}_{CE}+\mathcal{L}_{Dice}$、Boundary Segmentation Branch 用 $\mathcal{L}_{SDM}$）。

### 核心模块

#### 模块 1：像素级对比学习预训练（§III-A，Fig. 1(a)，Fig. 2）

**设计动机**：CT 前景简单（肋骨），把每个像素视为单独类别并区分空间上接近的像素，即可让模型学到肋骨的形状分布，为边界敏感的下游任务提供表征。

#### Figure 2: Diagram of the overlapped rib region sampling algorithm / 重叠肋骨区域采样示意图

![[SA-FracNet_fig2_overlap_sampling.png]]

**说明**：无标注 CT 中红色框 $\chi^+$ 与蓝色框 $\chi^-$ 为两个重叠采样块；经 Encoder 后得到特征图，重叠区域 $S$（黄色框内）中空间相近的像素构成 Positive Pair（绿箭头），其它构成 Negative Pair（红箭头）。该采样使同一位置的像素在不同视图中形成正样本对，支撑像素级对比学习。

**重叠肋骨区域采样（§III-A1，Algorithm 1）**：
- 利用 CT 值（HU）先验：肋骨通常位于 400–1000 HU。
- 随机选中心 $(x,y,z)$，裁取 $H\times W\times D$ 的 $\chi^+$，计算区域内平均 CT 值，不满足阈值 $\omega$ 就重选（Algorithm 1 原文写作 "d ≥ ω"，有笔误）。
- 在 $[-d_{\max}, d_{\max}]$ 生成 $((d_x,d_y,d_z))$，偏移得到 $\chi^-$；重叠比例 $S=\chi^+\cap\chi^-$ 占 $\chi^+$ 的比例限制在 $[0.7,0.9]$。
- 下限保证足够多的正样本对；上限防止两块过于相似，避免对比学习 collapse。
- 每幅 CT 采样 $k$ 对；实际预训练块为 $64\times64\times64$。

##### Algorithm 1: 肋骨区域耦合采样算法（Rib Region Coupling Sampling Algorithm）

```
INPUT: 无标注肋骨 CT 数据集 D_u = {(X_u^i)}_{i=1}^m；单幅 CT 内重叠采样次数 k；
       采样区域像素平均灰度阈值 ω；坐标偏移上界 d_max；大小为 H×W×D 的采样对 χ+、χ−
OUTPUT: 重叠区域样本对集合 D_u^s

For each CT image X_u^i in D_u, iter k times, iter ← 0
  While iter ≤ k:
    随机选中心点 d = (x,y,z)，且 d ≥ ω
    裁取区域 χ+ = H×W×D 并计算区域内平均 CT 值
    If χ+ ≤ ω then 回到重新选择 χ+
    从 [−d_max, d_max] 生成 (dx, dy, dz)，χ− ← (x+dx, y+dy, z+dz)
    If χ+ ∩ χ− ≤ [0.7, 0.9] then 回到重新选择 χ−
    D_u^s ← D_u^s + [χ+, χ−]
  end while
```

**说明**：伪代码存在若干不严谨处（`iter` 未自增、`d ≥ ω` 混用坐标与灰度阈值、重叠比例条件写作 `≤ [0.7, 0.9]`），复现需按 §III-A1 文字描述理解。实际设置：重叠比例 $[0.7,0.9]$，预训练块 $64\times64\times64$，$\tau=0.3$，ResNeXt 各段通道 {32,64,128,256}。

**预训练网络（§III-A2，Fig. 1(a)）**：
- 常规编码器 $F(\cdot)$ 与动量编码器 $F_m(\cdot)$ 均采用 3D [[ResNeXt]]，动量更新方式同 [[MoCo-v2]] [34]；因 CT 为单通道、语义弱于自然图像，残差块输出通道降为 `{32,64,128,256}` 以防过拟合。
- 投影头 $p(\cdot)$：$1\times1$ 卷积 4096 通道 → BatchNorm → ReLU → $1\times1$ 卷积 256 通道。
- 正负对：把两视图特征图的每个像素 warp 回原始 3D 空间，计算欧氏距离 $d(i,j)$，按阈值 $\lambda$ 判定（Eq. (1)）；另设 Negative Sample Queue 提供负样本。
- 损失：逐像素 InfoNCE（Eq. (2)，温度 $\tau=0.3$），在重叠区域 $S$ 上对两侧像素求平均（Eq. (3)）。

##### 公式 1: 正负像素对判定（[[像素级对比学习|空间距离阈值]]）

$$
A(i,j)=\begin{cases}
1 & \text{if } d(i,j)\le \lambda\\
0 & \text{if } d(i,j) > \lambda
\end{cases}
$$

**含义**：把两视图特征图 $f_1$、$f_2$ 的像素 warp 回原始 3D 空间后，用欧氏距离 $d(i,j)$ 是否超过阈值 $\lambda$ 判定像素对是否同类（正对）。

**符号说明**：
- $A(i,j)$：像素对指示值（1 为正，0 为负）
- $i$：来自特征图 $f_1$ 的像素；$j$：来自特征图 $f_2$ 的像素（原文 "i, and j donate the pixel from the feature map f1 and f2"）
- $d(i,j)$：两像素在原始 3D 空间的欧氏距离
- $\lambda$：距离阈值（正文未给数值）

> ⚠️ 原文 §III-A2 的文字写「distance is larger than a threshold λ」为正样本，与 Eq. (1) 方向相反；按对比学习惯例应以公式（$d\le\lambda$ 为正）为准。

##### 公式 2: 逐像素对比损失（[[InfoNCE损失]]）

$$
\mathcal{L}_{\text{pix}}(i)=-\log\frac{\sum_{j\in\chi^+}\exp\left(\cos(x_i,x'_j)/\tau\right)}
{\sum_{j\in\chi^+}\exp\left(\cos(x_i,x'_j)/\tau\right)+\sum_{k\in\chi^-}\exp\left(\cos(x_i,x'_k)/\tau\right)}
$$

**含义**：对重叠区域中的像素 $i$，最大化其与正像素特征相似度在所有正/负像素中的 softmax 比例（原文排版整理后的形式）。

**符号说明**：
- $i$：两视图重叠部分中的像素
- $x_i$：像素 $i$ 经投影头输出的特征；$x'_j, x'_k$：来自另一视图的正/负像素特征
- $\chi^+$、$\chi^-$：正像素集合与负像素集合（注意与 Algorithm 1 中表示采样块的 $\chi^+,\chi^-$ 同名冲突）
- $\cos(\cdot,\cdot)$：余弦相似度
- $\tau$：温度超参，原文取 0.3

##### 公式 3: 重叠区域总对比损失

$$
\mathcal{L}_{\text{PIX}}=\frac{\sum_{i\in S}\mathcal{L}_{\text{pix}}(i)+\sum_{j\in S}\mathcal{L}_{\text{pix}}(j)}{2|S|}
$$

**含义**：在重叠区域 $S$ 上对两视图两侧像素的逐像素损失求平均。

**符号说明**：
- $S$：两采样块的重叠区域（$\chi^+\cap\chi^-$）
- $|S|$：重叠区域的像素数
- $\mathcal{L}_{\text{pix}}(\cdot)$：公式 2 的逐像素对比损失

#### 模块 2：微调骨折检测模型（§III-B，Fig. 1(b)）

**设计动机**：把预训练得到的肋骨形状表征迁移到检测；并利用左右肋骨对称性构造无标签负样本，提升正常/骨折肋骨的区分能力、降低误报。

**具体实现**：
- 检测器为 3D 版 [[3D RetinaNet]] [47]；ResNeXt-50 骨干由阶段 A 的编码器 $F(\cdot)$ 初始化。
- 输入 patch 经骨干与 [[特征金字塔网络]] 多尺度特征提取后，在每个像素点做二分类与 3D 框回归，分类损失与回归损失联合更新（RetinaNet 原文以 [[Focal Loss]] 作为分类损失）。
- **正负样本构造**：每个标注骨折的正样本中心为 3D 标注框中心 $(x_0,y_0,z_0)$；负样本中心取关于人体矢状面的对称坐标 $(512-x_0, y_0, z_0)$（原文假设矩阵 512×512、中线 $x=256$）；正负样本 1:1 混合，同一 batch 内配对（见 [[难负样本采样]]）。
- **滑窗预测（§III-B）**：
  1. 用滑动窗口把整幅 CT 切片为多个待检测区域，步长 = 窗口大小的一半，以减轻预测边界问题；
  2. 对每个 CT patch 用训练好的模型输出框预测与置信度；
  3. 合并各 patch 结果：重叠区出现多个检测时，若框间 IoU > 0.7 或大框能覆盖小框，仅保留较大框（见 [[滑动窗口推理]] 与 [[非极大值抑制]]）。

#### 模块 3：骨折形状感知多任务分割模型（§III-C，Fig. 1(c)）

**设计动机**：检测框定位误差会影响分割；骨折边界是分割核心；用 SDM 作为辅助任务提供形状/表面特征。

**具体实现**：
- **Dithering 采样**：在检测框中心 $(x_0,y_0,z_0)$ 三个坐标各加 ≤ 5 像素的随机偏移，模拟检测框定位变化；以检测框最大边长 1.2 倍为边长裁 cuboid 覆盖整个病灶。
- **预处理**：病灶区域插值到统一 $48\times48\times48$，CT 值裁剪到 $[-200, 1000]$ HU，再归一化。
- **主干**：3D [[3D ResU-Net|ResUNet]]（基于 ResNet 的编码-解码结构），输出两个分支：语义分割图分支与 [[符号距离图|SDM]] 分支（输出层 tanh，GT 归一化到 $[-1,1]$）。
- **损失**：分割分支用 [[交叉熵损失]] + [[Dice损失]]（Eq. (4)）；SDM 分支用 MSE（Eq. (6)）；联合 [[多任务学习|FSA loss]]（Eq. (7)），$\alpha$ 前 50 epoch 为 0，第 50–100 epoch 线性升到 0.5，之后保持 0.5。
- **假阳性抑制（推理阶段）**：
  1. 分割置信度 $p_{\text{seg}}$ 取分割区域 $\Omega$ 内所有像素预测置信度的均值（Eq. (8)），最终置信度 $p=0.5\,p_{\text{det}}+0.5\,p_{\text{seg}}$（Eq. (9)）；若 $p_{\text{seg}}<0.5$，该骨折病灶分割视为假阳性并删除；
  2. 删除像素总数小于 100 的微小分割预测（经验阈值，针对噪声与伪影）。

##### 公式 4: 分割图损失（[[交叉熵损失]] + [[Dice损失]]）

$$
\begin{aligned}
\mathcal{L}_{\text{Seg}} &= \mathcal{L}_{\text{CE}}+\mathcal{L}_{\text{Dice}}\\
&= \sum_t\left(-G_t\log(P_t)-(1-G_t)\log(1-P_t)\right)\\
&\quad + 1-\frac{2\times\sum_t G_t P_t+\epsilon}{\sum_t G_t+\sum_t P_t+\epsilon}
\end{aligned}
$$

**含义**：二分类交叉熵与 Dice 损失的组合，用于分割图分支。

**符号说明**：
- $G_t$：第 $t$ 个像素的 GT 标签；$P_t$：第 $t$ 个像素的预测
- $\epsilon$：防止除零的极小值

##### 公式 5: SDM 真值（[[符号距离图]]）

$$
G_{\text{SDM}}=\begin{cases}
0 & \text{if } i\in\partial G\\
-\min_{j\in\partial G}\|i-j\|_2 & \text{if } i\in G_{\text{in}}\\
+\min_{j\in\partial G}\|i-j\|_2 & \text{if } i\in G_{\text{out}}
\end{cases}
$$

**含义**：对每个像素 $i$，以到最近 CT 真值边界的欧氏距离构造有符号距离图：目标内为负、外为正、边界为 0。

**符号说明**：
- $G$：真值区域；$G_{\text{in}}$、$\partial G$、$G_{\text{out}}$：真值区域的内部、边界与外部
- $\|i-j\|_2$：像素 $i$ 与边界上最近点 $j$ 的欧氏距离
- 注：原文称 GT 归一化到 $[-1,1]$，但未说明距离的缩放常数

##### 公式 6: SDM 回归损失

$$
\mathcal{L}_{\text{SDM}}=\text{MSE}(P_{\text{SDM}},G_{\text{SDM}})
$$

**含义**：SDM 分支预测与真值 SDM 的均方误差。

**符号说明**：
- $P_{\text{SDM}}$：SDM 分支预测；$G_{\text{SDM}}$：SDM 真值
- $\text{MSE}$：均方误差

##### 公式 7: 骨折形状感知损失（FSA loss）

$$
\mathcal{L}_{\text{FSA}}=\mathcal{L}_{\text{Seg}}+\alpha\times\mathcal{L}_{\text{SDM}}
$$

**含义**：把分割图损失与 SDM 损失按权重 $\alpha$ 组合为 [[多任务学习]] 的联合损失。

**符号说明**：
- $\alpha$：SDM 权重；前 50 epoch 为 0，第 50–100 epoch 线性升至 0.5，之后固定 0.5，直至收敛
- $\mathcal{L}_{\text{Seg}}$：公式 4 的分割损失
- $\mathcal{L}_{\text{SDM}}$：公式 6 的 SDM 损失

##### 公式 8: 分割置信度

$$
p_{\text{seg}}=\frac{1}{|\Omega|}\sum_{i\in\Omega}p_i
$$

**含义**：分割预测的置信度取分割区域内所有像素预测置信度的平均。

**符号说明**：
- $\Omega$：预测的骨折病灶区域内所有像素集合
- $p_i$：分割模型在像素 $i$ 的预测置信度，范围 $[p_0,1]$
- $p_0$：分割模型置信度阈值；置信度大于 $p_0$ 的像素区域判为骨折病灶区域

##### 公式 9: 最终骨折置信度

$$
p=0.5\times p_{\text{det}}+0.5\times p_{\text{seg}}
$$

**含义**：检测框置信度与分割置信度等权融合，作为最终骨折置信度；若 $p_{\text{seg}}<0.5$ 则判为假阳性并移除。

**符号说明**：
- $p_{\text{det}}$：检测模型的检测框置信度
- $p_{\text{seg}}$：公式 8 的分割置信度
- $p$：最终骨折置信度

---

## 实验

### 数据集

| 数据集 | 规模 | 特点 | 用途 |
|--------|------|------|------|
| RibFrac 公开集 | 主文给出公开测试集 80 例；训练/验证划分未在主文给出（指向补充 S.II） | 公开肋骨骨折 CT 基准（检测 + 骨折病灶分割） | 测试（公开） |
| 私有数据集 | 40 例测试样本 | 来源、设备、标注细节不在主文（S.II） | 测试（私有/外部） |

### 实现细节

- **Backbone**：预训练 3D ResNeXt-50（残差块输出通道 {32, 64, 128, 256}）；检测 3D RetinaNet + ResNeXt-50；分割 3D ResUNet
- **投影头**：$1\times1$ conv 4096 → BN → ReLU → $1\times1$ conv 256
- **预训练**：重叠比例 $[0.7,0.9]$，块 $64\times64\times64$，$\tau=0.3$（其余在补充 S.II–S.IV）
- **分割**：输入 $48^3$，HU 裁剪 $[-200,1000]$，$\alpha$ warmup $0\to0.5$（前 100 epoch），推理时 $p_{\text{seg}}<0.5$ 或像素数 <100 的预测剔除
- **优化器 / 学习率 / batch size / epochs / GPU / 训练与推理耗时**：主文未给出（补充 S.II–S.IV）
- **推理**：检测滑窗步长为窗口一半；合并时 IoU > 0.7 或大框覆盖小框则保留较大框

### 主要结果

#### 检测结果（§IV-A）

- 公开 80 例（Table I）：SA-FracNet 在 5 个 FP 阈值、FROC（83.51）、Recall（92.64）上最优；Avg FP 5.98，低于 3D RetinaNet 的 8.43，但高于 Jin et al. [12] 的 5.28。
- 私有 40 例（Table II）：FROC 81.81、Recall 91.24、Avg FP 6.53，全部指标最优。
- 3D RetinaNet 所有检测指标均高于 2D RetinaNet（Table I/II），支持 3D 空间建模的必要性。
- 作者称相对基线 3D RetinaNet，SA-FracNet 在公开/私有集的检测召回提升 "3.4% / 7.6%"（按原文口径为相对值；绝对值为 92.64 − 89.61 = 3.03 pp、91.24 − 84.79 = 6.45 pp）。
- 私有集上其它方法 Recall 相对下降 6%–13%，其中 Jin et al. [12] 下降 13.62%；SA-FracNet 仅从 92.64 降到 91.24，作者归因于大规模自监督预训练提升鲁棒性（§IV-A）。

##### Table I: Comparison of our proposed method with known detection methods on the public test set (80 samples)

| Model | Detection @0.5 FP | @1 FP | @2 FP | @4 FP | @8 FP | FROC | Recall (%) | Avg FP |
|-------|------------------:|------:|------:|------:|------:|-----:|-----------:|-------:|
| Zhou et al. [9] | 67.32 | 74.89 | 81.54 | 84.20 | 84.85 | 78.56 | 84.85 | 6.73 |
| Jin et al. [12] | 66.02 | 75.11 | 81.82 | 87.66 | 90.26 | 80.17 | 90.69 | 5.28 |
| Mask R-CNN [49] | 68.18 | 77.27 | 80.52 | 83.77 | 84.63 | 78.87 | 84.63 | 6.58 |
| FCOS [50] | 67.10 | 76.19 | 80.74 | 84.41 | 85.50 | 78.79 | 85.93 | 8.25 |
| RetinaNet [47] | 67.96 | 76.62 | 80.95 | 85.28 | 86.36 | 79.43 | 86.80 | 9.85 |
| 3D RetinaNet [47] | 69.05 | 77.92 | 82.24 | 86.58 | 88.96 | 80.95 | 89.61 | 8.43 |
| **SA-FracNet** | **71.21** | **79.65** | **84.42** | **89.83** | **92.42** | **83.51** | **92.64** | **5.98** |

**说明**：Detection (%) 各列为不同平均假阳性数（0.5/1/2/4/8）下的检测敏感度；FROC 为自由响应 ROC 指标；Recall (%) 为最大召回率；Avg FP 为平均每例假阳性数。原文注："The best values of each category are marked in bold."。⚠️ 原表将 Avg FP 的 **5.98** 加粗，但 Jin et al. [12] 的 **5.28** 更低，加粗有误。

##### Table II: Comparison of our proposed method with known detection methods on the private test set (40 samples)

| Model | Detection @0.5 FP | @1 FP | @2 FP | @4 FP | @8 FP | FROC | Recall (%) | Avg FP |
|-------|------------------:|------:|------:|------:|------:|-----:|-----------:|-------:|
| Zhou et al. [9] | 55.76 | 62.21 | 69.12 | 76.96 | 79.26 | 68.66 | 79.26 | 7.65 |
| Jin et al. [12] | 58.06 | 63.59 | 70.96 | 76.50 | 78.34 | 69.49 | 78.34 | 8.83 |
| Mask R-CNN [49] | 56.68 | 66.36 | 72.35 | 78.80 | 81.11 | 71.06 | 81.56 | 7.18 |
| FCOS [50] | 58.99 | 67.74 | 74.19 | 79.72 | 81.57 | 72.44 | 82.03 | 8.55 |
| RetinaNet [47] | 59.91 | 68.20 | 74.65 | 80.65 | 82.49 | 73.18 | 82.95 | 9.25 |
| 3D RetinaNet [47] | 61.29 | 70.05 | 76.50 | 82.48 | 83.87 | 74.83 | 84.79 | 7.98 |
| **SA-FracNet** | **67.59** | **78.80** | **83.41** | **88.94** | **90.32** | **81.81** | **91.24** | **6.53** |

**说明**：私有测试集 40 例（来源与采集细节主文未交代）。SA-FracNet 全部指标最优；其余方法 Recall 相对公开集下降约 6%–13%，SA-FracNet 仅从 92.64 降到 91.24。

#### 分割结果（§IV-B）

- Table III：SA-FracNet 两个数据集 Dice 最高、95HD 最小。
- 相对次优 3D DUnet：公开 +1.38 Dice pp / −1.17 95HD，私有 +1.93 Dice pp / −1.08 95HD（作者表述为 "2.6% higher Dice metric and reduces the 95% Hausdorff distance by 13.7%"，均为相对值）。
- 3D AttUnet 相对 3D Unet 无提升（公开 70.27 vs 71.13；私有 71.93 vs 73.86），作者归因于注意力过度关注病灶区域、忽略周围肋骨区域（作者解释，主文未给证据）。
- 作者称 Jin et al. [12] 与 Mask R-CNN 在两个测试集上的分割指标差异较大，提示泛化问题主要体现在检测任务，分割相对鲁棒（作者推断）。

##### Table III: Comparison of our proposed method with known segmentation methods

| Model | Public Dice (%) | Public 95HD | Private Dice (%) | Private 95HD |
|-------|----------------:|------------:|-----------------:|-------------:|
| Jin et al. [12] | 71.51 | 13.16 | 62.39 | 15.33 |
| Mask R-CNN [49] | 65.36 | 17.98 | 60.72 | 18.83 |
| 3D AttUnet [11] | 70.27 | 13.84 | 71.93 | 14.26 |
| 3D Unet [11] | 71.13 | 12.52 | 73.86 | 12.07 |
| 3D DUnet [51] | 74.08 | 8.33 | 75.21 | 7.96 |
| **SA-FracNet** | **75.46** | **7.16** | **77.14** | **6.88** |

**说明**：表中每行方法依次列出公开测试集（80 例）与私有测试集（40 例）结果（原文：Separate results obtained on the public test set (80 samples) and private test set (40 samples) are reported in each method's top and bottom rows respectively）；所有分割模型都基于 SA-FracNet 的检测结果、同超参配置训练。SA-FracNet 在两集合的 Dice 与 95HD 均为最优；相对 3D DUnet 的领先为公开 +1.38 Dice pp / −1.17 95HD、私有 +1.93 Dice pp / −1.08 95HD。

### 可视化结果

主文没有定性可视化图（指向补充 S.V、S.VI，本次未获取）。Fig. 1 与 Fig. 2 为方法示意图。

---

## 关联笔记

### 基于
- **PixPro / 像素级对比学习（Xie et al. [18]）**：像素级对比思想来源（库内暂无专著笔记，概念见 [[像素级对比学习]]）
- **MoCo-v2（He et al. [34]）**：动量编码器与负样本队列（见 [[MoCo-v2]]、[[动量编码器]]）
- **3D RetinaNet（Lin et al. [47]）**：检测基础模型（见 [[3D RetinaNet]]）
- **SDM 形状感知半监督分割（Li et al. [48]）**：分割辅助任务来源（见 [[符号距离图]]）

### 对比
- **FracNet（Jin et al. [12]）**：3D U-Net 检测 + 分割基线，同样基于 RibFrac（库内暂无对应笔记）
- **3D Unet [11] / 3D AttUnet / 3D DUnet [51]**：分割基线（库内暂无对应笔记）
- **Mask R-CNN [49] / FCOS [50] / RetinaNet [47] / 3D RetinaNet [47]**：检测基线

### 方法相关
- [[像素级对比学习]]：阶段一预训练范式
- [[MoCo-v2]]、[[动量编码器]]：对比学习框架
- [[肋骨区域重叠采样]]：核心采样策略（Algorithm 1、Fig. 2）
- [[InfoNCE损失]]：逐像素对比损失（Eq. (2)–(3)）
- [[3D RetinaNet]]：检测基础模型
- [[特征金字塔网络]]：检测多尺度特征
- [[ResNeXt]]：预训练与检测骨干
- [[3D ResU-Net]]：分割骨干
- [[符号距离图]]：形状感知辅助任务（Eq. (5)–(7)）
- [[多任务学习]]：分割双分支设计
- [[滑动窗口推理]]、[[非极大值抑制]]：整片推理与框合并
- [[Dice损失]]、[[交叉熵损失]]、[[Focal Loss]]：损失函数
- [[难负样本采样]]：镜像负样本策略
- [[自监督预训练]]：阶段一
- [[RibFrac]]：评测数据集

---

## 速查卡片

> [!summary] A Robust Shape-Aware Rib Fracture Detection and Segmentation Framework With Contrastive Learning
> - **核心**: 无标注 CT 像素级对比预训练 + 3D RetinaNet 检测 + SDM 形状感知多任务分割的三阶段肋骨骨折框架
> - **方法**: 重叠区域采样（HU 400–1000、重叠比 0.7–0.9）+ MoCo-v2 动量编码器 3D ResNeXt 预训练；镜像负样本（$512-x_0$）检测；3D ResUNet 双分支分割（CE+Dice 与 SDM MSE，FSA loss）
> - **结果**: 公开 80 例 FROC 83.51 / Recall 92.64 / Dice 75.46 / 95HD 7.16；私有 40 例 FROC 81.81 / Recall 91.24 / Dice 77.14 / 95HD 6.88
> - **判决**: 👀 领域工程细节值得借鉴；SOTA 仅限于自定 80/40 例划分与自复现基线，消融在未读补充材料，不可直接对标官方 160 例测试集
> - **代码**: 正文未提供

---

*笔记创建时间: 2026-12-28*

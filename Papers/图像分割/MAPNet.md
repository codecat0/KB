---
title: "Deep learning-based framework for segmentation of multiclass rib fractures in CT utilizing a multi-angle projection network"
method_name: "MAPNet"
authors: [Yuan Gao, Han Chen, Rongjun Ge, Zhan Wu, Hui Tang, Dazhi Gao, Xiaoli Mai, Libo Zhang, Benqiang Yang, Yang Chen, Jean-Louis Coatrieux]
year: 2022
venue: International Journal of Computer Assisted Radiology and Surgery (IJCARS)
tags: [rib-fracture-segmentation, medical-image-segmentation, multi-angle-projection, attention-fusion, 2d-segmentation, ct-image-processing, classical-image-processing]
zotero_collection: 图像分割
image_source: local
created: 2026-12-29
---
## 锐评

> **判决**：👀 值得借鉴但需补证（偏工程组合）。用「经典图像处理逐根提取肋骨 → 两个正交角度投影成 2D 胸片 → 共享卷积 + Softmax 注意力做双视角软加权融合 → 5 级 2D U-Net 分割」绕开 3D CT 显存/下采样限制，管线完整、可读性强；但全部证据来自 2 家医院私有的 50 例测试集（301 个骨折），无公开 RibFrac 对照、只有 1 组消融（No Fusion）、基线训练与实现细节几乎空白、标题的 multiclass 并未做分类，因此其 85.41% Dice 等数字不能与文献中的 3D 病灶级结果直接比较，适合借鉴管线思路而非直接复现数字。

### 真正的新意

- 对照前作看：FracNet（Jin et al., *EBioMedicine* 2020，本文 [24]）直接在 3D CT 上分割肋骨骨折；[11–13] 用圆柱投影/肋骨展开（rib unfolding）把肋骨笼重排成 2D 视图。MAPNet 新增的是「经典图像处理逐肋提取 + 两个正交角度 2D 投影 + 可学习双视角注意力融合 + 2D U-Net」的组合，把 3D 分割问题整体转成 2D 投影图分割（§1、§2.3–2.4）。
- 机制层面不是新原理：RE 模块的五步（自适应阈值、连通域去噪、形态学闭运算、测地膨胀填髓腔、K-means 去非肋骨）都是传统图像处理；MPF 的融合借鉴 [29–31]（CFNet、ME-Net、MV-RAN），本质是两个分支共享卷积后做 2 通道 Softmax 空间门控（Eq. (8)）；FS 是标准 2D 编码-解码 + 跳跃连接（Fig. 6）。作者称 "avoid the down-sampling of 3D CT data"，代价是投影丢失深度、且 2D 掩膜如何映回 3D 未交代。
- 判断范围：仅限正文 10 页（未提供补充材料、未检索到代码/项目页）。

### 最强证据

- **Table 2 内部对照（MAPNet vs No Fusion）**：Acc 88.06 vs 85.05、Sensitivity 89.26 vs 83.09、Specificity 87.58 vs 80.98、Dice 85.41 vs 80.53（+4.88 pp）、IoU 80.37 vs 75.68（+4.69 pp）、HD 4.34 vs 4.94。这是全文唯一能把增益归因到 MPF 模块的证据，支持「双正交视角融合在作者管线内确有贡献」。
- **相对 2D/3D 基线的领先**：UNet-att Dice 76.47、UNet 66.86、UNet-3D 43.08，MAPNet 85.41 为全表最高；Fig. 7–8 的定性结果方向一致（MAPNet 掩膜与 GT 最接近）。
- 但这些基线是否使用同样的 RE + 逐肋投影输入、是否同等调参、参数量/算力是否对等均未交代（见下），因此只能算「在作者实现的对比中更优」，不足以证明相对已有 3D 方法或调优后的 2D 方法的领先。作者在 Fig. 10 也承认细长/薄骨折分割效果较差。

### 关键缺口与适用边界

1. **消融不完整**：只有 No Fusion 一组。RE、Gamma 预处理、正交双视角本身、注意力融合 vs 简单拼接、FS 深度均无消融；No Fusion 的具体配置（单视角还是双视角去融合）也未写明，无法判断 +4.88 Dice 是来自多视角信息还是注意力机制本身。
2. **基线公平性与实现细节缺失**：所有模型均无优化器、学习率、batch size、epoch、硬件、损失设置；无参数量/FLOPs/推理时间对比。UNet-3D 的 Dice 43.08 远低于 2D UNet 的 66.86，与 3D 骨折分割的已知水平不符（论文只解释为 3D 分割后投影到 2D 比较），不能排除 3D 基线因显存下采样或未调优而被削弱；最多只能说「证据不足以支持相对 3D 方法的优越性」，而不是已证明 2D 投影优于 3D。
3. **数据与评测口径**：私有 600 例 CT（2 家医院、4 台设备，层厚 < 2.0 mm、512×512），按 500/50/50 划分；未说明患者级/设备级分层，无跨中心或跨设备泛化实验；测试仅 50 例 CT（301 个骨折）。未用公开 [[RibFrac]] 基准，缺少与 FracNet 等 3D 病灶级结果的同口径对照；2D 投影空间的 Dice/IoU/HD 与 3D 病灶级指标定义不同，不能直接比较。未说明指标是逐例平均还是汇总、HD 单位（像素/mm）及是否对空预测有处理。
4. **Table 1 内部不一致**：train/val 的 projection label 是骨折数 ×2（4720=2×2360，414=2×207），test 却写 301=1×301（按 ×2 应为 602），总计 5435=4720+414+301（按 ×2 应为 5736）。可能是测试实际只用单视角或有笔误，但直接影响复现与数据理解。
5. **标题 “multiclass” 名不副实**：作者明说五种骨折类型（displaced / non-displaced / buckle / segmental / healed callus）"detected but not classified in this study"，任务是二值骨折分割，既无分类头也无分类别指标。
6. **公式与符号问题**（详见方法各节）：Eq. (4) 文字把 $\oplus$/$\ominus$ 说成 erosion/dilation，与数学形态学惯例相反（按公式实际是闭运算）；Eq. (5) 未给初始 $X_0$；Eq. (7) 未给第二个正交投影的公式，$b_y$ 用 $s_z,c_z$，$P_{\text{in}}$ 的上标 $k/j$ 不一致；Eq. (10) 的 $TP_n/TP_P/FN_p/FP_p$ 与 $\alpha,\beta$ 未定义、形式也不是标准 Dice loss；Eq. (11) 的 $w_i$ 未定义；Eq. (1) 的 $A$ 与窗宽窗位数值未给。这些都使损失和预处理无法按原文精确复现。
7. **误差传播与失败模式**：RE 是固定经典管线，阈值/连通域/K-means 一旦失败会连带破坏投影与分割；论文没有报告 RE 的分割准确率或端到端失败率，只展示有利个例（Fig. 3、4、8–10），Fig. 10 自认细长薄骨折偏弱。

### 潜在改进方向

1. 在公开 RibFrac（含修正标注）或独立外部多中心集上复评，按病例级/骨折级两套口径报告，并交代 2D 投影结果映回 3D 的方式。
2. 补齐消融：去 RE、去 Gamma、单视角 vs 双正交 vs 拼接 vs 注意力融合、FS 深度与参数量，逐个量化 Dice/IoU/HD。
3. 公平基线与成本对比：同预处理下 2D UNet / UNet-att / Transformer，以及全分辨率 patch 的 3D 方法（FracNet、[[SA-FracNet]]），报告参数量、FLOPs、训练/推理时间。
4. 针对细长/薄骨折：形状感知损失、更高分辨率特征、多尺度融合；若坚持 “multiclass”，加入骨折类型分类头并按类型报告指标。
5. 公开代码、划分与超参，澄清 Table 1 与 Eq. (4)(5)(7)(10)(11)。

### 可复现性评估

- [ ] 代码开源：正文未提供代码或项目主页链接（未检索外部仓库）
- [ ] 预训练模型：未提及权重释放
- [ ] 训练细节完整：未给出优化器、学习率、batch size、epoch、硬件、损失权重与 RE 参数
- [ ] 数据集可获取：私有数据（2 家医院 600 例 CT）未公开；也未使用公开 RibFrac

---

## 元信息

| 项目 | 内容 |
|------|------|
| 机构 | 东南大学影像科学与技术实验室 / 计算机科学与工程学院（Yuan Gao, Zhan Wu, Hui Tang, Yang Chen, Jean-Louis Coatrieux 等）；解放军总医院海南医院信息科（Han Chen）；南京航空航天大学计算机科学与技术学院（Rongjun Ge）；南京大学医学院附属金陵医院医学影像科（Dazhi Gao）；南京鼓楼医院放射科（Xiaoli Mai）；北部战区总医院放射科（Libo Zhang, Benqiang Yang）；法国雷恩第一大学 Inserm 中法生物医学信息研究中心（Jean-Louis Coatrieux） |
| 日期 | IJCARS 2022, 17:1115–1124（Received 2 July 2021；Accepted 9 March 2022；Published online 6 April 2022） |
| 项目主页 | 正文未提供 |
| 对比基线 | [[3D U-Net\|UNet-3D]] [32]、[[Attention U-Net\|UNet-att]] [33]、[[U-Net\|UNet]] [34]、No Fusion（本文去融合模块） |
| 链接 | [DOI: 10.1007/s11548-022-02607-1](https://doi.org/10.1007/s11548-022-02607-1) ｜ 本地 PDF：`/Users/codecat/work/imedway/ribfrac/papers/s11548-022-02607-1.pdf` |
| 阅读范围 | 正文 10 页全部（Fig. 1–10、Table 1–2、Eq. (1)–(11)）；无补充材料，未检索代码 |

---

## 一句话总结

> 用经典图像处理逐肋提取 + 双正交投影 + 注意力融合 + 2D U-Net，把 3D CT 肋骨骨折分割转为 2D 投影图分割，在私有 600 例数据上报 Dice 85.41%。

---

## 核心贡献

1. **MAPNet 多角度投影框架**：避开 3D 高分辨 CT 的裁剪/下采样，把逐根肋骨投影成两张正交 2D 图像后分割（§1、§2、Fig. 1）。
2. **肋骨提取（RE）模块**：自适应阈值骨架边缘 + 连通域去噪 + 形态学填充 + 髓腔填充 + K-means 去非肋骨，分离每根肋骨（§2.2、Fig. 3、Eq. (2)–(6)）。
3. **多角度投影融合（MPF）模块**：对冠状面/矢状面两张正交投影做共享权重卷积、拼接 Softmax 生成 $A_{\text{att}}, B_{\text{att}}$ 并逐元素软加权融合（§2.3、Fig. 4–5、Eq. (7)–(8)）。
4. **骨折分割（FS）模块与私有数据验证**：5 级 2D 编码-解码 + 跳跃连接，Dice + BCE 联合损失；600 例 CT 上准确率 88.06%、Dice 85.41%、IoU 80.37%、HD 4.34（§2.4、§3、Table 2）。

---

## 问题背景

### 要解决的问题

CT 肋骨骨折的自动、准确分割。3D CT 数据高分辨率且体积大，受显存限制输入通常要被裁剪或下采样，导致分辨率损失与数据批次类别不平衡，进而降低分割性能（§1、Abstract）。

### 现有方法的局限

- 人工阅片耗时、易漏诊：肋骨窄而弯曲、长短不一、骨折形态多样，CT 上的误诊率明显高于胸骨等骨骼（§1）。
- 已有深度学习工作 [11, 22, 23] 多为检测或分类，精度不够；[24]（FracNet）虽做分割，但仍受 3D 数据内存与预处理耗时限制（§1）。
- 3D 体积分析需要额外裁剪/下采样预处理，既丢信息又慢（§1）。

### 本文的动机

- 用多角度 2D 投影替代 3D 输入：保留整幅图像与组织结构的完整性；保留长跨度肋骨与离散骨折的全局结构信息；2D 处理更快（§1）。
- 胸片是胸部外伤首选检查，2D 数字放射图比 3D CT 冗余更少，更利于平衡检测精度与速度（§2.3）。
- 单角度投影存在重叠伪影，故用两个正交角度投影并学习融合模块突出骨折目标（§2.3）。

---

## 方法详解

### 模型架构

MAPNet 是**四阶段 2D 投影分割管线**（§2、Fig. 1）：

- **输入**：原始胸部 3D CT 图像。
- **① 图像预处理**（§2.1）：用 [[伽马校正]] 调整窗宽窗位，统一不同 CT 设备的像素分布（Eq. (1)）。
- **② 肋骨提取 RE**（§2.2）：[[自适应阈值分割]] → [[连通域分析]] 去噪 → [[数学形态学]] 闭运算与测地膨胀填髓腔 → [[K-means聚类]] 剔除脊柱等非肋骨，逐根分离肋骨（Eq. (2)–(6)）。
- **③ 多角度投影融合 MPF**（§2.3）：对每根肋骨做 [[多角度正交投影]]（冠状面 + 矢状面）得到 2D 投影 A、B → 共享权重卷积 → 拼接 → Softmax 得注意力图 $A_{\text{att}}, B_{\text{att}}$ → 逐元素加权求和得到 Fusion（Eq. (7)–(8)）。
- **④ 骨折分割 FS**（§2.4）：5 级 2D 编码-解码网络 + [[跳跃连接]] 做 [[多尺度特征融合]]（[[U-Net]] 式结构）→ Dice + BCE 联合损失（Eq. (9)–(11)）→ 输出 2D 骨折分割掩膜。
- **输出**：2D 投影图上的骨折分割结果（Fig. 1 右端 Result visualization）。

#### Figure 1: The pipeline for rib fracture segmentation in CT images / 肋骨骨折分割总体流程

![[MAPNet_fig1_pipeline.jpg]]

**说明**：上排自右向左为输入 CT → 图像预处理 → 肋骨提取模块（多张横断面骨架提取效果 + 冠状位肋骨笼渲染）；下排为多角度投影融合模块（Projection A/B → 共享权重 Conv → 拼接 → Softmax → 注意力加权 → Fusion）→ 骨折分割模块（融合模块 → 5 级 2D 编码-解码 → Segmentation Output）→ 结果可视化。核心思路是把 3D 容积问题压到逐肋 2D 投影图上。

### 模块 1：图像预处理（§2.1，Eq. (1)，Fig. 2）

不同 CT 扫描设备输出的图像在像素值、灰度分布上存在差异（Fig. 2 中 GE Discovery GT750HD 与 SOMATOM Sensation 16 的同一层面差异明显），预处理用 [[伽马校正]] 调整窗宽窗位，尽量避免纹理特征损失 [25–27]。

#### Figure 2: Difference of JPG images between different CT scanning devices / 不同 CT 设备的图像差异

![[MAPNet_fig2_ct_devices.jpg]]

**说明**：(a) 来自 GE Discovery GT750HD，(b) 来自 SOMATOM Sensation 16；两图的灰阶范围、对比度与背景分布明显不同，说明需要统一的灰度归一化。

##### 公式 1: [[伽马校正|设备间灰度归一化]]

$$
V_{\text{out}} = A V_{\text{in}}^{\gamma}, \qquad \gamma = \frac{\log_{10} 0.01}{\log_{10}(m/255)}
$$

**含义**：根据图像均值 $m$ 自适应确定 $\gamma$，再对每个像素做幂次变换，拉伸/压缩灰度分布以统一不同设备的图像表现。

**符号说明**：
- $V_{\text{out}}$: 输出图像像素值
- $V_{\text{in}}$: 输入图像像素值
- $A$: 常数（原文称"usually a constant"，未给具体取值）
- $\gamma$: Gamma 值，由图像均值自适应计算
- $m$: 处理图像的平均值

**注**：原文称其"adjusts the window width and level using a gamma correction"，但未给窗宽/窗位及 $A$ 的具体数值；当 $m=255$ 时 $\log_{10}(m/255)=0$ 会除零，实际实现如何处理未说明（推断）。

### 模块 2：肋骨提取（RE）模块（§2.2，Eq. (2)–(6)，Fig. 3）

RE 模块包含五步：(i) 骨架边缘提取；(ii) 噪声消除；(iii) 骨架形态学填充；(iv) 髓腔低密度区填充；(v) 非肋骨剔除，最终把每根肋骨从原始 CT 中分离出来。

#### Figure 3: Rib extraction process diagram / 肋骨提取过程示意

![[MAPNet_fig3_rib_extraction.jpg]]

**说明**：(a) 骨架边缘提取效果，可见肋骨轮廓为连续亮线；(b) 形态学提取结果，红圈标出髓腔低密度区域；(c) 前后位（anteroposterior）上的肋骨提取效果，脊柱等非肋骨已被剔除。

##### 公式 2: [[自适应阈值分割|骨架自适应阈值]]

$$
V_{\text{th}} = \operatorname{sort}(V_{\text{img}})(1-p)
$$

**含义**：对整幅图像像素值排序，按骨骼像素占比 $p$ 取高分位阈值，自动选出高灰度的骨骼候选（Fig. 3a）。

**符号说明**：
- $V_{\text{th}}$: 分割阈值
- $\operatorname{sort}(V_{\text{img}})$: 对整幅图像像素值排序
- $p$: 骨骼像素所占比例（原文未给具体数值）

**注**：原文把 $(1-p)$ 直接写在 $\operatorname{sort}(V_{\text{img}})$ 后，未说明是分位位置还是下标，也未给 $p$ 的取值。

##### 公式 3: [[连通域分析|小连通域噪声剔除]]

$$
V_{\text{img}} = \begin{cases} C_k, & \text{if } \operatorname{Area}(C_k) > \lambda \\ 0, & \text{otherwise} \end{cases}, \quad k = 1, 2, 3, \dots
$$

**含义**：对每个连通分量 $C_k$ 计算面积，面积不超过 $\lambda$ 的孤立噪声点置 0；依据是骨骼边缘为连续线而噪声为孤立点。

**符号说明**：
- $C_k$: 第 $k$ 个连通分量
- $\operatorname{Area}(C_k)$: 连通分量面积
- $\lambda$: 面积阈值（原文未给数值）
- $V_{\text{img}}$: 处理后的图像（原文以同名变量覆盖输入）

##### 公式 4: [[数学形态学|骨架形态学闭运算]]

$$
V_m = (V_{\text{in}} \oplus e) \ominus e
$$

**含义**：用结构元素 $e$ 先对骨架做膨胀、再腐蚀（闭运算），把相连的骨骼轮廓填成完整区域（Fig. 3b）。

**符号说明**：
- $V_{\text{in}}$: 输入骨架图像
- $e$: 结构元素
- $\oplus, \ominus$: 原文文字称"erosion and dilation"（顺序与数学形态学惯例相反；按公式实际是先膨胀后腐蚀的闭运算）

##### 公式 5: [[数学形态学|髓腔低密度区域填充]]

$$
X_k = (X_{k-1} \oplus e) \cap V_{\text{in}}, \quad k = 1, 2, 3, \dots
$$

**含义**：在输入 $V_{\text{in}}$ 的约束下反复对 $X$ 做膨胀（测地膨胀 / 形态学重建），当 $X_k = X_{k-1}$ 时终止，从而把骨内低密度髓腔（Fig. 3b 红圈）填满，强化骨骼细节。

**符号说明**：
- $X_k$: 第 $k$ 次迭代结果
- $e$: 填充用结构元素
- $V_{\text{in}}$: 输入图像，作为约束掩膜（原文称"input image"，是否已二值化未说明）
- 初始 $X_0$ 未给出

##### 公式 6: [[K-means聚类|K-means 簇中心更新]]

$$
\mu_k = \frac{\sum_{i=1}^{N} r_{ik} x_i}{\sum_{i=1}^{N} r_{ik}}, \qquad r_{nk} = \begin{cases} 1, & \text{if } x_n \in k \\ 0, & \text{else} \end{cases}
$$

**含义**：把骨架数据点按距离分到 $k$ 个簇中，迭代更新簇中心，将肋骨与脊柱等其他骨质分到不同簇，从而只保留肋骨（Fig. 3c）。

**符号说明**：
- $\mu_k$: 第 $k$ 个簇的中心
- $x_i, x_n$: 骨架数据点
- $r_{ik}, r_{nk}$: 点与簇的指示矩阵（原文称"cluster center points matrix"）
- $N$: 数据点总数（原文未显式定义）
- $k$: 聚类簇数（原文未给数值）

### 模块 3：多角度投影融合（MPF）模块（§2.3，Eq. (7)–(8)，Fig. 4–5）

#### (a) 正交角度投影（Orthogonal angular projection）

胸片是胸部外伤的首选检查，2D 数字放射图冗余少于 3D CT，更利于平衡精度与速度。对每根提取出的肋骨单独投影：用平行于 Y 轴的投影 $P_{\text{in}}$ 把 3D 点 $(a_x, a_y, a_z)$ 投到 2D 平面得到 $(b_x, b_y)$。

##### 公式 7: [[多角度正交投影|3D 到 2D 投影与归一化]]

$$
\begin{aligned}
b_x &= s_x a_x + c_x \\
b_y &= s_z a_z + c_z \\
P_{\text{in}} &= \left(b_x^{k}, b_y^{j}\right), \quad k = 1,\dots,\operatorname{shape}(x),\; j = 1,\dots,\operatorname{shape}(y) \\
P_{\text{out}} &= \frac{255}{P_{\max} - P_{\min}} \left(P_{\text{in}} - P_{\min}\right)
\end{aligned}
$$

**含义**：把 3D 肋骨点沿投影方向缩放/平移映射到 2D 网格，再将投影值线性归一化到 $[0, 255]$，得到数字投影图 $P_{\text{out}}$。

**符号说明**：
- $a_x, a_y, a_z$: 原始 3D 点坐标（沿 Y 轴投影，$a_y$ 被丢弃）
- $b_x, b_y$: 投影后 2D 点坐标
- $s_x, c_x, s_z, c_z$: 投影的缩放因子与偏置（原文统称 $s$ 和 $c$）
- $P_{\text{in}}$: 投影得到的二维值；上标 $k/j$ 为列/行索引
- $P_{\max}, P_{\min}$: 投影值最大/最小值
- $P_{\text{out}}$: 归一化后的投影图像素值（0–255）

**注**：原文未给第二个正交角度（矢状面）的投影公式；$b_y$ 写作用 $s_z, c_z$（因沿 Y 投影后第二坐标来自 $a_z$）；$P_{\text{in}}$ 的 $k/j$ 与原式中的 $\text{shape}(x)/\text{shape}(y)$ 对应关系略显混乱。

#### Figure 4: The effect of digital radiography from different angles / 不同角度数字放射投影效果

![[MAPNet_fig4_projection_overlap.jpg]]

**说明**：(a) 单角度投影的肋骨呈 U 形，红圈处为重叠区，其亮度与骨折目标非常接近，易导致误判；(b) 正交角度投影下肋骨被拉直展开，重叠明显减少。

#### (b) 融合模块（Fusion module）

两张正交投影（冠状面与矢状面，记为 A、B）应动态融合，保留有用信息、抑制重叠冗余。作者借鉴 [29–31]，用神经网络模块自学习融合过程。结构见 Fig. 5：A、B 各自过**共享权重卷积**得到两张特征图 → 拼接（图中写 "Contact"，应为 Concat）→ Softmax → 按维度拆成两张注意力图 $A_{\text{att}}, B_{\text{att}}$ → 与对应投影图逐元素相乘后相加。

#### Figure 5: Fusion module can integrate digital projection radiographs using an attention mechanism / 基于注意力机制的投影融合模块

![[MAPNet_fig5_fusion_module.jpg]]

**说明**：Projection A 与 Projection B 分别经共享权重的 Conv 得到特征图，拼接后经 Softmax 产生两张注意力图 $A_{\text{att}}$、$B_{\text{att}}$，各与原投影逐元素相乘（⊙）再求和得到 Fusion。Softmax 使 $A_{\text{att}} + B_{\text{att}} = 1$（逐像素），实质上是一个 2 通道空间门控，可为重叠区域分配更小权重。

##### 公式 8: [[注意力机制|双视角注意力软加权融合]]

$$
\text{Fusion} = A \odot A_{\text{att}} + B \odot B_{\text{att}}
$$

**含义**：在逐像素位置对两个正交投影做凸组合加权，突出骨折目标、抑制重叠区域，得到融合特征图送入 FS 模块。

**符号说明**：
- $A, B$: 两张正交数字投影图
- $A_{\text{att}}, B_{\text{att}}$: 由拼接特征经 Softmax 拆分得到的注意力图
- $\odot$: 逐元素乘积

### 模块 4：骨折分割（FS）模块（§2.4，Eq. (9)–(11)，Fig. 6）

骨折在投影图上属于小目标。FS 模块反复使用**跳跃连接**整合多尺度特征图，最大深度设为 5 级，以避免小目标特征经过多次卷积后被耗尽（Fig. 6 图例：Conv1 n64s1、Conv2 n128s1、Conv3 n256s1、Conv4 n512s1、Conv5 n1024s1）。

#### Figure 6: Fracture segmentation module / 骨折分割模块结构

![[MAPNet_fig6_segmentation_module.jpg]]

**说明**：融合模块输出的两张投影经 5 级编码-解码网络处理，各层之间以虚线箭头表示跳跃连接（编码器特征直接拼接/传递到对应解码层），最终输出分割掩膜（白点为骨折）。网络采用 2D 卷积（非 3D），因此避开 3D 显存限制。

##### 公式 9: [[Dice损失|Dice]] + [[交叉熵损失|BCE]] 联合损失

$$
L = L_{\text{Dice}} + \lambda L_{\text{BCE}}, \qquad \lambda = 1
$$

**含义**：Dice loss 提升小目标分割精度，加权 BCE 改善训练稳定性与收敛；两项等权相加。

**符号说明**：
- $L$: 总损失
- $L_{\text{Dice}}$: Eq. (10) 的 Dice 损失
- $L_{\text{BCE}}$: Eq. (11) 的二元交叉熵损失
- $\lambda$: 权衡系数，原文设为 1

##### 公式 10: [[Dice损失|原文形式 Dice 损失]]

$$
L_{\text{Dice}} = C - \sum_{c=0}^{C} \frac{TP_n(c)}{TP_P(c) + \alpha FN_p(c) + \beta FP_p(c)}
$$

**含义**：按类别 $c$ 累加的类 Dice 形式损失（原文印刷形式）；$C$ 同时作为求和上限与外部常数项。

**符号说明**：
- $c$: 类别索引，求和从 0 到 $C$
- $C$: 类别数（亦作为常数项）
- $TP_n(c), TP_P(c), FN_p(c), FP_p(c)$: 原文符号，未定义下标 $n/P/p$ 的区别
- $\alpha, \beta$: 未定义权重的系数（原文未给数值）

**注**：该式与常见 Dice loss $1-\frac{2TP}{2TP+FP+FN}$ 不同，且 $\alpha,\beta$ 未给值，无法按原文精确复现。

##### 公式 11: [[交叉熵损失|加权二元交叉熵损失]]

$$
L_{\text{BCE}}(X_i, y_i) = -w_i \left[ y_i \log x_i + (1 - y_i)\log(1 - x_i) \right]
$$

**含义**：逐像素加权二元交叉熵；$w_i$ 可对像素/类别加权以缓解骨折前景极小带来的类别不平衡。

**符号说明**：
- $X_i$ / $x_i$: 第 $i$ 个像素的预测概率（原文左侧函数参数写 $X_i$，右侧 log 内写 $x_i$）
- $y_i$: 真值标签（0/1）
- $w_i$: 权重（原文未定义取值方式）

---

## 实验

### 数据集

| 项目 | 内容 |
|------|------|
| 数据来源 | 复旦大学附属华东医院 + 解放军总医院海南医院 |
| 规模 | 600 例胸部 CT（层厚 < 2.0 mm，分辨率 512×512） |
| 扫描设备 | 4 台：GE Discovery GT750HD、GE LightSpeed VCT 64、SOMATOM Definition Flash、SOMATOM Sensation 16 |
| 标注 | 1 名专家放射科医生标注骨折标签 |
| 划分 | 500 训练 / 50 验证 / 50 测试 CT |
| 骨折类型 | 移位、非移位、青枝（buckle）、节段性肋骨骨折及已愈合骨痂；**仅检测、未分类** |
| 增强 | 训练集水平/垂直翻转 4 种操作，训练数据 ×4（4720 → 18,880） |

#### Table 1: The data distribution of rib fracture images / 肋骨骨折数据分布

| 划分 | CT scan | Rib fracture | Projection label | Augmentation |
|------|---------|--------------|------------------|--------------|
| Train | 500 | 2360 | 4720 | 18,880 |
| Validation | 50 | 207 | 414 | – |
| Test | 50 | 301 | 301 | – |
| Total | 600 | 2868 | 5435 | – |

**表格说明**：每例 CT 可含多个肋骨骨折；projection label 按原文定义为"每例 CT 对应两个正交角度投影的骨折标签"。**注意内部不一致**：train、val 的 projection label 均为骨折数 ×2（4720=2×2360，414=2×207），但 test 为 301（=1×301，按 ×2 应为 602），Total 5435=4720+414+301（按 ×2 应为 5736）。作者未解释该差异。

### 实现细节

- **FS 结构**：5 级 2D 编码-解码网络，通道 64/128/256/512/1024（Fig. 6 图例 `Conv1 n64s1` … `Conv5 n1024s1`），每级带跳跃连接。
- **损失**：$L = L_{\text{Dice}} + 1\cdot L_{\text{BCE}}$（Eq. (9)–(11)）；但 Eq. (10) 的 $\alpha,\beta$ 与 Eq. (11) 的 $w_i$ 均未定义。
- **增强**：训练数据水平/垂直翻转，×4（4720→18,880）。
- **未在正文提供**：优化器、学习率、batch size、epoch、硬件、训练/推理耗时、参数量、框架，以及 RE 模块的 $p$、$\lambda$、$e$、K-means 簇数 $k$、Gamma 常数 $A$ 等关键超参。
- **代码/数据/权重**：均未见公开。

### 评价指标

原文说"Four metrics"，实际列出 6 个：Accuracy、Sensitivity、Specificity、[[Dice系数|Dice score]]、[[交并比|IoU]]、[[Hausdorff距离|Hausdorff distance (HD)]]，其中 Accuracy/Sensitivity/Specificity 属于 [[敏感度与特异度]] 一类的像素级混淆指标。原文未说明这些指标是在 2D 投影空间逐图计算还是全体汇总、HD 的单位（像素或 mm）、以及测试集 50 例 CT / 301 个骨折的统计方式（逐病例或逐骨折平均）。

### 主要结果

#### Table 2: The comparison of different methods for rib fractures segmentation / 不同方法肋骨骨折分割对比

| Method | Accuracy ± Std Dev | Sensitivity ± Std Dev | Specificity ± Std Dev | Dice ± Std Dev | IoU ± Std Dev | HD ± Std Dev |
|--------|--------------------|------------------------|------------------------|----------------|---------------|--------------|
| **MAPNet** | **88.06 ± 6.97%** | **89.26 ± 5.69%** | **87.58 ± 7.66%** | **85.41 ± 3.35%** | **80.37 ± 4.63%** | **4.34 ± 3.1** |
| UNet-3D [32] | 50.21 ± 5.25% | 53.93 ± 7.23% | 58.62 ± 8.91% | 43.08 ± 8.32% | 28.85 ± 5.19% | 6.18 ± 0.09 |
| No Fusion | 85.05 ± 7.15% | 83.09 ± 8.65% | 80.98 ± 9.38% | 80.53 ± 3.43% | 75.68% ± 4.75% | 4.94 ± 3.16 |
| UNet-att [33] | 83.39 ± 7.08% | 82.33 ± 5.51% | 85.37 ± 8.68% | 76.47 ± 3.86% | 56.14 ± 4.95% | 5.2 ± 3.63 |
| UNet [34] | 80.48 ± 7.56% | 78.81 ± 9.76% | 78.28 ± 8.77% | 66.86 ± 4.13% | 47.48 ± 5.29% | 5.23 ± 3.88 |

**表格说明与关键发现**：

- **方法关系**（§"Experimental results"）：UNet-3D 在 3D CT 上直接分割后再投影到 2D 以便与 MAPNet 比较；No Fusion、UNet-att、UNet 三者均在 3D 投影出的 2D 图像上运行；No Fusion 是"本文方法去掉融合模块"。
- **MAPNet 全面最优**：Accuracy 88.06±6.97%、Sensitivity 89.26±5.69%、Specificity 87.58±7.66%、Dice 85.41±3.35%、IoU 80.37±4.63%、HD 4.34±3.1（摘要与正文一致）。
- **融合模块的贡献（唯一消融）**：MAPNet 相对 No Fusion：Dice +4.88 pp、IoU +4.69 pp、Sensitivity +6.17 pp、Specificity +6.60 pp、HD −0.60，作者据此认为融合步骤很重要。但 No Fusion 的具体输入配置（是否仍用双视角）未写明，无法判断提升来自多视角信息本身还是注意力融合方式。
- **2D 基线 vs 3D 基线**：UNet-att、UNet 明显好于 UNet-3D，但仍低于 MAPNet；最大差距在 Dice、IoU、HD。UNet-3D 的 Dice 仅 43.08%，与常规 3D 医学分割水平差距较大，作者未报告其训练配置与是否下采样。
- **表格小瑕疵**：No Fusion 的 IoU 印刷为"75.68% ± 4.75%"（百分号位置异常）；UNet-3D 的 HD 标准差 0.09 明显小于其它方法的 3–4 量级，原文未解释。
- **口径提示**：本表是 2D 投影空间、私有 50 例测试集上的结果，不能与公开 [[RibFrac]] 或其他 3D 病灶级论文（如 [[SA-FracNet]]、[[M2SUXNet]]）的 Dice/IoU/HD 直接比较。

### 可视化结果

#### Figure 7: Segmentation results / 分割结果总览

![[MAPNet_fig7_ct_views_segmentation.jpg]]

**说明**：(a) 原始 CT 轴位；(b) 原始 CT 冠状位；(c) 原始 CT 矢状位；(d) 原始 CT 3D 冠状位视图；(e) 原始 CT 3D 矢状位视图；(f) 原始投影图；(g) Ground truth；(h) MAPNet；(i) UNet-3D。MAPNet 的骨折高亮位置与范围与 GT 最接近，UNet-3D 在肋骨笼上多处误检/漏检。

#### Figure 8: Segmentation results: some details / 分割细节对比

![[MAPNet_fig8_segmentation_comparison.jpg]]

**说明**：(a) 原始图像；(b) Ground truth（橙红）；(c) MAPNet（黄）；(d) No Fusion（绿）；(e) UNet-att（橙）；(f) UNet（蓝）。MAPNet 的掩膜形状/位置与 GT 最贴合；No Fusion 次之但边界略差；UNet-att 仅给出一小块、UNet 位置偏移且形态失真，直观呈现 Table 2 的差距。

#### Figure 9: The visualization results of different size feature maps / 不同尺度特征图可视化

![[MAPNet_fig9_feature_maps.jpg]]

**说明**：(a)–(e) 分别为 16×16、32×32、64×64、128×128、256×256 的特征图；(f) 在原始投影图上的叠加结果。低分辨率特征覆盖肋骨整体轮廓，随尺度增大高亮逐渐集中到骨折目标位置。作者称这些中间特征图可与分割结果一并提交放射科医生辅助诊断。

#### Figure 10: The segmentation results for elongated shape fractures / 细长形骨折分割结果

![[MAPNet_fig10_elongated_fracture.jpg]]

**说明**：(a) 原始图像；(b) Ground truth（橙红，细长条状）；(c) MAPNet（黄色，面积明显偏小）。作者在 Conclusions 中据此承认细长、薄形骨折的分割效果弱于圆形骨折，是后续工作重点。

---

## 关联笔记

### 基于
- [[U-Net]]: FS 模块的 2D 编码-解码 + 跳跃连接结构基础（[34]）
- FracNet（Jin et al., *EBioMedicine* 2020，本文 [24]）: 同为肋骨骨折分割，本文动机针对其 3D 数据内存/下采样问题（未在库内）
- [11–13] 肋骨展开（rib unfolding）与投影可视化: 2D 投影思路的先例

### 对比
- [[SA-FracNet]]: 同为肋骨骨折分割（3D 检测 + SDM 多任务分割，RibFrac 80/40 例），与本文的 2D 投影路线与口径均不同，Dice 不可直接比较
- [[M2SUXNet]]: 3D CT 肋骨骨折分割，自划 55 例测试集 Dice 75.34%，可作为 3D 路线参照
- [[3D U-Net|UNet-3D]] / [[Attention U-Net|UNet-att]] / [[U-Net|UNet]]: Table 2 的 2D/3D 基线

### 方法相关
- [[多角度正交投影]]: 核心思路，正交双视角投影（Eq. (7)）
- [[伽马校正]]: 设备间灰度归一化（Eq. (1)）
- [[自适应阈值分割]] / [[连通域分析]] / [[数学形态学]] / [[K-means聚类]]: RE 模块五步
- [[注意力机制]]: MPF 双视角 Softmax 注意力加权（Eq. (8)）
- [[多尺度特征融合]]: FS 模块跳跃连接多尺度整合
- [[Dice损失]] / [[交叉熵损失]] / [[Dice系数]] / [[交并比]] / [[Hausdorff距离]] / [[敏感度与特异度]]: 损失与评价指标

### 数据相关
- [[RibFrac]]: 公开肋骨骨折基准（约 660 例 CT、5304 骨折），本文**未使用**，是其证据缺口之一

---

## 速查卡片

> [!summary] Deep learning-based framework for segmentation of multiclass rib fractures in CT utilizing a multi-angle projection network
> - **核心**: 用逐肋双正交 2D 投影 + 注意力融合 + 2D U-Net 避开 3D CT 下采样，实现肋骨骨折分割
> - **方法**: RE（阈值/连通域/形态学/K-means）→ MPF（双视角 Softmax 软加权）→ FS（5 级 2D U-Net，Dice+BCE）
> - **结果**: 私有 600 例 CT（测试 50 例/301 骨折）上 Dice 85.41±3.35%、IoU 80.37±4.63%、HD 4.34±3.1；No Fusion 消融 Dice 80.53
> - **判决**: 👀 管线思路值得借鉴，但单中心小测试集、仅一组消融、基线/实现细节缺失、multiclass 未分类，数字不可直接对外比较
> - **代码**: 正文未提供

---

*笔记创建时间: 2026-12-29*

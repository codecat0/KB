---
Date: 2026-12-02
tags:
  - 无监督
  - 息肉内镜
  - SAM
来源: Nature Biomedical Engineering
年份: "2025"
机构: 复旦大学基础医学院数字医学研究中心、中山医院内镜中心、香港科技大学等
Code: https://github.com/shuowang26/EndoKED
---

> [!总结]
> **核心贡献一句话**：提出 EndoKED 知识提取与蒸馏范式，利用大语言模型（LLM）和大视觉模型（LVM，如 SAM）从真实世界大规模图文结肠镜记录（约 100 万张图像）中自动生成像素级标注，进而预训练出泛化能力更强、数据效率更高的息肉检测/分割/光学活检模型。

## 1. 摘要总结

结肠镜 AI 系统通常依赖专家标注的图像数据集，但标注成本高、规模有限，制约了模型性能与泛化能力。日常临床产生的大量图文结肠镜记录（图像 + 自由文本报告）是宝贵数据源，却难以直接利用。

本文提出 **EndoKED**（Endoscopy Knowledge Extraction and Distillation）：
1. 用 LLM 从自由文本报告中提取**报告级**息肉是否存在标签；
2. 用多示例学习（MIL）将报告级标签蒸馏到**图像级**；
3. 用类激活图（CAM）得到区域级边界框，再提示 Segment Anything Model（SAM）生成**像素级**掩码；
4. 迭代精炼后训练分割模型，并用蒸馏出的大规模数据预训练视觉骨干网络。

在约 1 百万张图像的多中心数据上验证后，EndoKED 在报告级/图像级检测、像素级分割上表现优异；预训练后的分割模型达到 SOTA 并显著提升跨中心泛化与抗伪影能力；用于光学活检的转移学习模型仅需少量病理标签即可达到资深内镜医师水平，并在内外部及前瞻性验证中保持高性能。

## 2. 要解决的问题与研究动机

### 核心痛点
- 结肠癌是全球第二大癌症死因，结肠镜是筛查金标准，AI 辅助可提高腺瘤检出率并实现实时光学活检。
- 现有深度学习模型需要大量像素级专家标注，成本高、规模小、多样性不足 → 泛化差、对伪影敏感。
- 医院信息系统每天产生海量原始记录（数十张截图 + 结论性文本报告），但图像-文本配对复杂：一次检查约 60 张图，仅少数含病变；报告偏结论性而非描述性。

### 现有方法局限
- CLIP 类多模态对比学习适合放射学报告（一对一描述性），但不直接适配结肠镜“多图-单报告”场景。
- 半监督/弱监督分割仍依赖部分专家标注，扩展到百万级数据成本依然高。
- 光学活检需要病理确认的良恶性标签，数据收集更困难。

### 研究动机
利用新兴基础模型（LLM 理解文本、LVM 如 SAM 生成掩码）实现**零专家标注**的知识挖掘，把历史原始记录转化为带像素级标注的数据集，并预训练通用视觉骨干，实现数据高效的下游临床任务。


## 3. 方法拆解（EndoKED 范式）

### 3.1 整体流程

![[Leveraging large language and vision modelsfor knowledge extraction from large-scaleimage–text colonoscopy records-1796199098920.webp]]

### 3.2 关键模块

**（1）LLM 报告级标签提取**
- 模型：ChatGPT (GPT-3.5)、Claude、ERNIE（均支持中文）。
- 方式：设计问答提示，让模型以“内镜医师”角色判断报告中是否存在息肉（Yes/No）。
- 结果：在三家医院各 100 份报告上，三种 LLM 准确率均为 **100%**（与人工标注完全一致）。

**（2）EndoKED-MIL：报告级 → 图像级**
![[Leveraging large language and vision modelsfor knowledge extraction from large-scaleimage–text colonoscopy records-1796199220124.webp]]
- 结构：教师-学生双分支。
  - 教师：图像编码器（ResNet18）+ 注意力池化（Attention-based MIL + DSMIL 双流）→ 报告级预测。
  - 学生：共享编码器 + 实例预测头 → 图像级预测。
- 训练：教师用报告级真值（LLM 标签）训练；学生用教师注意力分数作为伪标签训练。
- 推理：仅用学生网络得到每张图分数，取 max 作为报告级预测。
- 公式要点：
  - 伪标签融合：$\hat{Y}_i = \frac{1}{2}(A_{t1}(f_t(X_i)) + A_{t2}(f_t(X_i)))$
  - 损失：教师与学生均用交叉熵。

**（3）弱监督像素级分割（CAM + SAM 迭代）**
![[Leveraging large language and vision modelsfor knowledge extraction from large-scaleimage–text colonoscopy records-1796199239233.webp]]
- 图像级标签 → ViT 基弱监督语义分割框架生成 CAM。
- 利用中间层 patch 关系（InfoNCE 对比损失）缓解 CAM 不完整/不准确问题。
- 将 CAM 转为边界框，作为 SAM 提示 → 生成伪掩码。
- 用伪掩码训练 EndoKED-SEG；再由 EndoKED-SEG 生成新掩码与新边界框，反馈给 SAM，**迭代精炼**。

**（4）光学活检转移学习（EndoKED-PATH）**
- 直接复用 EndoKED-MIL 编码器作为骨干。
- 更换轻量预测头（两层全连接），在少量病理标签上微调。
- 任务：二分类（良性 vs 需治疗的前恶性/恶性，按修订 Vienna 标准）。

### 3.3 网络与实现细节
- 编码器：ResNet18（MIL）、ViT（WSSS）。
- 分割骨干：多种（U-Net、U-Net++、Polyp-PVT、FCBFormer、Polyp-CASCADE、PIDNet 等）。
- 代码已开源。

## 4. 训练或推理流程

### 数据规模
- 总记录：14,177 例（约 100 万张图像）。
  - 中山医院：8,730 回顾 + 405 前瞻。
  - 厦门中山：1,238。
  - 郑州中心：3,404。
  - 988 医院：400（外部）。
- 训练：13,372 回顾记录；内部测试 400；外部 400；前瞻 405。
- 光学活检：训练 716 张（来自 250 例有病理记录），内部 155、外部 502、前瞻 202。

### 训练流程
1. LLM 批量提取报告级标签（无需微调）。
2. 端到端训练 EndoKED-MIL（教师-学生联合）。
3. 用图像级标签训练 ViT-WSSS 得 CAM → SAM 生成初始伪掩码。
4. 迭代：伪掩码 → 训练 SEG → 新掩码/边界框 → SAM 更新。
5. 用最终像素级标注预训练各类分割/检测模型。
6. 光学活检：固定或微调编码器 + 新头，在病理数据上微调。

### 推理
- 息肉帧检测：学生网络直接输出图像分数。
- 分割：EndoKED-SEG 或预训练后的任意分割网络。
- 光学活检：EndoKED-PATH 直接输出恶性概率。

## 5. 实验设置与关键结果

### 5.1 LLM 报告抽象
![[Leveraging large language and vision modelsfor knowledge extraction from large-scaleimage–text colonoscopy records-1796199453047.webp]]
- 三医院各 100 例：ChatGPT / Claude / ERNIE 准确率均为 **100%**。

### 5.2 EndoKED-MIL 息肉帧检测
![[Leveraging large language and vision modelsfor knowledge extraction from large-scaleimage–text colonoscopy records-1796199476470.webp]]

| 测试集 | 报告级 AP | 图像级 AP |
|--------|-----------|-----------|
| 内部   | 0.983     | 0.901     |
| 外部   | 0.968     | 0.875     |
| 前瞻   | 0.976     | 0.899     |

### 5.3 EndoKED-SEG 像素级分割（无任何公开数据微调，直接测试）

- 平均 DSC：**0.827**  
  （Kvasir-SEG 0.883, CVC-ClinicDB 0.815, CVC-ColonDB 0.806, CVC-300 0.893, ETIS 0.819, PolypGen 0.745）
- 已接近甚至匹配用专家标注训练的 SOTA 模型。

### 5.4 EndoKED 预训练对分割的提升（在 Kvasir-SEG + CVC-ClinicDB 上训练，多数据集测试）
![[Leveraging large language and vision modelsfor knowledge extraction from large-scaleimage–text colonoscopy records-1796200709160.webp]]
![[Leveraging large language and vision modelsfor knowledge extraction from large-scaleimage–text colonoscopy records-1796200729981.webp]]
![[Leveraging large language and vision modelsfor knowledge extraction from large-scaleimage–text colonoscopy records-1796199550714.webp]]
- 几乎所有架构均有提升，尤其跨中心与困难样本：
  - U-Net 在 PolypGen-Frame：+26.5%
  - PIDNet（轻量）：PolypGen-Video +22.3%
  - Polyp-CASCADE 在 PolypGen-Small：+7.1%
- 跨中心变异显著降低；推理速度不变（仍实时）。
- 在 FPPD-13 伪影数据集上，假阳性率从 40.45% 降至 **9.52%**。

### 5.5 光学活检（EndoKED-PATH）
![[Leveraging large language and vision modelsfor knowledge extraction from large-scaleimage–text colonoscopy records-1796200874548.webp]]

| 测试集 | AUC（EndoKED） | AUC（ImageNet 预训练） | 资深医师平均 | 初级医师平均 |
|--------|----------------|------------------------|--------------|--------------|
| 内部   | **0.889**      | 0.833                  | 0.805        | 0.755        |
| 外部   | **0.880**      | 0.796                  | 0.806        | 0.682        |
| 前瞻   | **0.911**      | 0.832                  | 0.824        | 0.799        |

- 数据效率：仅用 10% 病理数据（约 20 张）微调，即可达到 ImageNet 全量数据性能。
- 特征空间 UMAP 显示：EndoKED 预训练后不同中心样本分布更紧凑，表示能力更通用。

## 6. 亮点、局限、适用边界

### 亮点
1. **真正零专家标注**的像素级数据集构建流水线（LLM + MIL + CAM + SAM 迭代）。
2. 大规模真实世界数据（约 100 万图）预训练显著提升泛化与抗伪影能力。
3. 光学活检数据效率极高，达到资深医师水平，仅需少量病理标签。
4. 框架通用：可替换更强 LLM/LVM，也可扩展到其他病变（出血、器械等）。
5. 开源代码与模型，便于复现与二次开发。

### 局限
1. 依赖回顾性报告，可能存在诊断噪声（教师-学生设计有一定鲁棒性，但仍有影响）。
2. 主要为静止白光图像，图像质量与设备差异可能影响结果。
3. 尚未在真实实时结肠镜流程中验证。
4. 光学活检数据集排除了通常不活检的极小直肠息肉（≤2 mm 假定增生性），可能限制对小/组织学均质息肉的表现。

### 适用边界
- 适合有大量历史图文报告的医疗中心做预训练。
- 当前主要针对息肉；其他病变需报告中有明确描述。
- 实时部署前需进一步前瞻性临床试验与伪影/设备鲁棒性验证。



## 7. 对实际应用或研究延展的判断

### 实际应用潜力
- **短期**：作为预训练骨干，提升现有商用/开源息肉检测/分割系统的泛化与假阳性控制。
- **中期**：光学活检模型可辅助“留在原位”决策，减少不必要活检与切除，降低并发症与成本。
- **长期**：把“报告文本 → 像素级知识”的范式推广到其他内镜（胃镜、肠镜、胶囊）甚至超声/CT 报告，实现真正的大规模医疗视觉预训练。

### 研究延展方向
1. 更强基础模型：医学专用 LLM、MedSAM 等替代当前通用模型。
2. 多任务联合蒸馏（息肉 + 出血 + 器械 + 准备质量）。
3. 视频级时序建模（当前主要处理截图）。
4. 因果/反事实知识挖掘：从报告结局反推图像特征，辅助假设生成。
5. 联邦/隐私保护预训练，解决数据不可公开问题。

整体判断：这是一篇将基础模型真正落地到临床数据资产挖掘的标杆工作，方法论清晰、实验扎实（多中心 + 前瞻 + 公开基准），对解决医学影像“标注瓶颈”具有示范意义。



## 8. 术语解释

| 术语 | 解释 |
|------|------|
| **EndoKED** | Endoscopy Knowledge Extraction and Distillation，本文提出的知识提取与蒸馏范式 |
| **MIL** | Multiple Instance Learning，多示例学习。把一次检查的所有图像视为一个“包”，报告级标签是包标签 |
| **CAM** | Class Activation Map，类激活图，用于从分类模型中可视化重要区域 |
| **SAM** | Segment Anything Model，Meta 提出的大视觉分割基础模型，可接受点/框提示生成掩码 |
| **光学活检（Optical Biopsy）** | 不取组织、仅凭内镜图像实时判断息肉组织学性质（良/恶） |
| **Vienna 标准** | 胃肠道肿瘤组织学分类标准，本文用其区分良性（category 1）与需治疗的前恶性/恶性（3/4/5） |
| **DSC** | Dice Similarity Coefficient，分割重叠度指标 |
| **AP** | Average Precision，检测平均精度 |
| **WSSS** | Weakly Supervised Semantic Segmentation，弱监督语义分割 |
| **DSMIL** | Dual-Stream Multiple Instance Learning，双流多示例学习网络 |
| **InfoNCE** | 对比学习常用损失，用于拉近正样本、推开负样本 |

---


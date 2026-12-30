---
type: concept
aliases: [Grounded Diagnostic Segmentation, DiagSeg benchmark, DiagSeg 基准]
---
# DiagSeg

## 定义
"Grounded Diagnostic Segmentation"（诊断落地分割）评测任务与基准：给定医学图像与诊断性问题，模型须先给出诊断判断，再分割与该诊断对应的区域。由 [[MedSIGHT]] 提出，1,655 条 VQA 对每对配一个像素级 mask，覆盖 CT、MRI、X-ray、Pathology、Ultrasound、Endoscopy、Dermatoscopy、OCT 共 8 个模态。

## 核心要点
1. **任务动机**：现有分割 VQA（如 MeCoVQA-G）常在问题中直接给出目标类别（"Segment the liver cancer"），忽略了临床上"先识别异常是什么、再确定范围"的诊断推理过程。
2. **构造**：从 BiomedParse 异常区域 image–mask–description 三元组抽样（源数据集 13 个：Breast Ultrasound、ISIC、CESM、KiTS23、MSD、LIDC-IDRI、NeoPolyp、OCT-CME、PanNuke、COVID-19-CT、QaTa-COV19、SIIM-ACR、UwaterlooSkinCancer），用 GPT-5（`beta-gpt-5-2025-08-07`）按给定提示词生成诊断 QA 与短诊断答案；无异常的纯器官 mask 跳过。提示词见 MedSIGHT Fig 4 / 附录 B.2。
3. **指标**：诊断用 Recall（沿 LLaVA-Med 协议），分割用 mean Dice。
4. **人工校验**：100 例由一名医师按 1–5 打一致性分，均分 4.96/5；扩展 240 例（8 模态×30）两位专家均分 4.77 / 4.79，4 个模态因分数零方差无法算相关系数。校验的是"与生成描述/mask 的一致性"，非诊断正确率。
5. **使用边界**：源数据来自 BiomedParse（>250K 图）同一语料，而 RP、码本、$t\to v$ 对齐、$\mathcal{D}_{\text{inst}}^{g}$ 都使用 BiomedParse；附录 B.1 自承 MedSIGHT 与 MedPLIB 均与源数据集"部分重叠"，未见去污染证据。基线以通用域模型为主，唯一医学统一基线 MedPLIB 分割 Avg 31.8、MedSIGHT 69.9。所以 DiagSeg 上结果不能直接当方法优劣的独立证据，且无双跑/显著性。
6. **获取**：README 给 https://huggingface.co/datasets/Caf0914/DiagSeg ；正文称 1,655 条（§3、Table 7）。

## 代表工作
- [[MedSIGHT]]: 提出 DiagSeg；Table 3 上诊断 Avg 58.9、分割 Avg 69.9（含 US 诊断 51.7 < MedPLIB 71.9）。

## 相关概念
- [[视觉定位]]
- [[医学大视觉语言模型]]
- [[区域令牌]]

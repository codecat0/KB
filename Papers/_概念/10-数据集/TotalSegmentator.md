---
type: concept
aliases: [TotalSegmentator, Total Segmentator]
---

# TotalSegmentator

## 定义
Wasserthal et al.（Radiology: AI 2023）发布的 CT 全身多器官分割数据集与基准，标注 104 个解剖结构（含肋骨）。

## 核心要点
1. 覆盖全身 CT 的 104 个解剖结构，常作为 3D 医学分割模型的预训练数据来源。
2. [[STUNet]] 在其上做大规模监督预训练，可作为下游任务（如骨折分割）的微调初始化。
3. RibFrac Challenge 论文指出其肋骨标签来源于在 [[RibFrac]] 上用 [[RibSeg]] 训练的模型——下游预训练收益的归因需注意这一同源关系。

## 代表工作
- [[Deep Rib Fracture Instance Segmentation and Classification from CT on the RibFrac Challenge|RibFrac Challenge]]: FracNet+ 体素分支在 TotalSegmentator 预训练的 STUNet Base 上全模型微调。

## 相关概念
- [[STUNet]]
- [[RibFrac]]
- [[RibSeg]]

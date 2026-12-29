---
title: 研究者档案
description: 关于作者、研究版图与知识库维护说明
---

## 身份与定位

**CodeCat** · 医学影像分析笔记作者

聚焦医学图像分割、多模态大模型与无监督学习，持续精读 MICCAI、CVPR、ICCV、TMI、Medical Image Analysis 等会议与期刊论文，并把可复用的方法沉淀为概念笔记。

- **主攻模态**：CT、MRI、超声、病理切片、内镜
- **核心任务**：医学图像分割、多模态理解与报告生成、弱监督 / 无监督学习、目标检测
- **笔记原则**：每篇精读包含核心贡献、方法拆解、实验对照与独立锐评

## 研究版图

| 方向 | 笔记数 | 代表主题 |
| --- | ---: | --- |
| 图像分割 | 21 | UNet / Transformer / Mamba / SAM / 弱监督 |
| 多模态 | 10 | 医学视觉-语言模型、CLIP 适配、超声报告生成 |
| 无监督 | 2 | 弱监督语义分割、多模态知识抽取 |
| 目标检测 | 1 | 脑肿瘤检测 |
| 生存预测 | 1 | 多模态注意力融合 |
| 即插即用模块 | 1 | 轻量化卷积与损失函数 |

## 代表性笔记

- [[Papers/图像分割/SA-FracNet|SA-FracNet：形状感知肋骨骨折检测与分割]] — 检测 + 分割多任务、像素级对比预训练与形状先验的精读与锐评
- [[Papers/多模态/EchoVLM- Dynamic Mixture-of-Experts Vision-Language Model for Universal Ultrasound Intelligence|EchoVLM：超声通用多模态大模型]] — MoE 视觉-语言模型在超声场景的适配
- [[Papers/多模态/MedCLIPSeg Probabilistic Vision–Language Adaptation for Data-Efficient and Generalizable Medical Image Segmentation|MedCLIPSeg：概率视觉-语言适配的分割]] — 数据高效、可泛化的多模态分割思路
- [[Papers/无监督/Token Contrast for Weakly-Supervised Semantic Segmentation|Token Contrast：弱监督语义分割]] — 视觉 Transformer token 一致性驱动的弱监督分割
- [[Papers/图像分割/图像分割|图像分割目录页]] 与 [[Papers/_概念/_概念|概念库目录页]] — 按方向与主题整理的完整入口

## 学术关注

- **会议**：MICCAI、CVPR、ICCV、AAAI、MIDL
- **期刊**：IEEE TMI、Medical Image Analysis、IEEE TMM、Nature Biomedical Engineering
- **方法关键词**：分割、多模态大模型、Mamba、Transformer、SAM、弱监督、目标检测

## 知识库维护说明

> **Editorial Note** — 这份知识库不是论文摘要的堆叠，而是持续更新的研究档案。

- **`Papers/`**：按研究方向组织的论文精读，结构统一为锐评、核心贡献、问题背景、方法详解、实验与分析、关联笔记
- **`Papers/_概念/`**：沉淀跨论文复用的通用概念，包括数据集、损失函数、网络模块与训练策略
- **图表规范**：关键公式与图表嵌入对应章节而非单独成章，结论标注原文表格与图号，便于回溯核对
- **目录页**：各方向目录页与概念目录页由脚本自动生成，标注 `MOC / auto-generated`，请以笔记正文为准

## 外部入口

- **GitHub**：[codecat0/KB](https://github.com/codecat0/KB)
- **学术主页 / 联系方式**：可在本页底部补充 Google Scholar、ORCID、邮箱或简历 PDF 链接

<!-- 在这里补充公开的学术主页与联系方式，例如：
- Google Scholar：https://scholar.google.com/...
- ORCID：https://orcid.org/...
- Email：you@example.com
-->

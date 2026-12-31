---
title: 研究者档案
description: 关于作者、研究版图与知识库维护说明
---

## 研究方向

聚焦医学图像分割、多模态大模型与无监督学习，关注 CT、MRI、超声、病理切片与内镜等医学影像模态。

- **图像分割**：UNet / Transformer / Mamba / SAM / 弱监督分割
- **多模态**：医学视觉-语言模型、CLIP 适配、超声报告生成
- **无监督**：弱监督语义分割、多模态知识抽取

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

- [[Papers/图像分割/Segment Anything|Segment Anything：提示驱动的通用图像分割模型]] — 图像编码器、提示编码器与掩码解码器的精读与源码要点
- [[Papers/无监督/Leveraging large language and vision modelsfor knowledge extraction from large-scaleimage–text colonoscopy records|EndoKED：大规模图文结肠镜记录知识抽取]] — 用 LLM 从报告抽取弱标签、以 SAM 蒸馏像素级分割
- [[Papers/无监督/Token Contrast for Weakly-Supervised Semantic Segmentation|Token Contrast：弱监督语义分割]] — 视觉 Transformer token 一致性驱动的弱监督分割
- [[Papers/多模态/MedCLIPSeg Probabilistic Vision–Language Adaptation for Data-Efficient and Generalizable Medical Image Segmentation|MedCLIPSeg：概率视觉-语言适配的分割]] — 数据高效、可泛化的多模态医学图像分割
- [[Papers/多模态/Qwen2.5-VL原理|Qwen2.5-VL 原理：源码级拆解]] — 数据处理、动态分辨率视觉编码器、MRoPE 与 LM Decoder
- [[Papers/多模态/Qwen3-VL原理|Qwen3-VL 原理：源码级拆解]] — Interleaved MRoPE、DeepStack、显式视频时间戳与 SigLIP-2 视觉编码器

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
- **学术主页**：[个人学术档案](https://scholar.google.com/citations?hl=zh-CN&user=6rkSrCgAAAAJ&authuser=1&scilu=&scisig=ANhW0C4AAAAAazM2Motk8KfW8-2inu-89tF-lA8&gmla=AD5itApKYi1xkteZUigDnKDrCM49lpmx496b8hPiiguEUsn0CSRhc0rTplGG2Q0AdHVrajyEwSQkiFAb-BZ_vs7m10ceuaTH0dKFjyyHcrQ&sciund=13633187516326979208)
- **联系方式** ： 2049413359@qq.com

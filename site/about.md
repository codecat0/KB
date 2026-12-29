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
- **学术主页**：[个人学术档案](https://scholar.google.com/citations?hl=zh-CN&user=6rkSrCgAAAAJ&authuser=1&scilu=&scisig=ANhW0C4AAAAAazM2Motk8KfW8-2inu-89tF-lA8&gmla=AD5itApKYi1xkteZUigDnKDrCM49lpmx496b8hPiiguEUsn0CSRhc0rTplGG2Q0AdHVrajyEwSQkiFAb-BZ_vs7m10ceuaTH0dKFjyyHcrQ&sciund=13633187516326979208)
- **联系方式** ： 2049413359@qq.com

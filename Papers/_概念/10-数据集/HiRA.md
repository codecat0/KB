---
type: concept
aliases: [HiRes-Aneurysm, HiRes-Aneurysm Dataset, HiRA 数据集]
---

# HiRA

## 定义
HiRes-Aneurysm（HiRA）是论文 [[FAPL-VLM]] 提出的首个 HR-VWI 颅内动脉瘤分割数据集：83 例患者的对比增强 HR-VWI 扫描，共 2,182 张 2D 图像，提供像素级动脉瘤掩膜（两位医师独立标注、第三位资深医师仲裁）。

## 核心要点
1. 规模：83 例患者 / 2,182 张图像；按动脉瘤大小分层：S（<7 mm）266 张、M（7–10 mm）1,109 张、L（>10 mm）807 张。
2. 每张图像配一段短放射学风格文本提示（如 "intracranial aneurysm on brain MRI"），用于语言引导分割与对齐。
3. 经当地 IRB/伦理委员会批准；作者称未来将发布扩展版本。
4. 论文未说明训练/验证/测试划分方式（是否患者级划分未报告）；截至 2026-12-31 数据集与测试集尚未公开（代码仓库仅有 README/LICENSE）。

## 代表工作
- [[FAPL-VLM]]: 提出 HiRA，并在其上报告按尺寸分层的 Dice/IoU（Table 1）、MSD 泛化（Table 2）与消融（Table 3）。

## 相关概念
- [[颅内动脉瘤]]
- [[HR-VWI]]
- [[血管壁强化]]
- [[MSD]]

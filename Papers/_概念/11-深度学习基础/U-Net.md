---
type: concept
aliases: [UNet, U-net, 2D U-Net, UNet]
---

# U-Net

## 定义
由 Ronneberger 等（MICCAI 2015）提出的编码器-解码器分割网络：编码器逐级下采样提取语义，解码器逐级上采样恢复分辨率，并通过同层**跳跃连接**拼接编码器特征以保留空间细节。

## 数学形式
编码：$F_l = \operatorname{Down}_l(F_{l-1})$；解码：$\hat{F}_l = \operatorname{Up}_l(\hat{F}_{l+1}) \oplus F_l$（$\oplus$ 为通道拼接），末端接 1×1 卷积输出逐像素分类。

## 核心要点
1. U 形对称结构，跳跃连接是其核心，弥补下采样丢失的边界/小目标细节。
2. 原始 U-Net 为 2D 卷积，适合 2D 投影图或切片；3D 版本见 [[3D U-Net]]。
3. 参数/内存开销低于 3D 版本，但直接处理 3D 体时需逐层 2D 处理或切片融合。
4. 常作为医学图像分割的基础骨干，配合 Dice/BCE 联合损失与注意力门控（Attention U-Net）等改进。

## 代表工作
- [[SA-FracNet]]: 3D 分割分支以 3D ResUNet 为骨干（相关 3D 变体）。
- [[M2SUXNet]]: 采用 U 形编码-解码结构与 UXNet Block 结合。
- [[MAPNet]]: FS 模块采用 5 级 2D U-Net 式编码-解码网络（Fig. 6），并在 Table 2 中将 UNet 作为 2D 基线（Dice 66.86%）。
- [[Attention U-Net]]: 在跳跃连接中加入注意力门控的变体。

## 相关概念
- [[3D U-Net]]
- [[Attention U-Net]]
- [[跳跃连接]]
- [[多尺度特征融合]]

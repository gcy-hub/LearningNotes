---
type: paper
tags: ['Diffusion', 'DiT', 'Flow Matching', 'VAE']
status: reading
summary: 'In this work, we explore replacing the VAE with pretrained representation encoders (e.g., DINO, SigLIP, MAE) paired with trained decoders, forming what we term Representation Autoencoders (RAEs).'
models: ['RAE', 'DiT-DH']
---

# Diffusion Transformers with Representation Autoencoders

> **参考来源** · Boyang Zheng、Nanye Ma、Shengbang Tong、Saining Xie，纽约大学。[arXiv:2510.11690v1](https://arxiv.org/abs/2510.11690v1)（2025-10-13） · [论文 PDF](https://arxiv.org/pdf/2510.11690v1) · [ICLR 2026 Poster](https://openreview.net/forum?id=0u1LigJaab) · [项目页](https://rae-dit.github.io/) · [官方 GPU `a4d18c4`](https://github.com/bytetriper/RAE/tree/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041) · [官方 XLA `31a442c`](https://github.com/bytetriper/RAE/tree/31a442cf2b0db28f8f0c158f1a068b2c0b95d627)
>
> 正文、页码、公式和图表均按 **arXiv v1**。OpenReview 登记页摘要另报 256 分辨率 FID 1.18，该页面的数值独立于本文引用的 v1 结果。原图表裁自 arXiv v1，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
>
> **精读进度**
>
> - 🔄 §1 引言 · 任务、动机和贡献
> - 🔄 §2 方法 · Pipeline 与公式
> - 🔄 §3 理论 · DiT 为什么需要足够宽
> - 🔄 §4 对比实验 · 重建、生成与评测口径
> - 🔄 §5 消融实验 · 哪个设计在起作用
> - 🔄 §6 讨论 · 可迁移的结论与边界

::: tip 发表信息
- **预印本首发**　2025 年 10 月 13 日（[arXiv v1](https://arxiv.org/abs/2510.11690v1)）
- **正式发表**　2026 年 4 月 20 日，ICLR 2026 Poster，pp. 35791–35820（[ICLR 论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/3c4141c12660ad3625eb4ae845e0a6f9-Abstract-Conference.html)）

**BibTeX**

```bibtex
@inproceedings{ICLR2026_3c4141c1,
 author = {Zheng, Boyang and Ma, Nanye and Tong, Shengbang and Xie, Saining},
 booktitle = {International Conference on Learning Representations},
 editor = {C. Vondrick and B. Hariharan and C. Raffel and L. Pinto and D. Yang and A. Faust},
 pages = {35791--35820},
 title = {Diffusion Transformers with Representation Autoencoders},
 url = {https://proceedings.iclr.cc/paper_files/paper/2026/file/3c4141c12660ad3625eb4ae845e0a6f9-Paper-Conference.pdf},
 volume = {2026},
 year = {2026}
}
```
:::

## 1. 引言 · 任务、动机和贡献

RAE 研究的是 **latent 扩散图像生成**。给定 ImageNet 类别，模型先在 latent 空间从噪声采出图像表示，再解码成 RGB。论文也评估了给定原图的重建和去掉类别条件的生成。

常用的 Stable Diffusion VAE（SD-VAE）会把 $256\times256$ 原图压成 $32\times32\times4$。论文认为，低通道瓶颈限制了信息容量，只用重建目标学到的 latent 也缺少预训练视觉模型的语义结构。REPA 将 DiT 中间层对齐到外部视觉特征。RAE 把这些特征直接用作扩散的数据，去掉额外的表示对齐损失。[论文 §1–3](https://arxiv.org/pdf/2510.11690v1#page=1)

![图 1，RAE 与已有 VAE 方法在 ImageNet 生成上报告的 FID，按是否使用引导和发表时间展示。](/rae/fig1.png)

<p class="note-caption">图 1 · 左侧汇集已有方法，右侧标出 RAE 的 DiT 与宽头版本。看点是生成 FID 与是否使用引导。<a href="https://arxiv.org/pdf/2510.11690v1#page=1">论文原图 · p.1</a></p>

作者冻结 DINOv2、SigLIP2 或 MAE 的视觉编码器，训练一个 ViT 解码器把 patch 特征还原为像素。直接换 latent 会让原有 DiT 表现很差。论文据此调整速度模型宽度、按 latent 总维度平移噪声时间表，并让解码器在编码特征附近见到噪声。最终的 DiT$^{\mathrm{DH}}$ 把宽度集中到一个浅层去噪头。ImageNet 上，v1 报告 $256\times256$ 无引导 FID **1.51**，用 AutoGuidance 后在 $256\times256$ 和 $512\times512$ 均为 **1.13**。[论文 §4–5](https://arxiv.org/pdf/2510.11690v1#page=4)

## 2. 方法 · Pipeline 与公式

![图 2，SD-VAE 的卷积编码与解码和 RAE 的 ViT 特征路径对比，中间皆为 latent diffusion transformer。](/rae/fig2.png)

<p class="note-caption">图 2 · 看右侧蓝色路径。ViT 编码器的空间 patch 表示接到 latent 扩散，输出表示再由 ViT 解码。图中 GFLOPs 按单张 256×256 图计。<a href="https://arxiv.org/pdf/2510.11690v1#page=3">论文原图 · p.3</a></p>

原文用图 2 对照两种 latent 系统，图 5 展开速度网络。两张图合起来可跟完从图像到训练数据、再从噪声到图像的路径。

1. **训练 RAE。** RGB 进冻结的预训练编码器。以默认 DINOv2-B/14 为例，把 $256\times256$ 原图送进编码器前缩到 $224\times224$，得到 $16\times16$ 网格上的 256 个 768 维 patch token。训练 ViT 解码器，每个位置输出 $16\times16$ RGB patch，拼回原图分辨率。训练增强只扰动送给解码器的 token，目标仍是原图。
2. **训练 latent 速度模型。** 固定 RAE。编码器将训练图变成干净 latent，以它和同形状高斯噪声构造带噪 latent，DiT 接收带噪 latent、时间和类别，预测每个位置的 768 维速度。只更新速度模型。
3. **采样。** 给定类别和一张高斯 latent 网格，用速度场把它积分成生成 latent。固定解码器把 latent 拼回 RGB 图。这个阶段可以从纯噪声开始，图中左侧的图像编码路径用于训练或重建。

### 2.1 冻结视觉编码器，训练 ViT 解码器

在论文 §3 的记号中，$x\in\mathbb R^{3\times H\times W}$ 是编码器尺寸下的 RGB 图。编码器 patch 边长为 $p_e$，输出 $N=HW/p_e^2$ 个 $d$ 维 token。解码器每个 token 产出边长 $p_d$ 的 RGB patch，拼成 $3\times H\frac{p_d}{p_e}\times W\frac{p_d}{p_e}$。通常 $p_d=p_e$。DINOv2 的 $H=W=224$、$p_e=14$、$p_d=16$，所以拼回 $256\times256$。SigLIP2-B/16 来自图文监督，MAE-B/16 来自掩码重建，DINOv2 来自自监督蒸馏。论文使用带 registers 的 DINOv2，S/B/L 的 $d$ 分别为 384/768/1024。编码时丢弃 `[CLS]`、`[REG]`，保留 patch token。关闭末层 LayerNorm 的仿射参数，留下逐 token、沿通道的归一化。解码器另加一个可学习的 `[CLS]` 参与计算，输出时丢弃它。[论文 §3、附录 C.1–C.2](https://arxiv.org/pdf/2510.11690v1#page=22)

论文在 §3 与附录 C.2 写出同一组无编号公式。像素 L1 约束颜色和位置，LPIPS 比较图像的感知特征，GAN 项让解码结果接近真实图像。$E$ 是冻结的视觉编码器，$D$ 是可训练解码器，$z$ 是编码 latent，$\hat x$ 是重建图。论文取 $\omega_L=1$、$\omega_G=0.75$。$\lambda$ 自适应地平衡重建和对抗梯度。

$$
\begin{aligned}
z &= E(x),\qquad \hat x=D(z),\\
\mathcal L_{\mathrm{rec}}(x)&=\omega_L\operatorname{LPIPS}(\hat x,x)
  +\operatorname{L1}(\hat x,x)+\omega_G\lambda\operatorname{GAN}(\hat x,x).
\end{aligned}
$$

附录 C.2 将自适应权重写成下面的梯度范数比。$\nabla_{\hat x}$ 表示对重建输出取梯度，$\epsilon$ 稳定分母。附录说明分子用来度量重建梯度，公式沿用了包含 GAN 项的 $\mathcal L_{\mathrm{rec}}$ 记号。公开实现明确取 L1 加加权 LPIPS 作为分子所用损失，对 decoder 最后一层的参数取梯度，分母加 `1e-6`，裁剪权重后 `detach`。[论文附录 C.2](https://arxiv.org/pdf/2510.11690v1#page=23) · [官方权重算法](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/train_stage1.py#L68-L78) · [官方解码器更新](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/train_stage1.py#L373-L420)

$$
\lambda=\frac{\|\nabla_{\hat x}\mathcal L_{\mathrm{rec}}\|}{\|\nabla_{\hat x}\operatorname{GAN}(\hat x,x)\|+\epsilon}.
$$

![表 12，ViT 解码器和使用冻结 DINO-S/8 特征的判别器各自的优化器、损失和启用时点。](/rae/tab12.png)

<p class="note-caption">表 12 · 解码器跑 16 个 epoch，LPIPS 从 epoch 0 起用，判别器从 epoch 6 开始更新，解码器从 epoch 8 起计入 GAN 梯度。<a href="https://arxiv.org/pdf/2510.11690v1#page=22">论文原表 · p.22</a></p>

论文将训练图缩到 $384\times384$ 后随机裁 $256\times256$，判别器的输入插值到 $224\times224$ 并使用 DiffAug。判别器沿用 StyleGAN-T 的主要设计，把特征提取器换成冻结的 DINO-S/8，用标准 BN 替代 virtual BN。表 12 的 Adam 学习率按余弦从 $2\times10^{-4}$ 降至 $2\times10^{-5}$，warmup 1 epoch，batch 512，论文和公开 XLA 配置的 betas 均为 $(0.5,0.9)$。公开 GPU 配置填写 $(0.9,0.95)$，启用 hinge 判别器损失与 `vanilla` 生成器损失，更新判别器时重新取一次无梯度重建。[论文附录 C.2](https://arxiv.org/pdf/2510.11690v1#page=22) · [官方 GPU 训练配置](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/configs/stage1/training/DINOv2-B_decXL.yaml#L16-L75) · [官方 XLA 训练配置](https://github.com/bytetriper/RAE/blob/31a442cf2b0db28f8f0c158f1a068b2c0b95d627/configs/stage1/training/DINOv2-B_decXL.yaml#L25-L53) · [官方判别器更新](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/train_stage1.py#L422-L449)

代码从 DINOv2 输出切掉前五个 token，MAE 切掉一个 `[CLS]`，SigLIP2 直接取 patch 序列。`RAE.encode` 完成输入缩放、颜色归一化、token 转二维网格。Stage 2 另用保存的 latent 均值与方差做标准化，和编码器末层的 LayerNorm 分工不同。`RAE.decode` 撤销 latent 标准化，恢复序列，解码并拼回 RGB。ViT 解码器在进入 blocks 前加可学习的 `[CLS]` 和固定正余弦位置嵌入，像素投影后去掉 `[CLS]`。[官方 DINOv2](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/stage1/encoders/dinov2.py#L15-L36) · [官方编解码](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/stage1/rae.py#L73-L114) · [官方 MAE](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/stage1/encoders/mae.py#L8-L31) · [官方 SigLIP2](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/stage1/encoders/siglip2.py#L8-L28) · [官方 ViT decoder](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/stage1/decoders/decoder.py#L627-L739)

### 2.2 解码器噪声增强 ★

冻结编码器会为每个训练样本产生一个确定 latent。干净 latent 上学到的解码器，采样时会收到扩散产生的近似 latent。论文把训练点周围也变成可见输入，原图监督保持不变。训练样本编码为 $\{z_i\}$，$\delta$ 是点质量。原文用下面的未归一化记法表达离散支撑，其中 $\delta$ 内的 $x$ 指 latent 空间的取值。VAE 可在每个样本处用连续的 $\mathcal N(\mu,\sigma^2\mathbf I)$ 表示 latent，$\mu$ 是中心，$\mathbf I$ 是单位阵。[论文 §4.3](https://arxiv.org/pdf/2510.11690v1#page=7)

$$
\begin{aligned}
p(z)&=\sum_i\delta(x-z_i),\\
\mathbf n&\sim\mathcal N(0,\sigma^2\mathbf I),\qquad
\sigma\sim|\mathcal N(0,\tau^2)|,\\
p_{\mathbf n}(z)&=\int p(z-\mathbf n)\,\mathcal N(0,\sigma^2\mathbf I)(\mathbf n)\,\mathrm d\mathbf n.
\end{aligned}
$$

$\mathbf n$ 是附加噪声，$\sigma$ 是一份样本的噪声标准差，$\tau$ 控制其取值范围的尺度。上式先给定 $\sigma$，再对所有可能的噪声平移积分，相当于给每个训练点铺开一片高斯邻域。论文默认 $\tau=0.8$，表 15 与正文 §4.3 的随机尺度定义一致，附录 G.2 叙述同一档时写作 $\sigma=0.8$。公开 GPU 和 XLA 实现都用每图一个 **均匀** 随机尺度 `noise_tau * torch.rand(...)`，乘逐元素高斯噪声。它只在 RAE 训练模式执行，Stage 2 的官方配置显式置零。[论文 §4.3、附录 G.2](https://arxiv.org/pdf/2510.11690v1#page=26) · [GPU 噪声增强](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/stage1/rae.py#L73-L95) · [XLA 噪声增强](https://github.com/bytetriper/RAE/blob/31a442cf2b0db28f8f0c158f1a068b2c0b95d627/src/stage1/rae.py#L73-L86) · [官方训练配置](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/configs/stage1/training/DINOv2-B_decXL.yaml#L1-L13) · [官方 Stage 2 配置](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/configs/stage2/training/ImageNet256/DiTDH-XL_DINOv2-B.yaml#L1-L14)

### 2.3 Latent Flow Matching 和维度相关时间偏移 ★

论文 §4 和附录 J 在这里把 $x$ 用作**干净 latent**，$\varepsilon$ 为独立标准高斯噪声，$t\in[0,1]$，$\mathbf I_n$ 的大小为输入维数 $n$。线性插值把干净数据从 $t=0$ 连到 $t=1$ 的纯噪声。$\rho_t$ 是该时间对应的 latent 分布。一次训练只抽一个时间，看到这条路径上的一个点。

$$
x_t=(1-t)x+t\varepsilon,\qquad x\sim p(x),\quad
\varepsilon\sim\mathcal N(0,\mathbf I_n),\qquad
\rho_0=p(x),\quad\rho_1=\mathcal N(0,\mathbf I_n).
$$

给定 $x_t$ 的最优速度 $v$ 是路径切向量 $\dot x_t$ 的条件均值。训练时手里已有 $x$ 和 $\varepsilon$，直接用二者之差监督参数为 $\theta$ 的速度网络 $v_\theta$。类别条件在网络里输入，附录为说明 flow 而省略了它。反向传播只更新 DiT 或 DiT$^{\mathrm{DH}}$。[论文 §4、附录 J](https://arxiv.org/pdf/2510.11690v1#page=27) · [官方线性路径](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/stage2/transport/path.py#L18-L29) · [官方路径目标](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/stage2/transport/path.py#L115-L137) · [官方速度损失](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/stage2/transport/transport.py#L185-L209) · [官方 Stage 2 训练循环](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/train.py#L393-L418)

$$
\begin{aligned}
v(x_t,t)&=\mathbb E[\dot x_t\mid x_t]=\mathbb E[\varepsilon-x\mid x_t],\\
\mathcal L_{\mathrm{velocity}}(\theta)
&=\int_0^1\mathbb E_{x,\varepsilon}\!\left[\|v_\theta(x_t,t)-(\varepsilon-x)\|^2\right]\mathrm dt.
\end{aligned}
$$

原有分辨率 shift 主要针对少通道像素或 VAE 网格。论文 §4.2 将空间位置与通道一起计入，$m$ 取 token 数乘通道宽度，$n=4096$ 是参考维数，$t_n$ 是未偏移的时间，$t_m$ 是传给插值路径的时间。$\alpha>1$ 时，中间时间更多落在高噪声侧，端点不变。以 DINOv2-B 的 256 图像设置为例，$m=196608$。官方 GPU 配置先按 `logit-normal_0_1` 抽训练时间再做同一变换，采样端也对时间网格做 shift。[论文 §4.2](https://arxiv.org/pdf/2510.11690v1#page=6) · [官方参考维数与时间分布](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/configs/stage2/training/ImageNet256/DiTDH-XL_DINOv2-B.yaml#L35-L61) · [官方训练时间抽样](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/stage2/transport/transport.py#L155-L182) · [官方 ODE 时间网格](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/stage2/transport/integrators.py#L86-L106)

$$
t_m=\frac{\alpha t_n}{1+(\alpha-1)t_n},\qquad \alpha=\sqrt{m/n}.
$$

### 2.4 DiT$^{\mathrm{DH}}$ · 浅而宽的去噪头 ★

![图 5，带噪 latent、时间和类别进入 DiT。带噪 latent 和时间也直接进入 DDT head，头部输出速度。](/rae/fig5.png)

<p class="note-caption">图 5 · 沿 xₜ 的两条箭头读。它同时进主干和宽头，主干输出给宽头提供条件。<a href="https://arxiv.org/pdf/2510.11690v1#page=8">论文原图 · p.8</a></p>

把所有 DiT blocks 都加宽，计算量会随这些层的宽度增长。论文把一条**直接看到原始带噪 latent** 的路径接进宽头，只在少数层用大宽度。$M$ 是 LightningDiT 主干，$z_t$ 是其条件特征，$H$ 是宽头，$v_t$ 是同 latent 形状的速度，$y$ 是类别条件。$y$ 先作用于主干，经 $z_t$ 影响宽头。论文这里的 $z_t$ 指主干特征，与 RAE 的干净 latent $z$ 不同。[论文 §5](https://arxiv.org/pdf/2510.11690v1#page=8)

$$
\begin{aligned}
z_t&=M(x_t\mid t,y),\\
v_t&=H(x_t\mid z_t,t).
\end{aligned}
$$

默认宽头是 **2 层、2048 维**。XL 主干是 28 层、1152 维。两支都投影原始 $x_t$，主干用时间和类别的嵌入调制。头部的每个 token 用相应的主干特征与时间嵌入做自适应归一化调制，产生注意力和 MLP 的 shift、scale 与 residual gate。主干特征经线性层升到头部宽度，尾层把头部特征投回输入 latent 的通道数。时间用 Gaussian Fourier embedding，主干同时使用绝对位置嵌入和 RoPE，默认头部只用 RoPE。[论文附录 D](https://arxiv.org/pdf/2510.11690v1#page=23) · [官方宽头投影与位置编码](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/stage2/models/DDT.py#L215-L277) · [官方条件调制](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/stage2/models/DDT.py#L125-L152) · [官方双支路前向](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/stage2/models/DDT.py#L339-L362)

![表 13，LightningDiT 的 S、B、L、XL、XXL、H、G、T 默认宽度、注意力头数与深度。](/rae/tab13.png)

<p class="note-caption">表 13 · 这些是模型档位。采用 G 宽度的宽头实际只用 2 层。<a href="https://arxiv.org/pdf/2510.11690v1#page=23">论文原表 · p.23</a></p>

ImageNet $256\times256$ 对照控制为 256 个 diffusion token。RAE 的 DiT patch 为 1，SD-VAE latent 用 patch 2，像素用 patch 16。固定相同主干时，论文称换输入的 patchify 计算差异不到总 GFLOPs 的 1%。宽头实验另外增加两层，并更换了优化配方。DiT 用 AdamW、固定学习率 $2\times10^{-4}$、batch 1024、EMA 0.9999。DiT$^{\mathrm{DH}}$ 用同样的峰值学习率和 batch，40 epoch 恒定 warmup，之后线性降到 $2\times10^{-5}$，EMA 0.9995，梯度裁剪 1.0。论文默认训练 80 epoch，报告 EMA 模型。公开 256 XL GPU 训练 YAML 的 `epochs` 是 1400、`decay_end_epoch` 是 800。论文表 8 的最佳模型行实训长度是 800 epoch。[论文附录 D](https://arxiv.org/pdf/2510.11690v1#page=24) · [官方 XL 训练配置](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/configs/stage2/training/ImageNet256/DiTDH-XL_DINOv2-B.yaml#L70-L91)

### 2.5 从噪声积分到 latent，再解码

附录 J 给出常微分方程（ODE）与随机微分方程（SDE）两种采样形式。$\mathrm dx_t$ 表示 latent 的微小变化，$v$ 是前面学到的速度场，$s$ 是 score，$w_t$ 为连续标量函数，$\bar{\mathbf w}_t$ 是反向 Wiener 过程。SDE 的后两项校正漂移并注入随机增量。最终实验默认用 ODE Euler 50 步，从 $t=1$ 积分到 $t=0$。$s$ 的公式通过条件噪声均值来表达当前分布对位置的梯度，使用 ODE 时只需预测 $v$。[论文附录 D、J](https://arxiv.org/pdf/2510.11690v1#page=27) · [官方选择采样器](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/sample_ddp.py#L135-L164) · [官方噪声到 RGB 路径](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/sample_ddp.py#L246-L277)

$$
\begin{aligned}
\text{ODE}\qquad \mathrm dx_t &= v(x_t,t)\,\mathrm dt,\\
\text{SDE}\qquad \mathrm dx_t &= v(x_t,t)\,\mathrm dt-\tfrac12w_t s(x_t,t)\,\mathrm dt
 +\sqrt{w_t}\,\mathrm d\bar{\mathbf w}_t,\\
s(x_t,t)&=-\tfrac1t\mathbb E[\varepsilon\mid x_t].
\end{aligned}
$$

**AutoGuidance（AG）** 让两张速度网络吃相同的 noisy latent、时间和类别。强网络和较弱、较早的 DiT$^{\mathrm{DH}}$-S 的速度之差用于引导。代码在指定区间内算 `ag_eps + cfg_scale * (eps - ag_eps)`，区间外用强模型。其中变量 `eps` 在这份 velocity 配置里实际装的是速度。论文默认 scale 1.5 与 20 epoch 的弱模型，256 最佳结果用 scale 1.42 和 14 epoch 弱模型。CFG 用的是同一个网络在有类别、空类别时的两个输出。论文仅对表 8 的 RAE + DINOv2-S 的带引导 DiT-XL 行使用 interval CFG，附录称从首步全程开 CFG 会拉高该设置下的 FID，最终 XL + DINOv2-B 最优 CFG 也落后于 AG。[论文附录 I](https://arxiv.org/pdf/2510.11690v1#page=27) · [官方 CFG 与 AG](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/stage2/models/DDT.py#L364-L408) · [256 AG 配置](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/configs/stage2/sampling/ImageNet256/DiTDHXL-DINOv2-B_AG.yaml#L40-L78) · [512 AG 配置](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/configs/stage2/sampling/ImageNet512/DiTDH-XL_DINOv2-B_decXL_AG.yaml#L41-L80)

## 3. 理论 · DiT 为什么需要足够宽

### 3.1 单个 token 的输出瓶颈 · 公式 (1)–(2)

模型从干净特征和全维高斯噪声构造监督目标。即便训练集只有一张图，目标速度也会随噪声在各个方向变化。标准 DiT 最后用固定线性层把内部的 $d$ 个数转成 $n$ 维速度。内部再深，这一层能提供的输出方向仍至多 $d$ 个。[论文 §4.1](https://arxiv.org/pdf/2510.11690v1#page=6)

$$
\mathcal G_d=\{g(x_t,t)=Bf(Ax_t,t): A\in\mathbb R^{d\times n},\ B\in\mathbb R^{n\times d},\ f:[0,1]\times\mathbb R^d\to\mathbb R^d\}.\tag{1}
$$

这里 $n$ 是**单个 token** 的维度，$d$ 是速度网络宽度。前一节时间偏移公式中的 $n$ 则指参考总维数。$A$ 投影输入，$f$ 是宽度为 $d$ 的内部层，$B$ 投影最终速度。$g$ 指整个预测器。下面把该类预测器的均方误差与目标速度的协方差谱联系起来。$W=\varepsilon-x$，$\lambda_i$ 是 $W$ 的协方差按从大到小排列的特征值。加总被宽度限制舍掉的那些方向，就得到误差下界。

$$
\mathcal L(g,\theta)=\int_0^1\mathbb E_{x\sim p(x),\,\varepsilon\sim\mathcal N(0,\mathbf I_n)}
 \big[\|g(x_t,t)-(\varepsilon-x)\|^2\big]\,\mathrm dt
 \ \geq\ \sum_{i=d+1}^n\lambda_i.\tag{2}
$$

单样本实验取 $p(x)=\delta(x-x_0)$。此时 $x_0$ 固定，$W\sim\mathcal N(-x_0,\mathbf I_n)$，每个 $\lambda_i=1$。正文给出的按维平均损失下界是 $\tilde{\mathcal L}(g,\theta)\geq\frac1n\sum_{i=d+1}^n1=\frac{n-d}{n}$。当 $d\geq n$ 时，这个固定线性输出层的秩限制解除，论文称理论函数类可包含最优预测器。有限深度、有限数据和优化条件下的拟合效果仍要看实验。[论文 §4.1](https://arxiv.org/pdf/2510.11690v1#page=6)

### 3.2 附录 B.1 · 投影与特征值 · 公式 (3)–(5)

附录用连续性方程 $\partial_t\rho+\nabla\cdot(v\rho)=0$ 表示速度搬运分布。最优速度预测器 $f^*\in C^0((C^1(\mathbb R^n))^n;[0,1])$ 对时间连续，对空间连续可微。此处用 $y=\varepsilon-x$ 表示目标速度，与前面的类别符号 $y$ 无关。$p_y$ 和 $p_{x_t}$ 分别是目标速度和带噪输入的分布，$w$ 是后者的取值。附录用下列卷积记法表达高斯噪声给目标和中间输入带来的全维支撑。第二式沿用 PDF 的缩放因子写法。对 $n$ 维密度严格换元时，该因子要计入全部维度，且端点分布单独定义。[论文附录 B.1](https://arxiv.org/pdf/2510.11690v1#page=20)

$$
\begin{aligned}
p_y(y)&=\int_{\mathbb R^n}\mathcal N(0,\mathbf I_n)(y+x)p(x)\,\mathrm dx,\\
p_{x_t}(w)&=\int_{\mathbb R^n}\mathcal N(0,t^2\mathbf I_n)(w-x)
  \frac{1}{1-t}p\!\left(\frac{x}{1-t}\right)\mathrm dx.
\end{aligned}
$$

固定 $B$ 时，$g$ 的值落在 $\operatorname{Im}(B)$，其秩 $\operatorname{rank}(B)\leq d$。式 (3) 的 $u_g$ 表示在输出空间找离目标最近的投影点。沿证明读取时，使用包含输出的线性子空间 $\operatorname{Im}(B)$ 作为投影空间。$f$ 的非线性意味着 $\operatorname{Im}(g)$ 本身未必是可作正交投影的线性子空间。

$$
\|g(x_t,t)-y\|^2\geq\|u_g-y\|^2.\tag{3}
$$

式 (4) 对随机样本取期望，并允许选择任意维数不超过 $d$ 的子空间 $S$。$u$ 是用来近似 $y$ 的子空间向量，$P_S$ 是正交投影，留下的能量差是投影未能表示的部分。

$$
\begin{aligned}
\inf_{g\in\mathcal G_d}\mathbb E_{x,\varepsilon}[\|g(x_t,t)-y\|^2]
 &\geq\inf_{g\in\mathcal G_d}\mathbb E[\|u_g-y\|^2]\\
 &\geq\inf_{u\in S;\,\dim S\leq d}\mathbb E[\|u-y\|^2]\\
 &\geq\inf_{S;\,\dim S\leq d}\mathbb E[\|y\|^2-\|P_Sy\|^2].
\end{aligned}\tag{4}
$$

式 (5) 在 $\mathbb E[x]=0$ 时把平方范数的期望写成协方差的迹。$y_i$、$(P_S y)_i$ 是对应坐标，Ky Fan 最大值原理说明最有利的 $S$ 也只能保留最大的 $d$ 个谱方向。原文脚注指出，非中心化的 $\mu=\mathbb E[x]$ 会带来额外的 $\|\mu\|^2-\|P_S\mu\|^2$ 项。$d\geq n$ 时，论文写 $\sup_S\mathbb E[\|P_Sy\|^2]=\mathbb E[\|y\|^2]$，故投影带来的下界为零。[论文附录 B.1](https://arxiv.org/pdf/2510.11690v1#page=21)

$$
\begin{aligned}
\inf_{g\in\mathcal G_d}\mathbb E_{x,\varepsilon}[\|g(x_t,t)-y\|^2]
 &\geq\sum_{i=1}^n\mathbb E[y_i^2]-\sup_{S;\,\dim S\leq d}\sum_{i=1}^n\mathbb E[(P_S y)_i^2]\\
 &=\operatorname{Tr}(\operatorname{Cov}(y))-\sup_{S;\,\dim S\leq d}\operatorname{Tr}(\operatorname{Cov}(P_Sy))\\
 &\geq\sum_{i=1}^n\lambda_i-\sum_{i=1}^d\lambda_i=\sum_{i=d+1}^n\lambda_i.
\end{aligned}\tag{5}
$$

### 3.3 附录 B.2 · 推理误差主张 · 公式 (6)–(8)

附录 B.2 继续比较同一个纯噪声起点 $x_1$ 的两次 ODE 积分。$x_0$ 来自窄模型 $g$，$x_0^*$ 来自最优场 $f^*$。$L>0$ 是作者给 $f^*$ 假设的空间 Lipschitz 常数，即同一时间的输入距离最多被速度场放大 $L$ 倍。这里的 $x,y$ 都是 latent 空间中的点。作者据此声称终点距离有式 (6) 的下界。[论文附录 B.2](https://arxiv.org/pdf/2510.11690v1#page=21)

$$
\begin{aligned}
x_0&=\operatorname{ODE}(g,x_1,1\to0),\qquad
x_0^*=\operatorname{ODE}(f^*,x_1,1\to0),\\
\|f^*(x,t)-f^*(y,t)\|&\leq L\|x-y\|.
\end{aligned}
$$

$$
\|x_0^*-x_0\|\geq\frac{1-e^{-L}}{L}\sum_{i=d+1}^n\lambda_i.\tag{6}
$$

证明把比较过程按 $0\to1$ 记，原文定义 $x_{\leftarrow t}:=x_{-t}$，在该时间记号下写两条轨迹。$\Delta$ 是在同一输入点上的场近似误差。作者在 (7) 将终点误差的中间变化分成场本身的差异和已有轨迹偏差，再在 (8) 乘指数因子积分。[论文附录 B.2](https://arxiv.org/pdf/2510.11690v1#page=21)

$$
\begin{aligned}
\mathrm dx_{\leftarrow t}&=g(x_{\leftarrow t},t)\,\mathrm dt,\\
\mathrm dx^*_{\leftarrow t}&=f^*(x^*_{\leftarrow t},t)\,\mathrm dt.
\end{aligned}
$$

$$
\begin{aligned}
\frac{\mathrm d}{\mathrm dt}\|x^*_{\leftarrow t}-x_{\leftarrow t}\|
 &=\|f^*(x^*_{\leftarrow t},t)-g(x_{\leftarrow t},t)\|\\
 &\geq\|f^*(x_{\leftarrow t},t)-g(x_{\leftarrow t},t)\|
       -\|f^*(x^*_{\leftarrow t},t)-f^*(x_{\leftarrow t},t)\|\\
 &\geq\|\Delta\|-L\|x^*_{\leftarrow t}-x_{\leftarrow t}\|.
\end{aligned}\tag{7}
$$

$$
\begin{aligned}
\left.e^{L\leftarrow t}\|x^*_{\leftarrow t}-x_{\leftarrow t}\|\right|^1_0 &\geq \int_0^t e^{Ls}\|\Delta\|\,\mathrm ds,\\
\Longrightarrow\quad \|x_0^*-x_0\|&=\|x^*_{\leftarrow 1}-x_{\leftarrow 1}\|
 \geq \frac{1-e^{-L}}{L}\sum_{i=d+1}^n\lambda_i.
\end{aligned}\tag{8}
$$

::: warning 推理下界的证据边界
式 (7) 的首个等号将距离的导数写成速度差的模，忽略了速度差在两点连线方向上的投影。附录最后还以定理 1 声称 $\|\Delta\|\geq\sum_{i=d+1}^n\lambda_i$，但定理 1 给的是相对训练目标的**期望平方误差**下界，不能推出这个逐点的场误差下界。因此 (6)–(8) 在此按 v1 记录为原文推理主张。宽度设计直接依赖式 (2) 的训练瓶颈和图 3 的实验。[论文附录 B.2](https://arxiv.org/pdf/2510.11690v1#page=21)
:::

## 4. 对比实验 · 重建、生成与评测口径

### 4.1 数据、指标和控制变量

- **数据。** 解码器和生成模型主要在 ImageNet-1K 上训练。重建在验证集把真实图先编码再解码。生成从噪声采 50,000 张图，以 ADM 提供的 ImageNet 参考统计进行比较。消融默认 $256\times256$、80 epoch、无引导，使用 EMA 参数和 50 步 Euler。$512\times512$ 直接生成在对应分辨率训练解码与扩散。[论文 §3–4、附录 C–E、K](https://arxiv.org/pdf/2510.11690v1#page=24)
- **rFID 与 gFID（越低越好）。** FID 根据 Inception-v3 特征的均值和协方差比较两批图。rFID 比较重建与原图分布。gFID 比较生成与真实数据分布。rFID 衡量的是整批重建质量，对单张图是否逐像素一致没有直接评分。[论文 §3、附录 K](https://arxiv.org/pdf/2510.11690v1#page=28)
- **IS、Precision、Recall 与线性探测 Top-1（越高越好）。** IS 用 Inception 类别概率同时衡量单图类别清晰度和全样本类别多样性。Precision 关注生成图落入真实特征邻域的比例，Recall 关注真实特征覆盖。Top-1 用冻结编码器特征训练线性分类器，考察类别语义。GFLOPs、参数量和 epoch 分别描述计算、规模和训练长度，横向对照时还需看采样方法与引导设置。[论文表 1、附录 K](https://arxiv.org/pdf/2510.11690v1#page=28)

### 4.2 RAE 能保留多少用于重建和识别的信息

![表 1，比较不同编码器和解码器的重建 FID、解码 GFLOPs、线性探测 Top-1。](/rae/tab1.png)

<p class="note-caption">表 1 · 四栏依次是编码器类型、解码器规模、DINOv2 编码器规模和分类线性探测。<a href="https://arxiv.org/pdf/2510.11690v1#page=4">论文原表 · p.4</a></p>

![图 8，两组 ImageNet 原图与 DINOv2-B、SigLIP2-B、MAE-B、SD-VAE 的逐列重建。](/rae/fig8.png)

<p class="note-caption">图 8 · 左一是原图，后四列依次是三种 RAE 和 SD-VAE。看鸟羽和车身边缘。<a href="https://arxiv.org/pdf/2510.11690v1#page=23">论文原图 · p.23</a></p>

DINOv2-B、SigLIP2-B、MAE-B 的 rFID 分别为 **0.49、0.53、0.16**，低于 SD-VAE 的 **0.62**。固定 DINOv2-B，从 ViT-B 到 ViT-XL，rFID 从 0.58 降到 0.49，解码 GFLOPs 从 22.2 增到 106.7，SD-VAE 为 310.4。换 DINOv2 编码器规模，S/B/L 的 rFID 为 0.52/0.49/0.52，未随尺寸单调改善。线性探测上，DINOv2-B 为 84.5%，SigLIP2-B 为 79.1%，MAE-B 为 68.0%，SD-VAE 为 8.0%。线性探测和后续生成使用不同目标，二者不能直接排序。[论文表 1](https://arxiv.org/pdf/2510.11690v1#page=4)

### 4.3 ImageNet 256 与 512 类别条件生成

![表 8，ImageNet 256 类别条件生成比较。原表同时给训练 epoch、参数量、无引导和有引导的 FID、IS、Precision、Recall。](/rae/tab8.png)

<p class="note-caption">表 8 · 256 分辨率主表。重点比较相同引导口径的列和最后三行的训练长度。<a href="https://arxiv.org/pdf/2510.11690v1#page=9">论文原表 · p.9</a></p>

表 8 给了三类外部对照。**自回归**有 VAR、MAR、xAR。**像素扩散**有 ADM、RIN、PixelFlow、PixNerd、SiD2。**VAE latent 扩散**有 DiT、MaskDiT、SiT、MDTv2、VA-VAE、REPA、DDT 和 REPA-E。其中 DiT/SiT 是基础 Transformer 对照，VA-VAE 改动 VAE 表示，REPA 对齐扩散特征，REPA-E 还联合优化 autoencoder，DDT 把扩散主干分成编码和去噪部分。RAE 自身另有不用宽头的 DiT-XL + DINOv2-S，800 epoch 的无引导/有引导 gFID 为 1.87/1.41。[论文 §2、表 8](https://arxiv.org/pdf/2510.11690v1#page=9)

RAE 的 DiT$^{\mathrm{DH}}$-XL + DINOv2-B 有 839M 个速度模型参数。20、80、800 epoch 的无引导 gFID 为 **3.71 → 2.16 → 1.51**，无引导 IS 为 **198.7 → 214.8 → 242.9**。800 epoch 的 1.51 低于表中同为 800 epoch 的 REPA-E（1.70）和 VA-VAE（2.17）。开启 AG 后为 1.13，REPA-E 为 1.15、DDT 为 1.26、xAR 为 1.24。RAE 的引导 IS 为 262.6、Precision 为 0.78，VAR 的 IS 为 350.2，其他方法也有更高 Precision。RAE 的 Recall 从 0.63 到 0.67。表内模型参数量、训练时间、预训练和引导方法不同，这些是各自配置下的成绩，数值小差距也需放回表 14 的采样口径看。[论文表 8、14](https://arxiv.org/pdf/2510.11690v1#page=25)

![表 7，ImageNet 512 带引导的主结果，RAE 在 FID 上为 1.13，表中同时有 IS、Precision、Recall。](/rae/tab7.png)

<p class="note-caption">表 7 · 512 分辨率主表。RAE 行来自直接训练 400 epoch 的 1024-token 模型。<a href="https://arxiv.org/pdf/2510.11690v1#page=9">论文原表 · p.9</a></p>

512 设置覆盖 BigGAN-deep 与 StyleGAN-XL 的 GAN 对照，VAR、MAGVIT-v2、XAR 的 token 生成对照，ADM、SiD2 的像素扩散对照，以及 DiT、SiT、DiffiT、REPA、DDT 等扩散模型和 EDM2。RAE + AG 的 **1.13** 低于 EDM2 的 1.25 和 DDT 的 1.28。RAE 的 Recall 与 DDT 同为 0.63，但 IS 259.6 低于 DDT 的 305.1 与 MAGVIT-v2 的 324.3，Precision 0.80 也低于 BigGAN-deep 的 0.88。[论文表 7](https://arxiv.org/pdf/2510.11690v1#page=9)

![图 7，使用 AutoGuidance 的 512 ImageNet 类别条件样本，包括鸟、海龟、灯塔和汉堡。](/rae/fig7.png)

<p class="note-caption">图 7 · 按列看同类别的构图变化，也可观察羽毛、龟壳与食物纹理。<a href="https://arxiv.org/pdf/2510.11690v1#page=10">论文原图 · p.10</a></p>

<details>
<summary>附录 M 的 512×512 未筛选样本 · 图 10–15</summary>

![图 10，金毛寻回犬类别的未筛选生成样本。](/rae/fig10.png)

<p class="note-caption">图 10 · 金毛寻回犬（207），AG scale 1.5。<a href="https://arxiv.org/pdf/2510.11690v1#page=29">论文原图 · p.29</a></p>

![图 11，哈士奇类别的未筛选生成样本。](/rae/fig11.png)

<p class="note-caption">图 11 · 哈士奇（250），AG scale 1.5。<a href="https://arxiv.org/pdf/2510.11690v1#page=29">论文原图 · p.29</a></p>

![图 12，悬崖类别的未筛选生成样本。](/rae/fig12.png)

<p class="note-caption">图 12 · 悬崖（972），AG scale 1.5。<a href="https://arxiv.org/pdf/2510.11690v1#page=30">论文原图 · p.30</a></p>

![图 13，金刚鹦鹉类别的未筛选生成样本。](/rae/fig13.png)

<p class="note-caption">图 13 · 金刚鹦鹉（88），AG scale 1.5。<a href="https://arxiv.org/pdf/2510.11690v1#page=30">论文原图 · p.30</a></p>

![图 14，北极狐类别的未筛选生成样本。](/rae/fig14.png)

<p class="note-caption">图 14 · 北极狐（279），AG scale 1.5。<a href="https://arxiv.org/pdf/2510.11690v1#page=31">论文原图 · p.31</a></p>

![图 15，气球类别的未筛选生成样本。](/rae/fig15.png)

<p class="note-caption">图 15 · 气球（417），AG scale 1.5。<a href="https://arxiv.org/pdf/2510.11690v1#page=31">论文原图 · p.31</a></p>

</details>

### 4.4 类别抽样对 FID 的影响

![表 14，比较按类别随机或均衡抽样时，无引导及有引导的 FID 与 IS。](/rae/tab14.png)

<p class="note-caption">表 14 · 找同一行中的 Random 和 Balanced 两列。灰底是各方法原报告值。<a href="https://arxiv.org/pdf/2510.11690v1#page=25">论文原表 · p.25</a></p>

均衡评测为每类恰好 50 张。随机评测均匀抽 50,000 次类别，有限样本下各类数量会有波动。表 14 中两种口径都给出的 gFID，均衡抽样均更低。RAE 无引导 **1.60 → 1.51**，AG **1.28 → 1.13**，REPA-E 的有引导数值 **1.26 → 1.15**。ImageNet 训练集本身并非完全均衡，附录指出每类约 732–1300 张，其中 895 类恰有 1300 张。作者推测这可能解释一部分差值。[论文附录 E、表 14](https://arxiv.org/pdf/2510.11690v1#page=24)

::: warning 读取 v1 的跨表比较
表 8 caption 说重新采样使部分基线数值更高。表 14 与正文实验口径段报告的成对变化方向相反。表 8 的 SiT 行还沿用了表 14 的 Random 数值 8.61/2.06，而表 14 的 Balanced 为 8.54/1.95。比较两种抽样方式时按表 14 配对，表 8 保留 v1 的原值。官方 `sample_ddp.py` 默认 `equal`，也提供 `random`。[论文表 8、14](https://arxiv.org/pdf/2510.11690v1#page=9) · [官方标签抽样参数](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/sample_ddp.py#L294-L310)
:::

### 4.5 无类别条件生成

![表 18，ImageNet 256 无条件生成结果，比较 DiT-XL + VAE、RAE + AG 与 RCG。](/rae/tab18.png)

<p class="note-caption">表 18 · RAE 训练和采样都用空标签，采样使用 AutoGuidance。<a href="https://arxiv.org/pdf/2510.11690v1#page=28">论文原表 · p.28</a></p>

附录 L 给 DiT$^{\mathrm{DH}}$-XL + DINOv2-B 训练 200 epoch，训练和生成都传空标签。CFG 缺少有/无类别差值，AG 仍可比较不同强度模型。RAE + AG 为 gFID 4.96、IS 123.12，DiT-XL + VAE 为 30.68、32.73。专为无条件生成设计的 RCG + DiT-XL 为 4.89、143.2，gFID 比 RAE 低 0.07，IS 更高。RAE 不需要 RCG 的两级生成流程。这组比较同时变动表示、速度网络和引导。[论文附录 L](https://arxiv.org/pdf/2510.11690v1#page=28)

## 5. 消融实验 · 哪个设计在起作用

### 5.1 直接换 latent 的代价，宽度和深度各能解决什么

![表 2，使用标准训练配方时，DiT-S 和 DiT-XL 在 RAE 与 SD-VAE latent 上的 gFID。](/rae/tab2.png)

<p class="note-caption">表 2 · 不改标准配方时，RAE 在两种 DiT 宽度均落后于 SD-VAE。<a href="https://arxiv.org/pdf/2510.11690v1#page=5">论文原表 · p.5</a></p>

标准配方下，DiT-S 的 RAE/SD-VAE gFID 为 **215.76/51.74**，DiT-XL 为 **23.08/7.13**。增大模型已有帮助，但 XL 仍明显落后。作者把问题拆成宽度、噪声时间表和解码器鲁棒性，分别改变设置。[论文 §4](https://arxiv.org/pdf/2510.11690v1#page=5)

![图 3，固定宽度或固定深度时，单图拟合损失和生成图的变化。宽度达到 768 时损失明显降低。](/rae/fig3.png)

<p class="note-caption">图 3 · 左边改宽度，右边固定 384 宽、改深度。插图是从噪声回采单张训练目标时的输出。<a href="https://arxiv.org/pdf/2510.11690v1#page=5">论文原图 · p.5</a></p>

![表 3，DINOv2-S/B/L 与 DiT-S/B/L 组合的单图过拟合损失。](/rae/tab3.png)

<p class="note-caption">表 3 · 行是输入 token 维度，列是速度网络宽度，比较放大编码器后哪些组合遇到瓶颈。<a href="https://arxiv.org/pdf/2510.11690v1#page=6">论文原表 · p.6</a></p>

图 3 是让模型只记一张训练图的受控实验。固定深度时，宽度到 DINOv2-B token 的 768 附近，损失跌下去，生成图接近目标。宽度固定 384 时，增深到 24 层仍有伪影。表 3 换 S/B/L 编码器和对应 DiT 宽度。DINOv2-B 搭 DiT-S/B/L 的损失为 0.52、0.024、0.0013，DINOv2-L 搭 DiT-B 仍为 0.27，搭 DiT-L 降至 0.022。附录 F 使用三张缩到 256 的目标图、无数据增强，按单图独立训练后求平均，AdamW 学习率 $2\times10^{-4}$、batch 32、1200 steps、无 EMA、25 步 Euler。这组证据检验的是标准 DiT 的拟合瓶颈，ImageNet 整体生成效果另看表 6–8。[论文 §4.1、附录 F](https://arxiv.org/pdf/2510.11690v1#page=25)

### 5.2 时间偏移和解码增强分别改善哪一环

![表 4，DINOv2-B 上启用维度相关时间平移前后，gFID 从 23.08 降至 4.81。](/rae/tab4.png)

<p class="note-caption">表 4 · 同一 latent 上，改变的是时间表。<a href="https://arxiv.org/pdf/2510.11690v1#page=7">论文原表 · p.7</a></p>

![表 5，解码器用干净或带噪 latent 训练时的 gFID 和 rFID。](/rae/tab5.png)

<p class="note-caption">表 5 · 时间平移保持打开，解码器加入噪声后 gFID 降低，rFID 上升。<a href="https://arxiv.org/pdf/2510.11690v1#page=7">论文原表 · p.7</a></p>

维度相关 shift 将 DiT-XL 的 gFID **23.08 → 4.81**。表 4 只对照有无 shift，未拆分训练时标和采样时标各自的收益。继续在解码器加入噪声，gFID **4.81 → 4.28**，rFID **0.49 → 0.57**。结果符合作者的解释，解码器用部分精细重建能力换取对采样 latent 偏差的耐受度。[论文 §4.2–4.3](https://arxiv.org/pdf/2510.11690v1#page=7)

![表 15，附录比较不同编码器、DINOv2 尺寸和噪声强度下，干净与噪声增强解码的 gFID 和 rFID。](/rae/tab15.png)

<p class="note-caption">表 15 · (a) 跨编码器种类，(b) 跨 DINOv2 尺寸，(c) 只调 DINOv2-B 的 τ。(a)、(b) 的斜线左边为无增强，右边为有增强。<a href="https://arxiv.org/pdf/2510.11690v1#page=25">论文原表 · p.25</a></p>

- **编码器种类。** 对照选用同为 768 维的 DINOv2-B、SigLIP2-B、MAE-B。增强后 gFID 分别为 **4.28、4.93、8.38**。MAE-B 的 rFID 最低，但增强前 gFID 16.14，增强后仍排在最后。重建排序不足以选生成 latent。
- **编码器大小。** 同一标准 DiT-XL 下，增强使 DINOv2-S/B/L 的 gFID 分别由 3.83/4.81/6.77 降为 3.50/4.28/6.09，三者 rFID 都上升。此处 S 的 gFID 最好，换 DiT$^{\mathrm{DH}}$-XL 后表 6 的最优尺寸是 B。
- **增强强度。** DINOv2-B 的 $\tau=0,0.5,0.8,1.0$ 时，gFID 为 4.81、4.39、4.28、4.20，rFID 为 0.49、0.54、0.57、0.60。0.8 是作者采用的折中点，表中最低 gFID 出现在 1.0。[论文附录 G.1–G.2](https://arxiv.org/pdf/2510.11690v1#page=25)

![图 4，普通 DiT-XL 在 RAE latent 上的无引导 FID 曲线，与 SiT-XL 和 REPA-XL 的训练 epoch 比较。](/rae/fig4.png)

<p class="note-caption">图 4 · 纵轴 gFID、横轴 epoch，虚线比较达到基线 FID 水平所需的训练长度。<a href="https://arxiv.org/pdf/2510.11690v1#page=7">论文原图 · p.7</a></p>

把宽度配对、维度 shift、增强解码合起来，普通 DiT-XL 在 80 epoch 到 4.28、720 epoch 到 2.39。图 4 标出的 **47×/16×** 分别以达到 SiT-XL/REPA-XL 图中 FID 水平所需的 epoch 比较，尚未计入视觉编码器预训练或解码器训练，对应的也不是同一台设备上的计时倍率。[论文图 4](https://arxiv.org/pdf/2510.11690v1#page=7)

### 5.3 宽头、深度和训练计算

![图 6，三个子图分别对比宽头与普通 DiT 的计算效率、与 VAE 基线的收敛过程，以及不同规模方法的 80 epoch FID。](/rae/fig6.png)

<p class="note-caption">图 6 · (a) 比较 RAE 上的同预算训练，(b) 横轴为扩散训练 GFLOPs，(c) 气泡面积编码模型 FLOPs。<a href="https://arxiv.org/pdf/2510.11690v1#page=8">论文原图 · p.8</a></p>

图 6a 中，DiT$^{\mathrm{DH}}$-B 用普通 DiT-XL 约 40% 的扩散训练 FLOPs 已超过后者，DiT$^{\mathrm{DH}}$-XL 在相近预算下达到 2.16。图 6b 用蓝线画 RAE 的收敛过程，用离散点画基线的报告终点。RAE 约在 $5\times10^{10}$ 训练 GFLOPs 越过 REPA-XL、MDTv2-XL、SiT-XL，约 $5\times10^{11}$ 时达到图中的最好 gFID。正文的「逾 40×」针对图中达到相关 gFID 水平的训练计算比较。图 6c 对照规模，S 到 B 的 gFID 从 6.07 降到 3.38，XL 在 80 epoch 到 2.16。宽头版本也用了不同的优化设置，整套收敛曲线的收益不能全归给结构。[论文 §5–5.1](https://arxiv.org/pdf/2510.11690v1#page=9)

![表 6，在三种 DINOv2 尺寸上比较带宽头和不带宽头的 XL 模型。](/rae/tab6.png)

<p class="note-caption">表 6 · 同一列固定 RAE 编码器，比较普通 DiT-XL 与宽头版。<a href="https://arxiv.org/pdf/2510.11690v1#page=8">论文原表 · p.8</a></p>

用 DINOv2-S/B/L 时，普通 DiT-XL 的 gFID 是 3.50/4.28/6.09，宽头版为 **2.42/2.16/2.73**。三种尺寸都受益，L 降幅最大，但固定默认宽头下 B 的最终 gFID 最低。[论文表 6](https://arxiv.org/pdf/2510.11690v1#page=8)

![表 16，宽头深度和宽度消融，列出每个头部的 FLOPs 和 FID。](/rae/tab16.png)

<p class="note-caption">表 16 · 看 FLOPs 接近的 6 层窄头与 2 层宽头，再对照预算更高的 4 层宽头。<a href="https://arxiv.org/pdf/2510.11690v1#page=26">论文原表 · p.26</a></p>

![表 17，固定 DiT-XL 主干和两层宽头，在三种 DINOv2 尺寸上扫描宽头宽度。](/rae/tab17.png)

<p class="note-caption">表 17 · 每一列都为两层头，区别是宽度。DINOv2-L 搭宽 768 的组合未报数值。<a href="https://arxiv.org/pdf/2510.11690v1#page=26">论文原表 · p.26</a></p>

表 16 的 6 层 × 1152 头用 25.65 GFLOPs、FID 2.36。2 层 × 2048 头用相近的 26.78 GFLOPs、FID 2.16。保持 2048 宽但多加两层，计算量增至 53.14 GFLOPs、FID 2.31。表 17 固定 XL 主干和两层头，S/B 到宽 2048 达最优，再到 2688 略变差。L 从宽 2048 到 2688 仍有 **2.73 → 2.64** 的改善。结果支持这组测试里宽而浅的设计，最合适的宽度取决于编码器。附录 H 从训练 loss 验证更大模型收敛更快、最终训练 loss 更低。[论文附录 G.3–H](https://arxiv.org/pdf/2510.11690v1#page=26)

![图 9，DINOv2-B latent 上四种 DiT-DH 主干的训练 loss 对迭代次数曲线。](/rae/fig9.png)

<p class="note-caption">图 9 · 用权重 0.9 的 EMA 平滑训练损失。此处平滑权重与最终采样使用的模型参数 EMA 不同。<a href="https://arxiv.org/pdf/2510.11690v1#page=27">论文原图 · p.27</a></p>

## 6. 讨论 · 可迁移的结论与边界

### 6.1 调大 decoder patch 做 512 解码

当每个 token 的解码边长从 $p_d=p_e$ 变为 $p_d=2p_e$，输出边长翻倍。DINOv2 的实际配置还包括编码输入到其原生 patch 网格的 resize，按实际 token 数与解码器 patch 大小计算输出。论文保留 256 模型的 256 个 latent token，换每 token 输出 $32\times32$ 像素块的超分 decoder，复用原扩散网络。与 1024-token 直接方案相比，扩散序列长度为四分之一，端到端时延并未在表 9 测出。[论文 §6.1](https://arxiv.org/pdf/2510.11690v1#page=10)

![表 9，直接 512 生成用 1024 token，换解码器的上采样路径用 256 token，分别报告 gFID 与 rFID。](/rae/tab9.png)

<p class="note-caption">表 9 · 同样输出 512×512。Direct 与 Upsample 的扩散训练都报 400 epoch。<a href="https://arxiv.org/pdf/2510.11690v1#page=11">论文原表 · p.11</a></p>

直接生成的 gFID/rFID 为 **1.13/0.53**，上采样为 **1.61/0.97**。这是生成和重建指标换更短扩散序列的取舍。官方 512 **采样** YAML 配置为编码尺寸 448、$32\times32$ latent 网格、400 epoch 主模型，与直接方案对应。固定提交中，GPU 与 XLA 的 512 **训练** YAML 都是 `encoder_input_size: 448` 与 `input_size: 16`、`latent_size: [768, 16, 16]` 并存。照该训练配置的 `RAE.encode` 与生产 token 的 `PatchEmbed` 读，448/14 对应 32×32，与训练 YAML 的预期空间尺寸不对齐。表 7 的 512 结果用论文和采样配置核对，不能据这份训练 YAML 声称可原样复现。[论文表 7、9](https://arxiv.org/pdf/2510.11690v1#page=11) · [官方 512 采样](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/configs/stage2/sampling/ImageNet512/DiTDH-XL_DINOv2-B_decXL_AG.yaml#L1-L32) · [官方 512 训练](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/configs/stage2/training/ImageNet512/DiTDH-XL_DINOv2-B.yaml#L1-L21) · [GPU 训练 latent 尺寸](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/configs/stage2/training/ImageNet512/DiTDH-XL_DINOv2-B.yaml#L55-L59) · [XLA 训练配置](https://github.com/bytetriper/RAE/blob/31a442cf2b0db28f8f0c158f1a068b2c0b95d627/configs/stage2/training/ImageNet512/DiTDH-XL_DINOv2-B.yaml#L1-L59)

### 6.2 换到 VAE 或像素后，宽头还有收益吗

![表 10，SD-VAE 与 DINOv2-B latent 各自搭配 DiT-XL 或 DiT-DH-XL 的无引导生成 FID。](/rae/tab10.png)

<p class="note-caption">表 10 · 同为 256、80 epoch 的生成对照。加宽头在 SD-VAE 上恶化结果，在 RAE 上改善结果。<a href="https://arxiv.org/pdf/2510.11690v1#page=11">论文原表 · p.11</a></p>

![表 11，同样 768 维输入 token 时，原始像素与 DINOv2-B latent 搭配两种速度模型的 FID。](/rae/tab11.png)

<p class="note-caption">表 11 · 像素输入用 16×16 RGB patch，单 token 和 DINOv2-B 一样宽。<a href="https://arxiv.org/pdf/2510.11690v1#page=11">论文原表 · p.11</a></p>

SD-VAE latent 用 patch 2 时，加宽头令 gFID **7.13 → 11.70**。同样做在 DINOv2-B 上是 **4.28 → 2.16**。换原始像素，patch 16 的单 token 是 $16\times16\times3=768$ 维，这时宽头能将 **51.09 → 30.56**，仍远高于 RAE 的 2.16。两项结果分别限制了「增加一个宽头就会提高质量」和「高维本身就足够」的解释。结论对应论文所用的速度模型和训练预算。[论文 §6.2–6.3](https://arxiv.org/pdf/2510.11690v1#page=11)

### 6.3 结论与证据范围

冻结表示加独立 ViT 解码器能在 ImageNet 上同时获得较好的重建与可用于生成的 latent。生成收益来自表示和针对其维度调整的训练配方。相同 token 数下保留更多通道有效，保持高维且没有语义结构的像素条件并没有在这些对照中达到相近的效果。论文的量化实证集中在 ImageNet 256/512 的图像任务。文字条件生成、视频，以及纳入视觉编码器预训练的总成本都没有相应实验。[论文 §6–7](https://arxiv.org/pdf/2510.11690v1#page=11)

论文附录 D 说明其 RAE 实验主要使用 PyTorch/XLA，VAE 基线另有内部 JAX 代码。这里以公开 GPU 主分支对照流程，并在配置有差异处核对公开 XLA 分支。公开仓库还给出 GPU 重跑的阶段结果，DINOv2-B 噪声增强版 rFID 0.54（论文 0.57），80 epoch DiT$^{\mathrm{DH}}$-XL gFID 2.16（与论文相同）。代码与论文的区别应逐项按各自设置读取。[论文附录 D](https://arxiv.org/pdf/2510.11690v1#page=24) · [官方 GPU 复现实验](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/README.md#L343-L358)

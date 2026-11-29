---
type: paper
tags: ['Diffusion', 'DiT', 'Flow Matching', 'Distillation', 'VAE']
status: reading
summary: 'Motivated by recent progress in scalable pixel-space diffusion, we introduce PiD, a pixel diffusion decoder that reformulates latent decoding as conditional pixel diffusion, unifying decoding and upsampling into one generative module.'
models: ['PiD']
---

# PiD: Fast and High-Resolution Latent Decoding with Pixel Diffusion

> **参考来源** · Yifan Lu、Qi Wu、Jay Zhangjie Wu、Zian Wang、Huan Ling、Sanja Fidler、Xuanchi Ren，NVIDIA。[arXiv:2605.23902v1](https://arxiv.org/abs/2605.23902v1) · [论文 PDF](https://arxiv.org/pdf/2605.23902v1) · [项目页](https://research.nvidia.com/labs/sil/projects/pid/) · [官方代码 `2c8814c`](https://github.com/nv-tlabs/PiD/tree/2c8814c2b91cc41a2be7809962c891e0d0ccff5f)
>
> **精读进度**
>
> - 🔄 §1 引言 · 任务、动机和贡献
> - 🔄 §2 方法 · Pipeline 与公式
> - 🔄 §3 对比实验
> - 🔄 §4 消融实验

::: tip 发表信息
- **预印本首发**　2026 年 5 月 22 日（[arXiv v1](https://arxiv.org/abs/2605.23902v1)）
- **会议录用**　NeurIPS 2026 Poster（[官方会议议程](https://neurips.cc/virtual/2026/poster/148976)）

**BibTeX**

```bibtex
@inproceedings{lu2026pid,
    author    = {Lu, Yifan and Wu, Qi and Wu, Jay Zhangjie and Wang, Zian and Ling, Huan and Fidler, Sanja and Ren, Xuanchi},
    title     = {{PiD}: Fast and High-Resolution Latent Decoding with Pixel Diffusion},
    booktitle = {Neural Information Processing Systems},
    year      = {2026},
    url       = {https://neurips.cc/virtual/2026/poster/148976}
}
```
:::

## 1. 引言 · 任务、动机和贡献

**PiD 是生成式 latent 解码器。** 上游模型在低分辨率对应的 latent 空间里完成场景布局。PiD 接收 latent 与文本，在目标分辨率的像素空间生成图像。它以 [PixelDiT](./pixeldit) 为生成先验，增加一条 latent 条件支路。论文主要展示从 $512\times512$ 对应的 latent 直接生成 $2048\times2048$ RGB 图。 [论文 §1](https://arxiv.org/pdf/2605.23902v1#page=3)

![论文图 1。上半部分展示 VAE 和视觉编码器 latent 的解码结果，中间比较传统超分级联与 PiD，下方给出延迟、质量和偏好评估。](/pid/fig1-teaser.png)

<p class="note-caption">图 1 · 先看中间两条路径。灰色路径先做低分辨率 VAE 解码，再做超分扩散和高分辨率解码。绿色路径直接把低分辨率 latent 交给 PiD。<a href="https://arxiv.org/pdf/2605.23902v1#page=1">论文原图</a></p>

传统 VAE decoder 学的是尽量还原编码器留下的信息。小字笔画、织物纹理可能已经在压缩时丢失，上游生成的 latent 也可能带有伪影。RAE 更能说明这个问题。DINOv2、SigLIP 一类语义表示可以保留对象、位置和语义，同一个表示却可能对应多种低层外观。作者用 latent 保留结构约束，用像素扩散先验补出高分辨率细节。 [论文 §1–2](https://arxiv.org/pdf/2605.23902v1#page=3)

1. **统一解码与超分。** PixelDiT 在目标像素网格上去噪，一次生成过程同时完成 latent 解码和空间上采样。
2. **支持部分去噪的 latent。** 训练时对 latent 注入不同程度的噪声，用 sigma-aware gate 调节条件注入量。推理时可以在上游 LDM 的后段把 latent 交给 PiD。
3. **覆盖多种表示。** 实验包含 FLUX.1、FLUX.2、SD3 的 VAE latent 和 DINOv2、SigLIP 的语义 latent。
4. **把像素解码蒸馏到四步。** 使用 DMD2 和 CFG 蒸馏。启用 `torch.compile` 时，2K 解码在 GB200 上约 210 ms，在 RTX 5090 上约 0.98 s。表 3 报告 PiD 的 2K 解码峰值显存为 13 GB。 [论文 §1、表 3](https://arxiv.org/pdf/2605.23902v1#page=14)

## 2. 方法 · Pipeline 与公式

![论文图 3。左侧是从 latent 加噪、对齐、门控注入到 RGB 速度预测的路径，右侧是上游 latent 采样提前交棒。](/pid/fig3-pipeline.png)

<p class="note-caption">图 3 · 左图下方是像素主干，上方是 latent 条件支路。右图中的 Skip 表示省略上游 LDM 尾段的采样步。<a href="https://arxiv.org/pdf/2605.23902v1#page=6">论文原图</a></p>

从左下走，目标尺寸的带噪 RGB 图进入 PixelDiT。图像 token 和文本在 DiT 中交互，随后经过 PiT 输出同尺寸的 RGB 速度场。从左上走，低分辨率 latent 经加噪、网格对齐和卷积编码，变成与图像 patch 一一对应的条件 token，经过门控注入 DiT 图像流。右图连接了两条去噪轨迹。**上游交接时的 latent 噪声强度 $\sigma$** 和 **PiD 当前像素时间步 $t$** 是两个独立输入。 [论文 Fig. 3、§3](https://arxiv.org/pdf/2605.23902v1#page=6)

### 2.1 问题定义 · 公式 (1)–(2)

传统级联先用 $\mathcal D$ 从低分辨率 latent $\mathbf z$ 解出 $\mathbf x_{\mathrm{dec}}$，再用 $\mathcal U_s$ 把这张 RGB 图的长宽各放大 $s$ 倍。$H,W$ 是原解码图的尺寸，latent 本身的网格用 $h,w$ 表示。 [论文 §3.1](https://arxiv.org/pdf/2605.23902v1#page=5)

$$
\hat{\mathbf{x}}_0=\mathcal{U}_s(\mathbf{x}_{\mathrm{dec}})
\in \mathbb{R}^{3\times(sH)\times(sW)}. \tag{1}
$$

PiD 建模的是给定 $\mathbf z$ 和文本 $c$ 时的高分辨率图像分布。$\theta$ 是像素扩散解码器的参数，$s$ 是上采样倍率，论文主要评估 $4\times$ 和 $8\times$。输出采样自条件分布，局部纹理可以由模型合成。 [论文 §3.1](https://arxiv.org/pdf/2605.23902v1#page=5)

$$
\hat{\mathbf{x}}_0\sim p_\theta^{(s)}(\mathbf{x}_0\mid\mathbf z,c),
\qquad \mathbf{x}_0\in\mathbb R^{3\times(sH)\times(sW)}. \tag{2}
$$

### 2.2 高分辨率 PixelDiT 先验

作者以 1K、1.3B 参数的 PixelDiT 为起点，继续训练 2K 文生图。主干采用 $16\times16$ patch、14 个图文 MM-DiT 块和 2 个 PiT 块。MM-DiT 隐藏宽度为 1536。PiT 的逐像素 token 宽 16，内部注意力宽度为 1152。文本由冻结的 Gemma-2-2B-it 编码。 [论文 §4.2](https://arxiv.org/pdf/2605.23902v1#page=8)

分辨率升高会扩大 patch 网格。**NTK-aware RoPE** 以 1K 为参考，代码按当前网格的高和宽分别调整旋转频率的基数，适应更大的位置网格。训练的 timestep shift 也从 1K 配置的 4 调到 2K 的 6。先完成高分辨率文生图训练，再接入 latent adapter。 [论文 §3.2、§4.2](https://arxiv.org/pdf/2605.23902v1#page=8) · [官方 NTK-aware RoPE](https://github.com/nv-tlabs/PiD/blob/2c8814c2b91cc41a2be7809962c891e0d0ccff5f/pid/_src/networks/pixeldit_official.py#L162-L198)

### 2.3 给 latent 加噪 · 公式 (3)

$$
\tilde{\mathbf z}_{\sigma}=(1-\sigma)\mathbf z+\sigma\boldsymbol\xi,
\qquad \boldsymbol\xi\sim\mathcal N(\mathbf 0,\mathbf I),
\qquad \sigma\sim\mathcal U(0,\sigma_{\max}). \tag{3}
$$

式 (3) 构造的是**条件支路**的输入。训练代码从高分辨率图下采样并编码，得到低分辨率 latent，再用高斯噪声 $\boldsymbol\xi$ 对它做线性插值。论文设 $\sigma_{\max}=0.8$。噪声强度也随 latent 一起交给模型，因此同一个目标像素训练任务可以覆盖不同质量的条件。推理时，上游 LDM 的中间 latent 可以直接送入这条支路。下面的 `s` 是广播到 latent 形状的 $\sigma$。 [论文 §3.2、§4.2](https://arxiv.org/pdf/2605.23902v1#page=6) · [官方 latent 加噪](https://github.com/nv-tlabs/PiD/blob/2c8814c2b91cc41a2be7809962c891e0d0ccff5f/pid/_src/models/latent_noising.py#L245-L261) · [官方训练数据路径](https://github.com/nv-tlabs/PiD/blob/2c8814c2b91cc41a2be7809962c891e0d0ccff5f/pid/_src/models/pid_model.py#L386-L415)

```python
x_t = (1.0 - s) * latent + s * torch.randn_like(latent)
```

### 2.4 Latent 对齐、编码和注入 · 公式 (4)–(5) ★★★★

$$
\hat{\mathbf z}_{\sigma}=\operatorname{Resize}(\tilde{\mathbf z}_{\sigma}),
\qquad
\mathbf l_i=\operatorname{Linear}_i\!\left(
\operatorname{Flatten}\!\left(\operatorname{ResBlock}(\hat{\mathbf z}_{\sigma})\right)
\right). \tag{4}
$$

式 (4) 把 latent 变成能与 RGB patch token 逐位置对齐的条件。以 2K 输出为例，patch 网格为 `128 × 128`。论文的 16 通道配置将 noisy latent 对齐到该网格，经两层卷积和四个预激活残差块，得到 `[B, 512, 128, 128]`。残差块中两组 `GroupNorm → SiLU → 3×3 卷积` 加回捷径。展平后是 `[B, 16384, 512]`，每个注入点独立用 `512 → 1536` 的线性头生成 $\mathbf l_i$。公开实现对更稀疏的 latent 网格用最近邻扩张，对部分更密的网格可把空间位置折入通道。 [论文 §3.2、§4.2](https://arxiv.org/pdf/2605.23902v1#page=8) · [官方网格对齐](https://github.com/nv-tlabs/PiD/blob/2c8814c2b91cc41a2be7809962c891e0d0ccff5f/pid/_src/networks/lq_projection_2d.py#L482-L510) · [官方投影头](https://github.com/nv-tlabs/PiD/blob/2c8814c2b91cc41a2be7809962c891e0d0ccff5f/pid/_src/networks/lq_projection_2d.py#L618-L626)

$$
\mathbf h_i\leftarrow
\mathbf h_i+g_i(\mathbf h_i,\mathbf l_i,\sigma)\odot\mathbf l_i. \tag{5}
$$

$\mathbf h_i$ 是第 $i$ 个 DiT 块的图像侧隐藏 token。条件 $\mathbf l_i$ 与之同形状，先按门值逐元素缩放，再通过残差加回。论文每隔两个骨干块注入一次。源码在目标块执行前更新 `s_main`，然后由图文块处理更新后的图像流和文本流。论文配置的注入点设在 DiT，PiT 接收 DiT 传下来的条件。 [论文 §3.2、§4.2](https://arxiv.org/pdf/2605.23902v1#page=6) · [官方注入循环](https://github.com/nv-tlabs/PiD/blob/2c8814c2b91cc41a2be7809962c891e0d0ccff5f/pid/_src/networks/pid_net.py#L285-L301)

### 2.5 Sigma-aware gate · 公式 (6) ★★★★

$$
g_i(\mathbf h_i,\mathbf l_i,\sigma)=\operatorname{sigmoid}\!\left(
\operatorname{Linear}_i([\mathbf h_i,\mathbf l_i])-\alpha\,\sigma
\right). \tag{6}
$$

门控看两路信号。第一项把当前图像 token 和同位置的 latent token 拼接，预测每个位置、每个通道的注入强度。第二项把样本的 $\sigma$ 广播到所有位置和通道，通过正的 $\alpha$ 下调注入。<mark class="hl-key">固定两路 token 内容时，$\sigma$ 越大，门值越低。</mark> 实现用 `log_alpha.exp()` 保证系数为正。门控初始化的内容投影 bias 为 2，$\alpha$ 约为 5。令模型起步时保留原行为的是 **latent 输出投影头的零初始化**，使残差注入初始为零。 [论文 §3.2、§4.2](https://arxiv.org/pdf/2605.23902v1#page=7) · [官方 v1 门控](https://github.com/nv-tlabs/PiD/blob/2c8814c2b91cc41a2be7809962c891e0d0ccff5f/pid/_src/networks/lq_projection_2d.py#L76-L102) · [官方投影头初始化](https://github.com/nv-tlabs/PiD/blob/2c8814c2b91cc41a2be7809962c891e0d0ccff5f/pid/_src/networks/lq_projection_2d.py#L392-L402)

```python
content_logit = self.content_proj(torch.cat([x, lq], dim=-1))  # (B, N, D)
sigma_offset = -self.log_alpha.exp() * sigma.float().view(-1, 1, 1)  # (B, 1, 1)
return torch.sigmoid(content_logit + sigma_offset)  # (B, N, D)
```

### 2.6 像素训练目标 · 公式 (7)–(10)

**式 (7) 构造带噪 RGB 输入。** $\mathbf x_0$ 是目标高分辨率图，$\boldsymbol\epsilon$ 是同形状的高斯噪声，$t$ 均匀采样。在论文记号中，$t=0$ 是噪声端，$t=1$ 是干净端。 [论文 §3.3](https://arxiv.org/pdf/2605.23902v1#page=7)

$$
\mathbf x_t=t\mathbf x_0+(1-t)\boldsymbol\epsilon,
\qquad \boldsymbol\epsilon\sim\mathcal N(\mathbf 0,\mathbf I). \tag{7}
$$

**式 (8) 定义网络输出。** 文生图先验根据 $\mathbf x_t,t,c$ 预测一张与 RGB 图同形状的速度场，监督方向从本次采样的噪声指向干净图。

$$
\mathbf v_\theta(\mathbf x_t,t,c)\approx\mathbf x_0-\boldsymbol\epsilon. \tag{8}
$$

**式 (9) 训练文生图先验。** 对预测速度与目标速度的平方误差取期望。这一阶段用文本条件。

$$
\mathcal L_{\mathrm{FM}}=\mathbb E\!\left[
\left\|\mathbf v_\theta(\mathbf x_t,t,c)-(\mathbf x_0-\boldsymbol\epsilon)\right\|_2^2
\right]. \tag{9}
$$

**式 (10) 训练条件解码器。** 网络额外接收 $\tilde{\mathbf z}_\sigma$ 与 $\sigma$，速度监督沿用式 (9) 的目标。VAE 实验联合微调骨干与 adapter。视觉编码器 latent 的设置冻结骨干，论文报告这样可减轻色偏。 [论文 §3.3、§4.2](https://arxiv.org/pdf/2605.23902v1#page=7)

$$
\mathcal L_{\mathrm{FM}}=\mathbb E\!\left[
\left\|\mathbf v_\theta(\mathbf x_t,t,c,\tilde{\mathbf z}_\sigma,\sigma)
-(\mathbf x_0-\boldsymbol\epsilon)\right\|_2^2
\right]. \tag{10}
$$

::: warning 对照源码时先看时间方向
官方训练器用 `t=0` 表示干净端、`t=1` 表示噪声端。velocity 模式中，`self.net` 采用 `noise - x0` 的输出约定，外层 `_net_fn` 取负后交给以 `x0 - noise` 为目标的 flow-matching loss。 [官方像素流匹配](https://github.com/nv-tlabs/PiD/blob/2c8814c2b91cc41a2be7809962c891e0d0ccff5f/pid/_src/networks/flow_matching.py#L98-L151) · [官方训练包装](https://github.com/nv-tlabs/PiD/blob/2c8814c2b91cc41a2be7809962c891e0d0ccff5f/pid/_src/models/pid_model.py#L441-L474)
:::

### 2.7 四步蒸馏与上游提前终止

**DMD2 缩短 PiD 的像素采样。** 多步 teacher 提供带 CFG 的目标分布，`fake_score` 跟踪 student 当前的输出分布，student 依靠两者的估计接受分布匹配信号。论文还在中间特征上加了 GAN 正则。蒸馏保留带噪 latent 条件，2K 配置的学生采样点为 `0.999, 0.866, 0.634, 0.342`，随后到 `0.0`。学生循环每步执行一次网络前向，CFG 已在蒸馏时吸收。 [论文 §3.4、§4.2](https://arxiv.org/pdf/2605.23902v1#page=8) · [官方蒸馏训练](https://github.com/nv-tlabs/PiD/blob/2c8814c2b91cc41a2be7809962c891e0d0ccff5f/pid/_src/models/pid_distill_model.py#L1208-L1280) · [官方学生采样](https://github.com/nv-tlabs/PiD/blob/2c8814c2b91cc41a2be7809962c891e0d0ccff5f/pid/_src/models/pid_distill_model_infer.py#L161-L213)

**Early termination 缩短上游 LDM 的 latent 采样。** `PiD(24/28)` 表示沿 28 步调度运行至第 24 步，取当时的 latent 和残余噪声，再交给四步 PiD。官方 `XtCaptureCallback` 在第 $K$ 步完成后读取 `scheduler.sigmas[K]`，成对保存 latent 和 $\sigma$。公开对比脚本跑完整条上游轨迹以便输出中间和最终结果。实际提前终止是在选定步直接交棒时省掉上游尾段计算。 [官方步末捕获](https://github.com/nv-tlabs/PiD/blob/2c8814c2b91cc41a2be7809962c891e0d0ccff5f/pid/_src/inference/step_capture.py#L28-L65) · [官方对比脚本](https://github.com/nv-tlabs/PiD/blob/2c8814c2b91cc41a2be7809962c891e0d0ccff5f/pid/_src/inference/from_ldm.py#L176-L222)

## 3. 对比实验

### 3.1 生成 latent 的解码质量与延迟

三类基线分别为 **原 VAE 或 RAE decoder + 超分**、**SSDD + 超分**和 **latent 上采样器 LUA**。超分对照使用 Real-ESRGAN、SeedVR2-3B、TSD-SR、InvSR-1。论文覆盖 FLUX.1、SD3、FLUX.2、Z-Image 的四种生成设置，以及 DINOv2 / DiT-DH 和 SigLIP / Scale-RAE。DINOv2 用 ImageNet-1K 类别采样，其他设置使用 DPG-Bench 中的 1,000 条 prompt。SigLIP 的超分倍率为 $8\times$，其余为 $4\times$。 [论文 §4.3](https://arxiv.org/pdf/2605.23902v1#page=9)

八项无参考指标为 MUSIQ、NIQE、DEQA、MANIQA、Q-Align、Unipercept-IAA、Unipercept-IQA、VisualQuality-R1。NIQE 越低越好，其余越高越好。IAA 侧重审美，IQA 侧重画质。延迟在单张 GB200 上分别测 eager 与 `torch.compile`。 [论文表 1](https://arxiv.org/pdf/2605.23902v1#page=10)

<p class="note-caption">表 1 摘录 · FLUX.1 [dev] 代表性对照。延迟为编译模式，单位毫秒。<a href="https://arxiv.org/pdf/2605.23902v1#page=10">论文原表</a></p>

[打开完整表 1 截图](/pid/table1-main.png)

| 方法 | MUSIQ ↑ | NIQE ↓ | DEQA ↑ | MANIQA ↑ | Q-Align ↑ | IAA ↑ | IQA ↑ | VQ-R1 ↑ | ms ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LUA | 67.14 | 7.33 | 4.20 | 0.36 | 4.71 | 59.13 | 70.15 | 4.66 | 369.3 |
| VAE + Real-ESRGAN | 71.65 | 4.93 | 4.25 | 0.50 | **4.77** | 62.95 | 73.77 | 4.65 | **62.2** |
| VAE + SeedVR2-3B | 72.98 | 4.05 | 4.22 | 0.52 | 4.71 | 64.02 | 73.84 | 4.64 | 1237.5 |
| VAE + TSD-SR | 73.35 | 4.15 | 4.23 | 0.53 | 4.76 | 62.81 | 74.22 | 4.67 | 724.8 |
| VAE + InvSR-1 | **73.40** | 4.23 | 4.23 | **0.56** | 4.75 | 64.12 | 73.95 | 4.65 | 1017.7 |
| SSDD + InvSR-1 | 73.07 | 4.04 | 4.28 | 0.55 | 4.76 | 63.94 | 73.98 | 4.65 | 1048.9 |
| **PiD (24/28)** | 73.26 | **3.50** | **4.31** | 0.54 | 4.74 | **66.21** | **75.21** | **4.68** | 211.2 |

PiD 的 NIQE、审美和综合质量分数领先，InvSR 的 MUSIQ、MANIQA 更高，Real-ESRGAN 延迟最低。DINOv2 组的 RAE + TSD-SR 在 NIQE 上为 **3.22**，PiD 为 **3.38**。SigLIP 组的 Unipercept-IAA 从最佳基线的 **59.95** 提到 **64.94**，PiD 的 NIQE **3.34** 略高于 InvSR 的 **3.30**。无参考感知指标衡量输出图自身的观感，输入细节忠实度要结合重建实验判断。 [论文表 1](https://arxiv.org/pdf/2605.23902v1#page=10)

### 3.2 原图对照与延迟口径

![论文图 7。固定 FLUX.1 latent，按列比较低分辨率 VAE、SeedVR2、InvSR、TSD-SR 和 PiD。](/pid/fig7-sr.png)

<p class="note-caption">图 7 · 观察围栏、植物细条和字的边缘。PiD 使用 24/28 的 latent，图中的 211.2 ms 是编译模式的解码延迟。<a href="https://arxiv.org/pdf/2605.23902v1#page=13">论文原图</a></p>

**图 4 的成对偏好**用 Claude Opus 4.6、Gemini 3 Flash、GPT-5.5 与五个基线做比较。每对图调换 A/B 再评一次。图中同时报告 PiD 胜率和换序后的一致率。对 InvSR-1 的胜率依次为 **85.4%、90.1%、80.5%**。评审问题集中在观感与细节。 [图 4 原图](/pid/fig4-preference.png) · [论文评估协议](https://arxiv.org/pdf/2605.23902v1#page=16)

**图 9 的系统比较**在 GB200 eager 下报告 PixelDiT 原生 2K **13.3 s**、FLUX.2 原生 2K **102.2 s**、FLUX.2 的 512² latent 接 PiD **7.1 s**。这里的计时含上游生成，画质结论来自图中展示样例。 [图 9 原图](/pid/fig9-native-2k.png) · [论文 Fig. 9](https://arxiv.org/pdf/2605.23902v1#page=15)

## 4. 消融实验

### 4.1 高分辨率先验与噪声门控 ★★★★

<p class="note-caption">表 4 摘录 · FLUX.1 [dev] 24/28 的生成 latent 解码及小字重建。使用蒸馏前的模型，解码 25 步。<a href="https://arxiv.org/pdf/2605.23902v1#page=14">论文原表</a></p>

[打开完整表 4 截图](/pid/table4-ablation.png)

| 设置 | MUSIQ ↑ | NIQE ↓ | DEQA ↑ | IAA ↑ | VQ-R1 ↑ | 小字 PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 去掉 T2I prior | 59.52 | 7.79 | 2.649 | 52.25 | 2.587 | 17.21 | 0.292 | 0.584 |
| 去掉 sigma-aware gate | 70.84 | 5.84 | **4.292** | **63.49** | 4.647 | 24.28 | 0.956 | 0.202 |
| **完整模型** | **71.63** | **5.43** | 4.289 | 63.36 | **4.649** | **25.00** | **0.965** | **0.179** |

移除 T2I 先验造成的退化最大，说明高分辨率生成能力是解码器补细节的基础。门控的收益主要体现在 NIQE 和小字重建的三项指标。去门控设置的 DEQA、IAA 略高，两组 Q-Align 都是 4.75。表 4 单独比较了门控的有无，latent 加噪的独立贡献仍是一个待拆分的问题。 [论文 §4.6](https://arxiv.org/pdf/2605.23902v1#page=14)

### 4.2 解码步数与四步蒸馏

<p class="note-caption">表 2 摘录 · 上游固定使用 FLUX.1 [dev] 的 24/28 latent。变化的是 PiD 的解码步数。<a href="https://arxiv.org/pdf/2605.23902v1#page=11">论文原表</a></p>

[打开完整表 2 截图](/pid/table2-distill.png)

| 解码模型 | 步数 | MUSIQ ↑ | NIQE ↓ | IQA ↑ | 小字 PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Teacher | 50 | 71.79 | 4.92 | 73.35 | 24.96 | **0.966** | 0.16 |
| Teacher | 25 | 71.63 | 5.43 | 73.26 | 25.00 | 0.965 | 0.18 |
| Teacher | 12 | 70.95 | 6.02 | 72.90 | 25.12 | **0.966** | 0.18 |
| Teacher | 8 | 70.32 | 6.31 | 72.51 | 25.24 | 0.964 | 0.19 |
| Teacher | 4 | 68.32 | 7.00 | 71.13 | **25.70** | 0.960 | 0.21 |
| **Student** | **4** | **73.26** | **3.50** | **75.21** | 24.19 | 0.964 | **0.09** |

直接把 teacher 从 50 步减到 4 步，NIQE 从 **4.92** 恶化到 **7.00**。四步 student 达到 **3.50**，也优于 50 步 teacher。小字的 LPIPS 降低，PSNR 低于各组 teacher。这组数据中，感知相似度改善与像素对齐下降同时发生。 [论文 §4.3、表 2](https://arxiv.org/pdf/2605.23902v1#page=11)

### 4.3 上游 LDM 在哪一步交棒

![论文图 6。横向比较 FLUX.1 采样的五个终止位置，上排是 VAE 解码，下排是 PiD。](/pid/fig6-trajectory.png)

<p class="note-caption">图 6 · 每列固定同一个 latent 时刻，从 16/28 到 28/28。上下两排显示原 VAE 与 PiD 在同一时刻的输出。<a href="https://arxiv.org/pdf/2605.23902v1#page=12">论文原图</a></p>

在提前交棒的几列，PiD 已能生成完整主体，同时会改变局部细节。图 8 上，Q-Align 约在第 20 步达到高点，VisualQuality-R1 约在第 24 步达到高点，到第 28 步两项均回落。主表的 FLUX.1 [dev] 使用 `24/28`，DINOv2 与 SigLIP 使用 `50/50`。交棒点取决于上游轨迹与所用指标。 [论文 Fig. 8、表 1](https://arxiv.org/pdf/2605.23902v1#page=14)

![论文表 3 和图 8。左侧是各分辨率的延迟和显存，右侧是 FLUX.1 的提前终止步数与 Q-Align、VisualQuality-R1 的关系。](/pid/table3-and-fig8.png)

<p class="note-caption">表 3、图 8 · 左边对照 2K 和 4K 的编译延迟与峰值显存。右边两条曲线的峰值位于不同上游步数。<a href="https://arxiv.org/pdf/2605.23902v1#page=14">论文原表和原图</a></p>

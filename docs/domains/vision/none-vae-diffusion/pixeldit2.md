---
type: paper
tags: ['Diffusion', 'DiT', 'Flow Matching']
status: reading
summary: 'To address this problem, we propose PixelDiT2, an end-to-end pixel-space diffusion model designed to decouple representation learning from pixel generation without introducing an autoencoder or latent reconstruction bottleneck.'
models: ['PixelDiT2']
---

# PixelDiT2: Representation-Grounded Pixel Diffusion Transformers

> **参考来源** · Yongsheng Yu、Wei Xiong、Yichen Sheng、Shiqiu Liu、Jiebo Luo，NVIDIA / University of Rochester。[arXiv:2609.24919v2](https://arxiv.org/abs/2609.24919v2)（2026 年 9 月 30 日修订，已录用至 NeurIPS 2026） · [论文 PDF](https://arxiv.org/pdf/2609.24919v2) · [项目页](https://pixeldit.github.io/pixeldit2/) · [官方代码 `f7d7c35`](https://github.com/NVlabs/PixelDiT/tree/f7d7c35f71893d81c6e71d2576ea80601a1e8529) · [官方权重](https://huggingface.co/nvidia/PixelDiT2-ImageNet)
>
> **精读进度**
>
> - 🔄 §1 引言 · 任务、动机和贡献
> - 🔄 §2 方法 · Pipeline 与公式
> - 🔄 §3 对比实验
> - 🔄 §4 消融实验

::: tip 发表信息
- **预印本首发**　2026 年 9 月 21 日（[arXiv v1](https://arxiv.org/abs/2609.24919v1)）
- **会议录用**　NeurIPS 2026 Poster（[官方会议议程](https://neurips.cc/virtual/2026/poster/155465)）

**BibTeX**

```bibtex
@inproceedings{yu2026pixeldit2,
    author    = {Yu, Yongsheng and Xiong, Wei and Sheng, Yichen and Liu, Shiqiu and Luo, Jiebo},
    title     = {{PixelDiT2}: Representation-Grounded Pixel Diffusion Transformers},
    booktitle = {Neural Information Processing Systems},
    year      = {2026},
    url       = {https://neurips.cc/virtual/2026/poster/155465}
}
```
:::

## 1. 引言 · 任务、动机和贡献

**PixelDiT2 做的是类条件图像生成。** 给定类别标签，从高斯噪声出发，逐步生成 $256\times256$ 或 $512\times512$ 的 RGB 图像。论文用 ImageNet 评估，两种分辨率各自在对应的像素网格上去噪。

![论文图 1。顶部是两排 ImageNet-512 类条件样本。左下是冻结视觉编码器对像素主干的逐块调制，右下是 PixelDiT2 和 PixelDiT 的 FID 随训练 epoch 变化曲线。](/pixeldit2/fig1-teaser.jpg)

<p class="note-caption">图 1 · 上方看生成样本，左下看两条路径共用同一张带噪图，右下看达到 FID 1.81 所用的训练 epoch。论文 v2，第 1 页。</p>

[查看原图](/pixeldit2/fig1-teaser.jpg) · [论文图 1](https://arxiv.org/pdf/2609.24919v2#page=1)

Latent diffusion 的去噪器接收预训练自编码器整理过的表示。直接在 RGB 上做扩散，模型得同时学会辨认图像结构和生成细节。作者把这看成像素扩散收敛较慢的一个原因。上一代 PixelDiT 用 patch 分支和 pixel 分支分工，两条分支的去噪表示仍随生成模型训练。PixelDiT2 改用单路 patch DiT，并给它一条来自预训练模型的条件支路。 [PixelDiT 笔记](./pixeldit) · [论文 §1–2](https://arxiv.org/pdf/2609.24919v2#page=2)

作者称这条支路为 **representation grounding（表征接地）**。冻结的 DINO 每一步读取当前带噪图像，按 patch 提取特征。一个知道当前时间步的投影器负责适配噪声，再用空间自适应归一化（Spatial AdaLN）把条件交给去噪主干。<mark class="hl-key">扩散状态始终是 RGB，视觉特征在每一步重新计算。</mark> ImageNet-512 上，PixelDiT2 在第 200 epoch 达到 FID 1.78，低于 PixelDiT 第 850 epoch 的 1.81，第 680 epoch 达到 1.48。ImageNet-256 的标准设置第 600 epoch 达到 1.46。 [论文图 1、§4.1](https://arxiv.org/pdf/2609.24919v2#page=6)

## 2. 方法 · Pipeline 与公式

![论文图 1 左下的架构原图。Noisy Image 一路 patchify 进入 DiT Blocks，另一路经过 ViT Encoder 和 DiT Projection 生成 Grounding Token，经 Spatial AdaLN 调节 DiT。](/pixeldit2/fig1-pipeline.png)

<p class="note-caption">图 1 左下 · 论文架构图。下路更新图像 patch，上路给同位置的 patch 提供条件。时间步进入投影器，类别与时间步也送入去噪器。论文 v2，第 1 页。</p>

[查看架构原图](/pixeldit2/fig1-pipeline.png) · [论文图 1](https://arxiv.org/pdf/2609.24919v2#page=1)

以一张 $256\times256$ 图和 H/16 为例。输入是当前带噪 RGB $x_t$、扩散时间 $t$ 和 ImageNet 类别 $y$。图的下路把 RGB 拆成 $16\times16$ 的不重叠块，每块的 768 个像素通道值嵌入一个 1280 维 token，共 256 个图像 token。上路将同一张 $x_t$ 编成 256 个 384 维 DINOv3-S 特征，再经 $P_g$ 变成 256 个 1280 维条件向量，位置与下路一一对应。DiT 在 patch 网格上逐层做全局交互，调制也按 patch 生效。图右端省略了输出头和拼图步骤。输出头从每个 token 读出一整块 RGB 值，拼成同尺寸的干净图估计 $\hat{x}_\theta$。训练时用它计算速度损失。采样时用它得到当前速度，更新 $x_t$ 后再回到图的左端。 [论文 §3、表 10](https://arxiv.org/pdf/2609.24919v2#page=4) · [官方 `PixelDiT2.forward`](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/pixeldit2_c2i.py#L138-L187)

### 2.1 像素 Rectified Flow · 公式 (1)–(3)

公式 (1) 把干净图像和噪声沿直线连起来，用这条线上的位置生成训练输入。$x\in\mathbb{R}^{B\times3\times H\times W}$ 是一批干净 RGB 图，$\varepsilon\sim\mathcal{N}(0,I)$ 是同形状的标准高斯噪声，$I$ 是单位协方差。$t\in[0,1]$ 指定混合比例。$t=0$ 是纯噪声，$t=1$ 是干净图，$v$ 是沿噪声到图像方向的恒定目标速度。训练的 $t$ 从 logit-normal 抽取，先以 $\mu=-0.8$、$\sigma=0.8$ 抽高斯值，再过 sigmoid。附录表 10 给出 256px 的噪声倍率为 1.0，512px 为 2.0。 [论文 §3.1、附录 A](https://arxiv.org/pdf/2609.24919v2#page=4)

$$
x_t=tx+(1-t)\varepsilon,\qquad v=x-\varepsilon. \tag{1}
$$

公式 (2) 把模型的干净图预测换算成速度。$\theta$ 是网络参数。用 $\hat{x}_\theta(x_t,t,y)$ 减当前像素状态 $x_t$，再除以到干净端点的剩余时间。$\tau=0.05$ 给分母设下限，免得临近 $t=1$ 时放大误差。采样也使用这一换算。

$$
\hat{v}_\theta=\frac{\hat{x}_\theta-x_t}{\max(1-t,\tau)}. \tag{2}
$$

公式 (3) 在速度空间做平方误差。每条样本比较模型速度和公式 (1) 的目标速度，期望对训练图、噪声及时间取平均，类别 $y$ 随训练图给定。按论文，在分母未触发裁剪的区间，这等价于按 $1/(1-t)^2$ 加权干净图预测误差。网络输出和损失空间因此可以分别读成「猜干净 RGB」和「沿正确方向更新当前 RGB」。

$$
\mathcal{L}_{\mathrm{diff}}=\mathbb{E}_{x,\varepsilon,t}\bigl\lVert\hat{v}_\theta(x_t,t,y)-v\bigr\rVert_2^2. \tag{3}
$$

::: warning 论文与公开代码的目标速度裁剪
公开 `GroundedFlowTrainer` 对预测速度和目标速度使用同一个裁剪分母。目标由干净图减带噪图，再除以该分母。$1-t\ge\tau$ 时与公式 (1) 的 $v$ 一致。在临近干净端点的裁剪区间，公开实现的目标速度幅度也会缩小，论文公式 (1) 的目标仍是图像减噪声。实现以逐像素、通道及 batch 的均值计算误差。 [官方训练加噪与速度损失](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/c2i/src/grounded_diffusion.py#L172-L203)
:::

### 2.2 冻结视觉编码器 · 公式 (4)

让预训练 DINO 直接读当前 $x_t$，保留 patch 特征。$\mathcal E$ 表示冻结的视觉编码器，$\bar{\mathbf g}_t$ 是未经适配的特征。$p=16$ 是两路对齐的 patch 边长，$L=(H/p)(W/p)$ 是每张图的 patch 数，$d_{\mathcal E}$ 是编码器输出宽度。默认 256px 的 DINOv3-S/16 输出宽度 384，512px 的 DINOv3-B/16 输出宽度 768。512px 有 $32\times32$ 个位置。随着 $t$ 变小，输入偏离 DINO 的干净图预训练分布。同一张图在不同噪声下提取的特征会漂移，图 4(a) 测量了这一点。 [论文 §3.2、表 10](https://arxiv.org/pdf/2609.24919v2#page=4)

$$
\bar{\mathbf g}_t=\mathcal E(x_t)\in\mathbb{R}^{B\times L\times d_{\mathcal E}}. \tag{4}
$$

公开代码的 `GroundingConditioner` 禁用编码器梯度并维持 eval 模式。`preprocess` 把训练图像对应的像素量纲换回 ImageNet 归一化所需的量纲，再按通道标准化，对齐网格需要时还会调整输入分辨率。`encode` 无梯度调用 DINO 的 `forward_features`，裁去包括 `[CLS]` 在内的前缀 token，返回空间 patch token。H/16 默认设置在原分辨率编码。 [官方 `GroundingConditioner`](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/grounding.py#L103-L156)

### 2.3 时间步条件投影与 Spatial AdaLN · 公式 (5)

$P_g$ 把受噪声影响的 DINO 特征翻译成主干可以直接使用的空间条件。先线性升维到主干宽度 $D$，再过一个 DiT 块。该块在 patch 上做自注意力和 MLP，两处归一化的调制参数由时间嵌入 $e_t$ 产生。同一张图的 patch 在这一步共享时间条件。末尾的线性层仍输出宽度 $D$，得到 $\mathbf g_t$，每块一个 grounding token。代码的自注意力使用二维 RoPE。 [论文 §3.2](https://arxiv.org/pdf/2609.24919v2#page=5) · [官方 `TimestepProjection`](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/grounding.py#L62-L89)

$$
\mathbf g_t=P_g\bigl(\bar{\mathbf g}_t,t\bigr)\in\mathbb{R}^{B\times L\times D}. \tag{5}
$$

**Spatial AdaLN 把条件落到对应的图像 patch。** 论文 §3.2 给出逐位置调制的描述。公开代码 `_grounded_condition` 先把 $\mathbf g_t$、时间嵌入和类别嵌入相加，H/16 256px 配置在这里额外过一次 SiLU，512px 配置则由各块内的调制头执行 SiLU。每块调制头对各位置分别生成注意力和 MLP 的平移、缩放与残差门控。具体用 RMSNorm 归一化，再逐通道缩放和平移，门控控制注意力或 MLP 写回残差的幅度。输出层也用空间条件调制后投影回 RGB。 [官方条件合成](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/pixeldit2_c2i.py#L118-L127) · [官方调制及输出层](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/modules.py#L278-L326)

H/16 的公开配置还从零索引第 8 个块开始，将 32 个带可学习位置嵌入的类别 token 放到图像序列前面。类别 token 的 AdaLN 条件由整张图的 patch 条件取均值后广播。图像 token 继续用各自位置的条件。最后去掉类别 token，再把图像 patch 通过 `fold` 拼回输出。这里的类别前缀与消融中测试的「拼接 DINO token」是不同的输入。 [官方 H/16 配置](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/c2i/configs/pixeldit2_h16_in256.yaml#L47-L64) · [官方前缀与拼图](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/pixeldit2_c2i.py#L159-L187)

### 2.4 训练期的 REPA 对齐

<p class="note-caption">表 1 · 按预训练特征的用途、被扩散的变量、采样时是否执行编码器区分方法。尤其对照 REPA、RAE、Latent Forcing 和 PixelDiT2 四行。论文 v2，第 3 页。</p>

[![论文表 1。REPA 以视觉特征作训练目标，RAE 在特征空间扩散，Latent Forcing 联合扩散特征与像素，PixelDiT2 用当前带噪图的特征作空间条件。](/pixeldit2/tab1-representation.png)](/pixeldit2/tab1-representation.png)

[论文表 1](https://arxiv.org/pdf/2609.24919v2#page=3)

主结果配置同时使用 grounding 和表征对齐损失（REPA）。Grounding 的 DINOv3 输入带噪图 $x_t$，给本次去噪前向提供条件。REPA 的冻结教师 DINOv2-B/14 读取同一训练样本的干净图 $x$，给主干中间层提供训练目标，采样阶段不执行教师。附录表 10 给出 REPA 权重 0.5，B/16 对齐第 4 个块，L/16 和 H/16 对齐第 8 个块。标准设置从头共同优化去噪主干、$P_g$ 和 REPA head，两路视觉编码器都冻结。 [论文 §2.2、附录 A](https://arxiv.org/pdf/2609.24919v2#page=12)

公开 `GroundedFlowTrainer` 通过 forward hook 取对齐块的输出，使用 `repa_align_layer - 1` 转成代码索引。干净图先归一化并按 DINOv2 的 patch 边长重采样，让教师产生同网格的 patch 特征。主干特征先去除存在的类别前缀，经三层线性 REPA head 对齐特征宽度，必要时再匹配网格。代码将一减余弦相似度取均值，乘 0.5 后加到速度损失。REPA head 与 $P_g$ 是两个不同模块。 [官方教师](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/c2i/src/grounded_diffusion.py#L55-L104) · [官方 REPA head 与对齐](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/c2i/src/grounded_diffusion.py#L140-L151) · [官方训练损失](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/c2i/src/grounded_diffusion.py#L182-L236) · [官方可训练参数分组](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/c2i/src/lightning.py#L117-L137)

### 2.5 条件丢弃与 CFG 采样

模型只拿掉类别标签时，grounding 特征仍可提供类别线索。论文让模型也练习缺少 grounding 的情况。标准训练从初始化起分别以 0.1 概率独立丢弃类别条件与 grounding。前者换成可学习的空类别嵌入，后者退回到时间及当前类别嵌入的广播。因此只丢 grounding 的训练样本仍可保留类别。公开前向使用 `skip_grounding_mask` 时先为整批生成条件，再逐样本用 `torch.where` 替换。采样的无条件分支同时使用空类别并传 `skip_grounding=True`，这条路径跳过冻结编码器和 $P_g$。 [论文 §3.2、§4.2](https://arxiv.org/pdf/2609.24919v2#page=5) · [官方掩码](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/c2i/src/grounded_diffusion.py#L153-L170) · [官方条件分支](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/pixeldit2_c2i.py#L118-L157)

无分类器引导（CFG）先取条件与无条件两条路径的速度，用差值加强类别及 grounding 带来的更新。引导区间外，公开实现把权重置为 1，结果等于条件速度。采样把初始噪声从 $t=0$ 积分到 $t=1$。Heun 用当前位置的速度先估计下一位置，再在那里重算速度，最后平均两次估计来更新。公开实现沿均匀时间网格推进，最后一步用 Euler。附录 B.4 的 NFE 用 Heun 每步两次和 Euler 每步一次的名义口径，CFG 两路的共同倍数省略。该口径下 Heun-50 标为 NFE 100，公开实现最后一步的处理使速度函数实际调用 99 次。 [论文附录 B.4](https://arxiv.org/pdf/2609.24919v2#page=13) · [官方采样器](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/c2i/src/grounded_diffusion.py#L264-L306)

::: warning 512px 公开配置有额外的联合丢弃
论文 v2 的默认说明和表 10 列出两个独立的 0.1 掩码。官方 H/16 512px YAML 额外配置 `grounding_joint_drop_p: 0.05`，独立抽样后再将联合掩码并入两路。256px 公开标准配置将该值设为 0。 [论文 §4、表 10](https://arxiv.org/pdf/2609.24919v2#page=12) · [官方 512px 配置](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/c2i/configs/pixeldit2_h16_in512.yaml#L65-L95) · [官方 256px 配置](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/c2i/configs/pixeldit2_h16_in256.yaml#L65-L95)
:::

<p class="note-caption">表 10 · 附录 A 的四组模型配置，覆盖主干、接地编码器、投影器、REPA、训练及采样。论文 v2，第 12 页。</p>

[![论文表 10。256px 有 B、L、H 三种深度和宽度，512px 使用 H 级主干及更大的 DINOv3-B 接地编码器。表中还列出噪声倍率、REPA 权重、训练与采样超参数。](/pixeldit2/tab10-implementation.png)](/pixeldit2/tab10-implementation.png)

[论文表 10](https://arxiv.org/pdf/2609.24919v2#page=12)

表 10 中，B/L/H 主干深度为 12/24/32，宽度为 768/1024/1280，头数为 12/16/16。使用 AdamW（$\beta_1=0.9,\beta_2=0.95$），全局 batch 1024，学习率线性预热 5 epochs 后恒定为 $2\times10^{-4}$，无权重衰减，EMA 衰减系数 0.9999，bf16。**论文正文报告梯度裁剪 1.0，公开的两个 H/16 preset 均未启用梯度裁剪**，官方 README 也写明这一点。附录 A 把实现参数汇总在表 10，附录 B.4 用文字给出 NFE 口径。公式 (1)–(5) 是 v2 全部编号方法公式，附录没有额外的编号方法推导。 [论文第 6 页及附录 A](https://arxiv.org/pdf/2609.24919v2#page=6) · [官方设置说明](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/c2i/README.md#L443-L461) · [官方 256px trainer](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/c2i/configs/pixeldit2_h16_in256.yaml#L8-L23) · [官方 512px trainer](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/c2i/configs/pixeldit2_h16_in512.yaml#L8-L23)

## 3. 对比实验

### 3.1 数据、指标和比较口径

论文评估 ImageNet 的 1000 类到图像生成，分别训练 256px 和 512px 模型。公开代码的 256px 训练集使用按 REPA-E 流程预处理的 ImageNet HDF5 和类别标签。512px 从 `train/` 分类目录读取原始 JPEG，加载时转 RGB 并中心裁剪。两者都启用随机水平翻转并归一化像素。评测由类别标签和独立高斯噪声生成 50,000 张图，公开默认实现每类 50 张。官方评测指南使用 LTH14 的 torch-fidelity 和 JiT 的 ImageNet 参考统计。 [官方数据准备](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/c2i/README.md#L291-L306) · [官方标签与噪声](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/c2i/src/data.py#L150-L208) · [官方评测](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/c2i/README.md#L94-L108)

FID-50K 越低，生成图与真实图的 Inception 特征分布越接近。IS 越高，Inception 对单张图的类别预测越集中，生成集的总体类别预测越多样。这两项都是生成集评估指标，速度损失和 REPA 才参与训练。PixelDiT2 用 Heun-50，对每个模型及 epoch 扫描 CFG 强度和生效区间。公开 H/16 标准采样设置为 256px 的 $w=2.4$、区间 $[0.125,0.9]$，512px 的 $w=2.1$、区间 $[0.1,0.925]$。表 10 的 GFLOPs 以一次带 grounding 的条件前向为单位，计入冻结编码器，采用 1 MAC 对应 2 FLOPs。 [论文 §4、表 10、表 13](https://arxiv.org/pdf/2609.24919v2#page=6) · [官方 GFLOPs 口径](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/c2i/README.md#L461-L464)

### 3.2 ImageNet-256

<p class="note-caption">表 2 · ImageNet-256 主结果，Budget 是训练 epoch，星号表示延迟 grounding dropout。论文 v2，第 5 页。</p>

[![论文表 2。类条件 ImageNet-256 上比较 latent 与像素扩散的预算、参数量、FID 和 IS，PixelDiT2-H 第 600 epoch 为 FID 1.46、IS 301.6。](/pixeldit2/tab2-imagenet256.png)](/pixeldit2/tab2-imagenet256.png)

[论文表 2](https://arxiv.org/pdf/2609.24919v2#page=5)

标准 H/16 在 480、600 epoch 分别取得 FID 1.52、1.46，IS 297.8、301.6。延迟 grounding dropout 的 H/16 在 480 epoch 得到 1.48 / 299.1。像素基线 PixelDiT-XL 在 320 epoch 为 1.61，JiT-G 在 600 epoch 为 1.82，PixNerd-XL 在 320 epoch 为 1.93。长预算像素基线 SiD2 在 1280 epoch 达到 1.38，latent 基线 REPA-XL 和 RAE-XL 分别为 1.29、1.13。表里的跨论文比较汇集各自报告的结果，训练预算、参数量和采样器都有差异。官方 README 说明 PixelDiT2 用 Heun-50，PixelDiT 用 FlowDPMSolver-100。 [论文表 2](https://arxiv.org/pdf/2609.24919v2#page=5) · [官方仓库结果说明](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/README.md#L66-L78)

![论文图 2。ImageNet-256 的九张精选图像，包含高尔夫球、白鹳、风车、狮子、蜥蜴、狗、火山与雏菊。](/pixeldit2/fig2-samples256.jpg)

<p class="note-caption">图 2 · H/16 的精选样本，用来读类别、构图和局部纹理。论文 v2，第 5 页。</p>

[查看原图](/pixeldit2/fig2-samples256.jpg) · [论文图 2](https://arxiv.org/pdf/2609.24919v2#page=5)

<p class="note-caption">表 14 · 附录 B.5 的完整 256px 基准，多列出自回归、VAE/RAE latent 扩散、像素扩散和 PixelDiT2 不同规模的结果。论文 v2，第 15 页。</p>

[![论文表 14。ImageNet-256 扩展基准，列出预算、参数、GFLOPs、FID 和 IS，并分列 PixelDiT2 的 B、L、H 与延迟 dropout 版本。](/pixeldit2/tab14-imagenet256-full.png)](/pixeldit2/tab14-imagenet256-full.png)

[论文表 14](https://arxiv.org/pdf/2609.24919v2#page=15)

同在 200 epoch，B/L/H 的 FID 为 5.29 / 2.35 / 1.82，对应单次前向 91 / 281 / 568 GFLOPs。H/16 从零开始丢弃两类条件，在第 320 epoch 为 1.59。延迟方案同 epoch 为 1.50。扩展表给出 PixelDiT-XL 在 800 epoch 的 FID 1.54，xAR-H 在 800 epoch 的 FID 1.24。规模和训练方式要与对应行一起读。 [论文附录 B.5](https://arxiv.org/pdf/2609.24919v2#page=15)

### 3.3 ImageNet-512

<p class="note-caption">表 3 · ImageNet-512 主结果。PixelDiT2 参数数目包含采样时运行的冻结 grounding 编码器，REPA 教师只参与训练。论文 v2，第 6 页。</p>

[![论文表 3。类条件 ImageNet-512 上，PixelDiT2-H 训练 680 epoch 达到 FID 1.48、IS 295.7，PixelDiT-XL 为 1.81、278.6，RAE-XL 为 1.13、259.6。](/pixeldit2/tab3-imagenet512.png)](/pixeldit2/tab3-imagenet512.png)

[论文表 3](https://arxiv.org/pdf/2609.24919v2#page=6)

H/16 用 DINOv3-B/16 接地，保留 DINOv2-B/14 REPA 教师。第 680 epoch 的 FID 1.48 是表中像素方法最低值。JiT-G 为 1.78 / 306.8，PixelDiT-XL 为 1.81 / 278.6。RAE-XL 的 FID 更低，为 1.13。图 1 的 4.25 倍来自 PixelDiT2 第 200 epoch 的 1.78 与 PixelDiT 第 850 epoch 的 1.81，比较单位是 epoch。PixelDiT2 每次有条件去噪额外运行冻结编码器，512px H/16 单次有条件前向为 2438 GFLOPs。论文未给出两者在相同 FLOPs 或相同墙钟时间下的对应加速比。 [论文图 1](https://arxiv.org/pdf/2609.24919v2#page=1) · [论文表 3、表 10](https://arxiv.org/pdf/2609.24919v2#page=6)

### 3.4 去掉单独的特征生成轨迹 · Latent Forcing

<p class="note-caption">表 12 · 同一名义训练预算下比较 PixelDiT2 与 Latent Forcing。论文 v2，第 13 页。</p>

[![论文表 12。ImageNet-256 的 PixelDiT2-H/16 为 FID 1.822、IS 275.4、1007.8M 参数，Latent Forcing 为 2.287、295.7、1080.7M 参数。](/pixeldit2/tab12-latent-forcing.png)](/pixeldit2/tab12-latent-forcing.png)

[论文表 12](https://arxiv.org/pdf/2609.24919v2#page=13)

Latent Forcing 让空间特征和 RGB 各走一条扩散轨迹，PixelDiT2 从当前 RGB 状态提取特征。两者都从头训练 H/16，ImageNet-256、200 epoch、全局 batch 1024，评估都用 50K 样本及 Heun-50，引导分别扫描。选中的 Latent Forcing 使用像素引导 4.0、DINO 流引导 2.4，后者作用于 $[0.06,1.0]$。PixelDiT2 的 FID 较低（1.822 vs. 2.287），Latent Forcing 的 IS 较高（295.7 vs. 275.4）。这里匹配了训练 epoch 和评测协议，模型参数量及两条引导路径仍有差异。 [论文附录 B.2](https://arxiv.org/pdf/2609.24919v2#page=13)

### 3.5 未筛选样本

![论文图 6。按类别展示未筛选的 ImageNet-256 样本，包括狼蛛、三角龙、蓝斑猎犬、间歇泉等八类，并排展示同一类别的不同噪声样本。](/pixeldit2/fig6-uncurated.jpg)

<p class="note-caption">图 6 · 观察同一类内的外观及构图差异。H/16 延迟 dropout，第 320 epoch，FID 1.502。Heun-50，CFG 2.4，区间 [0.1, 0.9]。论文 v2，第 17 页。</p>

[查看原图](/pixeldit2/fig6-uncurated.jpg) · [论文图 6](https://arxiv.org/pdf/2609.24919v2#page=17)

![论文图 7。未筛选的另外八类样本，包括蛱蝶、锯木厂、吸蜜鹦鹉、玫瑰果、存钱罐、水塔、单峰骆驼与松狮犬。](/pixeldit2/fig7-uncurated.jpg)

<p class="note-caption">图 7 · 与图 6 使用同一个 checkpoint 和采样设置，换另外八类展示。论文 v2，第 18 页。</p>

[查看原图](/pixeldit2/fig7-uncurated.jpg) · [论文图 7](https://arxiv.org/pdf/2609.24919v2#page=18)

图 2 用于展示精选结果，图 6–7 则让读者在重复采样中看同类的多样性。两个公开 checkpoint 对应 256px 第 600 epoch 和 512px 第 680 epoch，含 EMA 权重。官方说明 B/L 公开了模型定义，权重列表只包含 H/16。论文实验限于类条件 ImageNet。 [官方 checkpoint 说明](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/c2i/README.md#L60-L75) · [官方 B/L 说明](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/c2i/README.md#L458-L461) · [论文结论](https://arxiv.org/pdf/2609.24919v2#page=9)

## 4. 消融实验

### 4.1 Grounding 和 REPA 各自带来什么

<p class="note-caption">表 4 · 固定同一个 denoiser 架构和编码器类型，比较关闭两路、单开 REPA、单开 grounding、以及两路都开。论文 v2，第 6 页。</p>

[![论文表 4。使用同一种 DINOv3-S/16，四种设置并排比较第 200、320、400、480 epoch 的 FID。](/pixeldit2/tab4-repa-grounding.png)](/pixeldit2/tab4-repa-grounding.png)

[论文表 4](https://arxiv.org/pdf/2609.24919v2#page=6)

在这张表里，两路启用的教师或编码器统一为 DINOv3-S/16，去掉了编码器型号的影响。200 epoch 时，裸主干为 2.53，grounding 单开为 2.28，REPA 单开为 1.89，两者同开为 1.90。到 320、400、480 epoch，两者同开在四种设置里都最低，从 1.70 降至 1.59。同期 REPA 单开从 1.75 到 1.73，grounding 单开从 2.08 到 1.83。<mark class="hl-key">互补出现在训练中后段，200 epoch 的对照里 REPA 单开已接近合用。</mark> 主结果配置的 REPA 教师是 DINOv2-B/14，表 4 的作用是隔离两条表征路径。 [论文 §4.1、表 4](https://arxiv.org/pdf/2609.24919v2#page=6)

### 4.2 Grounding dropout 何时开启

![论文图 3。左图比较从初始化开始丢弃 grounding 与保留 grounding，右图比较第 160 epoch 启用 grounding dropout 与持续保留。](/pixeldit2/fig3-grounding-dropout.png)

<p class="note-caption">图 3 · 左图看后期 FID，右图看第 160 epoch 的橙色切换点和之后的 FID 差距。论文 v2，第 7 页。</p>

[查看原图](/pixeldit2/fig3-grounding-dropout.png) · [论文图 3](https://arxiv.org/pdf/2609.24919v2#page=7)

**从初始化启用。** 一直丢类别、保留 grounding 的对照在第 500 epoch 到 1.54，至第 600 epoch 回到 1.555。两路独立丢弃的设置从第 320 epoch 的 1.59 降至第 600 epoch 的 1.46。作者认为对照曲线与轻度后期过拟合一致。曲线直接支持的是 FID 的后期走势。

**第 160 epoch 再启用。** 一次续训沿用只做 class dropout 的 checkpoint，随后两路独立丢弃。200 / 320 / 480 epoch 的 FID 为 1.66 / 1.50 / 1.48，继续保留 grounding 的对应值为 1.75 / 1.59 / 1.54。同从初始化启用的轨迹比较，表 14 在这三点给出 1.82 / 1.59 / 1.52。这支持延迟方案在所测中期预算内更快到达较低 FID。论文未报告延迟方案的 600 epoch 终点。公开 trainer 没有自动切换，官方指南用两阶段配置和 checkpoint 续训实现。两阶段保持 class dropout 0.1，grounding dropout 从 0 切到 0.1。 [论文 §4.2](https://arxiv.org/pdf/2609.24919v2#page=7) · [官方续训设置](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/c2i/README.md#L322-L345)

### 4.3 空间注入、编码器选择与适配

表 5–7 共用 ImageNet-256、H/16、600 epoch 的评估设置，每种变体各自扫描 CFG scale 和 interval。

<p class="note-caption">表 5 · 四种 grounding 注入方式。论文 v2，第 7 页。</p>

[![论文表 5。Spatial AdaLN、输入相加、从第 0 层或第 8 层拼接 token 的 FID 依次为 1.462、1.521、1.621、1.603。](/pixeldit2/tab5-injection.png)](/pixeldit2/tab5-injection.png)

[论文表 5](https://arxiv.org/pdf/2609.24919v2#page=7)

**怎么送进主干。** 在输入相加、两处 token 拼接和 Spatial AdaLN 四种方案里，逐 patch 调制最佳（1.462）。输入相加为 1.521，拼接到第 0、第 8 层分别为 1.621 和 1.603。这个对照比较整种注入方式，未单独消融 AdaLN 的缩放、平移或门控。 [论文 §4.3](https://arxiv.org/pdf/2609.24919v2#page=7)

<p class="note-caption">表 11 · ImageNet-256 的全局 [CLS] token 与逐 patch 调制。论文 v2，第 13 页。</p>

[![论文表 11。B/16 第 200 epoch 的全局 CLS 拼接 FID 为 6.04，Spatial AdaLN 为 5.29。](/pixeldit2/tab11-spatial-vs-global.png)](/pixeldit2/tab11-spatial-vs-global.png)

[论文表 11](https://arxiv.org/pdf/2609.24919v2#page=13)

**空间位置还有没有用。** 另一组 B/16、第 200 epoch 的诊断固定 DINOv3-S/16，把逐 patch 条件换成一个全局 `[CLS]` token，接入 in-context 槽位，FID 从 5.29 增到 6.04。这个对照同时改变了条件的空间粒度和注入形式，支持所测方案中保留逐块信息的设计。 [论文附录 B.1](https://arxiv.org/pdf/2609.24919v2#page=12)

<p class="note-caption">表 6 · 同一训练与评估协议下换冻结编码器。论文 v2，第 7 页。</p>

[![论文表 6。六个冻结视觉编码器中，DINOv3-S/16 的 FID 1.462 最低，DINOv3-B/16 和 L/16 分别为 1.547 和 1.552。](/pixeldit2/tab6-encoders.png)](/pixeldit2/tab6-encoders.png)

[论文表 6](https://arxiv.org/pdf/2609.24919v2#page=7)

**冻结哪个编码器。** DINOv3-S/B/L 的 FID 分别为 1.462 / 1.547 / 1.552。DINOv2-S/B 和 MAE-B 分别为 1.624 / 1.591 / 1.553。这个排序对应 256px、默认单块 $P_g$ 和第 600 epoch。512px 放大编码器在早期有收益，见表 15。 [论文 §4.3、附录 C](https://arxiv.org/pdf/2609.24919v2#page=7)

<p class="note-caption">表 7 · 冻结、训时间步适配器、训 DINO 首块，后两种各比较联合和两阶段训练。论文 v2，第 7 页。</p>

[![论文表 7。冻结编码器的 FID 为 1.462，四种编码器适配策略的 FID 介于 1.581 和 1.625。](/pixeldit2/tab7-encoder-adaptation.png)](/pixeldit2/tab7-encoder-adaptation.png)

[论文表 7](https://arxiv.org/pdf/2609.24919v2#page=7)

**在哪里适配噪声。** 联合方案把时间步适配器或 DINO 第一个块与扩散模型一起优化。两阶段方案读取第一阶段的外部 conditioner checkpoint，冻结已适配的 DINO 侧组件，保持 $P_g$ 可训练。冻结原版编码器为 1.462，联合、两阶段的时间步适配器为 1.623、1.581，首块适配为 1.620、1.625。这四种设置下，保留冻结编码器并在下游适配更有效。论文未详述两阶段适配器首阶段的训练目标和配方。 [论文 §4.3](https://arxiv.org/pdf/2609.24919v2#page=8)

### 4.4 投影器的结构、容量及内部表征

<p class="note-caption">表 8 · 固定 143M 可训练参数，比投影层中的计算与将同样容量留给主干。论文 v2，第 8 页。</p>

[![论文表 8。线性投影配 13 层主干的 FID 是 6.79，时间步 DiT 投影配 12 层主干是 5.29。](/pixeldit2/tab8-projection-design.png)](/pixeldit2/tab8-projection-design.png)

[论文表 8](https://arxiv.org/pdf/2609.24919v2#page=8)

在 B/16、第 200 epoch 的等参数实验中，把 $P_g$ 换成线性层并给主干多加一块，FID 从 5.29 变为 6.79。这个实验同时改动跨位置注意力、MLP 和时间调制，支持把一个带时间条件的 DiT 块放在投影路径上，单独的时间调制收益没有被量化。 [论文 §4.3](https://arxiv.org/pdf/2609.24919v2#page=8)

<p class="note-caption">表 9 · 固定更大的 DINOv3-L/16，对照投影器加宽和加深，另列 DINOv3-S/16 参考。论文 v2，第 8 页。</p>

[![论文表 9。DINOv3-L 的单块、双倍宽、四块投影到 320 epoch 分别为 FID 1.73、1.64、1.69，DINOv3-S 单块参考为 1.59。](/pixeldit2/tab9-projection-capacity.png)](/pixeldit2/tab9-projection-capacity.png)

[论文表 9](https://arxiv.org/pdf/2609.24919v2#page=8)

DINOv3-L 加宽 $P_g$ 后，FID 在第 200 epoch 从 1.82 到 1.78，第 320 epoch 从 1.73 到 1.64。改成四块时，200 epoch 仍为 1.82，320 epoch 为 1.69。DINOv3-S 的单块参考在 320 epoch 仍更低（1.59）。投影容量可以解释部分差距，实验没有完全消除 S 到 L 的负向变化。 [论文 §4.3](https://arxiv.org/pdf/2609.24919v2#page=7)

![论文图 4。左图比较冻结编码器及投影后特征对干净端点的余弦相似度，右图比较不同去噪块的线性探测准确率。](/pixeldit2/fig4-internal-analysis.png)

<p class="note-caption">图 4 · 左图的横轴从干净到纯噪声，右图从浅层到深层。论文 v2，第 8 页。</p>

[查看原图](/pixeldit2/fig4-internal-analysis.png) · [论文图 4](https://arxiv.org/pdf/2609.24919v2#page=8)

图 4(a) 对每张图取带噪与干净端点特征的平均余弦相似度。DINOv3-S、DINOv2-B 和 MAE-B 的原始特征都随噪声增大而漂移，$t<0.7$ 后下降加快。经过 $P_g$ 后，相似度以同一个投影器在干净端点的输出为参照，全程高于 0.77。这个指标反映新条件的稳定性，未测量从噪声还原干净 DINO 特征的准确度。

图 4(b) 用第 200 epoch 的 B/16 在干净图上的中间层做线性探测，比较 grounding + REPA 与同架构 REPA-only，并给两边都传空类别，免得探针直接读到类别答案。都有第 4 块的 in-context 注入峰值。有 grounding 的模型每一层都更高，首块高 38.5 个百分点，深层高约 8–10 点。论文把中后层绝对值下降解释为使用空类别做探测带来的分布偏移，图中可直接比较的是同一层上两个模型的准确率差距。 [论文 §4.4](https://arxiv.org/pdf/2609.24919v2#page=8)

### 4.5 CFG 强度、引导区间和求解器

<p class="note-caption">表 13 · 两个一维扫参，分别固定区间和固定强度。标准 dropout 的 H/16，第 600 epoch，ImageNet-256，Heun-50。论文 v2，第 13 页。</p>

[![论文表 13。两组一维 CFG 扫描的最低 FID 都落在强度 2.4，区间 0.125 到 0.9，FID 1.4622。](/pixeldit2/tab13-cfg.png)](/pixeldit2/tab13-cfg.png)

[论文表 13](https://arxiv.org/pdf/2609.24919v2#page=13)

最优已测 FID 是 $w=2.4$、$[0.125,0.9]$ 下的 1.4622，IS 301.6。固定区间把 $w$ 增到 2.7，FID 升至 1.5019，IS 升至 312.8。固定 $w=2.4$ 把区间上限延至 0.975，FID 升至 1.6202，IS 为 303.2。最优设定所以取决于评估指标和已扫范围。 [论文附录 B.3](https://arxiv.org/pdf/2609.24919v2#page=13)

![论文图 5。并排比较 Heun 和 Euler 的 FID 及 IS 随 NFE 的变化，圈出名义 NFE 100 下的 Heun-50 和 Euler-100。](/pixeldit2/fig5-sampler-nfe.png)

<p class="note-caption">图 5 · 第 320 epoch 延迟 dropout 模型，固定 CFG 2.4 及区间 [0.1, 0.9]，横轴为对数刻度的名义 NFE。论文 v2，第 14 页。</p>

[查看原图](/pixeldit2/fig5-sampler-nfe.png) · [论文图 5](https://arxiv.org/pdf/2609.24919v2#page=14)

算力对照只变求解器和步数。NFE 100 时 Heun-50 的 FID 1.50、Euler-100 为 1.54，IS 则是 Heun 292.2、Euler 300.8。NFE 50 时方向反转，Heun-25 为 1.76，Euler-50 为 1.72。这组结果支持主表选用 Heun-50 来优化所测 NFE 100 档的 FID。附录 B.4 报告 IS 292.2，表 14 的第 320 epoch 延迟版报告 292.4。原文未说明这两个数的差异来源。 [论文附录 B.4、表 14](https://arxiv.org/pdf/2609.24919v2#page=13)

### 4.6 512px 的编码器规模与 patch 网格

<p class="note-caption">表 15 · 512px H/16 固定 REPA 教师为 DINOv2-B/14，只换接地侧 DINOv3 的规模。论文 v2，第 16 页。</p>

[![论文表 15。DINOv3-L 早期 FID 更低，到 600 epoch 时 DINOv3-B 以 1.52 低于 L 的 1.54。](/pixeldit2/tab15-encoder-scale512.png)](/pixeldit2/tab15-encoder-scale512.png)

[论文表 15](https://arxiv.org/pdf/2609.24919v2#page=16)

较大的 DINOv3-L 在第 200 / 320 / 400 epoch 为 1.71 / 1.54 / 1.50，DINOv3-B 为 1.78 / 1.59 / 1.54。第 600 epoch 则是 B 的 1.52 低于 L 的 1.54。这说明早期收益和后期排序要分开读。 [论文附录 C](https://arxiv.org/pdf/2609.24919v2#page=16)

<p class="note-caption">表 16 · 将去噪 patch 改为 32，比较同编码器换主干规模及同主干换编码器。论文 v2，第 16 页。</p>

[![论文表 16。512px 的 H/32 和 G/32 在第 200 到 400 epoch 的结果，DINOv3-B 的 G/32 第 400 epoch FID 为 1.625。](/pixeldit2/tab16-patch32.png)](/pixeldit2/tab16-patch32.png)

[论文表 16](https://arxiv.org/pdf/2609.24919v2#page=16)

Patch 从 16 改到 32 后，网格从 $32\times32$ 变为 $16\times16$。固定 DINOv3-B，将 H/32（1.08B）放大成 G/32（2.16B），第 200 epoch 从 2.093 降到 1.790，第 400 epoch 从 1.829 降到 1.625，仍高于 H/16 的 1.543。固定 H/32，把接地编码器由 DINOv2-B 换为 DINOv3-B，在三个 epoch 上都有小幅收益。与作者复现的 JiT-H/32 对比，PixelDiT2-H/32 在 200 epoch 的 FID 2.093，低于 JiT 在 320 epoch 的 2.321，匹配的是主干规模和 patch 大小，预算比较单位为 epoch。公开模型工厂定义了 H/32 和 G/32。公开 `GROUNDING_ENCODERS` 支持 DINOv3-S/B/L，表 6 的 DINOv2、MAE grounding 和表 7 的适配变体没有对应的公开配置。 [论文附录 C](https://arxiv.org/pdf/2609.24919v2#page=16) · [官方模型工厂](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/pixeldit2_c2i.py#L194-L218) · [官方 grounding 编码器列表](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/grounding.py#L15-L43)

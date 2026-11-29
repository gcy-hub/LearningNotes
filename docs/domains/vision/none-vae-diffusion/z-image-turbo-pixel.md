---
type: paper
tags: ['Diffusion', 'DiT', 'Flow Matching', 'VAE', 'T2I', 'Distillation']
status: reading
summary: 'This observation motivates a latent-to-pixel strategy that acquires generative priors efficiently in latent space and transitions to pixel space during post-training.'
models: ['Z-Image-Turbo (Pixel)', 'FLUX2-klein']
---

# An Empirical Study of Training Pixel-Space Text-to-Image Diffusion Models

> **参考来源** · Dengyang Jiang、Ruoyi Du、Zhennan Chen、Dongyang Liu、Zanyi Wang、Mingzhe Zheng、Xiangpeng Yang、Huanqia Cai、Aiming Hao、Yuming Jiang、Peng Gao、Harry Yang、Steven Hoi。阿里巴巴 Token Hub、香港科技大学、南京大学、加州大学圣迭戈分校。[arXiv:2608.16887v1](https://arxiv.org/abs/2608.16887v1)（2026-08-17） · [论文 PDF](https://arxiv.org/pdf/2608.16887v1) · [LaTeX 源码](https://arxiv.org/src/2608.16887v1)
>
> **精读进度**
>
> - 🔄 §1 引言 · 任务、动机和贡献
> - 🔄 §2 方法 · 从 latent 预训练到 RGB 生成
> - 🔄 §3 对比实验 · 预训练与系统结果
> - 🔄 §4 消融实验 · 配方中各项设计的作用
> - 🔄 §5 结论与复现边界

::: tip 发表信息
- **预印本首发**　2026 年 8 月 17 日（[arXiv v1](https://arxiv.org/abs/2608.16887v1)）
- **发表状态**　暂未查到正式发表记录。

**BibTeX**

```bibtex
@misc{jiang2026empirical,
    author = {Jiang, Dengyang and Du, Ruoyi and Chen, Zhennan and Liu, Dongyang and Wang, Zanyi and Zheng, Mingzhe and Yang, Xiangpeng and Cai, Huanqia and Hao, Aiming and Jiang, Yuming and Gao, Peng and Yang, Harry and Hoi, Steven},
    title  = {An Empirical Study of Training Pixel-Space Text-to-Image Diffusion Models},
    year   = {2026},
    note   = {arXiv:2608.16887v1},
    url    = {https://arxiv.org/abs/2608.16887v1}
}
```
:::

## 1. 引言 · 任务、动机和贡献

这是一个大规模**文生图**训练配方的实证研究。输入是文本提示，输出是 RGB 图像。论文把 Z-Image 系列的四次网络评估像素模型称为 **Z-Image-Turbo (Pixel)**，并用 FLUX2-klein 验证同一配方能否迁移到第二个模型家族。 [论文 §1、§6](https://arxiv.org/pdf/2608.16887v1#page=2)

![Z-Image-Turbo (Pixel) 生成的照片、插画、风景和含文字的海报样例。](/z-image-turbo-pixel/fig1-teaser.png)

<p class="note-caption">图 1 · 四次网络评估的 Z-Image-Turbo (Pixel) 样例。图注报告 H800 上约 0.2 秒每张。<a href="https://arxiv.org/pdf/2608.16887v1#page=1">论文原图，第 1 页</a></p>

latent diffusion 先用变分自编码器（VAE）压缩图像，在紧凑的表示里学构图和图文对应，最后再解码成 RGB。压缩会丢掉部分细节，VAE 解码又有固定耗时，采样步数降到很少时尤其明显。像素扩散能直接用 RGB 监督并直接输出 RGB，还可以增大 patch 来减少 token。已有像素扩散工作多集中于类别条件或较小规模的文生图。这篇论文问的是，规模上去以后，直接在像素上学是否划算，以及最终怎样兼顾画质和速度。 [论文 §1–2](https://arxiv.org/pdf/2608.16887v1#page=2)

作者先在共享主干、数据和计算预算下比较两种预训练，发现 latent 模型更早学会图像结构和图文对齐。随后把两种表示用在不同阶段。<mark class="hl-key">先在 latent 空间学生成先验，再把这套权重迁到 RGB 上做后训练。</mark> 文章系统比较初始化、数据、预测目标、解码头和噪声尺度，再逐级增大 patch 并做少步蒸馏。同 NFE（网络函数评估次数）对比下，两个家族的终版在四项指标上各有得失，端到端延迟对应 $3.18\times$–$4.75\times$ 加速。 [论文 §3–7](https://arxiv.org/pdf/2608.16887v1#page=3)

## 2. 方法 · 从 latent 预训练到 RGB 生成

![两个提示下的预训练输出。上排在 RGB 空间去噪，下排在 VAE latent 空间去噪，分别展示 2K、10K、50K、150K 训练步的生成结果。](/z-image-turbo-pixel/fig3-pretraining-samples.png)

<p class="note-caption">图 3 · 上下两排都展示最终 RGB 样本。上排由像素模型直接生成，下排经过 VAE 解码。先沿同一提示横看两条路线何时形成可辨认的物体。<a href="https://arxiv.org/pdf/2608.16887v1#page=3">论文原图，第 3 页</a></p>

原文没有独立的 Pipeline 图。图 3 对照同一类文本条件下两种生成空间的输出，训练与推理的中间形态由正文和附录给出。 [论文 §3–5、附录 A](https://arxiv.org/pdf/2608.16887v1#page=3)

1. **latent 预训练。** 一条训练样本包含一张图和对应文本。图像经 FLUX-AE 编码成空间边长缩小到八分之一的 latent，带噪 latent 再以边长 2 的 patch 输入 Z-Image Transformer，文本侧用预训练 Qwen-3-4B。按 $1024\times1024$ 对齐两条路线时，视觉序列是 $64\times64$ 个 token。latent 路线采样结束后经 VAE 解码，得到图 3 下排那样的 RGB 图。 [附录 A.1](https://arxiv.org/pdf/2608.16887v1#page=13)
2. **迁到 `ps16`。** 复制 latent Transformer 和条件模块的权重，换上像素输入模块和 RGB 输出头。训练用源模型生成图和真实图混合得到的 RGB。将 RGB 加噪、按 $16\times16$ 切块并投影，保持原来的 $64\times64$ token 网格。Transformer 根据带噪图、文本和时间步输出图像特征，DiP 头将特征映射到全分辨率 RGB 预测。默认预测干净图，再转成速度计算训练损失。 [论文 §4、附录 A.2](https://arxiv.org/pdf/2608.16887v1#page=13)
3. **迁到 `ps32`，再蒸馏。** 从收敛的 `ps16` 像素模型扩展输入投影，把 $1024\times1024$ 的视觉网格降到 $32\times32$。全步模型用这个像素网格生成，少步模型从该权重起步蒸馏。像素推理从按训练尺度缩放的 RGB 高斯噪声出发，每次把干净图预测转成速度交给 ODE 求解器，轨迹终点已经是 RGB。Turbo 版用 4 NFE，推理无需 VAE 解码或 CFG。 [论文 §5、附录 A.2](https://arxiv.org/pdf/2608.16887v1#page=15)

### 2.1 继承主干与构造监督数据

迁移时保留 Transformer 和条件模块的起始权重。初始化消融给两组像素输入、输出模块相同的初始化，差异在共享主干和条件模块是否载入 latent checkpoint。附录给出的像素后训练设定为全模型优化、原生 1K 分辨率、全局 batch 128、学习率 `5e-5`。这些数值对应论文的后训练实验。 [附录 A.2](https://arxiv.org/pdf/2608.16887v1#page=13)

自生成数据由**同一个提供初始化的 Z-Image latent checkpoint** 用默认采样设置离线生成，解码后的 RGB 和原 prompt 配成训练对。真实图来自 Z-Image 最新的监督微调（SFT）数据。默认按自生成图与真实图 $1{:}1$ 采样。数据消融还用 FLUX2-klein-9B 在同一批 prompt 上生成外部样本。源模型的生成分布可帮助像素模型较快继承已有能力，真实 RGB 则给被源 VAE 忽略或变形的细节提供直接监督。 [论文 §4.2、附录 A.2](https://arxiv.org/pdf/2608.16887v1#page=13)

### 2.2 像素加噪与预测目标 · 公式 (1)–(3)

每次训练先将干净 RGB 图 $\mathbf{x}_0$ 归一化到 $[-1,1]$。时间步 $t$ 从 logit-normal 分布采样。$\boldsymbol{\epsilon}$ 是和图像同形的标准高斯噪声，均值 $\mathbf{0}$、协方差 $\mathbf{I}$ 表示各分量独立且方差为 1。作者给噪声乘上一个幅度系数 $\gamma$，再按 $t$ 混入干净图得到 $\mathbf{x}_t$。这条路径以缩放后的噪声为 $t=0$ 端，以干净图为 $t=1$ 端。 [论文 §4.5](https://arxiv.org/pdf/2608.16887v1#page=6)

$$
\mathbf{x}_t = t\mathbf{x}_0 + (1-t)\gamma\boldsymbol{\epsilon},
\qquad \boldsymbol{\epsilon}\sim\mathcal{N}(\mathbf{0},\mathbf{I}).
\tag{1}
$$

$\gamma$ 怎么选？论文用平均池化给出量级参考。$r$ 是 RGB 与 VAE latent 的单边分辨率比，这里 $r=8$，与切块后的有效压缩倍率 16 是两个量。把 $r\times r$ 个独立像素噪声取平均，方差会缩小 $r^2$ 倍，而放大噪声幅度 $\gamma$ 会把方差放大 $\gamma^2$ 倍。$\operatorname{SNR}^{\downarrow r}_{\mathrm{pixel}}(t)$ 是像素输入降采样后的信噪比，$\operatorname{SNR}_{\mathrm{latent}}(t)$ 是同一时间步的 latent 信噪比。若只考虑空间分辨率差，用两种作用的比值得到下式及 $\gamma=r=8$ 的参考值。VAE 对信号的变换和真实 RGB 的统计特性超出了这个近似。 [论文 §4.5](https://arxiv.org/pdf/2608.16887v1#page=6)

$$
\operatorname{SNR}_{\mathrm{pixel}}^{\downarrow r}(t)
\approx \frac{r^2}{\gamma^2}\operatorname{SNR}_{\mathrm{latent}}(t).
\tag{2}
$$

附录以原编号 (3) 重列同一插值，用于定义四组噪声消融。比较时固定时间步分布、预测目标、损失加权、初始化和优化日程，仅改 $\gamma$。推理初始噪声也用该训练值缩放。后续实验采用表 2 选出的 $\gamma=2$。 [附录 A.2](https://arxiv.org/pdf/2608.16887v1#page=14)

$$
\mathbf{x}_t = t\mathbf{x}_0 + (1-t)\gamma\boldsymbol{\epsilon},
\qquad \boldsymbol{\epsilon}\sim\mathcal{N}(\mathbf{0},\mathbf{I}).
\tag{3}
$$

**预测目标和损失所在的空间要分开看。** $v$-prediction 直接输出插值路径的速度。$x$-prediction 先输出干净 RGB 估计，再用当前带噪图和时间步将估计换成沿同一路径的速度。两者都在**速度空间**计算损失，训练权重相同，推理也使用同一求解器与采样日程。这样图 8 比较的是网络输出的参数化。原文附录用文字说明速度转换，没有给出单独的转换式或损失式。 [论文 §4.3、附录 A.2](https://arxiv.org/pdf/2608.16887v1#page=13)

### 2.3 像素解码头

DiP 头是每次去噪前向中的轻量卷积 U-Net。共享 Transformer 按 token 计算图文及全局结构，局部头把这些特征送回全分辨率，卷积允许相邻位置在合成 RGB 前交换信息。这个 head 随像素模型一起使用，作用发生在每次网络评估中。原 latent 模型的 FLUX-AE decoder 在整段采样完成后才解码。论文固定主干和训练配方，在 JiT 的 patch 线性投影、DiP、PixelDiT 的四层 Transformer 像素头 PiT 和频率解耦的 Deco 头之间比较，并列出 FLUX-AE 作为成本参照。 [论文 §4.4、附录 A.2](https://arxiv.org/pdf/2608.16887v1#page=5)

### 2.4 渐进增大 patch · 公式 (4)

`ps16` 先处理生成空间的切换，`ps32-adapt16` 再把 patch 单边从 16 扩到 32。边长从 $p$ 加倍到 $2p$ 时，新 patch 含四块不重叠的 $p\times p$ 子块。$\mathbf{W}$ 是原输入投影 MLP 第一层的权重，$\mathbf{W}'$ 是扩宽后的权重。沿输入维把旧权重拼四份，每份乘 $1/2$，bias 原样复制。输入连接数变成四倍，系数用来近似保持初始激活方差。Transformer 和 decoder 的架构与继承权重保持原样。`ps64-adapt32` 也用相同做法。 [论文 §5.1、附录 A.2](https://arxiv.org/pdf/2608.16887v1#page=14)

$$
\mathbf{W}'=\frac{1}{2}\left[\mathbf{W},\mathbf{W},\mathbf{W},\mathbf{W}\right].
\tag{4}
$$

新投影从第一次更新起使用目标学习率，迁来的 Transformer 和 decoder 参数做 5,000 步线性 warm-up。对 1K 图，`ps16`、`ps32`、`ps64` 分别对应 4,096、1,024、256 个视觉 token。一轮加倍会把视觉 token 数减到四分之一，最终配方采用 `ps32-adapt16`。 [论文 §5.1、附录 A.2](https://arxiv.org/pdf/2608.16887v1#page=15)

### 2.5 少步蒸馏

以收敛的 `ps32-adapt16` 像素模型初始化少步生成器。第一阶段用 Decoupled-DMD，把无分类器引导（CFG）的增益信号与分布匹配拆开处理。第二阶段用 DMDR 结合 Z-Reward，把奖励优化和分布匹配结合起来。少步生成器最终用 ODE 采样，做 4 次网络评估且无需 CFG。附录将损失系数、fake-sample 更新频率和时间步采样分布指向 DMD2 与 Decoupled-DMD，本文没有另列像素版本的损失式或具体数值。 [论文 §5.2、附录 A.2](https://arxiv.org/pdf/2608.16887v1#page=15) · [Z-Image 团队对两种蒸馏方法的说明](https://github.com/Tongyi-MAI/Z-Image/blob/26f23eda626ffadda020b04ff79488e1d72004cd/README.md#L228-L254)

### 2.6 公开实现可核对到哪里

截至核查，未找到本文像素终版的官方代码或 checkpoint。可以固定到两个公开仓库，分别核对 latent 起点与论文引用的 DiP 头。公式 (1)–(4)、`ps32` warm-up 和四次评估的蒸馏配方以本文正文和附录为准。 [论文与版本记录](https://arxiv.org/abs/2608.16887v1)

- **官方 Z-Image latent 版，`26f23ed`。** `pipeline.py` 按 latent 网格和通道数初始化噪声，以 Transformer 输出推进 scheduler。采样结束再按 VAE 的 scale、shift 还原 latent 并调用 `vae.decode`。官方仓库 README 的常规 Z-Image-Turbo 配置写 8 NFE，本文表 3 的 latent Turbo 和像素 Turbo 均以 4 NFE 测试。 [噪声和网格](https://github.com/Tongyi-MAI/Z-Image/blob/26f23eda626ffadda020b04ff79488e1d72004cd/src/zimage/pipeline.py#L185-L209) · [去噪更新与 VAE 解码](https://github.com/Tongyi-MAI/Z-Image/blob/26f23eda626ffadda020b04ff79488e1d72004cd/src/zimage/pipeline.py#L245-L283) · [README NFE](https://github.com/Tongyi-MAI/Z-Image/blob/26f23eda626ffadda020b04ff79488e1d72004cd/README.md#L27-L33)
- **官方 L2P 对照实现，`fea0d8f`。** 输入投影将展平的像素 patch 映成 token。`MicroDiffusionModel` 对带噪 RGB 做卷积、下采样和跳连，将 Transformer 图像 token 还原成网格，在 U-Net 瓶颈对齐后拼接，再逐级上采样回像素。L2P pipeline 的噪声形状是 `(1, 3, height, width)`，循环结束直接把采样张量转换成图像。这里能核对论文附录所引用的 DiP 头如何接入，并观察独立的 L2P 基线如何推理。 [输入投影](https://github.com/TencentYoutuResearch/T2I-L2P/blob/fea0d8f9852dfded83e39d0035f51733f5e58f6e/diffsynth/models/z_image_dit_L2P.py#L465-L476) · [卷积头定义](https://github.com/TencentYoutuResearch/T2I-L2P/blob/fea0d8f9852dfded83e39d0035f51733f5e58f6e/diffsynth/models/z_image_dit_L2P.py#L281-L353) · [瓶颈融合](https://github.com/TencentYoutuResearch/T2I-L2P/blob/fea0d8f9852dfded83e39d0035f51733f5e58f6e/diffsynth/models/z_image_dit_L2P.py#L373-L388) · [输出头接线](https://github.com/TencentYoutuResearch/T2I-L2P/blob/fea0d8f9852dfded83e39d0035f51733f5e58f6e/diffsynth/models/z_image_dit_L2P.py#L783-L811) · [RGB 噪声](https://github.com/TencentYoutuResearch/T2I-L2P/blob/fea0d8f9852dfded83e39d0035f51733f5e58f6e/diffsynth/pipelines/z_image_L2P.py#L266-L282) · [图像输出](https://github.com/TencentYoutuResearch/T2I-L2P/blob/fea0d8f9852dfded83e39d0035f51733f5e58f6e/diffsynth/pipelines/z_image_L2P.py#L110-L132)

## 3. 对比实验 · 预训练与系统结果

### 3.1 大规模从零预训练

两组共享 Z-Image Transformer、预训练 Qwen-3-4B 文本条件栈、超过 200 亿图文对、训练配置与计算资源。训练分辨率按原 Z-Image 配方从 $256^2$ 逐步升到 $512^2$。latent 组用 FLUX-AE 的 8 倍空间下采样加 latent patch 2，像素组用 `ps16`，所以在同一分辨率下视觉 token 数匹配。这样可主要比较生成空间的差异。附录未分别列出预训练的 batch、学习率、优化器数值。 [论文 §3、附录 A.1](https://arxiv.org/pdf/2608.16887v1#page=13)

![从 2K 到 150K 步的 GenEval 和 DPG 曲线，蓝色 latent 组全程高于红色像素组。](/z-image-turbo-pixel/fig2-pretraining-curves.png)

<p class="note-caption">图 2 · 对齐同一训练步比较蓝线和红线。早期差距最大，最晚的观测点两条线仍未追平。<a href="https://arxiv.org/pdf/2608.16887v1#page=3">论文原图，第 3 页</a></p>

图 2 在 2K 步时，latent 组约为 GenEval 0.33、DPG 73，像素组约为 0.00、22。到 150K 步，latent 组约 0.73、87，像素组约 0.54、84（均为图读近似值）。图 3 的消防栓、球拍和长椅也能看出结构成形更早。作者推测，VAE 的紧凑表示已经去掉部分局部冗余和高频变化，使主干更容易学到构图和物体身份。这组对照支持同等训练预算下的收敛差异，机制解释仍是作者的假设。 [论文 §3、图 2–3](https://arxiv.org/pdf/2608.16887v1#page=3)

### 3.2 评测任务、指标与基线

系统实验用各 benchmark 的原始 prompt 文生图，不用 Prompt Enhancement（PE）。各质量指标越高越好。时延以秒每张计，越低越好。消融和预训练曲线只用 GenEval 与 DPG，终版还测 OneIG 和 LongText。 [论文 §3–6、表 3](https://arxiv.org/pdf/2608.16887v1#page=8)

- **GenEval** 检查物体是否出现、数量、颜色、相对位置及颜色归属等可组合条件。 [GenEval](https://arxiv.org/abs/2310.11513)
- **DPG**（Dense Prompt Graph）将较长、较复杂的提示拆成实体、属性、关系等要求，以视觉问答检查是否满足。 [ELLA / DPG-Bench](https://arxiv.org/abs/2403.05135)
- **OneIG** 对应 OneIG-Bench，覆盖主体与元素对齐、文字、推理、风格和多样性。本文表 3 仅列一个分数，未展开分项或汇总口径。 [OneIG-Bench](https://arxiv.org/abs/2506.07977)
- **LongText** 测量较长文字在图中是否写对。基准提供中英文提示，公开评测用视觉模型读出图中文字并和目标文本比较。 [X-Omni / LongText-Bench](https://github.com/X-Omni-Team/X-Omni#my-benchmark-section)

100 NFE 的 Z-Image 组比较原 latent Z-Image、已公开的像素迁移基线 L2P 和本文像素模型。FLUX2-klein 组比较 latent 9B-Base、像素迁移基线 AsymFlow 和本文像素模型。L2P 和 AsymFlow 使用各自官方 checkpoint 与推理设置。4 NFE 组分别对照官方 latent Z-Image-Turbo 和 FLUX2-klein。附录说明，本文将后训练混合数据扩大并延长训练，FLUX2-klein 从 9B-Base 初始化，合成图与真实图仍按 $1{:}1$ 混合，仅作所需的架构调整。表 3 与图 13 的时延均按单卡生成一张 $1024\times1024$ 图报告，原文的 GPU 标注分别见下。 [论文 §6、附录 A.3](https://arxiv.org/pdf/2608.16887v1#page=15)

### 3.3 端到端结果

![系统比较原表，按 Z-Image、FLUX2-klein 家族与 100、4 NFE 分组报告单图时延及 GenEval、DPG、OneIG、LongText。](/z-image-turbo-pixel/table3-system-comparison.png)

<p class="note-caption">表 3 · 括号内倍数相对同组 latent 基线。单张 1024×1024，单张 H800 GPU，无系统级优化，使用原 benchmark prompt。<a href="https://arxiv.org/pdf/2608.16887v1#page=8">论文原表，第 8 页</a></p>

- **Z-Image · 100 NFE。** 时延 20.12 → 4.56 秒（$4.41\times$）。像素版 GenEval 0.7644、DPG 87.60，高于 latent 的 0.7510、86.91。OneIG 0.564、LongText 0.9252 略低于 latent 的 0.566、0.9332。相对 18.26 秒的 L2P，本文像素版更快，四个指标都更高。
- **Z-Image · 4 NFE。** 时延 0.95 → 0.20 秒（$4.75\times$）。像素 Turbo 的 GenEval 0.7698、DPG 86.85、LongText 0.8732 高于 latent Turbo 的 0.7625、85.31、0.8639。OneIG 从 0.520 到 0.512。
- **FLUX2-klein · 100 NFE。** 时延 20.25 → 6.38 秒（$3.18\times$）。四项指标都高于 latent Base。与 21.42 秒的 AsymFlow 比，本文的 DPG 86.88、OneIG 0.554、LongText 0.6632 更高，GenEval 0.8096 低于 AsymFlow 的 0.8181。
- **FLUX2-klein · 4 NFE。** 时延 0.92 → 0.28 秒（$3.29\times$）。GenEval 0.8142 → 0.8185，DPG 84.36 → 86.00，LongText 0.4763 → 0.6105，OneIG 0.537 → 0.530。

这些数据是终版训练配方的整体比较。L2P 与 AsymFlow 使用各自的训练产物，因此表 3 不能将分差或时延差归给某一个模块。各项设计的证据来自下一节。 [论文表 3、附录 A.3](https://arxiv.org/pdf/2608.16887v1#page=8)

## 4. 消融实验 · 配方中各项设计的作用

默认组合为 latent 初始化、自生成与真实图混合、$x$-prediction、DiP 头、$\gamma=2$ 和 `ps16`。表 4、5 的粗体条目指出各实验实际改变的条件。除指定变量外，附录声明共享主干、文本条件、预处理、优化及评测设置。下文用“约”标记从曲线读取的数值。 [附录 A、表 4–5](https://arxiv.org/pdf/2608.16887v1#page=14)

![附录消融配置表一，分别列出初始化、数据来源、预测目标三个实验各自改变与固定的条件。](/z-image-turbo-pixel/table4-ablation-config-i.png)

<p class="note-caption">表 4 · 初始化、训练数据、预测目标的控制配置。<a href="https://arxiv.org/pdf/2608.16887v1#page=14">论文原表，第 14 页</a></p>

![附录消融配置表二，分别列出解码头、噪声尺度、patch 扩展三个实验各自改变与固定的条件。](/z-image-turbo-pixel/table5-ablation-config-ii.png)

<p class="note-caption">表 5 · 解码头、噪声尺度、patch 尺寸与渐进适配的控制配置。<a href="https://arxiv.org/pdf/2608.16887v1#page=14">论文原表，第 14 页</a></p>

### 4.1 latent 初始化是否能加快像素训练

两组都训练同一套像素模型，像素端模块初始化相同，只有共享权重的来源不同。50K 步时，有 latent 权重的组约为 GenEval 0.75、DPG 87.5，从头训约 0.12、28。图 5 的人物与广州塔也更早成形。这个对照验证了初始化携带的先验在这一后训练预算下可迁移，未比较从零训练达到同质量所需的最终总预算。 [论文 §4.1、附录 A.2](https://arxiv.org/pdf/2608.16887v1#page=4)

![两组像素模型的 GenEval 和 DPG 曲线，加载 latent 权重一组在 10K 到 50K 步明显领先。](/z-image-turbo-pixel/fig4-initialization-curves.png)

<p class="note-caption">图 4 · 共享权重来自 latent checkpoint 时，两项指标在首个观测点已大幅领先。<a href="https://arxiv.org/pdf/2608.16887v1#page=4">论文原图，第 4 页</a></p>

![人物和广州塔的训练样本对照。上排使用 latent 权重，下排从零初始化，分别展示 5K、10K、20K、50K 步。](/z-image-turbo-pixel/fig5-initialization-samples.png)

<p class="note-caption">图 5 · 看两排从 5K 步开始的物体轮廓和布局差异。<a href="https://arxiv.org/pdf/2608.16887v1#page=4">论文原图，第 4 页</a></p>

### 4.2 哪些 RGB 数据适合做迁移监督

四组都用 latent 权重初始化，分别训练于真实图、源模型自生成图、FLUX2-klein-9B 生成图，以及自生成与真实图的 $1{:}1$ 混合。图 6 中真实图单独训练最慢，外部合成图在所测步数持续落后于源模型合成图。到 50K，源模型组 GenEval 约 0.760，略高于混合组的约 0.754。混合组 DPG 约 87.5，高于源模型组约 86.9。图 7 的海报和水墨字样展示了混合监督对部分字形瑕疵的改善。作者据此用混合数据折中。源分布更接近初始化模型是作者给出的解释，实验只对照了一个外部生成器和一个混合比例。 [论文 §4.2、附录 A.2](https://arxiv.org/pdf/2608.16887v1#page=4)

![四种训练数据的 GenEval 和 DPG 曲线。源模型合成图的 GenEval 最高，混合数据最后的 DPG 最高，真实图单独训练的两项得分最低。](/z-image-turbo-pixel/fig6-data-curves.png)

<p class="note-caption">图 6 · 读取 50K 步时的绿色、紫色端点。源模型自生成图和混合数据各领先一项指标。<a href="https://arxiv.org/pdf/2608.16887v1#page=4">论文原图，第 4 页</a></p>

![相同提示下的 latent、纯源模型合成数据训练和混合训练输出，含交通灯、蓝羊与猪、英文海报和中文水墨字样。](/z-image-turbo-pixel/fig7-data-samples.png)

<p class="note-caption">图 7 · 看下排英文海报的字母拼写和中文水墨图的笔画，比较纯自生成监督与混合监督。<a href="https://arxiv.org/pdf/2608.16887v1#page=4">论文原图，第 4 页</a></p>

### 4.3 是否沿用 latent 模型的速度预测

固定 flow 路径、时间步采样、噪声幅度、主干、解码头及速度空间损失，只比较直接估速度的 $v$-prediction 和先估干净图的 $x$-prediction。两组都能收敛。50K 步时，$x$ 组约为 GenEval 0.754、DPG 87.5，$v$ 组约为 0.729、85.5。这个实验支持在已从 latent 初始化的设置中选 $x$-prediction。 [论文 §4.3、附录 A.2](https://arxiv.org/pdf/2608.16887v1#page=5)

![x-prediction 和 v-prediction 的 GenEval、DPG 曲线，两者随步数上升，x-prediction 在各观测点更高。](/z-image-turbo-pixel/fig8-prediction-curves.png)

<p class="note-caption">图 8 · 紫线是干净图预测，两条路线共用速度空间损失。<a href="https://arxiv.org/pdf/2608.16887v1#page=5">论文原图，第 5 页</a></p>

### 4.4 哪种解码头兼顾质量和成本

共享主干从同一 latent checkpoint 启动，候选像素头各自从零初始化。成本是单 H800、batch 1、$1024^2$ 下的**解码头单次**耗时与 GFLOPs。表中 FLUX-AE 是参照，仅报告成本。各数值不能直接当成整个模型的每图延迟。 [论文 §4.4、附录 A.2](https://arxiv.org/pdf/2608.16887v1#page=6)

![解码头原表，对照 JiT、DiP、PiT、Deco 和 FLUX-AE 的 GenEval、DPG、参数量、耗时与 GFLOPs，VAE 仅列开销。](/z-image-turbo-pixel/table1-decoder.png)

<p class="note-caption">表 1 · 质量列是对应模型的生成评测，成本列只计算解码头。<a href="https://arxiv.org/pdf/2608.16887v1#page=6">论文原表，第 6 页</a></p>

PiT 取得最高 GenEval 0.7697，但有约 2.25B 参数、19,731.88 GFLOPs 和 74.96 ms 耗时。JiT 成本最低（2.95M、24.16 GFLOPs、0.07 ms），图 9 在块边界可见网格伪影。Deco 的 5.01 ms 略低于 DiP 的 6.02 ms，但其参数量和 GFLOPs 更高，两个生成分数也更低。DiP 的 DPG 最高（87.54），GenEval 0.7545 居第二，且以 10.09M 参数和 834.03 GFLOPs 获得更平滑的边界。这个取舍支持把 DiP 用作本配方的默认头。 [论文表 1、图 9](https://arxiv.org/pdf/2608.16887v1#page=6)

![积木水景的多级放大。上排 JiT 输出在 patch 边界可见条状不连续，下排 DiP 输出过渡较平滑。](/z-image-turbo-pixel/fig9-decoder-samples.png)

<p class="note-caption">图 9 · 比较右侧放大框中红色物体旁的纵向边界。<a href="https://arxiv.org/pdf/2608.16887v1#page=5">论文原图，第 5 页</a></p>

### 4.5 分辨率推导能否直接选出噪声尺度

只改变噪声幅度 $\gamma$。在 1、2、4、8 四个测试值中，$\gamma=2$ 的 GenEval 0.7545 和 DPG 87.54 都最高。仅从分辨率和平均池化得到的参考值 $\gamma=8$ 是 0.7316、85.64。图 10 中其他设置出现较明显的色偏。实际的 VAE 到 RGB 分布差异需要以实验校准，表内只覆盖了这四个候选值。 [论文 §4.5、附录 A.2](https://arxiv.org/pdf/2608.16887v1#page=6)

![噪声尺度原表，列出 γ 为 1、2、4、8 的 GenEval 和 DPG，γ 为 2 时两项最高。](/z-image-turbo-pixel/table2-noise-scale.png)

<p class="note-caption">表 2 · 横向比较四个训练和采样所用的噪声尺度。<a href="https://arxiv.org/pdf/2608.16887v1#page=6">论文原表，第 6 页</a></p>

![人物照片和水墨插画在四种噪声幅度下的色彩对照。](/z-image-turbo-pixel/fig10-noise-scale-samples.png)

<p class="note-caption">图 10 · 看肤色与下排水墨画背景。作者认为 γ=2 的两类样本色彩更均衡。<a href="https://arxiv.org/pdf/2608.16887v1#page=6">论文原图，第 6 页</a></p>

### 4.6 先转到像素空间，再增大 patch 有何差别

`ps32` 直接从 latent 迁移，同时更改生成空间与网格。`ps32-adapt16` 先从已收敛的 `ps16` 起步。图 11 的 GenEval 轴按百分尺度绘制，50K 步时渐进版与直接版分别约为 75.5 对 70，DPG 约为 87 对 85。渐进版接近 `ps16` 虚线，视觉 token 只剩四分之一，图 12 的眼部伪影也减轻。继续走到 `ps64-adapt32` 可再将 token 减至四分之一，但 50K 时 GenEval 约 73、DPG 约 86，局部瑕疵重新出现。曲线比较展示的是对应阶段的收敛，渐进版此前已花费 `ps16` 训练。 [论文 §5.1、附录 A.2](https://arxiv.org/pdf/2608.16887v1#page=7)

![patch 扩展消融曲线，比较 ps32-adapt16、直接 ps32、ps64-adapt32，虚线是 ps16 基线。](/z-image-turbo-pixel/fig11-patch-size-curves.png)

<p class="note-caption">图 11 · 紫线的渐进 ps32 在各观测点领先青线的直接 ps32，最后接近 ps16 虚线。<a href="https://arxiv.org/pdf/2608.16887v1#page=7">论文原图，第 7 页</a></p>

![四种 patch 配置的溪边人物图及眼部放大，对照直接 ps32 和扩大至 ps64 时的局部瑕疵。](/z-image-turbo-pixel/fig12-patch-size-samples.png)

<p class="note-caption">图 12 · 比较眼睑、眼周和面部轮廓，左下是从 ps16 渐进迁到 ps32 的结果。<a href="https://arxiv.org/pdf/2608.16887v1#page=7">论文原图，第 7 页</a></p>

### 4.7 换空间、增大 patch、蒸馏各省多少时间

图 13 从 latent 路线 20.12 秒出发，只换到像素空间为 18.26 秒（$1.10\times$），叠加大 patch 后为 4.56 秒（$4.41\times$）。像素 Turbo 蒸馏到 0.20 秒，同 4 NFE 的 latent 路线为 0.95 秒，差 $4.75\times$。图中的 $100.6\times$ 将 4 NFE 终版与 100 NFE 原 latent 路线相比，包含生成空间、token 数和网络评估次数的共同变化。论文给的是阶段累计延迟，没有分别量化两段蒸馏的收益。 [论文 §5.2、图 13](https://arxiv.org/pdf/2608.16887v1#page=8)

![单张 1024×1024 图的推理时延柱图，从 20.12 秒 latent，经过像素转换与大 patch，再到 0.20 秒的少步像素版，并标出 0.95 秒的少步 latent 版。](/z-image-turbo-pixel/fig13-inference-latency.png)

<p class="note-caption">图 13 · 上三条比较流程改动，下两条对照少步模型。图注标的是单张 H100 GPU，表 3 标的是 H800。<a href="https://arxiv.org/pdf/2608.16887v1#page=8">论文原图，第 8 页</a></p>

## 5. 结论与复现边界

在匹配训练预算的 Z-Image 实验中，latent 预训练更快学到图像结构与图文对齐。后训练把这一先验迁到 RGB，再用真实图监督补细节。缩短视觉序列、减少网络评估和省掉尾部 VAE 解码共同降低了时延。相同 NFE 下，两家族的终版实现 $3.18\times$–$4.75\times$ 的加速。质量结果要按表 3 各列看，两种像素 Turbo 的 OneIG 均略低于各自的 latent 版。 [论文 §3、§6–7](https://arxiv.org/pdf/2608.16887v1#page=8)

- **数据与评估。** 本文给出 200 亿以上预训练图文对、后训练数据来源和混合比例，未给出可重建语料的样本清单、筛选细节、最终后训练规模或具体步数。评测报告没有交代本文各 benchmark 的样本量、每提示重复次数或不确定性，难以进一步判断微小分差。
- **代码与蒸馏。** 公开的 latent 实现和 L2P 头可以核对相邻机制。像素终版 checkpoint、训练代码及蒸馏参数的数值仍缺，无法逐项复核四次函数评估的生成质量。原文也没有两段蒸馏各自的质量消融。
- **时延口径。** 表 1 是 H800 上的 decoder-only 开销，表 3 是 H800 上的端到端时延，图 13 图注写的是 H100。原文没有说明图 13 和表 3 为何重复出现若干相同时延值。两处的 GPU 标注按原文保留。 [表 1、表 3、图 13](https://arxiv.org/pdf/2608.16887v1#page=8)

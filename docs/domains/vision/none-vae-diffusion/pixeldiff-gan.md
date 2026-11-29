---
type: paper
tags: ['Diffusion', 'Flow Matching', 'T2I', 'Fine-tuning', 'VAE']
status: reading
summary: 'Pixel diffusion models generate RGB images directly, avoiding the bottleneck of an autoencoder, yet their outputs still systematically underrepresent fine-scale natural-image statistics.'
---

# Adversarial Training for Pixel Diffusion

> **参考来源** · Xin Lin、Zhifei Zhang、Yuqian Zhou、Haitian Zheng、Zhe Lin、Ming-Hsuan Yang、Truong Nguyen（UC San Diego、Adobe Research、UC Merced）。[arXiv:2609.38170v1（2026-09-29）](https://arxiv.org/abs/2609.38170v1) · [论文 PDF](https://arxiv.org/pdf/2609.38170v1) · [LaTeX 源码](https://arxiv.org/src/2609.38170v1)。本地 `latex/main.tex` 与 v1 源码一致。PixelDiff-GAN 是本专题的条目名，论文将加入对抗损失的设置记作 `+GAN`。
>
> **精读进度**
>
> - 🔄 §1 引言 · 任务、动机和贡献
> - 🔄 §2 方法 · 训练数据流与公式
> - 🔄 §3 对比实验
> - 🔄 §4 消融与机制检验

::: tip 发表信息
- **预印本首发**　2026 年 9 月 29 日（[arXiv v1](https://arxiv.org/abs/2609.38170v1)）
- **发表状态**　暂未查到正式发表记录。

**BibTeX**

```bibtex
@misc{lin2026adversarial,
    author = {Lin, Xin and Zhang, Zhifei and Zhou, Yuqian and Zheng, Haitian and Lin, Zhe and Yang, Ming-Hsuan and Nguyen, Truong},
    title  = {Adversarial Training for Pixel Diffusion},
    year   = {2026},
    note   = {arXiv:2609.38170v1},
    url    = {https://arxiv.org/abs/2609.38170v1}
}
```
:::

## 1. 引言 · 任务、动机和贡献

这篇论文做的是**文生图扩散模型的质量后训练**。像素扩散直接生成 RGB，省去了从压缩 latent 解码到 RGB 的步骤，但作者发现，已经收敛的像素模型能画对物体和构图，仍容易把纹理画得太平滑。以 DeCo 为例，图像功率随频率衰减得比真实 COCO 图像更快，拟合斜率为 2.59，真实图像约为 2.19。 [论文 §1、表 2](https://arxiv.org/pdf/2609.38170v1#page=2)

![论文图 1。每对图左边无 GAN、右边有 GAN。上两排是八组 512 像素文生图，下排是两组 1K 图像及细节放大。](/pixeldiff-gan/fig1-teaser.png)

<p class="note-caption">图 1 · 先对照每对图里的构图，再看下方 1K 放大区的毛发和局部纹理。主表的像素模型在 512 像素评估。<a href="https://arxiv.org/pdf/2609.38170v1#page=1">论文 p. 1</a></p>

作者从已收敛的去噪器出发，保留原训练目标，再让判别器给**当前时间步估计的干净图**打分。只在噪声已足够低时使用对抗信号，避免在轮廓还没成形时就要求模型画出纹理。采样仍沿用原模型的多步流程。 [论文 §1、§3](https://arxiv.org/pdf/2609.38170v1#page=2)

论文围绕三件事给证据。

1. **两个像素模型都受益。** DeCo 和 PixelGen 在各自的配对比较中提高了文本对齐、分布拟合、覆盖率和无参考画质。例如 DeCo 的 FID 从 33.27 降至 28.59，DPG Score 从 81.6 升至 83.3。 [论文表 1](https://arxiv.org/pdf/2609.38170v1#page=5)
2. **测出模型原来缺了哪些频率。** 径向频谱显示 DeCo 补回了高频功率，斜率也更接近真实图像。感知损失和锐化滤镜同样能抬高高频，但在对应对照里没有带来相同的分布与对齐收益。 [论文 §4、附录 D](https://arxiv.org/pdf/2609.38170v1#page=5)
3. **检查训练信号能否到达要修正的输出。** 测试的 SANA 和 PixArt-$\alpha$ 配置没有复现像素模型的联合收益。作者进一步用扰动实测冻结的 PixArt VAE 对不同频率的响应，并用判别器、门限和权重扫参展示像素模型里的取舍。 [论文 §5](https://arxiv.org/pdf/2609.38170v1#page=7)

## 2. 方法 · 训练数据流与公式

![论文图 2。每行两组同提示词、同种子的输出对，比较无 GAN 与加入 GAN 后的人像、捧土的手、蜂鸟和建筑细节。](/pixeldiff-gan/fig2-paired-examples.png)

<p class="note-caption">图 2 · 原文没有独立 Pipeline 图。这组受控样例展示两个 checkpoint 分别沿原采样流程生成的 RGB 图。训练中的单步干净估计和判别器见下方数据流。<a href="https://arxiv.org/pdf/2609.38170v1#page=4">论文 p. 4</a></p>

用图 2 的蜂鸟对照看输出端。训练输入是一对图像和 caption。以 DeCo 为例，从干净的真图取 RGB 张量，采样时间步并加噪，把带噪 RGB 和文本条件送进已收敛的去噪器。去噪器先预测速度，然后把速度还原为**当前步的干净 RGB 估计**。原 flow-matching 目标继续训练去噪器。时间步通过门限时，真图和这张估计图作为判别器的两类输入。生成器从假图分数获得梯度，判别器则学习区分两者。图 2 展示的是训练后用原采样器从同一随机种子跑完多步得到的最终图，训练里的判别器只看单步估计，不参与推理。 [论文 §3、附录 A](https://arxiv.org/pdf/2609.38170v1#page=3)

原文的方法式均为行内无编号公式。以下按计算顺序保留原式。 [论文 §3、§5.2、附录 A](https://arxiv.org/pdf/2609.38170v1#page=3)

### 2.1 从网络预测得到干净估计

先统一判别器要看的对象。$y_0$ 是模型原生空间里的干净目标，$\hat y_0$ 是去噪器在当前时间步对它的估计。对 DeCo、PixelGen，原生空间是 RGB，目标记为 $x_0$。对 SANA、PixArt-$\alpha$，原生空间是 latent，目标记为 $z_0$。$h$ 把原生输出送到判别器的输入空间。像素模型的 $h$ 是恒等映射。latent 模型可直接用原生 latent，也可通过冻结的 VAE 解码器在 RGB 上打分。各式沿用论文省略条件参数的写法。 [论文 §3](https://arxiv.org/pdf/2609.38170v1#page=3)

**DeCo、SANA · 速度预测。** 式中 $t$ 是时间步，$\sigma_t$ 是这一时间步的噪声比例，$\epsilon$ 是噪声样本，$v_\theta$ 是参数为 $\theta$ 的去噪器输出。先将干净目标和噪声线性混合，再从同一份带噪输入中减掉按 $\sigma_t$ 缩放的预测速度。两条式子在两种骨干上的运算相同，张量分别是 RGB 和 latent。

$$
y_t=(1-\sigma_t)y_0+\sigma_t\epsilon,
\qquad \hat{y}_0=y_t-\sigma_t v_\theta(y_t,t).
$$

**PixelGen · 直接预测干净图。** 输入带噪图 $x_t$ 和时间步 $t$，$x_\theta$ 的输出直接作为 $\hat{x}_0$。

$$
\hat{x}_0=x_\theta(x_t,t).
$$

**PixArt-$\alpha$ · 噪声预测。** $z_t$ 是带噪 latent，$\epsilon_\theta$ 预测噪声，$\bar\alpha_t$ 是该扩散日程的累计信号系数。先从 $z_t$ 中减去日程缩放后的预测噪声，再把剩余量除以包在干净信号上的系数，恢复干净 latent 的尺度。附录 A 给出它用的是冻结的 $f8c4$ VAE。

$$
\hat{z}_0=\frac{z_t-\sqrt{1-\bar\alpha_t}\,\epsilon_\theta(z_t,t)}{\sqrt{\bar\alpha_t}}.
$$

### 2.2 时间步门限与 hinge 对抗损失

门限检查当前训练样本保留了多少原图。$\alpha_t$ 是线性混合写法里的信号比例，$\tau$ 是门限。信号占比至少达到 $\tau$ 才启用对抗项。$\alpha_t$ 和 PixArt 噪声预测式里的 $\bar\alpha_t$ 对应不同参数化。论文在 DeCo 实验表中用 $t\geq 0.35$ 表示仅图像 DINOv2 的标准消融设置，主结果的 DINOv2-text 用 $t\geq 0.53$。 [论文 §3、§5.4、附录 A–B](https://arxiv.org/pdf/2609.38170v1#page=4)

$$
\alpha_t=1-\sigma_t\geq\tau.
$$

**生成器怎么学。** $D$ 给假样本 $h(\hat y_0)$ 打出真假 logit。生成器最小化负分数的期望，相当于把假样本分数往上推。$w_\mathrm{gan}$ 控制这项梯度相对于原扩散或 flow-matching 目标有多重。判别器冻结参数，但保留从其输入回到去噪器的求导路径。 [论文 §3、附录 A](https://arxiv.org/pdf/2609.38170v1#page=3)

$$
\mathcal{L}_G=w_\mathrm{gan}\mathbb{E}[-D(h(\hat{y}_0))].
$$

**判别器怎么学。** 真实目标 $h(y_0)$ 的分数低于 $1$ 就受罚，生成估计 $h(\hat y_0)$ 的分数高于 $-1$ 就受罚。$\mathrm{relu}$ 将越过正确侧间隔的项置零。真、假两边各取期望，权重各为一半。更新判别器时，假样本从生成器计算图中分离。 [论文 §3、附录 A](https://arxiv.org/pdf/2609.38170v1#page=3)

$$
\mathcal{L}_D=\tfrac12\mathbb{E}[\mathrm{relu}(1-D(h(y_0)))]+
\tfrac12\mathbb{E}[\mathrm{relu}(1+D(h(\hat{y}_0)))].
$$

附录 A 把同一目标写成直接判别 RGB 的特例。$x$ 是真实 RGB，$\hat x_0$ 是估计的干净 RGB，$\lambda$ 对应 $w_\mathrm{gan}$，标准设置取 $0.1$。图像进入 $D$ 之前，真图与假图都经过可微的 DiffAugment（`color,translation,cutout`）。DeCo 同时保留权重为 $0.5$ 的 REPA 特征对齐，三层 MLP 投影在原文给出的宽度序列为 `1536 → 1536 → 768`，对齐到 DINOv2 第 6 层。这一路的监督与下节判别器取特征的层不同。原文没有展开原骨干损失、REPA 或感知对照的计算式。 [论文附录 A、B](https://arxiv.org/pdf/2609.38170v1#page=14)

$$
\mathcal{L}_G=\lambda\,\mathbb{E}[-D(\hat{x}_0)],
\qquad
\mathcal{L}_D=\tfrac12\mathbb{E}[\mathrm{relu}(1-D(x))]+\tfrac12\mathbb{E}[\mathrm{relu}(1+D(\hat{x}_0))].
$$

### 2.3 判别器如何看图和读文本

<mark class="hl-trick">保留接近原分辨率的 patch 网格，在冻结的视觉骨干上训练轻量真假头。</mark> DINOv2 ViT-B/14 从块 $\{2,5,8,11\}$ 取 patch token。每层用 `1×1 Conv (768 → 512) → GroupNorm (32 组) → LeakyReLU (0.2) → 1×1 Conv (512 → 1)` 得到逐 patch logit，再拼接四层的结果算 hinge loss。$512\times512$ 输入调整到 $504\times504$，形成 $36\times36$ 的 patch 网格。冻结视觉骨干的参数仍允许梯度对输入求导。 [论文附录 A](https://arxiv.org/pdf/2609.38170v1#page=14)

主结果的 DINOv2-text 为上述判别器增加一条文本支路。注意这里 $y$ 指 caption 的条件输入，$x$ 指被评分的图，与 §2.1 的 $y_0$ 命名不同。取池化后的 Qwen caption embedding，每个抽取层用各自的线性映射 $V$ 投到对应视觉特征空间。同层的池化图像特征为 $\phi(x)$。两者的内积加到这一层不看文本的 patch logit $D_{\text{uncond}}(x)$ 上，使判别器还能按图文匹配程度给分。此处沿用 StyleGAN-T 的投影式条件机制。 [论文附录 A](https://arxiv.org/pdf/2609.38170v1#page=14)

$$
D(x,y)=D_{\text{uncond}}(x)+\langle V(y),\phi(x)\rangle.
$$

附录 A 另给出两类对照。**从零训练**的 PatchGAN 用三层设计、基宽 64，直接读 $[-1,1]$ RGB，使用带谱归一化的 $4\times4$ stride-2 卷积和 GroupNorm。StyleGAN 在 256 px 上工作，用等化学习率卷积、fromRGB 的 $1\times1$ 卷积、下采样块和 $4\times4$ 处的 minibatch 标准差层。**冻结特征**的 DINOv2-Large 沿用逐层真假头，ViT-L/14 宽度 1024，取块 $\{5,11,17,23\}$。DINOv3 替换成 ViT-B/16。SigLIP 也用 ViT-B/16，将 224 px 的位置嵌入插值到 $32\times32$ token 网格。 [论文附录 A](https://arxiv.org/pdf/2609.38170v1#page=14)

### 2.4 数据、更新顺序与实现来源

- **数据与骨干。** 四个量化模型从收敛的公开 checkpoint 出发，用 BLIP3o-60k 的约 6 万张图和 caption 做后训练。DeCo 与 PixelGen 的量化分辨率为 $512^2$，参数量均约 1.1B。附录给出 DeCo 训练无随机裁剪，训练 timeshift 为 4.0，文本编码器 Qwen3-1.7B，最大文本长度 128，训练 30k 步，推理用 25 步 AdamLM。PixelGen 使用 JiT 骨干，`+GAN` 沿用论文的判别器、损失和优化配方。 [论文 §3、附录 A](https://arxiv.org/pdf/2609.38170v1#page=14)
- **更新顺序。** 每步先更新生成器，保留判别器的可微输入路径，再以分离的假样本更新判别器，比例 $1{:}1$，全局 batch 512，EMA 衰减 0.9999。生成器使用 AdamW，学习率 $10^{-5}$，betas $(0.9,0.999)$，weight decay 为 0。判别器使用自己的 AdamW，学习率 $2\times10^{-4}$，betas $(0.0,0.99)$，梯度裁剪为 1.0。原文记载生成器学习率提高十倍会导致训练崩溃。 [论文附录 A](https://arxiv.org/pdf/2609.38170v1#page=14)
- **实现来源。** arXiv v1 没有列出本论文的实现链接，按标题和 arXiv 编号检索也未定位到可归属作者的公开后训练代码。上面的训练细节均来自论文版，门限在批内的具体归约、判别器头的实现与 checkpoint 配置无法对到固定代码提交。 [arXiv v1](https://arxiv.org/abs/2609.38170v1)

## 3. 对比实验

### 3.1 任务、基线与评估口径

评估的是后训练能否同时提高**文本控制、样本分布和观感**。像素组用 DeCo、PixelGen，latent 组用 SANA 1.6B、PixArt-$\alpha$ XL/2 0.61B。同骨干的量化比较共享起始 checkpoint、BLIP3o-60k 后训练数据与训练时长。latent 组还明确对齐参数化、评测提示词和评估。PixArt 的 no-GAN checkpoint 名使用 micro/dataloader step，附录写作 `optimizer = micro / 4`，作者按每张表或图内部一致的单位对齐。图 2 的定性配对固定 prompt 和 seed。 [论文 §3、§5.1、附录 A](https://arxiv.org/pdf/2609.38170v1#page=4)

| 评估对象 | 数据和指标 | 怎么读 |
| --- | --- | --- |
| 提示词对齐 | DPG-Bench 的 DPG Score | 越高表示更忠实于提示词。图 6、表 4 另在该集合上使用 1,065 个配对提示词。 |
| 分布与覆盖 | COCO-30k 的 FID、pFID、CMMD、IS、recall | FID、pFID 分别测整图和局部 patch 的特征分布距离，CMMD 是另一种分布距离，均越低越好。IS 反映生成质量和多样性，recall 衡量真实分布的覆盖程度，均越高越好。 |
| 图文与单图质量 | 主表中相应列使用 COCO-30k，CLIP 评图文相似，TOPIQ、MUSIQ、MANIQA 评无参考画质 | 这些分数越高越好。论文评估口径还列出越低越好的 NIQE，图 6 按各指标各自的方向计算胜率。 |
| 频率结构 | COCO-30k 的径向功率谱及斜率，附录另有独立采样控制 | 判读目标是接近真实图像的频率分布。高频占比上升需要结合衰减斜率和其他质量指标观察。 |

来源见 [论文 §3–5](https://arxiv.org/pdf/2609.38170v1#page=4) 和 [附录 D](https://arxiv.org/pdf/2609.38170v1#page=18)。

### 3.2 像素主结果 · 表 1

<p class="note-caption">表 1 · 两个像素骨干分别与各自的 no-GAN SFT 对照配对。粗体只表示该骨干内部更好的数值。<a href="https://arxiv.org/pdf/2609.38170v1#page=5">论文 p. 5</a></p>

[![论文表 1。DeCo 和 PixelGen 各比较有无 GAN，列出 DPG Score、FID、IS、CMMD、recall、pFID 和三项无参考画质。](/pixeldiff-gan/table1-pixel-main.png)](/pixeldiff-gan/table1-pixel-main.png)

| 骨干 · no-GAN → +GAN | DPG ↑ | FID ↓ | CMMD ↓ | Recall ↑ | pFID ↓ | TOPIQ ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DeCo | 81.6 → 83.3 | 33.27 → 28.59 | 0.836 → 0.736 | 0.361 → 0.406 | 27.91 → 24.38 | 0.711 → 0.768 |
| PixelGen | 78.4 → 80.8 | 33.94 → 33.20 | 0.762 → 0.725 | 0.319 → 0.403 | 30.81 → 30.51 | 0.755 → 0.799 |

摘自表 1 的全部四行，选录六列并以箭头合并同骨干的两行。DeCo 的分布距离改善更大，PixelGen 的 recall 升幅更大。两者的 IS、MUSIQ 和 MANIQA 也同向改善。PixelGen 的主表 no-GAN SFT 是其原生感知监督基线。附录表 10 明确说明 PixelGen 的 `+GAN` 用对抗监督替换了该感知项，因此这条比较同时涉及监督类型的替换。 [论文表 1、表 10](https://arxiv.org/pdf/2609.38170v1#page=16)

### 3.3 补回了什么频率 · 图 3、图 7 与表 2

作者对每张图取亮度通道，去除直流分量并乘二维 Hann 窗，再做二维 FFT。$|\hat{I}(f)|^2$ 是频率系数的平方幅值。将二维频谱中同一径向频率 $f$ 的系数按环取平均，得到径向功率，再分别统计中频 $0.10\le f\le0.25$ 和高频 $0.25<f\le0.50$ 的功率占总径向功率的比例，单位 cyc/px，$0.50$ 为 Nyquist 上限。图 3 使用每个模型的 30,000 张图。 [论文 §4.2、附录 D](https://arxiv.org/pdf/2609.38170v1#page=5)

![论文图 3 与图 7 的原始合图。左侧 DeCo 和 PixelGen 的中频、高频占比均升高，右侧 SANA 和 PixArt 的高频占比变化很小。](/pixeldiff-gan/fig3-7-frequency-bands.png)

<p class="note-caption">图 3、图 7 · 同一份论文源图的左侧两组对应像素实验，右侧两组对应 latent self-GAN 实验。灰色为无 GAN，绿色为 +GAN。<a href="https://arxiv.org/pdf/2609.38170v1#page=5">图 3 · p. 5</a> · <a href="https://arxiv.org/pdf/2609.38170v1#page=8">图 7 · p. 8</a></p>

DeCo 的中频占比 4.9% → 7.5%，高频 2.1% → 3.9%。PixelGen 中频 6.6% → 8.9%，高频 3.9% → 6.4%。占比只能说明功率被分到了哪里，还需要判断整条谱的形状是否接近真实图像。 [论文 §4.2、图 3](https://arxiv.org/pdf/2609.38170v1#page=5)

$$
P(f)\propto f^{-\alpha}.
$$

$P(f)$ 是平均后的径向谱，作者在双对数坐标用最小二乘拟合，$\alpha$ 表示功率衰减得多快。$\alpha$ 越大，高频随频率消失得越快。真实自然图像的 $\alpha$ 约为 2，论文用真实 COCO 测出的对照值约为 2.19。表 2 的 HF log-$\Delta$ 是 GAN 与 no-GAN 的**未归一化高频带 log-power 之差**，以十进对数的 dex 表示，和图 3 的百分比量纲不同。 [论文 §4.2](https://arxiv.org/pdf/2609.38170v1#page=5)

<p class="note-caption">表 2 · 斜率与未归一化高频功率的变化。实图一行是 COCO 参照。<a href="https://arxiv.org/pdf/2609.38170v1#page=5">论文 p. 5</a></p>

[![论文表 2。DeCo 高频功率上升 0.34 dex，谱斜率由 2.59 变为 2.24，真实 COCO 约为 2.19。](/pixeldiff-gan/table2-pixel-spectrum.png)](/pixeldiff-gan/table2-pixel-spectrum.png)

DeCo 的高频提高 0.34 dex，斜率从 2.59 到 2.24，靠近真实 COCO 的 2.19。表 2 只给了 DeCo 的斜率和 dex 数值，PixelGen 的定量频谱证据在图 3 的频带占比。 [论文 §4.2、表 2](https://arxiv.org/pdf/2609.38170v1#page=5)

### 3.4 像素与 latent 的配对对照 · 表 5–6

latent 组换了三种判别器接入位置。**Self-GAN** 把同类生成器架构用作判别器，直接读预测的干净 latent（SANA 用 SanaMS，PixArt 用完整 DiT）。**Feature-PatchGAN** 用轻量的 PatchGAN 直接判别 SANA latent。**Decoded-RGB** 先经冻结 VAE 解码，然后 SANA 用 PatchGAN 打分，PixArt 用像素实验所用同类的冻结 DINOv2 判别器打分。三种设置中 VAE 都保持冻结，优化对象是扩散模型和判别器。 [论文 §5.1](https://arxiv.org/pdf/2609.38170v1#page=7)

<p class="note-caption">表 5 · 先在每个骨干内部比较对应的 no-GAN 行，再看指标是否一起改善。<a href="https://arxiv.org/pdf/2609.38170v1#page=8">论文 p. 8</a></p>

[![论文表 5。将 DeCo 的有无 GAN 对照与 SANA、PixArt 的 latent 或解码 RGB 判别器设置逐一比较。](/pixeldiff-gan/table5-pixel-latent.png)](/pixeldiff-gan/table5-pixel-latent.png)

SANA self-GAN 使 FID 从 36.58 降到 36.24，但 recall 从 0.340 降到 0.325。其 feature-PatchGAN 的 TOPIQ、MANIQA 改善，FID 升到 38.41。解码 RGB 上用 PatchGAN 时，DPG 从 83.6 降到 79.7，recall 降到 0.219。PixArt self-GAN 的 DPG 从 73.3 升到 75.5，FID 从 33.70 升到 35.08。解码 RGB 上用 DINOv2 时，CMMD 从 0.940 降到 0.701，同时 recall 从 0.433 降到 0.188。这些是各配置的局部收益与损失。结论针对被测的两个骨干、三类接入位置与冻结 VAE 设置。 [论文表 5](https://arxiv.org/pdf/2609.38170v1#page=8)

![论文图 6。1,065 组配对中，DeCo 的 +GAN 在各质量和偏好指标上的胜率均过 50%，SANA 多项落在 50% 以下。](/pixeldiff-gan/fig6-win-rates.png)

<p class="note-caption">图 6 · 每把尺子单独统计 +GAN 在配对样本中胜过 no-GAN 的比例。竖线是 50%，这些是自动质量和偏好指标的胜率。<a href="https://arxiv.org/pdf/2609.38170v1#page=8">论文 p. 8</a></p>

<p class="note-caption">表 6 · latent self-GAN 的解码频谱。右列拟合斜率对照真实图像约 2.19。<a href="https://arxiv.org/pdf/2609.38170v1#page=9">论文 p. 9</a></p>

[![论文表 6。SANA 的 HF log 差为 +0.09 dex，斜率由 2.54 到 2.80。PixArt 为 −0.14 dex，斜率由 2.72 到 2.86。](/pixeldiff-gan/table6-latent-spectrum.png)](/pixeldiff-gan/table6-latent-spectrum.png)

图 7 对应表 5 的 self-GAN，统计的是最终解码图。SANA 的高频占比只从 2.2% 到 2.3%，PixArt 从 2.1% 到 1.9%。表 6 显示两者的拟合斜率也都偏离真实 COCO 的参照值。这个频谱结论只对应两条 self-GAN 配置，表 5 的其余判别位置以质量和覆盖率指标作对照。 [论文 §5.1、图 7、表 6](https://arxiv.org/pdf/2609.38170v1#page=8)

![论文图 10。三个提示词下，左半给 PixArt 和 DeCo 的完整图及 GAN 配对，右半给相同组别的中心放大。](/pixeldiff-gan/fig10-pixel-latent-examples.png)

<p class="note-caption">图 10 · 在同一提示词下，观察右半的中心裁切。PixArt 的两种版本接近，DeCo +GAN 的局部纹理变化更明显。<a href="https://arxiv.org/pdf/2609.38170v1#page=16">论文 p. 16</a></p>

## 4. 消融与机制检验

### 4.1 判别器骨干和文本投影 · 表 7

<p class="note-caption">表 7 · DeCo 在从零训练和使用冻结特征的判别器之间切换。默认门限为 0.35，表中有单独标记的例外。<a href="https://arxiv.org/pdf/2609.38170v1#page=15">论文 p. 15</a></p>

[![论文表 7。对比 no-GAN、两种门限的 PatchGAN、StyleGAN 和五种冻结特征判别器，显示各指标的完整数值。](/pixeldiff-gan/table7-discriminator.png)](/pixeldiff-gan/table7-discriminator.png)

从零训练的 PatchGAN、StyleGAN 的 FID 在 32.51–33.50，接近 no-GAN 的 33.27。使用冻结特征的五种设置落在 28.59–31.02，但各有强项。仅图像 DINOv2 的 DPG 为 83.4，DINOv3 的 recall 为 0.463。DINOv2-text 的 FID 28.59、CMMD 0.736、pFID 24.38 为该表最好，recall 为 0.406，低于仅图像 DINOv2 的 0.447。DINOv2-text 与仅图像 DINOv2 同时改变了文本支路和门限。表 7 给出的是**配置之间的取舍**，文本投影的单独贡献未在同一门限下测量。 [论文 §5.3、表 7](https://arxiv.org/pdf/2609.38170v1#page=15)

### 4.2 时间门限 · 图 9 与表 8

[![论文图 9。左侧平均曲线低频残差降得更早，高频残差到末段才变小。右侧对单个样本展示各步的干净估计和低、高频残差图。](/pixeldiff-gan/fig9-noise-gate.png)](/pixeldiff-gan/fig9-noise-gate.png)

<p class="note-caption">图 9 · 以采样结束的图为参照，比较沿途干净估计中的低频结构残差与高频细节残差。左图平均了 1,000 个提示词，右图是单个样例。<a href="https://arxiv.org/pdf/2609.38170v1#page=10">论文 p. 10</a></p>

原文在同一条采样轨迹上取当前的干净估计 $\hat{x}_0(t)$，计算它与最终图之间的残差，并把残差拆成低频结构和高频细节。平均曲线在 $t\approx0.35$ 附近低频残差已小且趋平，高频残差仍明显，到接近 $t=1$ 才消失。作者据此把门限放在结构大致稳定、纹理还有空间补全的时间段。图中的参照是**同次生成的最终图**。 [论文 §5.4、图 9](https://arxiv.org/pdf/2609.38170v1#page=9)

<p class="note-caption">表 8 · 固定 DeCo、仅图像 DINOv2 和 GAN 权重 0.1，只扫启用对抗项的时间范围。full 指整段时间都启用。<a href="https://arxiv.org/pdf/2609.38170v1#page=15">论文 p. 15</a></p>

[![论文表 8。固定 DINOv2 和权重 0.1，比较全时段及门限 0.20、0.35、0.53、0.80 的全部指标。](/pixeldiff-gan/table8-gate.png)](/pixeldiff-gan/table8-gate.png)

$t\ge0.35$ 的 DPG 83.4、FID 31.02、TOPIQ 0.787 为该表最佳。改成 $t\ge0.53$ 后，DPG 为 82.9，但 IS 从 39.72 到 41.40，recall 从 0.447 到 0.450。全时段的 CMMD 0.755 和 pFID 26.12 更低，但 DPG 只有 82.6。把门限收紧到 0.80 后，DPG 为 82.3、recall 为 0.412。0.35 和 0.53 因而对应不同目标的工作点。该扫参使用仅图像判别器，主配置采用的是 DINOv2-text 加 0.53。 [论文 §5.4、表 8](https://arxiv.org/pdf/2609.38170v1#page=15)

### 4.3 对抗权重 · 表 9

<p class="note-caption">表 9 · 固定 DeCo、仅图像 DINOv2 和门限 0.35，用五个权重比较对抗梯度的强弱。<a href="https://arxiv.org/pdf/2609.38170v1#page=15">论文 p. 15</a></p>

[![论文表 9。GAN 权重从 0.01 到 1.00，TOPIQ、MUSIQ、MANIQA 单调上升，DPG 在 0.10 时最高。](/pixeldiff-gan/table9-weight.png)](/pixeldiff-gan/table9-weight.png)

权重从 0.01 提到 1.00，TOPIQ 从 0.769 单调升到 0.804，MANIQA 从 0.715 升到 0.749。FID 在 0.50 和 1.00 时同为该表最好的 30.73。另一方面，IS 从 40.59 降到 38.08，CMMD 从 0.798 恶化到 0.866。$w=0.05$ 的 pFID 为 26.05，升到 $w=1.00$ 时为 28.97。$w=0.10$ 在这组里的 DPG 最高（83.4），是论文固定 DINOv2 消融时采用的参考点。 [论文 §5.4、表 9](https://arxiv.org/pdf/2609.38170v1#page=15)

### 4.4 感知监督、锐化和样本覆盖 · 图 4–5 与表 3–4、10、12

<p class="note-caption">表 10 · 以表 1 的起点与对照为准。DeCo 加入 LPIPS + DINO 对照，PixelGen 比较其原生感知基线与用 GAN 替换感知项的版本。<a href="https://arxiv.org/pdf/2609.38170v1#page=16">论文 p. 16</a></p>

[![论文表 10。DeCo 有 no-GAN、感知监督和 GAN 三行，PixelGen 有原生感知监督和 GAN 两行，报告分布、对齐与无参考质量。](/pixeldiff-gan/table10-perceptual.png)](/pixeldiff-gan/table10-perceptual.png)

DeCo 加感知项后，TOPIQ 从 0.711 升到 0.749、MANIQA 从 0.636 升到 0.661，FID 却从 33.27 升到 34.14，pFID 从 27.91 升到 28.64，DPG 从 81.6 降到 81.4。它也有 CMMD 0.836 → 0.826、recall 0.361 → 0.367 的小幅收益。因此应把它理解为指标之间的取舍。与这个感知设置相比，DeCo +GAN 同时获得更好的 FID 28.59、DPG 83.3 和 TOPIQ 0.768。 [论文 §4.3、表 10](https://arxiv.org/pdf/2609.38170v1#page=16)

![论文图 4。DeCo、PixelGen 从官方 pre-SFT checkpoint 出发的 DPG 轨迹，感知项曲线向下，GAN 曲线向上。](/pixeldiff-gan/fig4-dpg-trajectories.png)

<p class="note-caption">图 4 · 从官方 pre-SFT checkpoint 出发的独立对照，GAN 曲线使用仅图像 DINOv2，训练起点与上表不同。<a href="https://arxiv.org/pdf/2609.38170v1#page=6">论文 p. 6</a></p>

按正文给出的端点，DeCo 的 DPG 从 81.4 出发，感知项到 81.2，GAN 到 83.4。PixelGen 从 79.4 出发，感知项到 77.8，GAN 到 80.8。两条轨迹支持作者在这两种初始化和配方下对齐方向的观察，表 10 则补上分布和覆盖率。 [论文 §4.3、图 4](https://arxiv.org/pdf/2609.38170v1#page=6)

<p class="note-caption">表 4 · 在 1,065 个 DPG-Bench 提示词上分别读颜色、拉普拉斯方差与二维频谱能量。<a href="https://arxiv.org/pdf/2609.38170v1#page=7">论文 p. 7</a></p>

[![论文表 4。原始、感知和 GAN 三行，列出饱和度、对比度、色彩丰富度、拉普拉斯方差与二维高频能量占比。](/pixeldiff-gan/table4-color-sharpness.png)](/pixeldiff-gan/table4-color-sharpness.png)

感知项的二维高频能量占比从 4.3% 到 7.9%，拉普拉斯方差从 0.0076 到 0.022。同时饱和度从 0.532 到 0.511、对比度从 0.240 到 0.210。GAN 的高频能量占比为 13.9%，对比度 0.239，接近原始的 0.240。附录 D 说明表 4 直接把二维频谱中 $f>0.25$ cyc/px 的能量除以二维总能量，外圈含更多 Fourier 系数。图 3 先对每一圈做平均，且使用另一评测集，两处百分比各自在本实验内比较。作者还报告真实照片的 TOPIQ 为 0.57，低于这些生成组，说明还要联读分布指标。 [论文 §4.3、表 4、附录 D](https://arxiv.org/pdf/2609.38170v1#page=7)

![论文图 5。PixelGen 的三组原始、感知和 GAN 对照均有全图和放大图，可比较锐度、颜色和对比度。](/pixeldiff-gan/fig5-perceptual-examples.png)

<p class="note-caption">图 5 · 从中间的感知项到右侧 +GAN，留意放大区域在清晰度和颜色上的变化。<a href="https://arxiv.org/pdf/2609.38170v1#page=7">论文 p. 7</a></p>

<p class="note-caption">表 12 · COCO-30k 锐化对照。普通 unsharp mask 分开调到近似匹配 GAN 的高频功率或谱斜率。<a href="https://arxiv.org/pdf/2609.38170v1#page=19">论文 p. 19</a></p>

[![论文表 12。比较 no-GAN、匹配高频功率的锐化、匹配斜率的锐化与 GAN 的频谱、FID 和画质。](/pixeldiff-gan/table12-sharpening.png)](/pixeldiff-gan/table12-sharpening.png)

匹配高频功率的滤镜达到 +0.35 dex，接近 GAN 的 +0.34 dex，FID 为 32.7。匹配斜率的滤镜达到 2.23，接近 GAN 的 2.24，FID 为 32.3。两种滤镜各自复现一种频谱统计，但都远离 GAN 的 FID 28.59。对应 TOPIQ 为 0.719、0.691，也低于 GAN 的 0.768。该控制检验的是这两种频谱匹配设置。 [论文附录 D、表 12](https://arxiv.org/pdf/2609.38170v1#page=19)

<p class="note-caption">表 3 · 每张生成图在约 6 万训练图里取最大的 DINOv2 余弦相似度，再查看所有生成图的均值和最大值。<a href="https://arxiv.org/pdf/2609.38170v1#page=6">论文 p. 6</a></p>

[![论文表 3。无 GAN 与 GAN 的最近邻均值都四舍五入为 0.586，最大相似度从 0.943 下降为 0.929。](/pixeldiff-gan/table3-nearest-neighbor.png)](/pixeldiff-gan/table3-nearest-neighbor.png)

最近邻均值只增加 0.0001，最大值从 0.943 降到 0.929。同时 DeCo 的 recall 上升。配合训练时长匹配的 no-GAN SFT，这些观察分别削弱了训练图复制、模式丢失或只是多训练了一段时间这三种解释。最近邻证据的范围是所用 DINOv2 表征和已评估的样本。 [论文 §4.3、表 1、表 3](https://arxiv.org/pdf/2609.38170v1#page=6)

### 4.5 冻结 VAE 的高频访问探针 · 图 8

作者把对抗细化能否奏效归结为两个条件。图像首先得确有可修正的频率缺口，模型原生输出的变化也得能传到最终图像的相应频段。图 8 单独检验第二个条件。 [论文 §1、§5.2](https://arxiv.org/pdf/2609.38170v1#page=9)

![论文图 8。横轴为径向频率，纵轴为归一化输出变化，像素恒等映射的响应近乎平坦，PixArt 的冻结 VAE 解码响应随频率下降。](/pixeldiff-gan/fig8-vae-response.png)

<p class="note-caption">图 8 · 对原生输出作匹配扰动后，按频率读取最终像素的响应。灰区标出高频带，红线是像素恒等映射，蓝线经过冻结的 PixArt VAE。<a href="https://arxiv.org/pdf/2609.38170v1#page=9">论文 p. 9</a></p>

$$
A_H=P_HJ_h.
$$

原文用 $A_H$ 表示输出能影响图像高频的局部路径。$J_h$ 是从模型原生输出到图像的映射 $h$ 的雅可比，描述原生空间小变化引起的像素变化。$P_H$ 再取出变化中的高频分量。像素模型的这条路径用恒等映射作参照，PixArt 的路径经过冻结的 VAE 解码器。图 8 测量前向扰动引出的归一化响应。论文正文及图注报告，PixArt 解码后高频响应相对像素恒等映射弱 $3.5\text{–}11\times$。原文另报告真实图经该 VAE 编解码后斜率升到 2.48，高频功率少约 0.2 dex。梯度仍可穿过 VAE，产生解码高频变化的方向在这条路径上响应较弱。探针直接测的是 PixArt 的该套 VAE，原文未展开扰动构造、幅度和归一化的实现细节。 [论文 §5.2、图 8](https://arxiv.org/pdf/2609.38170v1#page=9)

### 4.6 推理设置对照 · 图 12 与表 11

![论文图 12。扫 CFG 3 到 7 的一阶与二阶 no-GAN 曲线，分别与 GAN 在高频占比和 MANIQA 上的参考线对照。](/pixeldiff-gan/fig12-guidance-sampler.png)

<p class="note-caption">图 12 · 固定 300 个提示词和种子，用 512 像素、25 步 AdamLM 比较 CFG 与采样阶数。虚线为 CFG 4、二阶的 +GAN。<a href="https://arxiv.org/pdf/2609.38170v1#page=18">论文 p. 18</a></p>

<p class="note-caption">表 11 · 相同的推理对照，补充中频和 TOPIQ，并列出 +GAN 的一阶设置。<a href="https://arxiv.org/pdf/2609.38170v1#page=19">论文 p. 19</a></p>

[![论文表 11。列出 no-GAN 五个 CFG 与两个采样阶数的组合，加上 GAN 在 CFG 4 的两个阶数设置。](/pixeldiff-gan/table11-guidance-sampler.png)](/pixeldiff-gan/table11-guidance-sampler.png)

no-GAN 扫 CFG 3–7 和一、二阶，最高高频占比为 0.019%（CFG 7、二阶），同样 CFG 4、二阶的 no-GAN 为 0.015%，+GAN 为 0.198%。no-GAN 最高 MANIQA 为 0.404，+GAN 二阶为 0.662。二阶 no-GAN 从 CFG 3 拉到 7 时，MANIQA 从 0.404 降到 0.387，正文报告平均 HSV 饱和度从 0.527 升到 0.590。该结果覆盖这 300 个提示词和所扫的 AdamLM/CFG 配置。表 11 的径向占比有独立的采样口径，不与 COCO-30k 图 3 或 DPG-Bench 表 4 的百分比横比。 [论文附录 D、图 12、表 11](https://arxiv.org/pdf/2609.38170v1#page=18)

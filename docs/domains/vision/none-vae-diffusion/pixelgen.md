---
type: paper
tags: ['Diffusion', 'DiT', 'Flow Matching', 'Representation Alignment', 'T2I']
status: reading
summary: 'We propose PixelGen, an end-to-end pixel diffusion framework that augments x-prediction with perceptual supervision.'
models: ['PixelGen']
---

# PixelGen: Improving Pixel Diffusion with Perceptual Supervision

> **参考来源** · Zehong Ma、Ruihan Xu、Shiliang Zhang，北京大学。[arXiv:2602.02493v2（2026-05-07）](https://arxiv.org/abs/2602.02493v2) · [论文 PDF](https://arxiv.org/pdf/2602.02493v2) · [TeX 源稿](https://arxiv.org/src/2602.02493v2) · [官方项目页](https://zehong-ma.github.io/PixelGen/) · [官方代码 `7b94115`](https://github.com/Zehong-Ma/PixelGen/tree/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a)。代码 README 沿用早期标题 *Improving Pixel Diffusion with Perceptual Loss*。下文图表、章节和公式编号采用 v2。图为 Ma 等人的源图，表从 v2 PDF 裁切，均按 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 标注来源。
>
> **精读进度**
>
> - 🔄 §1 引言 · 任务、动机和贡献
> - 🔄 §2 方法 · Pipeline 与公式
> - 🔄 §3 对比实验
> - 🔄 §4 消融实验

::: tip 发表信息
- **预印本首发**　2026 年 2 月 2 日（[arXiv v1](https://arxiv.org/abs/2602.02493v1)）
- **发表状态**　暂未查到正式发表记录。笔记采用 2026 年 5 月 7 日修订的 [arXiv v2](https://arxiv.org/abs/2602.02493v2)。

**BibTeX**

```bibtex
@misc{ma2026pixelgen,
    author = {Ma, Zehong and Xu, Ruihan and Zhang, Shiliang},
    title  = {{PixelGen}: Improving Pixel Diffusion with Perceptual Supervision},
    year   = {2026},
    note   = {arXiv:2602.02493v2},
    url    = {https://arxiv.org/abs/2602.02493v2}
}
```
:::

## 1. 引言 · 任务、动机和贡献

**PixelGen 是直接在 RGB 像素空间采样的条件生成模型。** 给定 ImageNet 类别或文本提示，从高斯噪声生成图像。论文分别做了 $256\times256$ 类别生图和 $512\times512$ 文生图。图 1 的文生图例子对应附录 C 的九条提示词。[论文第 1 页](https://arxiv.org/pdf/2602.02493v2#page=1) · [附录 C 提示词](https://arxiv.org/pdf/2602.02493v2#page=16)

[![图 1。PixelGen 生成的文生图拼图，有穿衣小猫、熊猫、灯泡里的狐狸和阳台上的人物等。](/pixelgen/fig1-teaser.png)](/pixelgen/fig1-teaser.png)

<p class="note-caption">图 1 · v2 第 1 页。作者报告文生图训练合计约 6 天，使用 8 张 H800。</p>

潜空间扩散先用变分自编码器（VAE）把图压缩，再在压缩后的表示里学去噪。最终的细节取决于 VAE 保留和还原了什么。JiT 去掉这一步，让 Transformer 直接预测干净 RGB 图。PixelGen 追问的是 <mark class="hl-key">预测目标换成了图像，监督还只是逐像素误差吗？</mark> 逐像素比较会等量对待纹理、结构和不容易察觉的像素变化，作者用这个差异解释 JiT 样本偏糊。已有潜空间工作也用过感知损失，PixelGen 的贡献是把两种互补的感知监督接到像素空间的图像预测上，并选择合适的噪声区间施加监督。[论文 §1–2](https://arxiv.org/pdf/2602.02493v2#page=1)

[![图 2。左图是 VAE 编解码的潜空间扩散，中图是带 LPIPS 和 P-DINO 的像素扩散，右图比较无 CFG 的 ImageNet FID 与训练轮数。](/pixelgen/fig2-motivation.png)](/pixelgen/fig2-motivation.png)

<p class="note-caption">图 2 · v2 第 2 页。中间两条感知支路只在训练时接到预测图，右图的 5.11 对应无 CFG 的 80 epoch 结果。</p>

两条感知支路各看一种误差。**LPIPS** 用冻结的 VGG 特征看局部纹理，**P-DINO** 用冻结的 DINOv2 末层 patch 特征看物体和布局。**噪声门控**等到输入噪声降下来再启用两项损失，缓解覆盖率下降。最终保留 JiT 的单阶段 RGB 生成路径，ImageNet-256 无 CFG 的 FID 达到 5.11，GenEval 总分达到 0.79。[论文 §1、表 2 和表 4](https://arxiv.org/pdf/2602.02493v2#page=2)

## 2. 方法 · Pipeline 与公式

[![图 4。右下从带噪图到预测干净图和流匹配误差，右上把预测图与同一张真值图分别经 DINO 和 VGG 计算特征误差。左侧示意三种监督给预测带来的区别。](/pixelgen/fig4-pipeline.png)](/pixelgen/fig4-pipeline.png)

<p class="note-caption">图 4 · v2 第 5 页。沿右图下方走主干，再沿上方看并行的感知损失。门控和 REPA 由正文式 (6)、式 (9) 补全。</p>

从右图左下开始。训练时取一张干净 RGB 图 $x$、一个随机时间 $t$ 和一份同尺寸噪声，混出带噪图 $x_t$。DiT 把像素 patch 编成 token，结合时间和类别或文本条件，输出拼回同尺寸的预测图 $x_\theta$。这张预测图一边转成速度，与训练目标速度计算流匹配损失，一边与**同一张**真值图分别进 VGG 和 DINOv2 比特征。REPA 另取 DiT 的中间 token 对齐真图特征。几个损失共同更新去噪器，感知编码器冻结。采样时从纯噪声起步，每步只调用去噪器并用求解器更新 RGB 状态。 [论文 §3.1、图 4、附录 D](https://arxiv.org/pdf/2602.02493v2#page=4)

### 2.1 像素预测和流匹配 · 公式 (1)–(5)

式 (1) 定义去噪器的接口。$\theta$ 是网络参数，$c$ 是类别标签或文本表示，$x_t$ 是当前像素状态。$x_\theta$ 是网络在当前噪声强度下对干净图的估计，形状和 $x_t$ 一样。

$$
x_\theta = \operatorname{net}_{\theta}(x_t,t,c). \tag{1}
$$

式 (2) 给出训练时怎样得到 $x_t$。$x$ 是真图，$\epsilon\sim\mathcal N(0,I)$ 是同尺寸标准高斯噪声。$t\in[0,1]$ 是真图占比，$t=0$ 是纯噪声，$t=1$ 是干净图。

$$
x_t=tx+(1-t)\epsilon. \tag{2}
$$

式 (3) 把预测图换算成速度。先求从当前状态到预测终点的像素差，再除以剩余时间 $1-t$。式 (4) 用真实终点做同样计算。在线性路径上真速度恒为 $x-\epsilon$。

$$
v_\theta = \frac{x_\theta-x_t}{1-t}. \tag{3}
$$

$$
v = \frac{x-x_t}{1-t}=x-\epsilon. \tag{4}
$$

式 (5) 对速度误差的平方范数取期望。$\mathbb E_{t,x,\epsilon}$ 对时间、训练图和噪声平均。右边说明同一个速度损失也可看成按剩余时间缩放的图像误差，同一时间下各像素采用相同权重。$t$ 越接近 1，原式的误差缩放越强。附录 B 的实际配置将分母下限设为 0.05，代码在训练时对预测与目标的分母均做 `clamp_min(t_eps)`，并对张量的平方误差取均值。 [论文 §3.1、表 6](https://arxiv.org/pdf/2602.02493v2#page=4) · [线性调度器](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/src/diffusion/flow_matching/scheduling.py#L6-L14) · [时间采样及 FM](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/src/diffusion/flow_matching/training_repa_JiT_LPIPS_DINO_NoiseGating.py#L130-L161)

$$
\mathcal{L}_{\text{FM}} =
\mathbb{E}_{t,x,\epsilon}\left\|v_\theta-v\right\|^2
=\mathbb{E}_{t,x,\epsilon}\left\|\frac{x_\theta-x}{1-t}\right\|^2. \tag{5}
$$

**代码中的输入输出。** ImageNet loader 同时提供归一化到 $[-1,1]$ 的 RGB、类别索引和保留在 $[0,1]$ 的 `raw_image`。Lightning 通过统一字段 `vae` 调用 `PixelAE`，其默认缩放为 1、偏移为 0，输入和输出都保持像素形态。类别版本把时间嵌入与类别嵌入相加，若配置了 in-context token 则在指定层插入类别 token，末层去掉类别 token 后拼回 RGB。文生图版本把冻结的 Qwen3-1.7B 文本序列交给可训练的文本细化块，图像序列在 DiT 中读取文本条件，最后 `unpatchify`。 [ImageNet 数据项](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/src/data/dataset/imagenet.py#L66-L100) · [Lightning 调用](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/src/lightning_model.py#L132-L159) · [PixelAE](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/src/models/autoencoder/pixel.py#L4-L12) · [类别 JiT](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/src/models/transformer/JiT.py#L528-L581) · [Qwen3 编码](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/src/models/conditioner/qwen3_text_encoder.py#L8-L30) · [文本 JiT](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/src/models/transformer/JiT_T2I.py#L337-L373)

### 2.2 总损失与 REPA · 公式 (6)

式 (6) 把 FM、两个图像感知项和 REPA 相加。$\lambda_1$ 和 $\lambda_2$ 是感知损失系数，默认分别为 0.1、0.01。$g(t)$ 只控制 LPIPS 和 P-DINO。提高两个感知系数会加大相应特征误差在训练中的权重。

$$
\mathcal{L} = \mathcal{L}_{\text{FM}}
 + \lambda_1 g(t)\mathcal{L}_{\text{LPIPS}}
 + \lambda_2 g(t)\mathcal{L}_{\text{P-DINO}}
 + \mathcal{L}_{\text{REPA}}. \tag{6}
$$

**REPA 对齐网络里面的表示，P-DINO 对齐网络输出的图像。** REPA（表示对齐）在 JiT 对照组和 PixelGen 默认组都有。论文未单列 REPA 公式。公开实现用 `align_layer: 8` 取中间图像 token，经可训练的三层 MLP 投影到 DINOv2 的宽度 768，再与冻结编码器的真图 patch token 比余弦。代码中 REPA 系数 `feat_loss_weight` 默认为 0.5，真图 DINO 特征由两项对齐损失共用。反向传播经特征误差回到 `pred_img` 及去噪器，REPA 梯度也更新投影 MLP。 [论文 §3.1、附录 D](https://arxiv.org/pdf/2602.02493v2#page=4) · [L 配置](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/configs_c2i/PixelGen_Large.yaml#L68-L85) · [冻结和投影](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/src/diffusion/flow_matching/training_repa_JiT_LPIPS_DINO_NoiseGating.py#L31-L90) · [REPA 对齐与汇总](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/src/diffusion/flow_matching/training_repa_JiT_LPIPS_DINO_NoiseGating.py#L147-L184)

### 2.3 LPIPS · 局部纹理 · 公式 (7)

学习式感知图块相似度（LPIPS）把预测图和真图各送过同一个冻结 VGG。$l$ 遍历特征层，$f_{\text{VGG}}^l$ 是第 $l$ 层特征图，$w_l$ 是该层学得的通道权重，$\odot$ 表示逐通道加权。对同位置的特征作差，按论文简写加权后取平方范数，最后对层求和。不同图像即使逐像素误差相近，边缘和纹理不同也会使这些特征的距离不同。原式省略特征归一化与空间平均。仓库实际调用冻结的 `lpips.LPIPS(net='vgg')`，两个输入为 `pred_img` 和 `x`。 [论文 §3.2](https://arxiv.org/pdf/2602.02493v2#page=5) · [初始化](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/src/diffusion/flow_matching/training_repa_JiT_LPIPS_DINO_NoiseGating.py#L64-L69) · [损失调用与规约](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/src/diffusion/flow_matching/training_repa_JiT_LPIPS_DINO_NoiseGating.py#L117-L128)

$$
\mathcal{L}_{\text{LPIPS}} =
\sum_l\left\|w_l\odot\left(f_{\text{VGG}}^l(x_\theta)-f_{\text{VGG}}^l(x)\right)\right\|_2^2. \tag{7}
$$

### 2.4 P-DINO · 高层语义 · 公式 (8)

冻结的 DINOv2-B 分别编码预测图和真图。$\mathcal P$ 是 patch 位置集合，$f_{\text{DINO}}^p$ 是位置 $p$ 的特征向量。每个预测 token 和同位置真图 token 做余弦相似度，取 $1-\cos$ 作为误差，再用 $|\mathcal P|$ 对所有位置平均。余弦比较特征方向，末层 patch token 已经吸收跨位置上下文，因此逐位置对齐也能约束物体与场景布局。默认用第 12 层，公开代码以零起始的 `dino_layers=[11]` 取特征，不取 CLS token。代码先将预测图从训练图像的标度映射到 $[0,1]$ 对应的标度，再做 ImageNet 归一化和双三次缩放。缩放使 DINO 的 14 像素 patch 网格对齐生成器的 16 像素 patch 网格，例如 $256\times256$ 的 RGB 图缩成 $224\times224$，两边各有 $16\times16$ 个 patch。 [论文 §3.3、表 5e](https://arxiv.org/pdf/2602.02493v2#page=5) · [DINOv2-B/14 与预处理](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/src/models/encoder.py#L18-L50) · [层选择、余弦与输入图像](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/src/diffusion/flow_matching/training_repa_JiT_LPIPS_DINO_NoiseGating.py#L83-L115) · [预测图特征调用](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/src/diffusion/flow_matching/training_repa_JiT_LPIPS_DINO_NoiseGating.py#L155-L177)

$$
\mathcal{L}_{\text{P-DINO}} = \frac{1}{|\mathcal{P}|}
\sum_{p\in\mathcal{P}}\left(1-\cos\bigl(f_{\text{DINO}}^p(x_\theta), f_{\text{DINO}}^p(x)\bigr)\right). \tag{8}
$$

### 2.5 噪声门控 · 公式 (9) 与附录 A

预测还很模糊时，干净图里有些细节难以从当前输入恢复。作者把两个感知项同时关掉，等输入进入低噪声区间再开启。$\mathbf{1}[\cdot]$ 是指示函数，$\tau=0.3$ 时 $t\ge 0.3$ 取 1，其余取 0。这个阈值切的是时间轴，实际启用的样本比例取决于时间采样分布。FM 路径、REPA 和推理算法照常执行。 [论文 §3.4](https://arxiv.org/pdf/2602.02493v2#page=6)

$$
g(t)=\mathbf{1}\left[t\ge\tau\right]. \tag{9}
$$

[![图 6。左列展示干净目标和不同时间的模糊预测，中、右是各损失的输出梯度范数和感知项相对流匹配项的范数比。](/pixelgen/fig6-noise-gradients.png)](/pixelgen/fig6-noise-gradients.png)

<p class="note-caption">图 6 · v2 第 14 页。横轴越往左噪声越强。看中图的绝对大小，再看右图感知梯度在高噪声区间相对于 FM 梯度的大小。</p>

附录 A 用表 1 训练好的 JiT 在 50,000 张 ImageNet 图上做诊断。均匀扫 $[0,1]$ 上的时间点，重复式 (2) 加噪和式 (1) 预测。每个损失对 $x_\theta$ 求梯度，先取每条梯度的 $\ell_2$ 范数再对样本平均，同时比较感知梯度与 FM 梯度的范数之比。图中 $t=0.1$、$0.2$ 的预测明显模糊，且较小 $t$ 上感知梯度及其相对 FM 的比例偏大。诊断提供了门控的动机，覆盖率变化由 §4 的阈值消融测量。图中用 $g$ 表示对预测图的梯度，与式 (9) 的门值无关。图 6b、6c 的标签分别写作 $\|\mathbb E[g]\|$ 和 $\|\mathbb E[g_{\mathrm{perc}}]\|/\|\mathbb E[g_{\mathrm{fm}}]\|$，把范数写在期望外，与附录文字描述的先取范数再平均有出入。 [论文附录 A](https://arxiv.org/pdf/2602.02493v2#page=14)

**公开代码的门控有两种行为。** 代码用 timeshift 之后的 $t$ 建立每样本掩码，仍对整批提取特征。LPIPS 先用掩码筛选，再按命中数归一化。P-DINO 分支的余弦相似度为 `[B, N]`，掩码被改成 `[B, 1, 1]`，相乘广播成 `[B, B, N]`。只要批里至少一张图通过门控，后续平均和归一化就得到整批的 P-DINO 均值，高噪声样本也会贡献该项梯度。全批未命中时 LPIPS 为零，P-DINO 值为 1 且没有梯度。这个差异来自固定提交源码的张量规约。论文未提供表 5 的原始训练日志来校对当时的实现。 [掩码与汇总](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/src/diffusion/flow_matching/training_repa_JiT_LPIPS_DINO_NoiseGating.py#L160-L184) · [LPIPS 与 P-DINO 规约](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/src/diffusion/flow_matching/training_repa_JiT_LPIPS_DINO_NoiseGating.py#L100-L128) · [DINOv2 的 patch token 输出](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/dinov2/models/vision_transformer.py#L301-L327)

### 2.6 附录 B、D · 时间采样、梯度平衡与生成

附录 B 给出类别生图的 logit-normal 时间采样。先取均值为 $-0.8$、标准差为 $0.8$ 的正态变量，再通过 sigmoid 得到取值在 0 到 1 之间的时间。表 6 也给出三种配置共用的时间分布与分母下限。算法 1 按式 (1)–(9) 串起一次训练步。仓库用 `base_t` 实现上述采样，再交给 `time_shift_fn`。 [论文附录 B、算法 1](https://arxiv.org/pdf/2602.02493v2#page=15) · [代码时间变换与采样](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/src/diffusion/flow_matching/training_repa_JiT_LPIPS_DINO_NoiseGating.py#L27-L28) · [采样和训练步骤](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/src/diffusion/flow_matching/training_repa_JiT_LPIPS_DINO_NoiseGating.py#L130-L153)

$$
\operatorname{logit}(t)\sim\mathcal{N}(-0.8,0.8^2).
$$

论文说 XL 训练过 80 epoch 后用 autograd 平衡 FM 与感知梯度，未给权重公式。公开 Trainer 在 `global_step` 达到 400000 后，每 50 步对末层 `linear.weight` 分别求 FM 和加权感知项的梯度。它取两者范数之比，分母加 `1e-4`，裁到 `[0, 100]` 并截断梯度，以旧值占 0.8 的移动平均更新感知项乘数。其余训练步沿用缓存值，REPA 不参与计算这个比值。 [论文附录 B.2](https://arxiv.org/pdf/2602.02493v2#page=15) · [代码梯度范数](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/src/diffusion/flow_matching/training_repa_JiT_LPIPS_DINO_NoiseGating.py#L90-L98) · [更新频率及应用](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/src/diffusion/flow_matching/training_repa_JiT_LPIPS_DINO_NoiseGating.py#L176-L184)

算法 2 给的是未编号的 Euler 更新。$x_t$ 是当前样本，$t_{\mathrm{next}}$ 是下一个更干净的时间点，$v_\theta$ 来自式 (3)。从纯高斯噪声起步，用当前速度乘时间间隔，逐步推进到 $t=1$。推理的 CFG（无分类器引导）在代码中比较有条件和无条件速度，并用 guidance scale 放大差异，scale 为 1 时输出有条件预测。 [论文算法 2](https://arxiv.org/pdf/2602.02493v2#page=16) · [Euler 单步和 JiT 速度换算](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/src/diffusion/flow_matching/sampling.py#L151-L195) · [CFG 合成](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/src/diffusion/base/guidance.py#L3-L6)

$$
x_{t_{\mathrm{next}}}=x_t+(t_{\mathrm{next}}-t)v_\theta.
$$

三种论文配置分别用 50 步 Euler、50 步 Heun 和 25 步二阶 Adams。Euler 直接推进。公开 XL 的 `exact_henu: true` 每个非末步先预测 Euler 落点，再评估落点速度，用两次速度的平均来修正，最后一步仍用单次速度推进。XXL 推理保留最近的速度预测，用预计算系数组合速度来跨一步，起步时只使用已获得的速度。附录只有 Euler 方程，Heun、Adams 和时间重排的具体计算可沿代码核查。 [表 6](https://arxiv.org/pdf/2602.02493v2#page=15) · [Euler 更新函数](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/src/diffusion/flow_matching/sampling.py#L11-L15) · [XL 采样配置](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/configs_c2i/PixelGen_XL.yaml#L87-L99) · [Heun](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/src/diffusion/flow_matching/sampling.py#L484-L522) · [Adams](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/src/diffusion/flow_matching/adam_sampling.py#L148-L208)

<p class="note-caption">表 6 · v2 第 15 页。论文的 L、XL、XXL 架构及训练和采样配置。</p>

[![表 6。列出三种 PixelGen 的宽度、深度、参数量、batch、优化器以及采样步数。](/pixelgen/table6-config.png)](/pixelgen/table6-config.png)

::: warning 论文与公开配置的差别
论文表 6 的 L 深度为 22，公开 L YAML 设为 24。论文表 6 的训练学习率统一写 $10^{-4}$，公开的 `sft_res512.yaml` 单列 $10^{-5}$。同一 SFT 配置的二阶 Adams 与 25 步、scale 4.0、timeshift 3.0 对得上，但 YAML 未设置 CFG 区间，求解器默认用 $(0,1)$，论文表 6 写有引导时使用 $[0.1,0.9]$。论文正文/附录以新增阶段步数记文生图训练，仓库 512 预训练和 SFT 的 `max_steps` 分别为 300000、360000，并沿用上一阶段的 checkpoint 入口。这些配置值不足以确认表 4 评测的实际运行参数。 [论文 §4.3、表 6](https://arxiv.org/pdf/2602.02493v2#page=15) · [L 配置](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/configs_c2i/PixelGen_Large.yaml#L47-L62) · [512 预训练配置](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/configs_t2i/pretraining_res512.yaml#L1-L24) · [SFT 上限](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/configs_t2i/sft_res512.yaml#L1-L24) · [SFT 求解器和优化器](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/configs_t2i/sft_res512.yaml#L83-L103) · [Adams 的默认区间](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/src/diffusion/flow_matching/adam_sampling.py#L124-L146)
:::

## 3. 对比实验

ImageNet-256 给类别标签，检查生成图的**分布**。FID（↓）比较真实图和样本的 Inception 特征分布。IS（↑）看单张样本的分类置信与整批预测类别的多样性。Precision（↑）衡量样本落在真实图像特征分布附近的比例，Recall（↑）衡量样本覆盖真实图像特征分布的程度。公开评测配置采样 50,000 张并采用 ADM 的评测工具。无 CFG 时模型仍看类别，只关闭额外引导。 [论文 §4](https://arxiv.org/pdf/2602.02493v2#page=6) · [XL 评测配置](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/configs_c2i/PixelGen_XL.yaml#L119-L137) · [评测工具说明](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/README.md#L92-L95)

### 3.1 同预算对照 · ImageNet-256、200K 步、无 CFG

<p class="note-caption">表 1 · v2 第 7 页。对比潜空间与像素方法的训练开销、逐图推理时间和生成指标。† 表示训练时在线执行 VAE 编码。</p>

[![表 1。ImageNet-256 无引导对照，列出 DiT、REPA、DDT、PixNerd、PixelFlow、DeCo、JiT 和 PixelGen 的训练、推理和质量指标。](/pixelgen/table1-controlled.png)](/pixelgen/table1-controlled.png)

作者用 ImageNet $256\times256$、DiT-L 量级骨干、200K 步、全局 batch 256、AdamW 固定学习率 $10^{-4}$，在 8 张 H800 上训练。大部分模型配 REPA，DiT-L/2 和 PixelFlow-L/4 例外。推理默认 50 步 Euler、timeshift 1.0、无 CFG，附录 B.1 注明 PixelFlow 需 100 步。潜空间基线另外需要 86M 参数的 VAE，方法间的 patch 粒度和结构仍有区别。**最直接的对照是 JiT-L/16 + REPA**，它和 PixelGen-L/16 共用骨干、patch 大小和训练设置。 [论文 §4.1、表 1、附录 B.1](https://arxiv.org/pdf/2602.02493v2#page=7)

这组对照里，PixelGen 让 FID 从 **23.67 降到 7.53**，IS 从 64.1 升到 131.7，precision 从 0.55 升到 0.72，recall 从 0.63 降到 0.60。潜空间的 DDT-L/2 和 REPA-L/2 分别是 10.00 和 16.14，DDT-L/2 的 recall 仍较高（0.65）。每步时间从 0.19 秒增至 0.20 秒，显存从 29.5 GB 增至 33.9 GB，推理同为 0.32 秒/张。表中的 100K 行是 PixelGen 中途成绩，5.5 小时训练到 FID 10.50。 [论文表 1](https://arxiv.org/pdf/2602.02493v2#page=7)

### 3.2 类别生图 · XL 结果和 CFG 口径

PixelGen-XL/16 为 676M。作者用 50 步 Heun、timeshift 2.0，开启 CFG 时 scale 2.25、引导区间 $(0.1,0.9)$。无 CFG 表使用 80 epoch 权重，有 CFG 表使用 160 epoch 权重。两表因此不能拿来单独估计引导的作用。表 2 的潜空间结果用 250 步 Euler，跨论文的训练轮数、骨干和采样开销各异。 [论文 §4.2、附录 B.2](https://arxiv.org/pdf/2602.02493v2#page=7) · [无 CFG 配置](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/configs_c2i/PixelGen_XL_without_CFG.yaml#L87-L99) · [有 CFG 配置](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/configs_c2i/PixelGen_XL.yaml#L87-L99)

<p class="note-caption">表 2 · v2 第 8 页。类别生图，无 CFG。PixelGen 使用 80 epoch 权重。</p>

[![表 2。无引导 ImageNet-256 类别生图表，PixelGen 的 FID、IS、precision、recall 为 5.11、159.2、0.72、0.63。](/pixelgen/table2-no-cfg.png)](/pixelgen/table2-no-cfg.png)

无 CFG 时，PixelGen 的 FID **5.11** 低于同表的 MaskDiT 5.69、REPA-XL/2 5.90（800 epoch）、DDT-XL/2 6.62（同为 80 epoch）和 DeCo-XL/16 14.88（320 epoch）。REPA 的 recall 更高（0.69 对 0.63），MaskDiT 的 IS 和 precision 更高（177.9、0.74 对 159.2、0.72）。 [论文表 2](https://arxiv.org/pdf/2602.02493v2#page=8)

<p class="note-caption">表 3 · v2 第 8 页。类别生图，使用 CFG。PixelGen 使用 160 epoch 权重。</p>

[![表 3。有引导的类别生图表，PixelGen FID 为 1.83，REPA-XL/2 的长期训练结果为 1.42。](/pixelgen/table3-cfg.png)](/pixelgen/table3-cfg.png)

有 CFG 时，PixelGen 的 FID **1.83** 低于同表的 JiT-H/16（1.86，600 epoch）和 DeCo-XL/16（1.90，320 epoch），高于 MDT（1.79）和 REPA-XL/2（1.42，800 epoch）。PixelGen 的 IS 为 293.6，precision 为 0.79，recall 为 0.63。作者认为 CFG 与感知损失都可能压低覆盖率，但论文没有在同一个 checkpoint 上做两者交互的消融。 [论文 §4.2、表 3](https://arxiv.org/pdf/2602.02493v2#page=7)

[![图 5。PixelGen 在 ImageNet-256 有引导时生成的动物、交通工具、风景和食物。](/pixelgen/fig5-imagenet.png)](/pixelgen/fig5-imagenet.png)

<p class="note-caption">图 5 · v2 第 6 页。类别样例，可以看动物的毛发与轮廓，以及物体轮廓是否符合类别。</p>

[![图 8。附录的有引导 ImageNet-256 类别样例，包含犬猫、农产品和交通工具。](/pixelgen/fig8-imagenet-more.png)](/pixelgen/fig8-imagenet-more.png)

<p class="note-caption">图 8 · v2 第 18 页。附录样例的 CFG scale 为 3.0，表 3 的评测设置为 2.25。</p>

### 3.3 文生图 · BLIP3o 与 GenEval

PixelGen-XXL/16 的扩散模型为 1.1B。论文用 BLIP3o 约 3600 万张预训练图像和约 6 万条高质量指令微调样本。初始化后依次在 $256\times256$ 预训练 200K 步（全局 batch 1536）、在 $512\times512$ 继续预训练 80K 步（batch 512），再在 BLIP3o-60k 用 $512\times512$ 微调 40K 步。文本由冻结的 Qwen3-1.7B 编码。训练用梯度裁剪，整体报告为 8 张 H800 约 6 天。GenEval 评测图片为 $512\times512$，论文采样设置为 25 步二阶 Adams、CFG 4.0。 [论文 §4.3、附录 B.3](https://arxiv.org/pdf/2602.02493v2#page=8)

GenEval 用物体检测与属性检查衡量提示词遵循。六项是单物体、双物体、计数、颜色、相对位置、颜色和对象的绑定。Overall（↑）汇总这六项的通过率。公开配置用 553 条提示词，每条生成 4 张，共 2212 张。它测的是构图和属性等指定条件，成图的纹理和多样性由其他证据衡量。 [论文表 4](https://arxiv.org/pdf/2602.02493v2#page=8) · [仓库评测配置](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/configs_t2i/sft_res512.yaml#L119-L136) · [提示词文件](https://github.com/Zehong-Ma/PixelGen/blob/7b94115d6f14d1c4ce0fe7a17a06351934ef2d4a/evaluations/geneval/evaluation_metadata.jsonl)

<p class="note-caption">表 4 · v2 第 8 页。GenEval 的六类测试和总分。参数列只计扩散模型。</p>

[![表 4。PixelGen 的单物体 0.99、双物体 0.88、计数 0.59、颜色 0.90、位置 0.70、颜色绑定 0.70，总分 0.79。](/pixelgen/table4-geneval.png)](/pixelgen/table4-geneval.png)

PixelGen 的总分 **0.79** 高于 PixNerd-XXL/16 的 0.73、PixelFlow-XL/4 的 0.60、FLUX.1-dev 的 0.67，略低于 OmniGen2 的 0.80。与 PixNerd 相比，计数由 0.44 到 0.59、颜色绑定由 0.53 到 0.70，位置一项为 0.70 对 0.71。FLUX.1-dev 的计数 0.79 仍更高。对比系统的数据、预算、参数量及采样设置不同，表 4 支持低成本像素管线可以做到这一分数。文生图未单独消融感知损失。 [论文 §4.3、表 4](https://arxiv.org/pdf/2602.02493v2#page=8)

[![图 7。512 分辨率的文生图样例，第一行展示带中英文对照的长城、青花瓷人物、熊猫和冰晶龙。](/pixelgen/fig7-bilingual.png)](/pixelgen/fig7-bilingual.png)

<p class="note-caption">图 7 · v2 第 17 页。原图展示不同语言提示词的样例，论文未报告按语言拆分的量化结果。</p>

## 4. 消融实验

<p class="note-caption">表 5 · v2 第 9 页。和表 1 相同的 ImageNet-256、200K 步、无 CFG 协议，蓝底指默认配置。</p>

[![表 5。六张消融子表依次比较损失、LPIPS 权重、P-DINO 权重、REPA、DINO 特征层和门控阈值。](/pixelgen/table5-ablation.png)](/pixelgen/table5-ablation.png)

### 4.1 LPIPS、P-DINO 和门控各带来什么

<p class="note-caption">表 5a 摘录 · 四行组件累加实验，保留原表四项指标。</p>

| 训练设置（累加） | FID ↓ | IS ↑ | Precision ↑ | Recall ↑ |
| --- | ---: | ---: | ---: | ---: |
| JiT 基线，含 REPA | 23.67 | 64.13 | 0.55 | 0.63 |
| 加 LPIPS | 10.00 | 113.16 | 0.70 | 0.59 |
| 再加 P-DINO | 7.46 | 137.95 | 0.73 | 0.58 |
| 再加噪声门控 | 7.53 | 131.70 | 0.72 | 0.60 |

[![图 3。左侧用金鱼和鹰对比 JiT、加入 LPIPS、再加入 P-DINO 的样本，右侧画真实样本、JiT 和带两项感知损失的径向功率谱。](/pixelgen/fig3-perceptual-ablation.png)](/pixelgen/fig3-perceptual-ablation.png)

<p class="note-caption">图 3 · v2 第 3 页。左图三列对应表 5a 前三行。右图横轴为归一化径向频率，纵轴为对数尺度的径向功率，统计用 50,000 个样本。</p>

图 3a 中，加入 LPIPS 后羽毛和水底纹理更清晰。再加 P-DINO，鱼身轮廓、鹰嘴和头部结构更连贯。图 3b 的红线在所示频段更接近真图黑线，但仍有距离。径向功率谱把同频率半径上的能量汇总，可反映不同尺度的变化强度，与语义和覆盖率指标互补。表 5a 中，两项感知损失连加时 FID 降到 7.46，recall 同时从 0.63 降到 0.58。门控回收了部分覆盖率（0.60），代价是 FID 微升至 7.53、precision 微降至 0.72。表 5a 测到的是 P-DINO 加在 LPIPS 上的增益，未报告单独使用 P-DINO 的一行。 [论文图 3、表 5a](https://arxiv.org/pdf/2602.02493v2#page=3)

### 4.2 权重、编码层与门控阈值

- **LPIPS 权重（表 5b）。** 系数按 0.05、0.1、0.5、1.0 扫描，对应 FID 为 10.89、10.00、9.36、10.12，recall 为 0.61、0.59、0.58、0.57。默认 0.1 在保真与覆盖之间取折中。
- **P-DINO 权重（表 5c）。** 0.005、0.01、0.02、0.04 的 FID 依次为 8.11、7.46、6.84、6.62，recall 为 0.59、0.58、0.57、0.57。论文选择 0.01，并未取 FID 最低的点。
- **能否与 REPA 一起用（表 5d）。** 取消 REPA 后，基线 34.85，PixelGen 11.81。加回 REPA 后分别是 23.67 和 7.53。两种设置都支持加感知监督，且 PixelGen 仍能从 REPA 得益。
- **P-DINO 用哪一层（表 5e）。** 第 6、9、12 层各自的 FID 为 12.65、10.01、7.46，合用三层是 10.01，四行 recall 均为 0.58。末层在测试设置下最好。跨层监督可能互相干扰是作者的解释，表中只检验了这几种选层。
- **何时开启感知项（表 5f）。** $\tau=0$ 和 0.1 的 FID 分别为 7.46 和 7.42，recall 同为 0.58。默认 0.3 的 FID 为 7.53、recall 为 0.60。继续提高到 0.6，recall 保持 0.60，FID 升至 10.72、IS 降至 109.50。表 5f 的 0.3 行报告 IS 131.71，表 5a 和 5d 的默认行写 131.70。 [论文表 5](https://arxiv.org/pdf/2602.02493v2#page=9)

表 5b、5c、5e 的蓝底默认行数值分别与表 5a 的未门控行一致。它们提供单因素趋势，最终默认值还要结合门控后的结果理解。把表 5f 和附录 A 的图 6 一起看，高噪声区间的感知梯度偏大，移除这一段监督后在此实验中改善了覆盖率。论文没有在更高分辨率文生图上重复这些消融，也没有报告多次运行的误差条。 [论文表 5](https://arxiv.org/pdf/2602.02493v2#page=9) · [附录 A](https://arxiv.org/pdf/2602.02493v2#page=14) · [Checklist](https://arxiv.org/pdf/2602.02493v2#page=22)

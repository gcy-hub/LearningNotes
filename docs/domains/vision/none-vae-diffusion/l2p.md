---
type: paper
tags: ['Diffusion', 'DiT', 'Flow Matching', 'VAE', 'T2I', 'Efficiency']
status: reading
summary: 'To address this, we propose the Latent-to-Pixel (L2P) transfer paradigm, an efficient framework that directly harnesses the rich knowledge of pre-trained LDMs to build powerful pixel-space models.'
models: ['L2P', 'Z-Image-Turbo']
---

# L2P: Unlocking Latent Potential for Pixel Generation

> **参考来源** · Zhennan Chen、Junwei Zhu、Xu Chen、Jiangning Zhang、Jiawei Chen、Zhuoqi Zeng、Wei Zhang、Chengjie Wang、Jian Yang、Ying Tai。[arXiv:2605.12013v1（2026-05-12）](https://arxiv.org/abs/2605.12013v1) · [论文 PDF](https://arxiv.org/pdf/2605.12013v1) · [作者项目页](https://nju-pcalab.github.io/projects/L2P/) · [官方 1K 代码 `fea0d8f`](https://github.com/TencentYoutuResearch/T2I-L2P/tree/fea0d8f9852dfded83e39d0035f51733f5e58f6e) · [作者发布的高分辨率扩展 `91e3522`](https://github.com/HaojunChen663/PixVerve-95K/tree/91e352266128ff00af8ddf275b88c0826ff6f76f/L2P-ZImage-HR)。图表裁自 arXiv v1，沿用原编号及 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 许可。
>
> **精读进度**
>
> - 🔄 §1 引言 · 任务、动机和贡献
> - 🔄 §2 方法 · Pipeline 与公式
> - 🔄 §3 对比实验
> - 🔄 §4 消融实验

::: tip 发表信息
- **预印本首发**　2026 年 5 月 12 日（[arXiv v1](https://arxiv.org/abs/2605.12013v1)）
- **会议录用**　NeurIPS 2026 Poster（[官方会议议程](https://neurips.cc/virtual/2026/poster/153588)）

**BibTeX**

```bibtex
@inproceedings{chen2026l2p,
    author    = {Chen, Zhennan and Zhu, Junwei and Chen, Xu and Zhang, Jiangning and Chen, Jiawei and Zeng, Zhuoqi and Zhang, Wei and Wang, Chengjie and Yang, Jian and Tai, Ying},
    title     = {{L2P}: Unlocking Latent Potential for Pixel Generation},
    booktitle = {Neural Information Processing Systems},
    year      = {2026},
    url       = {https://neurips.cc/virtual/2026/poster/153588}
}
```
:::

## 1. 引言 · 任务、动机和贡献

**L2P 做的是文生图模型迁移。** 它以预训练的潜空间扩散模型（LDM）为起点，让迁移后的模型从 RGB 噪声直接生成 RGB 图像。推理时输入 prompt 和像素噪声，迁移时继承的是源模型的权重和训练目标，也用源模型生成的图像作为 1K 训练数据。 [论文摘要、§1](https://arxiv.org/pdf/2605.12013v1#page=1)

![图 1 示意图。红线在预训练 latent 空间中起步，再过渡到像素流形。像素流形上的灰线表示从头训练的路径。](/l2p/fig1-teaser.png)

<p class="note-caption">图 1（p. 1）· 红线表示从预训练模型迁移，灰线表示从头训练。曲面与轨迹是概念示意。</p>

[论文原图](https://arxiv.org/pdf/2605.12013v1#page=1)

VAE 压缩大幅缩减了去噪的计算量，但会丢掉部分高频细节，高分辨率解码还会占用大量显存。直接在像素空间从头训练可以省去 VAE，代价则是重新学习成熟 LDM 已经掌握的构图、物体关系和文字渲染。L2P 把这笔成本变成一个适配问题。<mark class="hl-key">保留 DiT 主干的序列处理能力，只改换输入输出接口并微调主干两端。</mark> [论文 §1、§3.3](https://arxiv.org/pdf/2605.12013v1#page=2)

- **适配结构。** 用大 RGB patch 维持源 DiT 的图像 token 网格，冻结中间层，用轻量 U-Net 式 Detailer Head 输出像素速度。 [论文 §3.3](https://arxiv.org/pdf/2605.12013v1#page=5)
- **适配数据。** 1K 实验用 8 张 GPU，以 Z-Image-Turbo 合成的 20k 张图做迁移，DPG-Bench 为 86.00，源模型为 84.86。 [论文 §4.1–4.2、表 1](https://arxiv.org/pdf/2605.12013v1#page=6)
- **提高分辨率。** 4K 用更大的 patch 和更偏向强噪声的调度，训练数据改用 UltraHR-100K。这样保持主干序列长度，同时去掉推理末端的 VAE 解码。 [论文 §3.4–4.1](https://arxiv.org/pdf/2605.12013v1#page=5)

## 2. 方法 · Pipeline 与公式

![图 3。带噪 RGB 一路切成 patch 进入 DiT，另一路直达 Detailer Head。文本编码进 DiT，DiT 的图像特征进入 Detailer Head，火焰和雪花标记可训练块与冻结块。](/l2p/fig3-l2p-pipeline.png)

<p class="note-caption">图 3（p. 5）· 沿蓝线看原尺寸 noisy RGB 支路，沿图中间看 patch token 和文本特征。两路在 Detailer Head 中汇合。</p>

[论文原图](https://arxiv.org/pdf/2605.12013v1#page=5)

以图里的鹦鹉为例。训练时，同一条 prompt 对应的合成 RGB 图先加噪成 $\mathbf{x}_t$。一条支路把 $\mathbf{x}_t$ 切成 $16\times16$ patch，展平并投影成 DiT 图像 token。文本编码器提供 prompt 特征，时间步调节 DiT。另一条支路把原尺寸的 $\mathbf{x}_t$ 交给 Detailer Head。这个头把 noisy RGB 的局部特征和 DiT 输出的图像特征拼在一起，返回与 $\mathbf{x}_t$ 同尺寸的像素速度场。训练用它对齐式 (5) 的目标，梯度经 Detailer Head 和主干传给选中的可训练参数。推理从全尺寸 RGB 高斯噪声开始，反复预测速度并更新图像，图右的彩色鹦鹉对应多步积分后的成图。 [论文 §3.3、附录 A](https://arxiv.org/pdf/2605.12013v1#page=5) · [1K 采样与像素输出](https://github.com/TencentYoutuResearch/T2I-L2P/blob/fea0d8f9852dfded83e39d0035f51733f5e58f6e/diffsynth/pipelines/z_image_L2P.py#L107-L132)

### 2.1 预备知识 · 公式 (1)–(4)

图像生成从噪声走回数据，需要知道每一步该往哪里走。原文先用传统扩散和 Flow Matching 对照输入如何构造、网络学什么。以下编号沿用原文 §3.1。 [论文 §3.1](https://arxiv.org/pdf/2605.12013v1#page=3)

$$
\mathbf{x}_{t}=\sqrt{\bar{\alpha}_{t}}\,\mathbf{x}_{0}+\sqrt{1-\bar{\alpha}_{t}}\,\epsilon,
\qquad \epsilon\sim\mathcal{N}(0,\mathbf{I}). \tag{1}
$$

式 (1) **直接构造指定步的带噪样本**。$\mathbf{x}_0$ 从数据分布 $q(\mathbf{x}_0)$ 取样，$\epsilon$ 是同形状的标准高斯噪声，$\mathbf I$ 是单位协方差。预设方差日程决定 $\bar\alpha_t$，两个平方根分别给干净信号和噪声加权再相加。靠近终点 $T$ 时信号权重趋近零，$\mathbf x_T$ 的边缘分布接近标准高斯。

连续时间下，原文先写出前向随机微分方程 $d\mathbf{x}=f(\mathbf{x},t)\,dt+g(t)\,d\mathbf{w}$。$f$ 是漂移，$g$ 调节布朗运动增量 $d\mathbf w$ 的强度。式 (2) 给出对应的概率流常微分方程（Probability Flow ODE），生成时从噪声端向数据端积分。 [论文 §3.1](https://arxiv.org/pdf/2605.12013v1#page=3)

$$
d\mathbf{x}=\left[f(\mathbf{x},t)-\frac{1}{2}g(t)^2\nabla_{\mathbf{x}}\log p_t(\mathbf{x})\right]dt. \tag{2}
$$

$p_t$ 是时刻 $t$ 的边缘密度。它对当前位置 $\mathbf{x}$ 的对数梯度是 score，给出局部密度增长的方向。乘以 $g(t)^2/2$ 后从漂移项扣除，得到确定性更新的向量场。给定起始点和向量场后，ODE 的更新不再逐步抽取布朗噪声。

$$
\mathcal{L}_{\mathrm{DDPM}}=\mathbb{E}_{t,\mathbf{x}_{0},\epsilon}\left[\left\|\epsilon-\epsilon_\theta(\mathbf{x}_t,t)\right\|^2\right]. \tag{3}
$$

式 (3) **监督网络预测加入的噪声**。抽取 $t$、干净样本和噪声，按式 (1) 构造 $\mathbf{x}_t$，再把 $\mathbf{x}_t$ 和时间步送入参数为 $\theta$ 的预测器 $\epsilon_\theta$。注入噪声已知，训练直接最小化预测和它之间的平方误差。

$$
\mathcal{L}_{\mathrm{FM}}=\mathbb{E}_{t,p_t(\mathbf{x}\mid\mathbf{x}_{0})}\left[\left\|u_t(\mathbf{x})-v_\theta(\mathbf{x},t)\right\|^2\right]. \tag{4}
$$

式 (4) **监督网络预测速度**。条件路径 $p_t(\mathbf{x}\mid\mathbf{x}_0)$ 规定从一张干净图出发，如何抽取时刻 $t$ 的状态 $\mathbf{x}$。$u_t(\mathbf{x})$ 是该路径在对应时刻和状态上的目标速度，$v_\theta$ 是网络预测。训练时拿路径上的单个状态做回归，无需先模拟完整生成轨迹。L2P 把这个通用的向量场回归具体化为式 (5)。

### 2.2 大 patch、DiT 迁移和冻结

1K 下，一张 $1024\times1024$ RGB 图切成 $64\times64$ 个 patch。每个 patch 展平为 768 维，经新的输入线性层投到 3840 维，保留 4096 个实际图像 token，与源模型经 VAE 压缩和 latent patch 化后的图像序列长度对齐。附录表 3 给出主干为 30 层、30 个注意力头、每头 128 维。公开实现先分别用 `noise_refiner` 和 `context_refiner` 处理图像与文本，再合并序列进 30 层主干。时间嵌入用于图像 refiner 和主干的自适应归一化调制。 [论文 §3.3、附录 A](https://arxiv.org/pdf/2605.12013v1#page=14) · [1K 切 patch](https://github.com/TencentYoutuResearch/T2I-L2P/blob/fea0d8f9852dfded83e39d0035f51733f5e58f6e/diffsynth/models/z_image_dit_L2P.py#L608-L624) · [1K 投影、时间和图文主干](https://github.com/TencentYoutuResearch/T2I-L2P/blob/fea0d8f9852dfded83e39d0035f51733f5e58f6e/diffsynth/models/z_image_dit_L2P.py#L673-L772)

论文更新输入投影、DiT 最前和最后各 $n$ 个块，以及 Detailer Head。1K 代码先按参数名和形状继承源权重，形状不匹配的投影矩阵和新增的 Head 参数保留新模型初始化。`freeze_except` 先冻结所有模块，再开启 `dit` 后仅关掉主干索引 `5–24` 的梯度，因此实际开启首尾各 5 个块，且 `dit` 下的 refiner 等主干列表外模块也可训练。文本编码器输出倒数第二层 token 特征，编码用 `no_grad`。 [论文 §3.3](https://arxiv.org/pdf/2605.12013v1#page=5) · [1K 权重迁移](https://github.com/TencentYoutuResearch/T2I-L2P/blob/fea0d8f9852dfded83e39d0035f51733f5e58f6e/examples/z_image/L2P_convert_weight.py#L282-L319) · [1K 冻结逻辑](https://github.com/TencentYoutuResearch/T2I-L2P/blob/fea0d8f9852dfded83e39d0035f51733f5e58f6e/diffsynth/diffusion/base_pipeline_L2P.py#L203-L225) · [1K 文本编码](https://github.com/TencentYoutuResearch/T2I-L2P/blob/fea0d8f9852dfded83e39d0035f51733f5e58f6e/diffsynth/pipelines/z_image_L2P.py#L185-L229)

### 2.3 Detailer Head · 用 noisy RGB 补局部信息

论文沿用 DiP 的轻量 U-Net 设计。对 1K 输入，$\mathbf{x}_t$ 在编码支路经四次减半，从 `1024 × 1024` 降到 `64 × 64`，通道从 3 升到 512。表 3 的 `16 → 8 → 4 → 2 → 1` 是相对单个 patch 边长的尺度表示。末端 DiT 的图像 token 恰好也铺成 `64 × 64` 网格，每格 3840 维。两路按通道拼接，由 1×1 卷积把 `512 + 3840` 通道融合成 512。解码端逐级上采样，拼回对应尺度的编码特征，最后投影为 3 通道的速度场。<mark class="hl-trick">DiT 传全局图文条件，U-Net 的 RGB 直连与跳接保留逐级空间细节。</mark> 1K 代码的 `local_decoder` 实际读取最后一个 DiT 块后的图像 token，卷积编码用 MaxPool，解码用最近邻上采样后接卷积。 [论文附录 A](https://arxiv.org/pdf/2605.12013v1#page=14) · [1K 两路输入](https://github.com/TencentYoutuResearch/T2I-L2P/blob/fea0d8f9852dfded83e39d0035f51733f5e58f6e/diffsynth/models/z_image_dit_L2P.py#L779-L811) · [1K Detailer Head](https://github.com/TencentYoutuResearch/T2I-L2P/blob/fea0d8f9852dfded83e39d0035f51733f5e58f6e/diffsynth/models/z_image_dit_L2P.py#L281-L429)

<p class="note-caption">表 3（p. 14）· 16×16 patch 配置的 DiT、Detailer Head 尺度和优化超参数。</p>

![表 3 原表，列出 30 层 DiT、Detailer Head 上下采样与通道配置，以及 AdamW 训练设置。](/l2p/tab3-config.png)

[论文原表](https://arxiv.org/pdf/2605.12013v1#page=14)

### 2.4 监督信号与更新 · 公式 (5)

L2P 保留源模型的速度回归目标，把状态和目标都放到 RGB 空间。 [论文 §3.3](https://arxiv.org/pdf/2605.12013v1#page=5)

$$
\mathcal{L}_{\mathrm{L2P}}=\mathbb{E}_{\mathbf{x}_0,\epsilon,t}\left[\left\|(\epsilon-\mathbf{x}_0)-v_\theta(\mathbf{x}_t,t)\right\|^2\right]. \tag{5}
$$

$\mathbf{x}_0$ 是干净 RGB，$\epsilon$ 是同形状高斯噪声，$t$ 确定当次加噪强度。$\epsilon-\mathbf{x}_0$ 是从图像端沿线性路径朝噪声端的速度，每个像素通道都有一项。$v_\theta(\mathbf{x}_t,t)$ 是 Detailer Head 输出的像素速度，原文公式省略了图 3 中的文本条件。取预测与目标的平方误差并对样本、噪声和时间取期望，反向传播只更新开放训练的参数。冻结块照常参与前向，梯度仍可经它们传回前端。论文附录给出 AdamW、学习率 $5\times10^{-5}$、权重衰减 0.01、batch 8、梯度累积 1。 [论文附录 A](https://arxiv.org/pdf/2605.12013v1#page=14)

公开 1K SFT 把 RGB 沿用变量名 `input_latents`，按调度器的 $\sigma$ 在线性路径上混合图像与噪声，再以 `noise - sample` 为目标做普通 MSE。入口从数据取 `seed` 给高斯随机数生成器，并传 `num_inference_steps=500` 供损失函数建时间表后抽索引。此处的 500 是训练取点用的网格，训练每个样本只抽一个点。DiT wrapper 反向转换时间坐标并对原始输出取负，scheduler 随后用式 (5) 的方向约定沿递减的 $\sigma$ 做 Euler 更新。 [1K 样本字段](https://github.com/TencentYoutuResearch/T2I-L2P/blob/fea0d8f9852dfded83e39d0035f51733f5e58f6e/examples/z_image/model_training/train_L2P.py#L79-L108) · [1K SFT 损失](https://github.com/TencentYoutuResearch/T2I-L2P/blob/fea0d8f9852dfded83e39d0035f51733f5e58f6e/diffsynth/diffusion/loss.py#L5-L31) · [1K 加噪、目标与采样](https://github.com/TencentYoutuResearch/T2I-L2P/blob/fea0d8f9852dfded83e39d0035f51733f5e58f6e/diffsynth/diffusion/flow_match.py#L144-L174) · [1K 时间与输出符号](https://github.com/TencentYoutuResearch/T2I-L2P/blob/fea0d8f9852dfded83e39d0035f51733f5e58f6e/diffsynth/pipelines/z_image_L2P.py#L309-L330) · [1K AdamW 更新循环](https://github.com/TencentYoutuResearch/T2I-L2P/blob/fea0d8f9852dfded83e39d0035f51733f5e58f6e/diffsynth/diffusion/runner.py#L20-L45)

### 2.5 数据构建 · 用源 LDM 合成 1K 训练对

![图 2。上部展示类别树、提示词生成、过滤与图像合成，下部展示类别分布和以 200–350 字符为主的提示词长度分布。](/l2p/fig2-data-pipeline.png)

<p class="note-caption">图 2（p. 4）· 先读 (a) 的四步构建流程，再看 (b) 类别和 (c) 字符长度分布。</p>

[论文原图](https://arxiv.org/pdf/2605.12013v1#page=4) · [公开 1K 数据集](https://huggingface.co/datasets/zhen-nan/L2P-dataset)

数据设计把模型和数据配在一起。先按 Nature、Design、Text、Human 四个大类划出 17 个子类，再让 LLM 扩成 1000 多个细类。然后根据通用规则和类别规则生成 JSON 格式描述。图 2(a) 的记录示例含 `id`、大类、子类和 `prompt`，成品提示词长度集中在 200–350 字符。过滤阶段检查句式、拼写、文字引号格式、安全与版权约束。最后把通过过滤的 10k 条 prompt 交给 Z-Image-Turbo，以不同随机种子生成 20k 张 1K 图，构成 prompt 与 RGB 的监督对。作者的动机是让迁移模型面对源 LDM 已建模的图像分布。训练仓库从现成图像和 CSV 读数据，公开入口实际读取 `image`、`prompt`、`seed`。类别分布、数据来源和训练设定对收敛的影响见图 9。 [论文 §3.2、§4.1、附录 B](https://arxiv.org/pdf/2605.12013v1#page=16) · [1K 数据加载](https://github.com/TencentYoutuResearch/T2I-L2P/blob/fea0d8f9852dfded83e39d0035f51733f5e58f6e/examples/z_image/model_training/train_L2P.py#L131-L149) · [1K 样本读取](https://github.com/TencentYoutuResearch/T2I-L2P/blob/fea0d8f9852dfded83e39d0035f51733f5e58f6e/examples/z_image/model_training/train_L2P.py#L79-L96)

![图 10。提示词生成模板定义类别、描述多样性、英文句式、文字转义和 JSON 输出要求。](/l2p/fig10-prompt-generation.png)

<p class="note-caption">图 10（p. 15，附录 B）· 生成模板按类别指定描述重点，并要求变化视角、光线与风格。</p>

[查看大图](/l2p/fig10-prompt-generation.png) · [论文原图](https://arxiv.org/pdf/2605.12013v1#page=15)

![图 11。提示词过滤模板检查格式、画面内文字引号、安全与版权，输出是否通过和原因。](/l2p/fig11-prompt-filtering.png)

<p class="note-caption">图 11（p. 16，附录 B）· 过滤模板对每条描述给出有效性和原因。</p>

[查看大图](/l2p/fig11-prompt-filtering.png) · [论文原图](https://arxiv.org/pdf/2605.12013v1#page=16)

### 2.6 原生 4K · 固定 DiT 网格，提高加噪强度

4K 从 $4096\times4096$ RGB 开始，用 $64\times64$ patch 维持 `64 × 64` 的 DiT 网格，主干每步仍处理 4096 个图像 token。RGB 路径的计算随分辨率改变。作者认为 4K 的邻近像素相关性更强，低噪声下模型容易依赖局部信息重建。调高 noise shift 会让训练分布多覆盖较大的噪声强度，迫使模型学习全局结构。论文用 UltraHR-100K 做 4K 训练，因为源模型直接生成的 4K 图无法作为可靠的合成数据。 [论文 §3.4、§4.1、附录 C.1](https://arxiv.org/pdf/2605.12013v1#page=5)

公开高分辨率扩展按 checkpoint 的模型配置选 patch 尺寸。4K 使用 64，输入投影同步调整，Detailer Head 有六次减半来对齐 `64 × 64` 网格。UHR 的 SFT 仍用式 (5) 对应的 MSE。公开训练和推理入口调用 Z-Image scheduler 时未传 `shift`，因此沿用默认的 3。下方消融图报告论文实验测试的最佳值为 4。原文没有给出 shift 的解析式，代码中的噪声强度重映射可直接查对应行。 [UHR 模型与分辨率配置](https://github.com/HaojunChen663/PixVerve-95K/blob/91e352266128ff00af8ddf275b88c0826ff6f76f/L2P-ZImage-HR/README.md#L25-L35) · [UHR 4K Head](https://github.com/HaojunChen663/PixVerve-95K/blob/91e352266128ff00af8ddf275b88c0826ff6f76f/L2P-ZImage-HR/diffsynth/models/z_image_dit_L2P.py#L558-L623) · [UHR SFT 损失](https://github.com/HaojunChen663/PixVerve-95K/blob/91e352266128ff00af8ddf275b88c0826ff6f76f/L2P-ZImage-HR/diffsynth/diffusion/loss.py#L17-L38) · [UHR 训练调度入口](https://github.com/HaojunChen663/PixVerve-95K/blob/91e352266128ff00af8ddf275b88c0826ff6f76f/L2P-ZImage-HR/diffsynth/diffusion/training_module.py#L140-L152) · [UHR 推理调度入口](https://github.com/HaojunChen663/PixVerve-95K/blob/91e352266128ff00af8ddf275b88c0826ff6f76f/L2P-ZImage-HR/diffsynth/pipelines/z_image_L2P.py#L78-L97) · [UHR shift 重映射](https://github.com/HaojunChen663/PixVerve-95K/blob/91e352266128ff00af8ddf275b88c0826ff6f76f/L2P-ZImage-HR/diffsynth/diffusion/flow_match.py#L104-L118)

## 3. 对比实验

### 3.1 1K · 图文对齐、组合性与种子多样性

1K 任务是 $1024\times1024$ 文生图。**DPG-Bench** 用问答核对长而密的 prompt 是否落实到图像，分项包括全局语义、对象、属性、关系和其他要求，越高越好。**GenEval** 检查物体存在、数量、位置和颜色等组合要求，Overall 越高越好。表 1 对照源模型 Z-Image-Turbo、其他 latent 模型 FLUX.1 [Dev]、SD3 Medium、Qwen-Image、Seedream 3.0，以及 PixelFlow、PixelGen、Deco、PixNerd、PixelDiT。文中给出了评测基准和分辨率，未逐模型列出采样器、步数、CFG、样本量和随机种子。仓库的 1K 推理示例是 30 步、CFG 2，论文表未给出该示例与评测配置的对应关系。 [论文 §4.1–4.2、表 1](https://arxiv.org/pdf/2605.12013v1#page=6) · [1K 推理示例](https://github.com/TencentYoutuResearch/T2I-L2P/blob/fea0d8f9852dfded83e39d0035f51733f5e58f6e/README.md#L96-L106)

<p class="note-caption">表 1（p. 6）· 先对照源模型与 L2P，再看像素组的 DPG-Bench Average 与 GenEval Overall 排名。</p>

![表 1 原表，列出潜空间和像素空间模型的 DPG-Bench 五项分数与平均分，以及 GenEval 总分。](/l2p/tab1-1k.png)

[查看大图](/l2p/tab1-1k.png) · [论文原表](https://arxiv.org/pdf/2605.12013v1#page=6)

L2P 的 DPG-Bench 为 **86.00**，高于源模型 **84.86**，也高于表中的其他像素模型，仍低于 Qwen-Image 的 88.32 与 Seedream 3.0 的 88.27。与源模型相比，Global、Entity、Relation、Other 上升，Attribute 从 90.14 降到 89.48。GenEval 为 **0.76**，低于 Z-Image-Turbo 的 **0.82**、Deco 的 0.86 和 PixelGen 的 0.79。正文称保留源模型约 93.6% 的 GenEval 表现，按表中两位小数直接相除约为 92.7%，摘要写 93%，未提供更高精度的分数供对照。 [论文摘要、表 1 与 §4.2](https://arxiv.org/pdf/2605.12013v1#page=6)

![图 5。比较 PixelGen、Deco、L2P 在猫与甜甜圈、盆栽与勺子两个示例上的不同种子输出，右侧列出各方法 LPIPS。](/l2p/fig5-diversity.png)

<p class="note-caption">图 5（p. 6）· 同一提示词换种子，观察物体外观和布局的变化。右侧柱状图衡量不同输出的感知距离。</p>

[查看大图](/l2p/fig5-diversity.png) · [论文原图](https://arxiv.org/pdf/2605.12013v1#page=6)

图 5 的 LPIPS 为 PixelGen **0.53**、Deco **0.55**、L2P **0.61**。在这个同 prompt、不同种子的对比中，越高表示生成图之间的感知差异越大。GenEval 和 LPIPS 分别反映组合正确性与输出差异，图中结果支持 L2P 在该设置下展现更多变化。图 6 的四行例图考查长文字、复杂属性、韩文牌子和水果构图。第三行的 `사랑` 是论文给出的零样本韩文渲染个例，证据范围限于例图。 [论文图 5–6 与 §4.2](https://arxiv.org/pdf/2605.12013v1#page=7)

![图 6。五列依次为 PixNerd、Deco、PixelGen、Z-Image 与 L2P，四行分别对照英文文字、牛油果房屋、韩文牌和水果飞溅。](/l2p/fig6-1k-qualitative.png)

<p class="note-caption">图 6（p. 7）· 横向逐行比较同一 prompt。第三行看人物举牌上的韩文字形，第四行看西瓜和橙片的位置。</p>

[查看大图](/l2p/fig6-1k-qualitative.png) · [论文原图](https://arxiv.org/pdf/2605.12013v1#page=7)

### 3.2 4K · 全局质量、局部细节与效率

4K 在 UltraHR-eval4k 上评估。**FID** 衡量生成图和参考图的全图特征分布差异，**FID-patch** 在局部块上度量，二者越低越好。**IS** 同时反映单图的类别判别置信度和跨图的预测类别多样性，越高越好。**Long CLIP Score**（表中 CLIP）衡量较长提示词和图像的一致性，**FG-CLIP** 更关注细粒度匹配，二者越高越好。基线分为免训练的 I-Max、HiFlow，以及需要训练的 Pixart-σ、SANA、Diffusion4K。原文没有逐模型给出 UltraHR-eval4k 的生成数量、采样设置和 patch 评测参数。 [论文 §4.1、表 2](https://arxiv.org/pdf/2605.12013v1#page=8)

<p class="note-caption">表 2（p. 8）· 4K 各方法的全局质量、局部质量和文本对齐分数。加粗为本表最佳。</p>

![表 2 原表，列出两组 4K 基线和 L2P 的 FID、FID-patch、IS、CLIP 与 FG-CLIP。](/l2p/tab2-4k.png)

[查看大图](/l2p/tab2-4k.png) · [论文原表](https://arxiv.org/pdf/2605.12013v1#page=8)

L2P 的 FID **33.46**、FID-patch **21.77**、IS **12.28**、CLIP **31.88** 均为表内最佳。对应的最佳基线分别是 Pixart-σ **35.60**、HiFlow **22.74**、Pixart-σ **12.23**、SANA **31.79**。L2P 的 FG-CLIP 为 **28.22**，低于 SANA **29.31** 和 Pixart-σ **28.74**。 [论文表 2](https://arxiv.org/pdf/2605.12013v1#page=8)

![图 7。左侧为 I-Max、Diffusion4K、Pixart-σ 和 SANA 的人像对照，右侧为 L2P 大图。](/l2p/fig7-4k-qualitative.png)

<p class="note-caption">图 7（p. 8）· 比较面部的皱纹、胡须与皮肤纹理。</p>

[查看大图](/l2p/fig7-4k-qualitative.png) · [论文原图](https://arxiv.org/pdf/2605.12013v1#page=8)

![图 8。两行示例并列原始 Z-Image 直出 4K、其 1K 输出上采样，以及 L2P 原生 4K 与局部放大。](/l2p/fig8-native-4k.png)

<p class="note-caption">图 8（p. 9）· 直接让源模型出 4K 时画面组织失稳，放大 1K 图会模糊细节。右侧看 L2P 原生 4K 及局部纹理。</p>

[查看大图](/l2p/fig8-native-4k.png) · [论文原图](https://arxiv.org/pdf/2605.12013v1#page=9)

![图 4。L2P 与源潜空间模型的 4K 单步去噪时间分别为 1.19 与 51.14 秒，峰值显存分别为 26.79 与 43.78 GB。](/l2p/fig4-efficiency.png)

<p class="note-caption">图 4（p. 5）· 左柱为单步去噪延迟，右柱为峰值 GPU 显存。比较对象为源潜空间模型直接生成 4K 的设置。</p>

[论文原图](https://arxiv.org/pdf/2605.12013v1#page=5)

图 4 报告 4K **单步**去噪从 51.14 s 降至 1.19 s（−97.67%），峰值显存从 43.78 GB 降至 26.79 GB（−38.81%）。这是 L2P 与源 LDM 的 4K 实现之间的比较。图未交代测量硬件或把耗时拆到各模块，也未给出整条采样轨迹的时间。 [论文 §3.4、图 4](https://arxiv.org/pdf/2605.12013v1#page=5)

### 3.3 附录样图 · 1K、4K 与 8K 外推

![图 13。1K 补充样图，包含文字海报、食物、动物、人像和场景。](/l2p/fig13-1k-gallery.jpg)

<p class="note-caption">图 13（p. 18，附录 C.2）· 1K 的补充样图，涵盖不同题材和风格。</p>

[查看大图](/l2p/fig13-1k-gallery.jpg) · [论文原图](https://arxiv.org/pdf/2605.12013v1#page=18)

![图 14。六张原生 4K 样图，包含人像、沙漠、食物、狐狸、山谷与幻想场景。](/l2p/fig14-4k-gallery.jpg)

<p class="note-caption">图 14（p. 19，附录 C.2）· 4K 的补充样图，可放大查看人物衣料与狐狸毛发。</p>

[查看大图](/l2p/fig14-4k-gallery.jpg) · [论文原图](https://arxiv.org/pdf/2605.12013v1#page=19)

![图 15。四个 8K 零样本外推样例，分别为草地建筑、雪山、湖畔和秋日树木。](/l2p/fig15-8k-extrapolation.png)

<p class="note-caption">图 15（p. 20，附录 C.2）· arXiv v1 的 8K 零样本外推例图。</p>

[查看大图](/l2p/fig15-8k-extrapolation.png) · [论文原图](https://arxiv.org/pdf/2605.12013v1#page=20)

8K 外推仅有视觉证据，未报告定量分数或外推采样配置。后续公开扩展分别提供 4K、8K、10K 的训练入口和分辨率对应权重，8K 可从 4K 权重初始化并加一层外部编码和解码结构。该 8K checkpoint 的训练口径与论文图 15 的零样本展示有别。 [论文附录 C.2](https://arxiv.org/pdf/2605.12013v1#page=17) · [UHR 结构和模型配置](https://github.com/HaojunChen663/PixVerve-95K/blob/91e352266128ff00af8ddf275b88c0826ff6f76f/L2P-ZImage-HR/README.md#L25-L35) · [UHR 分辨率独立训练](https://github.com/HaojunChen663/PixVerve-95K/blob/91e352266128ff00af8ddf275b88c0826ff6f76f/L2P-ZImage-HR/README.md#L118-L156)

## 4. 消融实验

### 4.1 1K · 数据来源、冻结范围和样本量

![图 9。六张折线图按列比较数据来源、微调层数和训练集样本数，上排为 DPG-Bench，下排为 GenEval，横轴为训练步数。](/l2p/fig9-ablations.png)

<p class="note-caption">图 9（p. 9）· 每列改一个训练因素，上下两行分别看 DPG-Bench 和 GenEval。下文数值按曲线读图，保留约数。</p>

[查看大图](/l2p/fig9-ablations.png) · [论文原图](https://arxiv.org/pdf/2605.12013v1#page=9)

- **(a) 数据来源。** 对比源 Z-Image 合成图、另一模型 GLM 的合成图和从 UltraHR-100K 随机取出的 20k 真实图。源数据在 10k 步就约为 **84.9 / 0.70**（DPG-Bench / GenEval），到 100k 步约为 **86.0 / 0.73**。同一终点 GLM 约为 **83.3 / 0.67**，真实图约为 **81.1 / 0.56**。这一设置支持用源模型合成训练对，但真实图和合成图的内容及覆盖也有差别，曲线无法把来源和分布匹配的作用单独隔离。 [论文 §4.4、图 9(a)](https://arxiv.org/pdf/2605.12013v1#page=9)
- **(b) 可训练层数。** 论文图标为 `5-Layer`、`10-Layer`、`Full-Layer`。100k 步时，5 和 10 的 DPG-Bench 都接近 **86.0**，全量调约 **84.5**。GenEval 分别约为 **0.73 / 0.68 / 0.66**，5 层方案在该指标上的优势更清楚。正文给出首尾各 $n$ 块的一般规则，并称 5 层为默认消融设置。公开 1K 代码确实开启首尾各 5 个块，但未给出三条曲线的对应脚本。 [论文 §3.3、§4.4、图 9(b)](https://arxiv.org/pdf/2605.12013v1#page=9) · [1K 冻结逻辑](https://github.com/TencentYoutuResearch/T2I-L2P/blob/fea0d8f9852dfded83e39d0035f51733f5e58f6e/diffsynth/diffusion/base_pipeline_L2P.py#L203-L225)
- **(c) 数据量。** 比较 **10k、20k、100k 张**源模型合成图，横轴仍按训练步数对齐。100k 步时，三个设置的 DPG-Bench 约为 **83.6 / 86.0 / 86.1**，GenEval 约为 **0.71 / 0.73 / 0.74**。从 10k 到 20k 的提升更大，继续加到 100k 仍可见小幅收益。这里的样本效率结论适用于该源模型、数据构造和训练预算。图 9 的 20k 线在 100k 步约为 0.73，表 1 则给出 0.76，正文未交代主表对应的 checkpoint 或与消融之间的设置差异。 [论文 §4.4、图 9(c)](https://arxiv.org/pdf/2605.12013v1#page=9) · [论文表 1](https://arxiv.org/pdf/2605.12013v1#page=6)

### 4.2 4K · 噪声偏移

![图 12。4K 训练 100k 步时的 FID 随 noise shift 从 1 到 4 下降，在 5 时略回升。](/l2p/fig12-noise-shift.png)

<p class="note-caption">图 12（p. 16，附录 C.1）· 纵轴为 FID，越低越好。各点对齐在 100k 训练步。</p>

[论文原图](https://arxiv.org/pdf/2605.12013v1#page=16)

shift 从 **1、2、3、4 到 5** 时，图上 FID 约为 **40.2、36.8、34.8、34.0、34.4**。4 是所测档位中的最低点，5 有小幅回升。作者把前段改善归因于更充分地破坏 4K 像素的局部相关性，把回升解释为噪声过强。这条曲线只覆盖该 4K 训练设置和 FID 指标。 [论文附录 C.1、图 12](https://arxiv.org/pdf/2605.12013v1#page=16)

### 4.3 证据边界

v1 单独消融了训练数据来源、可训练层范围、数据量和 4K noise shift。大 patch 与 Detailer Head 在整套方法中共同使用，论文没有报告独立的 patch 尺寸扫描、移除 Detailer Head、改变速度目标或改用随机初始化的受控消融。附录 A–D 提供结构参数、提示词模板、附加结果和局限，没有额外的方法公式。作者把源模型已有的语义与构图能力视为合成数据迁移的约束，像素空间的感知或物理类任务损失留作后续研究。 [论文 §4.4、附录 A–D](https://arxiv.org/pdf/2605.12013v1#page=14)

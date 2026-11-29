---
type: paper
tags: ['Unified Model', 'Multimodal', 'Flow Matching', 'T2I', 'Image Editing', 'Reasoning']
status: reading
summary: 'Hence, we introduce SenseNova-U1, a native unified multimodal paradigm built upon NEO-unify, in which understanding and generation evolve as synergistic views of a single underlying process.'
models: ['SenseNova-U1-8B-MoT', 'SenseNova-U1-A3B-MoT']
---

# SenseNova-U1: Unifying Multimodal Understanding and Generation with NEO-unify Architecture

> **参考来源** · Haiwen Diao 等，SenseNova Team。[arXiv:2605.12500v1](https://arxiv.org/abs/2605.12500v1)（2026-05-12） · [论文 PDF](https://arxiv.org/pdf/2605.12500v1) · [官方 NEO-unify 文章](https://huggingface.co/blog/sensenova/neo-unify) · [U1 官方代码与模型说明（`d2d9bd1`）](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/docs/u1_model.md)
>
> **精读进度**
>
> - 🔄 §1 引言 · 任务、动机和贡献
> - 🔄 §2 方法 · Pipeline、视觉接口与联合目标
> - 🔄 §3 数据、训练与推理
> - 🔄 §4 主实验
> - 🔄 §5 消融与验证
> - 🔄 §6 可视化与结论

::: tip 发表信息
- **预印本首发**　2026 年 5 月 12 日（[arXiv v1](https://arxiv.org/abs/2605.12500v1)）
- **发表状态**　暂未查到正式发表记录。

**BibTeX**

```bibtex
@misc{diao2026sensenovau1,
    author = {Diao, Haiwen and Wu, Penghao and Deng, Hanming and Wang, Jiahao and Bai, Shihao and Wu, Silei and Fan, Weichen and Ye, Wenjie and Tong, Wenwen and Fan, Xiangyu and Li, Yan and Wang, Yubo and Cao, Zhijie and Lin, Zhiqian and Yang, Zhitao and Cai, Zhongang and Niu, Yuwei and Zhu, Yue and Liu, Bo and Lv, Chengguang and Yu, Haojia and Xie, Haozhe and Wang, Hongli and Fan, Jianan and Li, Jiaqi and Lu, Jiefan and Ni, Jingcheng and Xu, Junxiang and Liang, Kaihuan and Shi, Lianqiang and Dai, Linjun and Wang, Linyan and Qian, Oscar and Gao, Peng and Liu, Pengfei and Sun, Qingping and Shen, Rui and Wang, Ruisi and Ma, Shengnan and Yang, Shuang and Xie, Siyi and Li, Siying and Zhong, Tianbo and Kong, Xiangli and Shi, Xuanke and Gao, Yang and Yao, Yongqiang and Wang, Yves and Bai, Zhengqi and Lin, Zhengyu and Yin, Zixin and Sun, Wenxiu and Gong, Ruihao and Wang, Quan and Lu, Lewei and Yang, Lei and Liu, Ziwei and Lin, Dahua},
    title  = {{SenseNova-U1}: Unifying Multimodal Understanding and Generation with {NEO-unify} Architecture},
    year   = {2026},
    note   = {arXiv:2605.12500v1},
    url    = {https://arxiv.org/abs/2605.12500v1}
}
```
:::

## 1. 引言 · 任务、动机和贡献

SenseNova-U1 是一个**同时读图、写文本和生成图像的统一多模态模型**。它可以回答图像问题，也可以用文本和参考图生成或编辑图片，还可以在一次回答里交替生成段落和插图。论文发布了稠密的 8B-MoT 与分支内使用专家网络的 A3B-MoT。 [论文 §1](https://arxiv.org/pdf/2605.12500v1#page=5)

![图 1。用 8B-MoT 直接生成图文密集的信息图与人物图像。](/sensenova-u1/fig01.webp)

<p class="note-caption">图 1 · 观察信息图里的文字与版式，以及人物样例的材质和局部细节。<a href="https://arxiv.org/pdf/2605.12500v1#page=2">论文 p. 2</a></p>

![图 2。8B-MoT 的图像编辑与交替输出文字和图片样例。](/sensenova-u1/fig02.webp)

<p class="note-caption">图 2 · 一组样例展示怎样按指令改图，另一组展示文字和多张生成图怎样组织成连续输出。<a href="https://arxiv.org/pdf/2605.12500v1#page=3">论文 p. 3</a></p>

常见统一模型把视觉编码器输出的语义特征交给理解模块，把 VAE latent 交给生成模块。两路视觉表示分别为语义抽象与像素重建服务，即使放进同一系统，接口和训练目标也可能各自独立。论文把相关工作分为几条线：NEO 等原生视觉语言模型直接从像素理解，离散统一模型把图像也量化成自回归 token，连续统一模型则探索共享连续视觉接口。SenseNova-U1 延续 NEO-unify 的原生像素路线，并把它扩展到更大的数据、模型与任务范围。 [论文 §1–2](https://arxiv.org/pdf/2605.12500v1#page=5)

<mark class="hl-key">理解和生成共享序列与注意力交互，保留各自的参数和训练目标。</mark> 干净图像与文本负责提供条件，生成分支在 RGB 像素空间去噪。轻量卷积直接接收像素，MLP 直接预测 RGB patch。文本继续用下一 token 交叉熵，图像用像素空间 Flow Matching。主实验里两版 GenEval 均为 0.91，8B 在 OpenING 的 CoT 设置下达 9.07，A3B 为 9.16。 [论文 §1、表 5、表 19](https://arxiv.org/pdf/2605.12500v1#page=5)

![图 3。模型概览将输入端的干净像素、文本和噪声像素连接到理解、生成和图文交替任务。](/sensenova-u1/fig03.png)

<p class="note-caption">图 3 · 左侧是理解任务，右侧是生成与交替推理任务，中间是共用的像素—文本架构。<a href="https://arxiv.org/pdf/2605.12500v1#page=6">论文 p. 6</a></p>

## 2. 方法 · Pipeline、视觉接口与联合目标

![图 4。三种架构对照，最右侧为 SenseNova-U1，干净图像与词进入理解分支，带噪像素进入生成分支，两个分支通过共享注意力交互。](/sensenova-u1/fig04.png)

<p class="note-caption">图 4 · 沿最右栏从下往上读，绿色是干净图和文字，蓝色是当前去噪步的像素，顶端分别输出文字和 RGB patch。<a href="https://arxiv.org/pdf/2605.12500v1#page=7">论文 p. 7</a></p>

图 4 右栏给出了模型的 Pipeline。以图像编辑为例，原图从 `Patch Emb1` 进入，编辑指令用 LLM 的 tokenizer 编码。两者组成干净上下文，随后用 `Patch Emb2` 把目标尺寸的随机 RGB 噪声映射为生成 token。两类 token 在 MoT 的每层做注意力交互，生成 token 能读到条件。理解分支的线性头预测下一文本 token，生成分支的 MLP 预测干净 RGB patch。推理把 patch 预测换成速度，从噪声沿 ODE 更新整张图。文生图只需要文本条件。交替生成时，输出图像重新编码为干净上下文，供后续文字和图片使用。 [论文图 4、§3.1–3.3](https://arxiv.org/pdf/2605.12500v1#page=7) · [官方交替生成的图像触发](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/src/sensenova_u1/models/neo_unify/modeling_neo_chat.py#L1174-L1197) · [回填及继续生成](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/src/sensenova_u1/models/neo_unify/modeling_neo_chat.py#L1331-L1379)

### 2.1 轻量视觉接口与分辨率条件

两层卷积的步幅分别为 16 和 2，使用 GELU 与二维正弦位置编码。进入 MoT 的每个视觉 token 对应一个 $32\times32$ 像素块，图像段以 `<img>` 和 `</img>` 边界标记。两路 patch embedding 分别处理干净图和带噪图，之后与文本进入同一隐藏维度。生成头从一个生成 token 回归一整个 RGB patch，最终按网格还原图像。报告所说的「近无损」指这条接口保留细节的实测能力，重建质量见表 23。 [论文 §3.1](https://arxiv.org/pdf/2605.12500v1#page=7) · [官方卷积与位置编码](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/src/sensenova_u1/models/neo_unify/modeling_neo_vit.py#L114-L192) · [两层 MLP 生成头](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/src/sensenova_u1/models/neo_unify/modeling_neo_chat.py#L188-L219)

相同时间步下，不同分辨率的像素图使用同一噪声幅度，作者认为会造成信噪比不一致，因此按生成 token 数调整初始噪声。$H,W$ 是像素高宽，$N(H,W)$ 是步幅 32 后的视觉 token 数，$N_0$ 是参考 token 数，$\sigma_0$ 是基础噪声尺度。论文 §3.1 的无编号式为

$$
N(H,W)=\frac{H\cdot W}{32^2},\qquad
\sigma_{\!R}(H,W)=\sigma_0\sqrt{N(H,W)/N_0}.
$$

把标准高斯样本乘以 $\sigma_{\!R}$，训练时用作插值的噪声端，推理时用作 ODE 起点。为让模型知道噪声的绝对幅度，先用最大尺度 $\sigma_{\max}$ 归一化，把结果送进独立的正弦 MLP `NSEmb`，再与时间嵌入 $\mathbf{\tau}_t$ 相加。$\mathbf{s}_t$ 加在带噪图 token 上，供主干同时读取当前时间与分辨率相关噪声幅度。 [论文 §3.1、表 2](https://arxiv.org/pdf/2605.12500v1#page=7)

$$
\bar\sigma=\sigma_{\!R}/\sigma_{\max}\in[0,1],\qquad
\mathbf{s}_t=\mathbf{\tau}_t+\mathrm{NSEmb}\big(\bar\sigma(H,W)\big).
$$

表 2 用 $\sigma_0=1$、$N_0=64$，生成 token 数从 64 到 4096 时尺度从 1 到 8。官方 U1 启动预设打开 `resolution` 和噪声嵌入，推理实现还在初始化噪声前做上限裁剪。取噪声端点的编号以式 (3) 为准。§3.1 开头的 $\mathbf z_1\sim\mathcal N(0,\mathbf I)$ 是引出固定噪声问题时的写法，§3.3 把 $t=1$ 定为干净图端。 [论文 p. 7、9–10](https://arxiv.org/pdf/2605.12500v1#page=9) · [8B 训练预设](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/training/shell/train_u1/8B.sh#L74-L97) · [A3B 训练预设](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/training/shell/train_u1/A3B.sh#L79-L102) · [推理初始化与时间嵌入](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/src/sensenova_u1/models/neo_unify/modeling_neo_chat.py#L1805-L1845)

### 2.2 Native RoPE 与 MoT ★★★★

Native RoPE 给文本一条顺序轴 $T$，文本的空间坐标 $H=W=0$。图像 token 另带 patch 网格行、列坐标。每个头的 Q/K 维度按 $T/H/W=64/32/32$ 划分，用各轴对应的频率旋转。论文在 8B 理解热身阶段把原 NEO 分离的时空 QK 投影与归一化作融合，并保留时空频率基数，时间为 5,000,000，空间为 10,000。公开稠密推理代码共用每路 Q/K 投影后拆出时空张量，仍调用分开的时间和空间 Q/K norm。 [论文 §3.2、§3.4](https://arxiv.org/pdf/2605.12500v1#page=8) · [官方 T/H/W 索引](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/src/sensenova_u1/models/neo_unify/modeling_neo_chat.py#L2006-L2021) · [官方 Q/K 拆分及 RoPE](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/src/sensenova_u1/models/neo_unify/modeling_qwen3.py#L816-L898)

MoT 先按 token 类型选参数。干净图和文本走理解路，带噪图走生成路。每路分别做 Q/K/V 投影、归一化、输出投影和 FFN。注意力计算允许两路交换信息。文本行只读因果前缀，同一图像段内的 token 双向可见，生成段能读到条件前缀里的干净 token，干净 token 不能读带噪 token。这样，同一序列训练同时含文本和目标图时，文本预测也不会读到正在去噪的目标。公开训练 mask 还结合了 packed 文档、同图分组与复制段边界。 [论文 §3.2](https://arxiv.org/pdf/2605.12500v1#page=8) · [官方 MoT 投影](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/src/sensenova_u1/models/neo_unify/modeling_qwen3.py#L816-L925) · [官方 FFN 与归一化](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/src/sensenova_u1/models/neo_unify/modeling_qwen3.py#L1044-L1086) · [官方训练 mask](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/training/sensenovavl/model/sensenovavl_moe_chat/modeling_sensenovavl_chat_mot.py#L140-L212)

![表 1。两种模型的 patch、层数、注意力头、隐藏宽度、专家数与分支参数量。](/sensenova-u1/table01.png)

<p class="note-caption">表 1 · 8B 有 Pre-Buffer，理解和生成各 8.2B、42 层、隐藏宽度 4096。A3B 有 48 层、隐藏宽度 2048，理解路 30.0B / 128 专家，生成路 8.2B / 32 专家，两路各 top-8。<a href="https://arxiv.org/pdf/2605.12500v1#page=8">论文 p. 8</a></p>

8B 的浅层 Pre-Buffer 把原始视觉和文本输入映射到便于后续 Post-LLM 处理的表示。A3B 去掉 Pre-Buffer，在理解与生成分支内部各做 MoE 路由，约 3B 是推理激活参数口径。实验生成表中的 `# Params` 只统计生成部分，`8BA3B` 指约 8B 总生成参数、约 3B 激活。 [论文 §3.2、表 1、表 5](https://arxiv.org/pdf/2605.12500v1#page=8) · [A3B 官方 MoE 配置](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/training/configs/sensenovavl_qwen3_gen/sensenovau1_a3b_mot_sft.py#L360-L380)

### 2.3 文本交叉熵与像素速度损失 · 公式 (1)–(5) ★★★★

式 (1) 把理解损失 $\mathcal L_{\mathrm{Und}}$ 与图像生成损失 $\mathcal L_{\mathrm{Gen}}$ 按阶段加权。$\lambda_1,\lambda_2$ 分别控制文本交叉熵与生成 MSE，联合中训及 SFT 用 0.1 和 1.0。 [论文 §3.3–3.4](https://arxiv.org/pdf/2605.12500v1#page=8)

$$
\mathcal L_{\mathrm{total}}=\lambda_1\mathcal L_{\mathrm{Und}}+\lambda_2\mathcal L_{\mathrm{Gen}}. \tag{1}
$$

式 (2) 在有文本监督的位置计算真实下一 token 的负对数概率。$x_n$ 是第 $n$ 个预测目标，$x_{<n}$ 是先前的文本 token，$\mathbf c$ 是多模态上下文，$p_\theta$ 是理解分支输出的词表概率，$N$ 是这里参与求平均的文本 token 数。 [论文 §3.3](https://arxiv.org/pdf/2605.12500v1#page=8) · [官方 CE 与损失权重](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/training/sensenovalm/model/losses/ce_loss.py#L48-L82)

$$
\mathcal L_{\mathrm{Und}}=-\frac1N\sum_{n=1}^N\log p_\theta(x_n\mid x_{<n},\mathbf c). \tag{2}
$$

式 (3) 为干净训练图 $\mathbf{x}\in\mathbb R^{3\times H\times W}$ 构造某个时刻的带噪输入。$\boldsymbol\epsilon\sim\mathcal N(0,\mathbf I)$，$\sigma_{\!R}$ 由图尺寸给出。$t=0$ 取经尺度调整的纯噪声，$t=1$ 到达干净图。 [论文 §3.3](https://arxiv.org/pdf/2605.12500v1#page=9) · [官方时间步采样与训练加噪](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/training/sensenovavl/model/sensenovavl_moe_chat/modeling_sensenovavl_chat_mot.py#L558-L678)

$$
\mathbf z_t=t\,\mathbf x+(1-t)\,\sigma_{\!R}\boldsymbol\epsilon,\qquad t\in[0,1]. \tag{3}
$$

式 (4) 把 MLP 预测的干净 RGB patch $\hat{\mathbf x}_\theta$ 换成速度。模型读当前 $\mathbf z_t$、时间 $t$ 与联合嵌入 $\mathbf s_t$。用预测终点减去当前位置，再除以剩余时间 $1-t$。官方训练和推理实现对分母设了下限。 [论文 §3.3](https://arxiv.org/pdf/2605.12500v1#page=9) · [官方训练速度预测](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/training/sensenovavl/model/sensenovavl_moe_chat/modeling_sensenovavl_chat_mot.py#L1420-L1446) · [官方推理速度预测](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/src/sensenova_u1/models/neo_unify/modeling_neo_chat.py#L600-L640)

$$
\mathbf v_\theta(\mathbf z_t,t)=\frac{\hat{\mathbf x}_\theta(\mathbf z_t,t,\mathbf s_t)-\mathbf z_t}{1-t}. \tag{4}
$$

式 (5) 用已知干净图 $\mathbf x$ 同样构造目标速度 $\mathbf v^\star$，对比预测速度的平方误差，期望覆盖时间、图像、噪声与图尺寸。公开训练代码先对每个 patch 的速度 MSE 求均值，再按生成序列长度的平方根倒数加权做归约。这是代码中的跨图权重细节。 [论文 §3.3](https://arxiv.org/pdf/2605.12500v1#page=9) · [官方速度误差和聚合](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/training/sensenovavl/model/sensenovavl_moe_chat/modeling_sensenovavl_chat_mot.py#L1441-L1482)

$$
\mathcal L_{\mathrm{Gen}}=\mathbb E_{t,\mathbf x,\boldsymbol\epsilon,(H,W)}\!\Big[\big\|\mathbf v_\theta(\mathbf z_t,t)-\mathbf v^\star\big\|_2^2\Big],\qquad
\mathbf v^\star=\frac{\mathbf x-\mathbf z_t}{1-t}. \tag{5}
$$

### 2.4 文本与参考图的 CFG · 公式 (6)

编辑时既要完成文字指令，又要保留参考图的约束。无分类器引导（CFG）将完整条件、仅图条件与无条件的预测组合起来。训练以 10% 概率只去掉文本条件，另有 10% 同时去掉图和文本条件。式 (6) 保留原文 score 写法，左端在这里指引导后的 score。$p$ 是相应条件下的图像分布，$c_{\mathrm{txt}}$ 是文字条件，$c_{\mathrm{img}}$ 是参考图上下文，$\nabla_{\mathbf x}$ 是对图像变量取梯度。先从无条件预测起步，用 $\gamma_{\mathrm{img}}$ 加回图像增量，再用 $\gamma$ 调整文本增量。 [论文 §3.3](https://arxiv.org/pdf/2605.12500v1#page=9) · [官方 U1 条件丢弃预设](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/training/shell/train_u1/8B.sh#L87-L91)

$$
\begin{aligned}
\nabla_{\mathbf{x}}\log p(\mathbf{x}\mid c_{\mathrm{img}},c_{\mathrm{txt}})
={}&\ \gamma\Big(\nabla_{\mathbf{x}}\log p(\mathbf{x}\mid c_{\mathrm{img}},c_{\mathrm{txt}})
-\nabla_{\mathbf{x}}\log p(\mathbf{x}\mid c_{\mathrm{img}})\Big)\\
&+\gamma_{\mathrm{img}}\Big(\nabla_{\mathbf{x}}\log p(\mathbf{x}\mid c_{\mathrm{img}})
-\nabla_{\mathbf{x}}\log p(\mathbf{x})\Big)+\nabla_{\mathbf{x}}\log p(\mathbf{x}).
\end{aligned} \tag{6}
$$

实现把这组差分用在**速度预测**上。论文采用 $\gamma=4$、$\gamma_{\mathrm{img}}=1$，配合 timestep shift 3.0 和全局 CFG 重归一。图像权重为 1 时，代码在仅图速度上加文本差分，只计算完整条件与仅图条件两路。全局重归一用完整条件与引导后速度范数的比值限制放大，随后 Euler 更新像素并恢复图像网格。纯文生图对应有文本与无条件两路。 [论文 §3.3](https://arxiv.org/pdf/2605.12500v1#page=9) · [官方编辑 CFG、归一化与像素更新](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/src/sensenova_u1/models/neo_unify/modeling_neo_chat.py#L1629-L1700) · [官方推理时间表](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/src/sensenova_u1/models/neo_unify/modeling_neo_chat.py#L431-L455)

## 3. 数据、训练与推理

### 3.1 数据怎样进入训练

**理解数据**由网页纯文本、图文对和交替文档整理而来。预训练语料按图文对 32%、caption 17%、信息图理解 14%、纯文本 37% 组织。流程包括跨源去重、内容及安全过滤、图像质量过滤，以及按 CLIP 对齐程度平衡的重新描述。中训主要来自 SenseNova V6.5 内部数据，通用、Agent 与空间、知识推理、纯文本分别占 39.2%、22.3%、19.3%、19.2%。图像先用 CLIP embedding 聚类后均匀抽样，再按感知和语义属性分层。扩写指令时改变表达、格式、场景和任务难度，随后重新生成回答，按标注正确性、视觉依据和指令遵循过滤。SFT 从同一候选池再选较高分样本，组合出长上下文、多图、多轮样本，给推理样本做难度筛选，并把含糊要求改写得更明确。SFT 理解语料中，空间、通用多模态、推理、通用 NLP、OCR 与文档、Agent 函数调用依次约占 15%、13%、12%、11%、11%、10%，其余含长上下文、代码、多轮等。 [论文 §4.1](https://arxiv.org/pdf/2605.12500v1#page=13)

![图 7。理解语料由多领域输入进入均衡采样，再作指令扩写和多维质量过滤。](/sensenova-u1/fig07.png)

<p class="note-caption">图 7 · 先看输入域，再看中间的分布平衡、指令扩写和质量过滤。<a href="https://arxiv.org/pdf/2605.12500v1#page=14">论文 p. 14</a></p>

**生成数据**覆盖自然内容、设计、人物和合成图。文生图是文字与目标图配对，自然、人物、设计约为 40.5%、26.7%、20.7%，另有复杂信息图、双语文字和长尾类别。编辑数据主要从网络规模语料来，样本包括源图、指令和目标结果，自然场景与人物约占 52.3% 和 14.7%。除常规过滤，编辑指令拆成「该变什么」和「哪些内容要留下」，连同对源图的物理一致性一起核验。交替数据包含按顺序排列的文字和图片，生活约 44%、信息图约 29%、视频约 19%、推理约 8%，推理子类含显式思维链。交替样本经预处理、任务相关合成和后处理，核查文字、图片、图文对应和整段轨迹。 [论文 §4.2](https://arxiv.org/pdf/2605.12500v1#page=14)

![图 8。四张旭日图分别给出理解、文生图、编辑和交替数据的类别比例。](/sensenova-u1/fig08.png)

<p class="note-caption">图 8 · 内圈是大类，外圈是细分类。四张图各自使用对应语料的比例口径。<a href="https://arxiv.org/pdf/2605.12500v1#page=15">论文 p. 15</a></p>

![图 9。文生图与编辑数据经过低层过滤、去重、视觉语言模型描述和质量过滤。](/sensenova-u1/fig09.webp)

<p class="note-caption">图 9 · 先按分辨率、光照、清晰度等过滤，再用感知哈希去近重复，接着用 Qwen3-VL-32B-Instruct 生成长短描述并打标签，最后做审美与异常元素过滤。<a href="https://arxiv.org/pdf/2605.12500v1#page=15">论文 p. 15</a></p>

### 3.2 从理解热身到联合 SFT

![表 2。理解热身、三段生成预训练、联合中训和 SFT 的学习率、步数、分辨率、数据配比与损失权重。](/sensenova-u1/table02.png)

<p class="note-caption">表 2 · 横向看冻结与解冻前后的训练阶段，纵向对照 CE/MSE 权重、生成分辨率、累计训练 token 与任务采样比。<a href="https://arxiv.org/pdf/2605.12500v1#page=10">论文 p. 10</a></p>

1. **理解热身。** 从预训练 NEO 初始化。融合时空 QK 后先冻结其余参数，只微调注意力相关投影与 norm，到理解准确率恢复。随后解冻理解分支，用相同中训语料以 $2\times10^{-5}$ 继续训练。表 2 合计 120K 步、0.75T token。
2. **生成预训练。** 冻结理解路，用它给生成路提供上下文，先学文生图，再加入编辑、推理和交替。Phase I 按表 2 在 256²–512² 训练 120K 步，学习率 $2\times10^{-4}$。正文把 1024² 列为原样本范围，高于 512² 的样本保持宽高比缩小。Phase II 将训练范围移到 512²–2048²，跑 60K 步、$10^{-4}$。Phase III 再跑 120K 步，$10^{-4}$ 余弦衰减到 $2\times10^{-5}$，文生图、编辑、交替采样分配为 0.56、0.37、0.07。A3B 生成专家平衡损失系数为 $5\times10^{-3}$。
3. **联合中训。** 解冻两路，以理解、文生图、编辑、交替的 0.33:0.37:0.24:0.06 配比训练 84K 步，学习率 $2\times10^{-5}$。论文报告约 40K 步、少于 80M 数据时接近收敛。两路损失按式 (1) 用 0.1:1。A3B 的理解和生成专家平衡损失系数均为 $10^{-3}$。
4. **联合 SFT。** 使用高质量指令样本，沿用中训的任务采样比和损失权重，全模型训练 9K 步，学习率由 $2\times10^{-5}$ 余弦衰减至 0。 [论文 §3.4、表 2](https://arxiv.org/pdf/2605.12500v1#page=9)

表 2 给出 AdamW（$\beta_1=0.9$、$\beta_2=0.95$、$\epsilon=10^{-8}$）、权重衰减 0、梯度范数裁剪至 1.0。生成预训练 EMA 为 0.9999，联合中训及 SFT 为 0.999。表中的生成时间采样为 logit-normal，$\mu=-0.8$、$\sigma=0.8$。公开 8B 启动预设的 `P_mean`、`P_std` 也为 -0.8、0.8，预设选用 `standard` 时间表，训练实现还提供按生成长度调整时间步的 `dynamic` 路径。两种 U1 公开启动预设的 EMA 为 0.9999，而论文表 2 的中训与 SFT 使用 0.999。论文的推理 shift 为 3.0。 [论文表 2](https://arxiv.org/pdf/2605.12500v1#page=10) · [官方 8B 预设](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/training/shell/train_u1/8B.sh#L68-L99) · [官方训练时间变换](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/training/sensenovavl/model/sensenovavl_moe_chat/modeling_sensenovavl_chat_mot.py#L558-L584)

### 3.3 文生图 RL · 公式 (7)–(9)

**动态分辨率热身。** RL 先多采容易的画幅与分辨率，训练稳定后再纳入较难组合。候选来自 $\{1{:}1,16{:}9,9{:}16,3{:}2,2{:}3\}$ 与目标面积 $\{1536^2,2048^2\}$。式 (7) 中 $p_i$ 是第 $i$ 个分辨率组合的基准概率，$d_i\in[0,1]$ 是按宽高比、像素数分配的难度，$e$ 是当前 epoch，$E_{\mathrm{warm}}$ 是热身长度。把进度与难度的差除以平滑边距 $\delta=0.3$，平移再裁剪到 $[0,1]$，乘到基准概率上。所有 $\hat p_i$ 再归一，用于采样；热身结束后恢复基准比例。 [论文 §3.4](https://arxiv.org/pdf/2605.12500v1#page=11)

$$
\hat p_i=p_i\cdot\mathrm{clamp}\!\left(\frac{\min(e/E_{\mathrm{warm}},1)-d_i}{\delta}+1,\;0,\;1\right). \tag{7}
$$

**文字渲染奖励。** 用 PaddleOCR 从生成图提取 $\hat T$，与要求渲染的 $T^*$ 比较。$\mathcal C$ 是文字项的 Counter，交集逐项取较小计数，并集逐项取较大计数，竖线表示多重集大小。式 (8) 的奖励同时考虑漏字和多出的字。 [论文 §3.4](https://arxiv.org/pdf/2605.12500v1#page=11)

$$
r_{\mathrm{ocr}}=\frac{|\mathcal C(\hat T)\cap\mathcal C(T^*)|}{|\mathcal C(\hat T)\cup\mathcal C(T^*)|}. \tag{8}
$$

**风格与偏好奖励。** 对明确指定风格的 prompt，由 VLM judge 打 $s\in\{1,2,3,4\}$，线性映射到 $r_{\mathrm{sty}}\in[0,1]$。美学奖励用 HPSv3 打分，论文的无编号式 $r_{\mathrm{aes}}=H_{\mathrm{v3}}(\mathbf x,p)$ 接收生成图 $\mathbf x$ 与其 prompt $p$。联合 RL 中，第一组 prompt 要同时满足文字和风格，用式 (9) 把 $r_{\mathrm{ocr}}$ 与加权风格分相加，$\lambda_{\mathrm{sty}}=0.5$。第二组一般文生图 prompt 只用美学分。两组逐 epoch 轮换。作者观察到 HPSv3 组倾向较暗背景，对 OCR 的帮助有限。 [论文 §3.4](https://arxiv.org/pdf/2605.12500v1#page=11)

$$
r=r_{\mathrm{ocr}}+\lambda_{\mathrm{sty}}\cdot r_{\mathrm{sty}}. \tag{9}
$$

先用英中双语渲染 prompt 跑 Flow-GRPO，训练 600 epochs，学习率 $10^{-5}$，KL 系数 $\beta=0.01$。每个 epoch 抽 48 个 prompt，每个生成 16 张候选图，用 10 步 Flow Matching、CFG 4.0 和噪声等级 0.7，前 200 epochs 做分辨率热身。之后进入双奖励组轮换，8B 训练 1,600 epochs，A3B 训练 200 epochs。报告在这部分冻结理解路、生成路最后三层和 MLP 头以缓解网格伪影，作者怀疑独立回归 $32\times32$ patch 的末端结构参与造成伪影。原文没有展开 Flow-GRPO 的更新式、每个画幅的难度或基准概率。 [论文 §3.4](https://arxiv.org/pdf/2605.12500v1#page=11)

### 3.4 蒸馏与服务

DMD2 将报告的图像生成函数评估次数从 100 降到 8。学生 $G$ 是待蒸馏生成器，$F$ 跟踪学生当前生成分布的 score，teacher $T$ 提供目标分布 score，三者都从 teacher 初始化。$F$ 每更新五次才更新一次 $G$。更新生成分支的 MoT 参数和 patch 编解码层。其蒸馏混合文生图、编辑、交替任务，后两类的 backward simulation 用真实参考图。$G$、$F$ 的学习率分别为 $2\times10^{-6}$ 和 $4\times10^{-7}$，AdamW 的 betas 是 $(0.0,0.999)$，weight decay 0.01。模拟采用 Euler、shift 3.0 和 CFG 4.0。官方公开仓库覆盖 U1 混合任务训练和推理，本次对应的固定提交未见式 (7)–(9) 的 RL 或 DMD2 训练入口。 [论文 §3.4](https://arxiv.org/pdf/2605.12500v1#page=12) · [官方训练代码范围](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/training/README.md#L215-L226)

![图 5。LightLLM 管理多模态前缀、文本与控制流，LightX2V 迭代生成像素，两端交换生成状态。](/sensenova-u1/fig05.png)

<p class="note-caption">图 5 · 看理解侧算出的上下文状态如何交给生成侧。两侧可各自调度和设定并行度。<a href="https://arxiv.org/pdf/2605.12500v1#page=12">论文 p. 12</a></p>

服务层用 LightLLM 做多模态 prefill、流式文本与控制流，LightX2V 去噪。两端用页锁定共享内存和传输 kernel 交接生成状态。理解侧支持张量并行，生成侧可用 CFG 或序列并行。可以分别放在不同 GPU 组，也可在相同组内分进程部署。论文 8B 生成 2048² 在分离部署的 TP2 + CFG2 设置下，5090 与 L40S 的每步延迟为 0.415 s 和 0.443 s。编辑和文生图的 KV cache 都从理解侧来，因此作者报告两者延迟形态近似。 [论文 §3.5](https://arxiv.org/pdf/2605.12500v1#page=12) · [官方服务说明](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/docs/inference_infra.md#L7-L26)

![图 6。文本块使用因果掩码，含图像 token 的行把 key 范围扩展到图像跨度末端。](/sensenova-u1/fig06.png)

<p class="note-caption">图 6 · 纯文本块保持标准因果快速路径。图像行可读取前文与同一图像段的完整网格。<a href="https://arxiv.org/pdf/2605.12500v1#page=13">论文 p. 13</a></p>

报告的 prefill kernel 通过可选的 `b_image_token_end` 按查询块决定是否扩展 key 范围，使图像段内的双向访问与文本的标准因果路径共存。报告实现了 Triton 和改版 FlashAttention3，分别侧重接入和吞吐。仓库服务说明将标记参数写作 `image_token_tag`。 [论文 §3.5](https://arxiv.org/pdf/2605.12500v1#page=13) · [官方混合 attention 说明](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/docs/inference_infra.md#L23-L38)

## 4. 主实验

主结果分别考查理解、文生图、编辑和交替生成。各表保留原有分组、模型与分项。表中 `–` 表示原表未给数值。理解优先用基线官方成绩，缺少时用 vLLM 和基线推荐配置在 EvalScope 重评。生成结果是与各基线报告的比较，训练数据量、模型规模或采样预算未逐项控制。论文没有统一列出所有评测的样本数。 [论文 §5.1](https://arxiv.org/pdf/2605.12500v1#page=16)

### 4.1 图像与文本理解 · 表 3–4

论文的多模态和纯文本理解使用 EvalScope 的 `llm_recall`，裁判为 `gpt-4o-mini-2024-07-18`。U1 开启 thinking，temperature 0.6、top-p 0.95、top-k 20、重复惩罚 1.0，最长 40,960 token、超时 600 s。空间测量、关系和视角推理由 EASI 评测，VSI-Bench 默认 32 帧，表 3 星号标出 Qwen 的 128 帧结果。任务分数越高越好。 [论文 §5.1.1–5.1.2](https://arxiv.org/pdf/2605.12500v1#page=16)

![表 3。8B 与 A3B 对比 Qwen3VL、Qwen3.5、Gemma4 和 LongCat-Next 的多模态理解结果。](/sensenova-u1/table03.png)

<p class="note-caption">表 3 · 包括 STEM 推理、通用视觉问答、OCR、幻觉、视觉推理和空间智能。VSI-Bench 中星号为 128 帧。<a href="https://arxiv.org/pdf/2605.12500v1#page=16">论文 p. 16</a></p>

8B 的 MathVision 为 75.82，高于同 LLM 系列的 Qwen3VL-8B（62.70），低于 Qwen3.5-9B（78.90）。A3B 的 OCRBench 为 91.90，但 InfoVQA 83.04 低于 Qwen3.5-35BA3B 的 90.76 和 Gemma4 的 94.22。VSI-Bench 上 8B 为 62.66，A3B 在 MindCube-Tiny 为 70.86，两项均居表首。表 3 的任务差异表明原生接口可以兼顾部分数学和空间任务，OCR 和视觉推理仍随数据集变化。 [论文表 3](https://arxiv.org/pdf/2605.12500v1#page=16)

![表 4。与 Qwen3VL、Qwen3.5 和 Gemma4 比较知识问答、可验证指令遵循和 Agent 任务。](/sensenova-u1/table04.png)

<p class="note-caption">表 4 · MMLU-Pro、MMLU-Redux、C-Eval、SuperGPQA 看知识与专业推理，IFEval、IFBench 看约束遵循，τ²-Bench 与 Claw-Eval 看工具交互。<a href="https://arxiv.org/pdf/2605.12500v1#page=17">论文 p. 17</a></p>

两版在 IFBench 为 67.01、79.79，分别超过 Qwen3.5-9B、35BA3B 的 64.50、70.20。IFEval 结果则是 8B 91.13 低于 Qwen3.5-9B 91.50，A3B 92.39 高于 Qwen3.5-35BA3B 91.90。τ²-Bench 看 Retail、Airline、Telecom 等交互任务的端到端完成，Claw-Eval 还用轨迹、日志和重复试验考查可靠性。两版在 τ²-Bench 分别为 71.70 和 75.39，高于对应 Qwen3VL 的 31.65 和 46.40，低于对应 Qwen3.5 的 79.10 和 81.20。 [论文 §5.1.2、表 4](https://arxiv.org/pdf/2605.12500v1#page=17)

### 4.2 常规文生图 · 表 5–10

论文以 2K 生成，再下采样到 1K 评估。以下各基准按自己的任务定义计分，分数越高越好。 [论文 §5.1.3](https://arxiv.org/pdf/2605.12500v1#page=18)

**GenEval** 检查单物体、双物体、计数、颜色、位置和属性绑定是否符合 prompt。两版 Overall 均为 0.91，略高于 Tuna、OneCAT 和 NEO-unify 8B 的 0.90。属性绑定 8B 为 0.76、A3B 为 0.77，低于 Tuna 的 0.83 和 Mogao 的 0.80。 [论文表 5](https://arxiv.org/pdf/2605.12500v1#page=18)

![表 5。GenEval 对照闭源生成器、专用生成器与统一模型的六项物体组合能力。](/sensenova-u1/table05.png)

<p class="note-caption">表 5 · 对照计数、位置和属性绑定，避免只看 Overall。<a href="https://arxiv.org/pdf/2605.12500v1#page=18">论文 p. 18</a></p>

**DPG-Bench** 检查长而密集的描述能否落到图上，分为整体、实体、属性、关系和其他要求。A3B 的 Global 为表首 94.19，Overall 88.14 与 Z-Image 持平，低于 Seedream 4.5 的 88.63、Qwen-Image 的 88.32，8B 为 87.78。 [论文表 6](https://arxiv.org/pdf/2605.12500v1#page=19)

![表 6。DPG-Bench 分别报告 Global、Entity、Attribute、Relation、Other 和 Overall。](/sensenova-u1/table06.png)

<p class="note-caption">表 6 · 整体场景一致性与各细项匹配分别计分。<a href="https://arxiv.org/pdf/2605.12500v1#page=19">论文 p. 19</a></p>

**OneIG-Bench** 分英语与中文，按对齐、文字、推理、风格、多样性评分。A3B 在 EN 对齐为 0.887，低于 Emu3.5 的 0.902。8B 的 EN 文字分 0.969，低于 Emu3.5 的 0.994，表值与正文声称两种语言的文字项都第一有出入。ZH 文字分 0.977 在表中最高，ZH 总分 A3B 0.540、8B 0.535，均低于 Qwen-Image 的 0.548。 [论文 p. 19–20、表 7–8](https://arxiv.org/pdf/2605.12500v1#page=20)

![表 7。OneIG 英文，对照 Emu3.5、Qwen-Image 和 Gemini 等的分项与总分。](/sensenova-u1/table07.png)

<p class="note-caption">表 7 · 英文测试的 Text 与 Alignment 要分别看。<a href="https://arxiv.org/pdf/2605.12500v1#page=20">论文 p. 20</a></p>

![表 8。OneIG 中文，对照 Qwen-Image、Seedream、Emu3.5 等的分项与总分。](/sensenova-u1/table08.png)

<p class="note-caption">表 8 · 中文测试中 8B 文字分最高，Qwen-Image 的总分最高。<a href="https://arxiv.org/pdf/2605.12500v1#page=20">论文 p. 20</a></p>

**TIIF-Bench** 的 testmini 短、长指令分别检查属性、关系、推理及其组合，以及风格、图中文字与真实场景要求。8B 两个 Overall 分别为 89.74 和 89.17，高于 GPT-Image-1 的 89.15 和 88.29、Emu3.5 的 89.48 和 88.18。Emu3.5 在长指令文字项为 95.93，8B 为 82.81。 [论文表 9–10](https://arxiv.org/pdf/2605.12500v1#page=21)

![表 9。TIIF testmini 短指令，按基础、组合要求和设计分项。](/sensenova-u1/table09.png)

<p class="note-caption">表 9 · 短指令看基础属性、关系和推理，以及它们的组合。<a href="https://arxiv.org/pdf/2605.12500v1#page=21">论文 p. 21</a></p>

![表 10。TIIF testmini 长指令，保留相同分项与闭源、开源基线。](/sensenova-u1/table10.png)

<p class="note-caption">表 10 · 长指令看分项变化，Overall 高分可与 Text 上的落后同时出现。<a href="https://arxiv.org/pdf/2605.12500v1#page=21">论文 p. 21</a></p>

### 4.3 文字、信息图与知识生成 · 表 11–15

**CVTG-2K** 要求在同张图里画对 2–5 个文字区域，比较词准确率、字符级归一化编辑距离得分（NED，越高越相似）与图文相似度（CLIPScore）。8B 平均词准确率 0.940，高于 Emu3.5 的 0.912 和 Seedream 4.5 的 0.899，A3B 为 0.881。8B 的 0.825 CLIPScore 低于 Lumina-DiMOO 的 0.831。 [论文表 11](https://arxiv.org/pdf/2605.12500v1#page=22) · [CVTG-2K 指标](https://arxiv.org/html/2503.23461v1)

![表 11。CVTG-2K 报告 NED、CLIPScore 和不同文字区域数量下的词准确率。](/sensenova-u1/table11.png)

<p class="note-caption">表 11 · 先看 2 到 5 个文字区域的各列，再看词准确率平均值。<a href="https://arxiv.org/pdf/2605.12500v1#page=22">论文 p. 22</a></p>

**LongText-Bench** 看英文与中文长文字的渲染正确性。8B 报告 EN 0.979、ZH 0.962，A3B 为 0.950、0.955。Seedream 4.5 是两列最高（0.989、0.987），JoyAI-Image 的 ZH 0.963 略高于 8B。 [论文表 12](https://arxiv.org/pdf/2605.12500v1#page=22)

![表 12。LongText-Bench 分别比较英文与中文的长文字渲染得分。](/sensenova-u1/table12.png)

<p class="note-caption">表 12 · 两个语言轨道单独计分。<a href="https://arxiv.org/pdf/2605.12500v1#page=22">论文 p. 22</a></p>

**IGenBench** 用可核验的问题检查文字、数据、图表与布局。Q-ACC 按检查问题统计正确率，I-ACC 要整张图的约束全部通过。8B 为 0.51 / 0.04，A3B 为 0.42 / 0.02，高于 Qwen-Image 的 0.36 / 0.01 和 Z-Image-Turbo 的 0.35 / 0.00。Nano-Banana-Pro 为 0.90 / 0.49，整图约束仍是主要难点。 [论文表 13](https://arxiv.org/pdf/2605.12500v1#page=23) · [IGenBench 指标](https://arxiv.org/html/2601.04498v1)

![表 13。生成信息图的题目分类正确率和整图正确率。](/sensenova-u1/table13.png)

<p class="note-caption">表 13 · 最右两列分别衡量单个检查项通过和整图全部通过。<a href="https://arxiv.org/pdf/2605.12500v1#page=23">论文 p. 23</a></p>

**BizGenEval** 看商业视觉内容的版面、属性、文字与知识，表的每格分别为 hard / easy。8B 的 Overall 为 39.7 / 61.7，A3B 为 28.2 / 51.9，在表中开源模型居前。GPT-Image-2 为 82.1 / 92.5，Nano-Banana-Pro 为 76.7 / 93.7，8B 的 hard Knowledge 仅 3.5。 [论文表 14](https://arxiv.org/pdf/2605.12500v1#page=23)

![表 14。BizGenEval 比较商业视觉生成的版面、属性、文字、知识及平均分。](/sensenova-u1/table14.png)

<p class="note-caption">表 14 · 每格前项为 hard、后项为 easy。知识项的差距比版面更大。<a href="https://arxiv.org/pdf/2605.12500v1#page=23">论文 p. 23</a></p>

**WISE** 检查图像是否画出了 prompt 隐含的文化、时间、空间与科学知识。A3B-SFT 开启先文本推理再画图的思维链（CoT）后，Overall 从 0.74 到 0.81，8B-SFT 从 0.69 到 0.78。表中 BAGEL 为 0.49、其 CoT 版为 0.70，GPT-Image-1 为 0.80，Nano-Banana-Pro 为 0.87。8B 的 Space 在两种设置下均为 0.82。 [论文表 15](https://arxiv.org/pdf/2605.12500v1#page=24)

![表 15。WISE 按文化、时间、空间、生物、物理与化学分项，U1-SFT 分别报告有无 CoT。](/sensenova-u1/table15.png)

<p class="note-caption">表 15 · 同一模型尺寸内比较有无 CoT，收益集中在部分知识类别。<a href="https://arxiv.org/pdf/2605.12500v1#page=24">论文 p. 24</a></p>

### 4.4 图像编辑 · 表 16–18

编辑要求做对目标修改，同时保留源图中无关的内容。论文涵盖单图、多图与推理编辑，主表按 benchmark 报分，未统一拆出单图与多图的控制对照。 [论文 §5.1.4](https://arxiv.org/pdf/2605.12500v1#page=25)

**ImgEdit** 看增加、调整、提取、替换、删除、背景、风格、复合与动作等编辑。A3B 3.91、8B 3.90，超过 BAGEL 3.20、OmniGen2 3.44，落后 Ovis-U1 3.97、Emu3.5 4.41 和 Qwen-Image-Edit-2511 4.51。8B 的 Hybrid 为 3.03，Qwen-Image-Edit-2511 为 4.16。 [论文表 16](https://arxiv.org/pdf/2605.12500v1#page=25)

![表 16。ImgEdit 对比各类编辑的分数，包含统一模型、专用编辑器与闭源模型。](/sensenova-u1/table16.png)

<p class="note-caption">表 16 · 留意风格（Style）与复合编辑（Hybrid）的差异。<a href="https://arxiv.org/pdf/2605.12500v1#page=25">论文 p. 25</a></p>

**GEdit-Bench** 表 17 采用英文轨道。$G_{\mathrm{SC}}$ 衡量编辑语义与要求是否相符，$G_{\mathrm{PQ}}$ 衡量视觉质量，$G_{\mathrm O}$ 是综合分，越高越好。8B 为 8.27 / 7.49 / 7.47，A3B 为 8.07 / 7.36 / 7.32。8B 的语义一致性略高于 Emu3.5 和 Z-Image-Edit 的 8.11，但整体低于两者的 7.59 和 7.57，也低于 Qwen-Image-Edit-2511 的 7.88。 [论文表 17](https://arxiv.org/pdf/2605.12500v1#page=26) · [GEdit-Bench 指标](https://arxiv.org/html/2504.17761v1)

![表 17。GEdit 英文编辑评测，对比语义一致性、视觉质量和整体得分。](/sensenova-u1/table17.png)

<p class="note-caption">表 17 · 对照三列可区分指令做对和编辑图本身的质量。<a href="https://arxiv.org/pdf/2605.12500v1#page=26">论文 p. 26</a></p>

**RISEBench** 要先推断时序、因果、空间或逻辑关系。IR 检查指令推理，AC 检查非目标外观保留，VP 检查结果是否合理。A3B-SFT 启用 CoT 后从 25.3 到 30.0，Logical 从 7.1 到 20.0，Temporal 从 25.9 到 24.7。8B-SFT 从 23.9 到 26.9。A3B-CoT 高于表中 Qwen-Image-Edit-2511（19.4）和 BAGEL-CoT（11.9），低于 Nano-Banana（32.8）及 GPT-Image-1.5（50.0）。 [论文表 18](https://arxiv.org/pdf/2605.12500v1#page=27) · [RISEBench 指标](https://arxiv.org/html/2504.02826v1)

![表 18。RISEBench 四类视觉推理编辑和 IR、AC、VP，呈现两个尺寸的有无 CoT 对照。](/sensenova-u1/table18.png)

<p class="note-caption">表 18 · 同一尺寸的上下两种 CoT 条件最好按分项一起读。<a href="https://arxiv.org/pdf/2605.12500v1#page=27">论文 p. 27</a></p>

### 4.5 图文交替与统一推理 · 表 19–22

**OpenING** 把完整性、质量、丰富度、正确性、人类偏好对齐、图文一致性与多步一致性合起来评分。A3B-SFT 与 8B-SFT 均开启 CoT，Overall 为 9.16 和 9.07，高于 Nano-Banana 8.85、Wan-Weaver 8.67 和 GPT-4o + DALL-E3 8.20。U1 没有同表无 CoT 对照。 [论文表 19](https://arxiv.org/pdf/2605.12500v1#page=28)

![表 19。OpenING 对比 U1 与闭源、组合式和原生系统的开放式图文交替表现。](/sensenova-u1/table19.png)

<p class="note-caption">表 19 · 图文一致性与多步一致性单列，U1 两行都开启 CoT。<a href="https://arxiv.org/pdf/2605.12500v1#page=28">论文 p. 28</a></p>

**VBVR-Image (Preview)** 用生成图解决迷宫、图案探索和空间推断等视觉问题，在预览子集上报告域内、域外分数。A3B-SFT 总分 68.9、8B-SFT 68.8，Nano-Banana-2 为 62.3、GPT-Image-2 为 60.1、VBVR-ThinkMorph 为 63.0。表中 `VBVR-` 前缀标记用 VBVR 训练集调过的基线。8B 的域外平均 66.8 高于 A3B 的 64.0。 [论文表 20](https://arxiv.org/pdf/2605.12500v1#page=28)

![表 20。VBVR-Image 预览版，分域内与域外并对比是否用 VBVR 训练集调过的基线。](/sensenova-u1/table20.png)

<p class="note-caption">表 20 · 总分接近时，看域内与域外的不同表现。<a href="https://arxiv.org/pdf/2605.12500v1#page=28">论文 p. 28</a></p>

**Uni-MMMU** 这里用 Generation aids Understanding（GaU）设置，四类任务都报告文本答案准确率，迷宫和滑块按完整样本计算。8B-SFT 平均 35.0、A3B-SFT 32.6，高于 Nano-Banana 27.4 和 BAGEL 20.5，主要优势在拼图和迷宫。8B 滑块为 0.0，几何 24.2，低于 Nano-Banana 的几何 47.8。 [论文表 21](https://arxiv.org/pdf/2605.12500v1#page=29)

![表 21。Uni-MMMU 的 GaU 结果包含拼图、迷宫、滑块和几何的文本正确率。](/sensenova-u1/table21.png)

<p class="note-caption">表 21 · 迷宫和滑块按整道样本评分，即多步解对才算成功。<a href="https://arxiv.org/pdf/2605.12500v1#page=29">论文 p. 29</a></p>

**RealUnify** 分理解帮助生成（UEG）和生成帮助理解（GEU）。原表报告逐步推理成绩，U1 的 GEU 由单次交替过程产生，UEG 用文生图推理。8B-SFT 的 UEG 55.7、GEU 47.5、总分 52.4，A3B-SFT 总分 50.5，BAGEL 42.9、Ovis-U1 35.4、OneCAT 35.1、UniPic2 33.8。GaU 和 GEU 的分数来自任务设置，表内没有给同一模型屏蔽图像生成的对照来估计生成贡献。 [论文表 21–22](https://arxiv.org/pdf/2605.12500v1#page=29)

![表 22。RealUnify 的双向任务、两种方向的平均分与总分。](/sensenova-u1/table22.png)

<p class="note-caption">表 22 · 分别看 Avg-UEG、Avg-GEU 与总分，U1 在两个方向用了不同推理流程。<a href="https://arxiv.org/pdf/2605.12500v1#page=29">论文 p. 29</a></p>

## 5. 消融与验证

论文的三组实验分别问：不靠预训练视觉编码器和 VAE 能否保留细节，已预训练的两路能否共同中训，以及生成和编辑随训练量怎样变化。 [论文 §5.2](https://arxiv.org/pdf/2605.12500v1#page=29)

### 5.1 近无损接口 · 重建和编辑

作者用此前的 **2B NEO-unify** 做重建和编辑。MS-COCO 2017 重建中，理解路冻结，生成路预训练 90K 步。看匹配分辨率的 512² 两行，线性下采样率为 32 的 NEO-unify 与下采样率 8 的 FLUX.1-dev VAE 都是 31.56 dB PSNR，分别为 0.85 与 0.93 SSIM。PSNR 看像素误差，SSIM 看结构相似度，两者都越高越好。SDXL VAE、SD3 VAE、RAE、UniFlow 和 UAE 的行使用 256²，不能直接当成同分辨率的比较。表 23 支持在较粗的 patch 网格下仍能恢复细节，SSIM 则保留了与 VAE 的差距。 [论文 §5.2.1、表 23](https://arxiv.org/pdf/2605.12500v1#page=30)

![表 23。MS-COCO 2017 的重建对照，下方两行分别是 512 分辨率的 FLUX.1-dev VAE 与 2B NEO-unify。](/sensenova-u1/table23.png)

<p class="note-caption">表 23 · 按相同分辨率读 PSNR、SSIM 和下采样率，最后两行都是 512。<a href="https://arxiv.org/pdf/2605.12500v1#page=30">论文 p. 30</a></p>

![图 10。四列分别为原图、2B NEO-unify、RAE 和 FLUX-VAE，展示书页、室内、人物和路牌的重建。](/sensenova-u1/fig10.webp)

<p class="note-caption">图 10 · 观察路牌、书页与衣物等局部细节。图中是域外样例，表 23 在 MS-COCO 2017 上计分。<a href="https://arxiv.org/pdf/2605.12500v1#page=30">论文 p. 30</a></p>

编辑验证同样冻结 2B 的理解路。参考图和指令只从理解路提供条件，生成路用公开文生图与编辑数据混训 60K 步，ImgEdit 为 3.32。图 11 展示按指令改背景、改风格和替换对象。冻结配置说明理解表示可以作为生成条件，但这组实验没有以等训练预算替换视觉接口并比较编辑质量。 [论文 §5.2.1](https://arxiv.org/pdf/2605.12500v1#page=30)

![图 11。2B NEO-unify 根据 ImgEdit 指令编辑参考图，左右并列展示输入与生成图。](/sensenova-u1/fig11.webp)

<p class="note-caption">图 11 · 对照输入和结果，检查该改的对象与应保留的主体。<a href="https://arxiv.org/pdf/2605.12500v1#page=31">论文 p. 31</a></p>

### 5.2 MoT 联合中训 · 理解有没有掉点

8B-MoT 从两路都预训练过的状态开始联合中训。图 12 的多模态理解均分 72.1→73.2，纯文本理解 77.7→77.8，DPG 84.7→86.5，GEdit 69.1→69.9（图中换算到 0–100）。在这套混合语料和 CE:MSE 0.1:1 的配置下，生成和编辑变好，理解均分维持或略升。比较变量是同一 MoT 联合中训前后，未给同预算去掉分支解耦或只训单任务的对照，不能量化 MoT 相对于共享参数的净收益。 [论文 §5.2.2、图 12](https://arxiv.org/pdf/2605.12500v1#page=31)

![图 12。8B-MoT 中训前后，多模态理解平均、文本理解平均、DPG 及 GEdit 四列各有两根柱。](/sensenova-u1/fig12.png)

<p class="note-caption">图 12 · 深色是中训前，浅色是中训后。GEdit 这里换算到 0–100，纵轴从 65 起。<a href="https://arxiv.org/pdf/2605.12500v1#page=31">论文 p. 31</a></p>

### 5.3 数据扩展 · 四条学习曲线

图 13 将 8B-MoT 的 DPG、WISE、GEdit、RISEBench 随训练 token 绘出。DPG 用 512，其余用 1024。从图上约读，DPG 从约 80 升到约 86，增幅主要在早段。WISE 从约 42 升到约 68，GEdit 从约 6.6 升到约 7.1，RISEBench 从约 11 升至约 20，部分区间有平台或回落。随着训练量增长，任务数据和训练阶段也推进，且没有同 token 数的替代架构曲线。这张图支持该训练配方能扩展到多任务，无法单从曲线把增益分配给训练量、数据构成或架构。 [论文 §5.2.3、图 13](https://arxiv.org/pdf/2605.12500v1#page=32)

![图 13。四条数据扩展曲线分别是 DPG-Bench、WISE、GEdit-Bench 和 RISEBench，横轴为训练 token 数。](/sensenova-u1/fig13.png)

<p class="note-caption">图 13 · 读图时注意起始评估点和各自的纵轴。DPG 用 512，其他三项用 1024。<a href="https://arxiv.org/pdf/2605.12500v1#page=32">论文 p. 32</a></p>

原文这三组消融没有单独开关动态噪声尺度、噪声嵌入、RoPE 或 CFG，也没在同一设置逐项拆开奖励和蒸馏的质量贡献。WISE、RISEBench 提供了同尺寸有无 CoT 的对比，OpenING 只报告开启后的成绩。 [论文表 15、18、19、§5.2](https://arxiv.org/pdf/2605.12500v1#page=29)

## 6. 可视化与结论

VLA 样例每段操作视频均匀取四帧，展示模型根据稀疏画面理解对象状态、操作轨迹和任务进度。世界建模样例给一张机器臂视角的图和动作指令，要求生成合理的下一视觉状态。两组都是定性结果，报告没有给出闭环机器人控制成功率。 [论文 §5.3](https://arxiv.org/pdf/2605.12500v1#page=32)

![图 14。三组机器臂操作视频各均匀抽四帧，展示物体和操作进度随时间变化。](/sensenova-u1/fig14.webp)

<p class="note-caption">图 14 · 每行沿时间读四帧，观察动作如何改变对象的状态。<a href="https://arxiv.org/pdf/2605.12500v1#page=33">论文 p. 33</a></p>

![图 15。给定机器臂视角参考图和动作指令，模型生成动作后的场景预测。](/sensenova-u1/fig15.webp)

<p class="note-caption">图 15 · 对照参考图和动作结果。图中展示的是简化指令，实际推理使用原 prompt。<a href="https://arxiv.org/pdf/2605.12500v1#page=33">论文 p. 33</a></p>

SenseNova-U1 的实验表明，两路各用适合自己的目标和参数，也能借助共享注意力在同一序列里完成读图、生成和交替推理。像素接口在重建、文字渲染和构图上保留了足够信息支撑这些任务。复杂编辑的局部保真和整张信息图的约束满足率仍弱，末端 patch 独立回归的网格伪影也需要处理。 [论文 §3.4、§6](https://arxiv.org/pdf/2605.12500v1#page=34)

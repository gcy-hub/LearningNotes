---
type: paper
tags: ['Diffusion', 'DiT', 'Flow Matching', 'Unified Model', 'T2I', 'Image Editing', 'Distillation', 'Prompt Rewriting']
status: reading
summary: 'By mapping raw image pixels, text tokens, and task-specific conditions into a single shared token space, HiDream-O1-Image achieves a structural unification of multimodal inputs within an Unified Transformer (UiT) architecture.'
models: ['HiDream-O1-Image', 'HiDream-O1-Image-Pro', 'HiDream-O1-Image-Dev']
---

# HiDream-O1-Image: A Natively Unified Image Generative Foundation Model with Pixel-level Unified Transformer

> **参考来源** · HiDream.ai，2026 年 5 月 11 日。[arXiv:2605.11061v1](https://arxiv.org/abs/2605.11061v1) · [论文 PDF](https://arxiv.org/pdf/2605.11061v1) · [LaTeX 源包](https://arxiv.org/src/2605.11061v1) · [官方代码 `2c2d29f`](https://github.com/HiDream-ai/HiDream-O1-Image/tree/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4) · [公开 8B checkpoint](https://huggingface.co/HiDream-ai/HiDream-O1-Image)。图表页码均对应 v1 PDF。
>
> **精读进度**
>
> - 🔄 §1 引言 · 任务、动机和贡献
> - 🔄 §2 方法 · Pipeline、公式与公开实现
> - 🔄 §3 对比实验
> - 🔄 §4 消融实验

::: tip 发表信息
- **预印本首发**　2026 年 5 月 11 日（[arXiv v1](https://arxiv.org/abs/2605.11061v1)）
- **发表状态**　暂未查到正式发表记录。

**BibTeX**

```bibtex
@misc{cai2026hidream,
    author = {Cai, Qi and Chen, Jingwen and Gao, Chengmin and Gong, Zijian and Li, Yehao and Pan, Yingwei and Peng, Yi and Qiu, Zhaofan and Yu, Kai and Zhang, Yiheng and Ai, Hao and Bai, Siying and Chen, Yang and Chen, Zhihui and Gao, Fengbin and Guo, Ying and Li, Dong and Shen, Zhen and Shi, Leilei and Wang, Jing and Wang, Siyu and Wang, Yimeng and Zheng, Rui and Yao, Ting and Mei, Tao},
    title  = {{HiDream-O1-Image}: A Natively Unified Image Generative Foundation Model with Pixel-level Unified Transformer},
    year   = {2026},
    note   = {arXiv:2605.11061v1},
    url    = {https://arxiv.org/abs/2605.11061v1}
}
```
:::

## 1. 引言 · 任务、动机和贡献

HiDream-O1-Image 用同一个模型做三类任务。**文生图**从文字生成新图，**指令编辑**根据一张源图和指令改图，**主体定制**根据人物或物体的参考图，把指定主体放进新的场景。三类任务都输出 RGB 图像。

[![论文图 1。左侧雷达图比较文生图和文字渲染，右侧比较编辑和不同参考主体数量下的定制表现。](/hidream-o1-image/fig1-teaser.png)](/hidream-o1-image/fig1-teaser.png)

<p class="note-caption">图 1 · 报告首页的 teaser，左图看文生图，右图看编辑和主体定制。具体数值回查 §3 的原表。v1，p. 1。</p>

常见 latent DiT 先用 VAE 压缩目标图像，再在 latent 上去噪，同时用独立文本编码器给生成主干提供条件。压缩节省计算，但细笔画和纹理可能在编码时丢失。像素 DiT 可以直接在 RGB 上去噪，许多现有做法仍沿用独立文本编码器，且主要服务于文生图。作者想让同一主干直接处理文字、任务参考图和带噪像素，扩展到图像编辑与定制。[论文 §1](https://arxiv.org/pdf/2605.11061v1#page=6)

[![论文图 5。从左到右是 VAE latent DiT、保留独立文本编码器的像素 DiT、共享文本与图像 token 的 Unified Transformer。](/hidream-o1-image/fig5-architectures.png)](/hidream-o1-image/fig5-architectures.png)

<p class="note-caption">图 5 · 比较三种架构。看 (b) 到 (c) 的变化，文本改由骨干自身处理，任务图像也进入共享序列。条件图仍有视觉编码路径，细节见图 7。v1，p. 6。</p>

<mark class="hl-key">统一的是主干里的 token 序列，去噪的是目标图像的原始像素。</mark> 像素级统一 Transformer（Unified Transformer，UiT）接收不同模态的嵌入，保留文本所需的因果注意力，同时让生成 token 做全局注意力。独立的 Gemma Prompt Agent 可以先把含糊的要求改写为带主体、空间关系、文字内容与位置的明确提示。报告展示了 8B 与 200B+ 两种规模、约 2K 输出，以及由完整模型蒸馏得到的 28 步 Dev 版。8B 与 Pro 在 GenEval、DPG 和长文本渲染上有竞争力，编辑和多主体定制的相对排名随指标而变。[论文 §1、§3、§5–8](https://arxiv.org/pdf/2605.11061v1#page=6)

## 2. 方法 · Pipeline、公式与公开实现

### 2.1 沿图 7 走一遍

[![论文图 7。参考图经视觉编码，提示经 tokenizer，带噪目标经 patch embedding，时间步有独立嵌入。共享 Transformer 输出干净 patch 并拼回目标图。](/hidream-o1-image/fig7-model-pipeline.png)](/hidream-o1-image/fig7-model-pipeline.png)

<p class="note-caption">图 7 · 从下往上看。每一行是一种任务的输入，三路 token 进入同一个 UiT。顶端线性头预测干净 RGB patch。图中展示的是生成模型内部数据流，Prompt Agent 在文本输入之前。v1，p. 10。</p>

以图中间的草地编辑为例。左边是源图，视觉编码器把它变成条件 token。中间的文本指定把草地改成有阳光、蓝天和远山的牧场，骨干词表把指令转成文本 token。右边训练时使用加噪后的**目标图**，切成互不重叠的 patch 后投影成生成 token，并附加一个时间步 token。三路输入共享隐藏宽度，在同一组 UiT block 中交互。推理没有干净目标图，生成支路从噪声起步，每轮预测干净 patch，采样器更新当前的 RGB patch 状态，结束后把 patch 拼成输出图。文生图省去参考图，主体定制把一张或多张参考图放进条件路径。[论文图 7、§3](https://arxiv.org/pdf/2605.11061v1#page=10) · [推理入口 `inference.py` L103–119](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/inference.py#L103-L119) · [采样循环 `models/pipeline.py` L369–435](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/models/pipeline.py#L369-L435)

### 2.2 训练样本与 Prompt Agent

[![论文图 6。训练数据从多任务来源汇总，经视觉去重、质量和任务一致性过滤，最后由 VLM 构造提示。](/hidream-o1-image/fig6-data-pipeline.png)](/hidream-o1-image/fig6-data-pipeline.png)

<p class="note-caption">图 6 · 从底部的原始样本池向上读。去重和过滤处理图像或图像组，顶层才生成训练提示。v1，p. 8。</p>

训练数据来自公开网络语料与内部授权图像。文生图补进幻灯片、海报、文档、长文本和各种风格样本。编辑样本有源图和目标图，来自公开编辑集、合成前后对和同视频帧。定制样本用同一人或物的多张不同视角、光照或场景图。多宫格来自网络拼图和同视频分段取帧。去重时以 SSCD 提取特征，在代表性的 200 万样本上拟合 16,000 个 k-means 簇，再用 GPU Faiss 在簇内查近邻，整体约去掉 20% 候选。其后用安全、美学、水印、Top-IQ 和 JPEG 每像素字节数筛图。编辑前后对及同主体图组再交给视觉语言模型检查是否真有可说明的编辑或身份一致性。报告未列出完整语料规模、过滤阈值、各任务配比与训练集去重后的实际数量。[论文 §2.1–2.3](https://arxiv.org/pdf/2605.11061v1#page=8)

**Qwen3-VL 离线给训练数据配提示。** 它读取元数据、OCR 文本、版式和风格等线索。普通样本写对象、属性和关系，长文本样本还要保留关键字句、阅读顺序与版式，编辑样本比较前后图后写改动指令，定制提示写清要保留的主体特征，多宫格描述总布局与格间差异。短、中、长三档提示覆盖不同细度，自动写提示失败或命中敏感词表的少量样本会被移除。[论文 §2.4](https://arxiv.org/pdf/2605.11061v1#page=9)

**Gemma Prompt Agent 处理用户指令。** 报告让 Agent 先理清隐含知识、空间布局、主体属性和物理关系，再写给生成器的明确描述。公开 main 的本地默认模型是 `google/gemma-4-31B-it`。脚本以系统提示约定 JSON 中的 `prompt`、`reasoning` 和 `resolved_knowledge`，同时在应用本地 chat template 时传 `enable_thinking=False`。Web 界面可把改写结果的 `prompt` 填回生成框，独立推理 CLI 直接把 `--prompt` 传给生成器。公开实现可核对的是改写请求和输出格式。论文未展示 Agent 的训练轨迹样本或收集细节。[论文 §3.1、§4.2](https://arxiv.org/pdf/2605.11061v1#page=11) · [输出格式 `prompt_agent.py` L34–50](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/prompt_agent.py#L34-L50) · [本地生成 L144–181](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/prompt_agent.py#L144-L181) · [默认模型 L205–221](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/prompt_agent.py#L205-L221) · [Web 应用 `app.py` L624–644](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/app.py#L624-L644)

### 2.3 三路 token 与像素插值

**文本 $y$** 是输入提示，可以是 Agent 的改写文本。论文把 $y$ 交给骨干的原生词表与 embedding。公开代码用 Qwen3-VL processor 的 chat template 得到 `input_ids`，加图像起始与时间步占位符，并为目标 patch 准备位置 ID。[论文 §3.2](https://arxiv.org/pdf/2605.11061v1#page=11) · [文本序列 `models/pipeline.py` L31–78](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/models/pipeline.py#L31-L78)

**条件 $c$** 是编辑源图或主体参考图。论文描述的条件支路是 `SigLip-2 → 可学习投影 → 共享空间`。公开 8B 仓库里的对应路径有两路。一路把较小的参考图交给 `Qwen3VLVisionModel`，将语义嵌入填入序列里的图像占位符，并在前几个 decoder block 注入 DeepStack 中间视觉特征。另一路把较高分辨率的参考图直接切成 RGB patch，附在目标 patch 后面，二者共用 `x_embedder`。仅目标 patch 的预测参与去噪更新。公开代码会跨采样步复用参考图的语义嵌入，参考图数量也会影响两路的缩放尺寸。[论文 §3.2](https://arxiv.org/pdf/2605.11061v1#page=11) · [参考图双路预处理 `models/pipeline.py` L198–272](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/models/pipeline.py#L198-L272) · [视觉骨干 `models/qwen3_vl_transformers.py` L1033–1049](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/models/qwen3_vl_transformers.py#L1033-L1049) · [占位符填充 L1423–1451](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/models/qwen3_vl_transformers.py#L1423-L1451) · [DeepStack 注入 L1378–1391](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/models/qwen3_vl_transformers.py#L1378-L1391) · [参考缓存与更新 `models/pipeline.py` L350–421](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/models/pipeline.py#L350-L421)

**生成输入 $x_t$** 来自目标 RGB 图像与高斯噪声的线性混合。这是原文 §3.2 的行内公式，无编号。[论文 §3.2](https://arxiv.org/pdf/2605.11061v1#page=11)

$$
\epsilon\sim\mathcal{N}(0,I),\qquad x_t=t x+(1-t)\epsilon.
$$

$x$ 是干净目标图，$\epsilon$ 是同形状的标准高斯噪声，$I$ 为单位协方差，$t$ 是扩散时间步。先在同一个像素坐标把干净分量和噪声分量按比例相加，再切成互不重叠的 patch。$t=0$ 给纯噪声，$t=1$ 给干净图，中间值给不同噪声程度的同一目标。时间步作为独立输入告诉主干当前的去噪位置。公开推理以 `32 × 32` 的 RGB patch 运行，单 patch 展平成 3072 个数。公开 Full 配置的共享宽度为 4096，`BottleneckPatchEmbed` 用两次线性投影把 patch 宽度从 3072 经 1024 变成 4096。以 `2048 × 2048` 输出为例，仅目标图就有 `64 × 64 = 4096` 个生成位置。[公开 Full 配置](https://huggingface.co/HiDream-ai/HiDream-O1-Image/blob/0b0901d99f200389e138c61946af1185f5f49a13/config.json) · [patch 投影 `models/qwen3_vl_transformers.py` L947–969](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/models/qwen3_vl_transformers.py#L947-L969) · [投影配置 L1033–1050](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/models/qwen3_vl_transformers.py#L1033-L1050) · [噪声初始化 `models/pipeline.py` L313–319](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/models/pipeline.py#L313-L319)

### 2.4 UiT、混合注意力与推理更新

论文的两版模型都用 decoder-only Transformer，归一化用 RMSNorm，前馈层用 SwiGLU，位置编码用 RoPE。8B 从 Qwen3-VL-8B-Instruct 初始化，Pro 超过 200B。时间步作为专用 token 进入序列。公开 Full 配置有 36 层语言 decoder，推理时 `TimestepEmbedder` 生成正余弦频率特征并经两层 MLP，替换 `<|tms_token|>` 的嵌入。图文和 patch 的位置由三轴 RoPE 位置 ID 表示。主干输出经线性层还原每个位置的 RGB patch 预测。[论文 §3.3](https://arxiv.org/pdf/2605.11061v1#page=12) · [公开 Full 配置](https://huggingface.co/HiDream-ai/HiDream-O1-Image/blob/0b0901d99f200389e138c61946af1185f5f49a13/config.json) · [decoder block `models/qwen3_vl_transformers.py` L480–537](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/models/qwen3_vl_transformers.py#L480-L537) · [时间嵌入 L983–1022](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/models/qwen3_vl_transformers.py#L983-L1022) · [序列拼接 L1514–1544](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/models/qwen3_vl_transformers.py#L1514-L1544) · [RoPE ID `models/utils.py` L246 起](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/models/utils.py#L246) · [输出头 `models/qwen3_vl_transformers.py` L1612–1621](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/models/qwen3_vl_transformers.py#L1612-L1621)

<mark class="hl-trick">混合注意力按查询 token 的用途划分。</mark> 论文把条件和文本放在因果侧，只看因果前缀。生成侧能看整条序列，也能看目标画面其他位置的 patch，因此全局布局可以在同一次前向中协调。公开推理启用 FlashAttention，在同一层上先对自回归 token 计算因果注意力，再对全序列计算双向注意力，把自回归位置换回第一遍的结果。在带参考图的路径中，语义占位符和文本落在因果侧。**时间步、目标 RGB patch、附加的参考 RGB patch** 都被标成非零类型，因此都走双向侧。论文的条件因果规则对应语义前缀，代码还多出可双向交互的参考像素路径。[论文 §3.3](https://arxiv.org/pdf/2605.11061v1#page=12) · [类型标记 `models/pipeline.py` L294–310](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/models/pipeline.py#L294-L310) · [启用 Flash L333–347](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/models/pipeline.py#L333-L347) · [两遍注意力 `models/qwen3_vl_transformers.py` L1288–1349](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/models/qwen3_vl_transformers.py#L1288-L1349)

**公开 8B 推理的采样过程。** `z` 是当前目标 RGB patch，`x_pred` 是模型预测的干净 patch。调度器时间从大往小走，代码将它换成递增的 `t_pixeldit`。当前预测减去 `z`，再除以设有下限的剩余噪声尺度 `sigma`，得到用于更新的速度估计。启用 classifier-free guidance（CFG）时，还会用空白提示得到一个速度。带参考图时两次前向共用参考图，变化的是文字条件。代码按调度器的方向约定传入取反后的速度，结束后把 `z` 反归一化并拼回 RGB。公开代码的初始噪声另乘尺度常量，训练插值式描述的是论文的训练路径。[调度器 `models/pipeline.py` L80–97](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/models/pipeline.py#L80-L97) · [预测换算、CFG 与输出 L372–435](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/models/pipeline.py#L372-L435)

### 2.5 目标函数、三阶段预训练与后训练

论文 §3.4 用 flow matching 约束像素生成，并加入 LPIPS 与感知 DINO 损失。直观上，前者训练去噪轨迹，后两项从视觉特征层面对干净预测施加感知监督。§3.4 只描述损失项，未给出 flow target、LPIPS/DINO 层或权重、LM/MMU 与图像损失的组合公式。公开生成前向可核对到 `x_pred` 的像素预测，训练目标的计算和更新流程未随该仓库发布。[论文 §3.4](https://arxiv.org/pdf/2605.11061v1#page=12) · [生成前向输出 `models/qwen3_vl_transformers.py` L1612–1621](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/models/qwen3_vl_transformers.py#L1612-L1621) · [官方仓库文件树](https://github.com/HiDream-ai/HiDream-O1-Image/tree/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4)

| 阶段 | 样本和任务 | 作用 |
| --- | --- | --- |
| 预训练 I · `512 × 512` | 图文对和纯文本，联合 T2I、语言建模（LM）、多模态理解（MMU）。报告称低分辨率和大 batch 可扩展到十亿量级的图文对 | 让像素 patch 与文字概念建立联系，保持语言能力 |
| 预训练 II · `1024 × 1024` | 延续上述任务，加入指令编辑与主体定制，接入 Prompt Agent 的显式推理过程 | 学会结合文本和参考图生成，提高空间细节 |
| 预训练 III · `2048 × 2048` 级别 | 限定在分辨率超过 `2048 × 2048` 的超高清子集 | 精修局部细节与感知质量 |
| 监督微调（SFT） | 数十万条高质量样本，另含用于微调 Agent 的高质量推理轨迹。将时间步采样从预训练的 Logit-Normal 改成 Uniform | 改善视觉质量和提示推理，并让近干净端的去噪步骤获得更多训练权重 |
| 人类反馈强化学习（RLHF） | 用 GRPO 汇合 OCR 准确度、美学、指令遵循、推理质量的奖励信号，构造复合 advantage | 同时优化可读性、美学与对任务要求的遵循 |

预训练各阶段保持原始宽高比。报告未公布精确 batch、学习率、各阶段训练步数、SFT 与 RLHF 的数据混合配方、reward 权重或 GRPO rollout 设置。[论文 §4](https://arxiv.org/pdf/2605.11061v1#page=13)

### 2.6 Dev · 对抗扩散蒸馏

Full 约 50 步。Dev 以 Full 为教师，目标是在 28 步的较短轨迹上维持生成质量。分布匹配蒸馏（DMD）让学生的生成轨迹分布靠近教师，常规扩散损失稳定训练，对抗损失用判别器补充清晰度和感知质量。学生充当生成器，判别器区分真实图和学生像素预测重建出的图，利用冻结教师骨干抽取的多层特征进行判断。[论文 §5](https://arxiv.org/pdf/2605.11061v1#page=14)

这是 §5 在 p. 15 给出的行内总目标，无编号。

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{DMD}} + \lambda_{\text{diff}}\mathcal{L}_{\text{diff}} + \lambda_{\text{adv}}\mathcal{L}_{\text{adv}}.
$$

$\mathcal{L}_{\text{DMD}}$ 是主项，系数固定为 1。$\mathcal{L}_{\text{diff}}$ 是常规扩散监督，$\mathcal{L}_{\text{adv}}$ 是对抗监督，$\lambda_{\text{diff}}$ 与 $\lambda_{\text{adv}}$ 分别控制两项的相对强度。报告未给出两项系数、DMD 的估计细节、判别器结构或更新频率。公开 CLI 对 Full 用 50 步 Flow UniPC，默认 CFG `5.0`、shift `3.0`。Dev 用预设的 28 个时间步，关闭双分支 CFG，单参考图编辑默认用 FlowMatch Euler，T2I 和多参考图默认用 Flash 调度器。README 另列 `dev` 分支和面向 T2I 的后续 Dev-2604 与对应 refiner。[论文 §5](https://arxiv.org/pdf/2605.11061v1#page=15) · [CLI 参数 `inference.py` L39–55](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/inference.py#L39-L55) · [采样分支 L78–101](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/inference.py#L78-L101) · [调度器 `models/pipeline.py` L80–97](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/models/pipeline.py#L80-L97) · [官方版本说明](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/README.md#L48-L57)

原报告的两处方法表达式均在本节按原文保留。附录 A 只列贡献人员和致谢，无额外方法公式。[论文附录](https://arxiv.org/pdf/2605.11061v1#page=27)

## 3. 对比实验

报告用表 1–5 评估文生图和文字渲染，表 6–7 评估指令编辑，表 8 评估多参考定制。各项分数均按原表的越高越好口径读取。基准规模和指标定义取自各原始基准。HiDream v1 对多数结果未逐表公开分辨率、每个提示的采样数、随机种子、是否经 Prompt Agent 改写、基线的生成设置或缺失样本处理，不能从公开 CLI 的默认值还原这些设置。精确到小数点的排名按原表读取，报告未给出方差或置信区间。[论文 §6–8](https://arxiv.org/pdf/2605.11061v1#page=15)

### 3.1 通用文生图 · 组合遵循与偏好

<p class="note-caption">表 1 · GenEval，以目标检测等视觉分析检查单对象、双对象、数量、颜色、位置和颜色属性绑定。v1，p. 15。</p>

[![论文表 1。GenEval 六项子任务与 Overall，8B 为 0.90，Pro 为 0.92。](/hidream-o1-image/table1-geneval.png)](/hidream-o1-image/table1-geneval.png)

GenEval 原基准有 553 条提示，用各任务通过率汇总 Overall。8B 的 **0.90** 和 Pro 的 **0.92** 高于 GPT Image 2 的 **0.89**，Qwen-Image 与 FLUX.2 [Dev] 均为 **0.87**。区别较大的是位置，8B/Pro 为 **0.93/0.94**，Qwen-Image 为 **0.76**。计数上 Qwen-Image 为 **0.89**，高于 8B/Pro 的 **0.79/0.85**。[GenEval 原基准](https://arxiv.org/abs/2310.11513)

<p class="note-caption">表 2 · DPG，按全局、实体、属性、关系和其他问题检查密集提示的视觉语义。v1，p. 16。</p>

[![论文表 2。DPG 各类问答与综合分，8B 为 89.83，Pro 为 90.30。](/hidream-o1-image/table2-dpg.png)](/hidream-o1-image/table2-dpg.png)

DPG-Bench 有 1,065 条长而密的提示。原基准将描述拆成带依赖关系的问题，使用视觉问答判分，Overall 用问题依赖图计分。8B/Pro 为 **89.83/90.30**，高于表中 Seedream-4.0 的 **88.63** 和 Qwen-Image 的 **88.32**。Pro 的实体项从 8B 的 **92.32** 提高到 **95.42**，关系项从 **92.88** 降到 **90.82**。[DPG-Bench 原基准（ELLA §4）](https://arxiv.org/abs/2403.05135)

<p class="note-caption">表 3 · HPSv3，用人类偏好数据训练的打分器评估图片，表中同时列出角色、美术、产品等类别。v1，p. 16。</p>

[![论文表 3。HPSv3 综合及各类别分数，8B 为 10.37，Pro 为 10.47。](/hidream-o1-image/table3-hpsv3.png)](/hidream-o1-image/table3-hpsv3.png)

HPSv3 对整体生成品质给出偏好分。8B/Pro 的 All 为 **10.37/10.47**，表中 GPT Image 2 为 **10.21**，Qwen-Image 为 **9.94**。Qwen-Image 的角色、动物项分别为 **10.91、10.61**，两款 HiDream 都低于这两个分数。该表未注明评测提示数或模型训练奖励与 HPSv3 的关系。[论文表 3、§6.1](https://arxiv.org/pdf/2605.11061v1#page=16)

[![论文图 8。Artificial Analysis 文生图 Arena 的榜单快照，Peanut 位于第 8 名。](/hidream-o1-image/fig8-arena.png)](/hidream-o1-image/fig8-arena.png)

<p class="note-caption">图 8 · 2026 年 5 月 5 日的 Artificial Analysis 文生图 Arena 快照，Peanut 排第 8。v1 图注使用 HiDream-O1-Image 名称，官方 README 把此榜单结果列在 Dev-2604 名下。v1，p. 14。</p>

[论文图 8](https://arxiv.org/pdf/2605.11061v1#page=14) · [官方 README 榜单说明](https://github.com/HiDream-ai/HiDream-O1-Image/blob/2c2d29ff729e48f33e41f49edfdbd81d5ac103b4/README.md#L5-L19)

### 3.2 多区域文字与中英长文本

<p class="note-caption">表 4 · CVTG-2K，按同一图要写出的文字区域数分组，右列给出平均词准确率、NED 和 CLIPScore。v1，p. 17。</p>

[![论文表 4。CVTG-2K 的 2 至 5 区域词准确率、NED 与 CLIPScore。](/hidream-o1-image/table4-cvtg-2k.png)](/hidream-o1-image/table4-cvtg-2k.png)

CVTG-2K 有 2,000 条多区域英文提示，含对字体、颜色和大小的控制要求。Word Accuracy 计 OCR 精确命中的目标词。NED 在原基准实现中是按编辑距离算出的**归一化相似度**，越高越好。CLIPScore 衡量整图与提示的语义匹配。8B/Pro 的平均词准确率为 **0.9128/0.9222**，Seedream-4.0 和 GPT Image 2 都是 **0.9003**。8B/Pro 的 NED 为 **0.9561/0.9628**，CLIPScore 为 **0.8076/0.8349**。FLUX.2 [Dev] 的两区域词准确率 **0.9261** 高于 Pro 的 **0.9133**，CLIPScore **0.8104** 高于 8B。[CVTG-2K 原基准（TextCrafter §3.3、附录 B–C）](https://arxiv.org/abs/2503.23461)

<p class="note-caption">表 5 · LongText-Bench，英文和中文分别报告图中文字准确度。v1，p. 17。</p>

[![论文表 5。LongText-Bench 的中英文文本渲染准确率，Pro 两列分别为 0.982、0.980。](/hidream-o1-image/table5-longtext-bench.png)](/hidream-o1-image/table5-longtext-bench.png)

LongText-Bench 原论文描述 8 类文本场景、160 条提示的构造流程，包括海报、幻灯片和网页。原协议用 Qwen2.5-VL-7B 识别画面文字，以 Text Accuracy 评估中英文长文本。8B 的英文/中文为 **0.979/0.978**，Pro 为 **0.982/0.980**，Qwen-Image 为 **0.943/0.946**。Nano Banana 2.0 的英文 **0.980** 介于两款 HiDream 之间。该指标主要回答字句是否画对，排版和印刷质感还可看图 2。[LongText-Bench 原基准（X-Omni §4、附录 A）](https://arxiv.org/abs/2507.22058)

[![论文图 2。文字渲染样例包括密集海报、菜单、杂志封面和中英文混排。](/hidream-o1-image/fig2-text-rendering.webp)](/hidream-o1-image/fig2-text-rendering.webp)

<p class="note-caption">图 2 · 放大看菜单、海报中的细字、分区和阅读顺序。v1，p. 3。</p>

### 3.3 镜头、风格和多宫格

[![论文图 3。各式电影画面、插画风格与多宫格分镜生成示例。](/hidream-o1-image/fig3-cinematic-styles.webp)](/hidream-o1-image/fig3-cinematic-styles.webp)

<p class="note-caption">图 3 · 上部看景别、角度与风格变化，底部看同一多宫格图中主体和画风能否贯穿。v1，p. 4。</p>

[![论文图 9。左侧是提示，右侧两列分别为 Qwen-Image-2512 与 HiDream-O1-Image，比较镜头、文字及多宫格。](/hidream-o1-image/fig9-t2i-comparison.webp)](/hidream-o1-image/fig9-t2i-comparison.webp)

<p class="note-caption">图 9 · 逐行对照左侧提示和两列输出。船上男孩一行看景别与视角，广告和中文段落看版式及文字，多宫格看提示的事件顺序。v1，p. 19。</p>

报告展示 15 类镜头控制，包括 7 种景别、4 种拍摄角度和 4 种主体朝向。多宫格由同一次生成输出为一张分镜图。图 3 和图 9 展示了这些能力的样例，报告未量化镜头准确率、格间一致性或对下游视频的收益。[论文 §6.3](https://arxiv.org/pdf/2605.11061v1#page=18)

### 3.4 指令图像编辑

给定源图与编辑指令，检查指定改动是否实现、未指定区域是否保留、结果是否自然。图 4 上半部展示文字或视觉属性改动的连续例子，下半部展示参考主体、布局条件与输出。[论文 §7](https://arxiv.org/pdf/2605.11061v1#page=18)

[![论文图 4。上部为指令编辑，下部为多参考主体定制及带布局约束的生成样例。](/hidream-o1-image/fig4-editing-personalization.webp)](/hidream-o1-image/fig4-editing-personalization.webp)

<p class="note-caption">图 4 · 编辑时看改动和保留区域，主体定制时对照小参考图、彩色位置框与结果中的人物或服饰。v1，p. 5。</p>

<p class="note-caption">表 6 · GEdit，Q-SC 衡量指令语义一致性，Q-PQ 衡量感知质量，Q-O 是综合评分。v1，p. 20。</p>

[![论文表 6。GEdit 的语义、感知及综合指标，Pro 的 Q-O 和 GPT Image 2 同为 7.67。](/hidream-o1-image/table6-gedit.png)](/hidream-o1-image/table6-gedit.png)

GEdit 原基准包含 606 组覆盖 11 类的编辑样本，提供英中指令和不同子集。原基准的 `Q` 列对应 Qwen2.5-VL-72B 评分，HiDream 表 6 未注明所用语言与子集。8B 的 Q-O **7.60** 超过 FLUX.1 Kontext 的 **6.34** 和 Qwen-Image-Edit 的 **7.41**。Pro 的 **7.67** 与 GPT Image 2 持平，Pro 的 Q-SC **8.05** 更高，Q-PQ **7.47** 低于 GPT Image 2 的 **7.60**。[GEdit 原基准（Step1X-Edit §4）](https://arxiv.org/abs/2504.17761)

<p class="note-caption">表 7 · ImgEdit，横向比较添加、调整、提取、替换、移除、换背景、风格、组合编辑、动作九项及 Overall。v1，p. 20。</p>

[![论文表 7。ImgEdit 九类编辑以及综合分，8B 为 4.14，Pro 为 4.51，GPT Image 2 为 4.73。](/hidream-o1-image/table7-imgedit.png)](/hidream-o1-image/table7-imgedit.png)

表 7 的九项对应 ImgEdit Basic-Edit，原基准这一部分有 734 个案例，用 1–5 分评估指令遵循、编辑质量和细节保留。8B 总分 **4.14** 高于 FLUX.1 Kontext 的 **4.00**，低于 Qwen-Image-Edit 的 **4.27**。Pro 的 **4.51** 与 Nano Banana 2.0 并列，低于 GPT Image 2 的 **4.73**。提取项中 Pro 为 **4.35**，8B 为 **2.05**，但 Pro 的风格和组合编辑分数均低于 8B。表 7 没有给出 ImgEdit 的多轮结果。[ImgEdit 原基准 §4](https://arxiv.org/abs/2505.20275)

### 3.5 多主体定制

UniSubject 是报告新增的测试集，有 300 个案例、共约 1,800 个主体。每例给一名人物、1–10 个参考物体及组合提示。作者用 Qwen-VL2.5-72B 比较输出与提示，得到提示遵循 Q-PF，再把输出与每个参考逐一比较，得到主体一致性 Q-SC。正文将 Q-O 描述为二者的均值。HPSv3 另给整体偏好评分。表 8 按主体数分成 2–3、4–8、9–11 三档。档内各模型面对同类多参考任务，报告未给出档内样本数或各基线输入适配设置。[论文 §8](https://arxiv.org/pdf/2605.11061v1#page=20)

<p class="note-caption">表 8 · UniSubject，每个主体数区间各列提示遵循、主体一致性、综合分和 HPSv3。v1，p. 21。</p>

[![论文表 8。UniSubject 的三个主体数量区间，每组给出四个指标及完整模型行。](/hidream-o1-image/table8-unisubject.png)](/hidream-o1-image/table8-unisubject.png)

少主体时，8B/Pro 的 Q-O 为 **7.95/8.50**，Nano Banana 2.0 为 **8.50**。4–8 个主体时，8B/Pro 为 **7.47/7.99**，高于 Echo-4o 的 **7.19**，Seedream-4.0 为 **8.01**。9–11 个主体时，8B/Pro 为 **7.65/7.92**，Echo-4o 为 **6.73**，Nano Banana 2.0 为 **7.98**。同档里 Pro 的 Q-SC **7.28** 高于 GPT Image 2 的 **5.56**，后者在提示遵循和 HPSv3 上更高。排名按表内数字读取。论文 §8 对比段把 8B 后两档 Q-O 写成 **7.50/7.48**，表 8 则是 **7.47/7.65**。此外表 8 的部分 HPSv3 加粗和下划线与数值排名不一致，例如 9–11 档 GPT Image 2 的 **11.33** 高于标粗的 Pro **9.83**。[论文 §8、表 8](https://arxiv.org/pdf/2605.11061v1#page=21)

[![论文图 10。三组参考输入旁边是 Qwen-Image-2512 与 HiDream-O1-Image 的定制结果，包括穿搭、道具和多人场景。](/hidream-o1-image/fig10-subject-comparison.webp)](/hidream-o1-image/fig10-subject-comparison.webp)

<p class="note-caption">图 10 · 逐个寻找输出中的参考主体。第一行看帽子、上衣、鞋和高尔夫包，第三行逐一核对五张人物参考对应的多人场景。v1，p. 22。</p>

## 4. 消融实验

**arXiv v1 未报告模块消融。** 因此没有对应的原图、原表或单项增益数值。图 5 是架构示意，图 9 和图 10 是与 Qwen-Image-2512 的案例比较。报告里的量化证据来自表 1–8 的整模型对比。[论文图 5](https://arxiv.org/pdf/2605.11061v1#page=6) · [论文表 1–8](https://arxiv.org/pdf/2605.11061v1#page=15)

| 原表或章节 | 实际比较与主要数值 | 结论范围 |
| --- | --- | --- |
| 表 1、4、5 | 完整系统与其他文生图模型。8B 的 GenEval 为 0.90、CVTG-2K 平均词准确率为 0.9128、LongText 英文/中文为 0.979/0.978 | 测到系统在组合遵循和字词渲染上的竞争力。这组对比没有单独量化目标像素空间、共享文本表示、排版训练集、Prompt Agent 与 OCR 奖励的贡献 |
| 表 1、2、7、8 | 表内两种 HiDream 规模。8B → Pro 的 GenEval 为 0.90 → 0.92，DPG 为 89.83 → 90.30，ImgEdit 为 4.14 → 4.51，UniSubject 9–11 档 Q-O 为 7.65 → 7.92 | 测到 Pro 在这些总分上更高。两套训练配方和架构细节披露有限，不能估计只增大参数时的收益，也没有中间规模用于拟合 scaling 曲线 |
| 表 6–8、图 10 | 指令编辑、按参考数量分组的主体定制，以及输出示例 | 比较了条件生成效果。报告未控制参考编码方式或注意力掩码，也未量化共用主干、LM/MMU 联训与高分辨率训练各自的增益 |
| §4–5 | 论文描述 LPIPS/DINO、SFT、GRPO 与 Dev 蒸馏。报告给出的 Full/Dev 推理步数约为 50/28 | 有采样步数设置。报告未给出逐项移除损失、关闭 Agent、蒸馏前后同设置质量或同硬件延迟表 |

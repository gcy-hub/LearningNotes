---
type: paper
tags: ['Diffusion', 'Attention', 'Efficiency', 'T2I']
status: reading
summary: 'We propose a novel training-free method ToDo that relies on token downsampling of key and value tokens to accelerate Stable Diffusion inference by up to 2x for common sizes and up to 4.5x or more for high resolutions like 2048x2048.'
models: ['ToDo', 'Stable Diffusion', 'DreamShaper v7', 'ToMe']
---

# ToDo: Token Downsampling for Efficient Generation of High-Resolution Images

> **参考来源** · Ethan Smith、Nayan Saxena、Aninda Saha，Leonardo AI Research Lab。图表、公式和实验数字据 [arXiv v3 PDF](https://arxiv.org/pdf/2402.13573v3)。实现据[作者仓库 `81928e4`](https://github.com/ethansmith2000/ImprovedTokenMerge/tree/81928e4fe47b2be47a983dcfdc0586c3cb138e61)。
>
> **精读进度**
>
> - 🔄 §1 引言
> - 🔄 §2 方法
> - 🔄 §3 对比实验
> - 🔄 §4 消融实验

::: tip 发表信息
- **预印本首发**　2024 年 2 月 21 日（[arXiv v1](https://arxiv.org/abs/2402.13573v1)）。本笔记采用 2024 年 5 月 8 日修订的 [v3](https://arxiv.org/abs/2402.13573v3)。
- **正式发表**　IJCAI 2024，Demo Track，2024 年 8 月，pp. 8801–8804。[论文集](https://ijcai.org/proceedings/2024/1036) · [官方 BibTeX](https://ijcai.org/proceedings/2024/bibtex/1036)

```bibtex
@inproceedings{ijcai2024p1036,
  title     = {ToDo: Token Downsampling for Efficient Generation of High-Resolution Images},
  author    = {Smith, Ethan and Saxena, Nayan and Saha, Aninda},
  booktitle = {Proceedings of the Thirty-Third International Joint Conference on
               Artificial Intelligence, {IJCAI-24}},
  publisher = {International Joint Conferences on Artificial Intelligence Organization},
  editor    = {Kate Larson},
  pages     = {8801--8804},
  year      = {2024},
  month     = {8},
  note      = {Demo Track},
  doi       = {10.24963/ijcai.2024/1036},
  url       = {https://doi.org/10.24963/ijcai.2024/1036},
}
```
:::

## 1. 引言

这篇论文研究**高分辨率文生图的推理加速**。给定已经训练好的 Stable Diffusion 模型和同一条提示词，作者希望缩短生成一张图的时间，同时尽量接近原模型画出的构图、轮廓和纹理。实验对象是采用 U-Net 去噪器的 DreamShaper v7。每个去噪步中，U-Net 会把二维特征图展开成一串图像 token，让每个位置通过自注意力读取全图。分辨率越高，每个位置要比较的对象就越多。 [论文 §1–2](https://arxiv.org/pdf/2402.13573v3#page=1)

以 $2048\times2048$ 输出为例，最大的 U-Net 特征网格有 $256\times256$ 个位置。原文按 $1\ \text{batch}\times8\ \text{heads}\times(256^2\ \text{tokens})^2\times2\ \text{bytes}$ 估算，若显式保存这个半精度注意力矩阵，单是分数就约 **69 GB**。FlashAttention 已能节省读写与显存，但稠密注意力仍要比较所有位置对。另一条路线 ToMe 在进注意力前把相似 token 合并，计算后再把结果分回原位置。这样缩短了序列，却要在多个去噪步重复搜索相似 token。合并比例很高时，几个位置共享一份更新，也容易丢细节。 [论文 §1、§2.1](https://arxiv.org/pdf/2402.13573v3#page=2)

作者注意到，相邻位置的 U-Net 特征往往相似。ToDo 因此保留每个位置的查询，只把**可供查询的键和值**换成整张网格上规则间隔的采样点。这样，每个位置仍能得到自己的输出，又省去了相似度搜索和输出还原。在论文测试的 $1536\times1536$ 设置中，ToDo 比相同移除比例的 ToMe 更接近原模型输出。在 $2048\times2048$ 的计时比较中，ToDo 相对原模型达到 **4.40 倍**加速。 [论文表 1、图 3](https://arxiv.org/pdf/2402.13573v3#page=3)

**贡献**

- 提出免训练的 token 下采样方法，在预训练模型的图像自注意力中缩短键、值序列，并在三种输出分辨率下检验速度与保真度的取舍。
- 测量 U-Net 不同层级、不同去噪阶段的邻域特征相似度，为规则稀疏采样为什么能保留较多图像细节提供实验证据。

## 2. 方法

### 2.1 一次去噪中的数据流

![图 1 的青蛙网格。四个面板里的蓝色查询位置各异，红色键位置始终按相同间隔覆盖全图。](/todo/fig1-method.png)

<p class="note-caption">图 1 · 我们的方法示意图。给定一个潜表示或一张图像，我们在网格上按步幅抽取位置，作为注意力使用的键和值，同时保留全部查询 token。演示视频链接见此处。</p>

[论文图 1](https://arxiv.org/pdf/2402.13573v3#page=1) · [图注所引演示视频](https://www.youtube.com/watch?v=e73aE7rFGrg)

从左上面板看青蛙眼睛旁的蓝格。这个位置需要更新，于是发出自己的查询（query）。红格分布在整张图上，每个红格提供一个键（key）和一个值（value）。蓝格用自己的查询和红格的键比较，再按匹配程度把红格的值加权汇总。换到右上面板，蓝格移到了眼睛下方，它有自己的查询，因此即使读取同一组红格，也可以得到不同的更新。四个面板展示同一层里不同位置的查询，实际计算可以并行。 [论文图 1、§2.2](https://arxiv.org/pdf/2402.13573v3#page=2)

放回生成流程，当前带噪 latent 进入 U-Net。图像自注意力层接到特征后，一路在完整网格上生成查询，另一路把特征排回二维网格，最近邻下采样，再生成键和值。两路做一次注意力，每个原位置各得到一个结果。输出投影后，特征直接交给后续 U-Net 层，采样器照常更新 latent。<mark class="hl-key">ToDo 减少的是每个位置能读取的候选位置数，完整保留需要写回的位置。</mark> 作者在代码中替换 `BasicTransformerBlock.attn1` 的处理器，改动落在图像自注意力上。 [官方挂接位置](https://github.com/ethansmith2000/ImprovedTokenMerge/blob/81928e4fe47b2be47a983dcfdc0586c3cb138e61/utils.py#L38-L71)

### 2.2 用空间采样选择 token

先看作者为什么替换 ToMe 的合并步骤。ToMe 把 token 分成源集合与目标集合，计算两组间的相似度，挑出匹配度高的源 token 合并到目标位置。原文用下面的未编号式说明一组合并特征怎样取平均，其中 $x_i$ 是参与平均的第 $i$ 个特征，$r$ 是式中参与平均的数量，$x_{\mathrm{merged}}$ 是合并结果。作者对匹配过程也用 $r$ 表示移除的源 token 数。官方对照实现用 `scatter_reduce` 将匹配到同一目标的特征归并。 [论文 §2.1](https://arxiv.org/pdf/2402.13573v3#page=2) · [官方相似度与归并代码](https://github.com/ethansmith2000/ImprovedTokenMerge/blob/81928e4fe47b2be47a983dcfdc0586c3cb138e61/merge.py#L190-L232)

$$
x_{\mathrm{merged}}=\frac{1}{r}\sum_{i=1}^{r}x_i
$$

ToDo 利用原有的二维位置关系。将 $n$ 个图像 token 排回网格，沿高、宽按固定间隔取样。例如图 1 的红格在两个方向都隔一个位置取一个点，留下四分之一的位置，仍然覆盖整张图。下式是原文对该过程的记法。$T=\{t_1,t_2,\ldots,t_n\}$ 是原网格上的特征集合，$D$ 是最近邻下采样，$T'$ 是保留的 $m$ 个 token。实现中 $D$ 作用在整张网格上，特征通道数保持原值。作者将按相似度匹配的计算量记为 $O(n^2)$，将空间下采样记为 $O(n)$；这个比较针对选择 token 的步骤。 [论文 §2.2](https://arxiv.org/pdf/2402.13573v3#page=2)

$$
T'=D(T)=\{D(t_1),D(t_2),\ldots,D(t_m)\},\quad m<n
$$

实现先把序列恢复为“批次、高、宽、通道”，再转成 PyTorch 的通道优先格式。调用 `F.interpolate` 做最近邻采样，再按原顺序展平成较短的序列。公开 demo 明确传入 `nearest`。取图 2 的三种分辨率时，demo 在第一层级分别将高和宽缩至原来的二分之一、三分之一、四分之一，第二层级的倍率设为 1。 [网格重排与采样](https://github.com/ethansmith2000/ImprovedTokenMerge/blob/81928e4fe47b2be47a983dcfdc0586c3cb138e61/merge.py#L55-L105) · [demo 分辨率配置](https://github.com/ethansmith2000/ImprovedTokenMerge/blob/81928e4fe47b2be47a983dcfdc0586c3cb138e61/app.py#L85-L115)

### 2.3 全量查询与稀疏键值

如果连查询也一起合并，注意力只会在缩短的序列上给出结果，随后还得把结果分回原网格。ToDo 保留全部 $Q$，只对 $K$ 和 $V$ 取相同的网格位置。原文用下面的未编号式描述这个注意力层。 [论文 §2.2](https://arxiv.org/pdf/2402.13573v3#page=2)

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{Q\cdot D(K)^{\mathsf T}}{\sqrt{d_k}}\right)\cdot D(V)
$$

$Q$ 有一行对应一个原始位置。该行与保留的每个键做点积，除以键维度 $d_k$ 的平方根，得到缩放后的匹配分数。softmax 在保留的键之间分配权重，然后用这些权重汇总对应的值。每个查询产生一行输出，因而稀疏网格之外的位置也有自己的更新。增大采样间隔能进一步减少匹配，但也会让每个查询看到的细节更少。

论文把操作写为对 $K,V$ 下采样。作者实现先从完整特征算 `query`，随后对键值共用的输入做一次最近邻取样，再分别做逐 token 的 `to_k`、`to_v` 投影。这样，两条支路选的是同一批位置，也省去了对被跳过位置做投影的开销。下面节选自同一个自注意力前向。 [官方实现](https://github.com/ethansmith2000/ImprovedTokenMerge/blob/81928e4fe47b2be47a983dcfdc0586c3cb138e61/merge.py#L337-L371)

```python
query = attn.to_q(hidden_states, *args)
```

```python
if self._tome_info['args']['merge_tokens'] == "keys/values":
    merge_fn, _ = compute_merge(encoder_hidden_states, self._tome_info)
    encoder_hidden_states = merge_fn(encoder_hidden_states)

key = attn.to_k(encoder_hidden_states, *args)
value = attn.to_v(encoder_hidden_states, *args)
```

这里的 `encoder_hidden_states` 在图像自注意力中取自 `hidden_states`。代码调用 PyTorch 的 `scaled_dot_product_attention` 或其他可用的注意力后端，输出仍按查询的顺序排列。ToMe 的 `all` 分支才在输出投影后调用 `unmerge_fn`。 [注意力后端](https://github.com/ethansmith2000/ImprovedTokenMerge/blob/81928e4fe47b2be47a983dcfdc0586c3cb138e61/merge.py#L244-L271) · [分支与输出](https://github.com/ethansmith2000/ImprovedTokenMerge/blob/81928e4fe47b2be47a983dcfdc0586c3cb138e61/merge.py#L337-L377)

## 3. 对比实验

### 3.1 基线与评测设置

作者在单张 A6000 上运行 DreamShaper v7，使用 FP16、FlashAttention、DDIM 采样器、50 个去噪步和 7.5 的引导强度。**Baseline** 是常规生成，保留完整图像自注意力。**ToMe** 按相似度合并 token，并还原输出位置。**ToDo** 按空间网格对键值下采样。论文比较 $1024^2$、$1536^2$ 和 $2048^2$ 三种分辨率，实验取 10 次生成的平均值。开源 Gradio demo 的调度器设为 Euler，论文中的计时对应上述 DDIM 设置。 [论文 §3](https://arxiv.org/pdf/2402.13573v3#page=2) · [demo 调度器](https://github.com/ethansmith2000/ImprovedTokenMerge/blob/81928e4fe47b2be47a983dcfdc0586c3cb138e61/app.py#L20-L23)

原文的 *merge ratio* 指移除的比例。对 ToDo，0.75 表示在键值网格的每个方向做 2 倍下采样，0.89 是两方向各做 3 倍下采样的近似记法。查询仍保留全量。图 2 在 2K 另取 0.9375，对应两方向各做 4 倍下采样。

### 3.2 保真度与纹理

<p class="note-caption">表 1 · 不同注意力方法的指标，对不同提示词在 1536 × 1536 分辨率下的 10 次生成取平均。MSE 表示相对于基线的均方误差，HPF 表示高通滤波后的平均绝对幅值。</p>

![表 1 原表。列为方法、移除比例、相对基线的 MSE 和高通幅值。](/todo/table1-quality.png)

这张表回答的是“加速后与原模型的图有多像”。**MSE 越小，像素输出越接近基线**。移除比例为 0.75 时，ToMe 的 MSE 为 0.02686，ToDo 为 **0.006247**。提高到 0.89 后，两者分别为 0.02671 和 **0.009207**。两档设置下，ToDo 都更接近基线。**HPF 要对照基线值读**。基线为 4.846，ToMe 在两档降到 4.022 和 4.003，ToDo 分别为 4.887 和 4.733，保留的高频幅值更接近基线。HPF 本身只测高频能量，纹理是否出现在正确的位置还要看样例。 [论文表 1](https://arxiv.org/pdf/2402.13573v3#page=3)

![图 2 的三行对应三档分辨率。最后一行中，ToMe 的墙面失去多数浮雕人脸，ToDo 保留了与基线相近的排列。](/todo/fig2-qualitative.jpg)

<p class="note-caption">图 2 · 各注意力方法的定性比较。在 1024 × 1024、1536 × 1536、2048 × 2048 下分别保留 25%、11%、6% 的 token，使合并后的 token 数均为 4096。</p>

三列依次是基线、ToMe 和 ToDo。对于 ToDo，图注里的 **4096** 个是保留的键值位置。最下排把压缩推到最高，基线生成了一面带多个人脸浮雕的墙，ToMe 丢掉了大部分浮雕，ToDo 的布局和面部轮廓仍接近基线。图中这一张 2K 图的计时分别是 **150.94、35.25、30.38 秒**。这是单个样例，移除比例也与图 3 不同。 [论文图 2](https://arxiv.org/pdf/2402.13573v3#page=3)

### 3.3 推理速度

![图 3 的各分辨率加速比。ToDo 在 2048、移除比例 0.89 时为 4.40 倍；同组 ToMe 为 4.28 倍。](/todo/fig3-throughput.png)

<p class="note-caption">图 3 · 在不同分辨率下使用各种合并比例的注意力方法时的推理吞吐量，以秒计。柱状条表示相对于基线的性能提升。</p>

作者以生成耗时计时，纵轴和柱顶给出相对基线的**加速倍数**。当移除比例为 0.75 时，ToDo 在三档分辨率上分别为 **1.52×、2.44×、3.17×**，对应的 ToMe 为 **1.60×、2.95×、4.30×**。这档设置下 ToMe 更快。提高到 0.89 时，ToDo 分别为 **1.66×、3.04×、4.40×**，均高于同组 ToMe 的 **1.60×、2.95×、4.28×**。 [论文图 3](https://arxiv.org/pdf/2402.13573v3#page=3)

把速度和质量放在同一设置下看更清楚。在 $1536^2$、移除比例 0.75 时，ToDo 的优势是失真更小，代价是比 ToMe 慢。比例升到 0.89 时，ToDo 同时取得更低的 MSE 和略高的加速比。摘要将 2K 的加速概括为约 4.5 倍或更高，图 3 中可直接核查的最高柱值是 **4.40×**。 [论文摘要、表 1 与图 3](https://arxiv.org/pdf/2402.13573v3)

## 4. 消融实验

### 4.1 移除比例的影响

论文在两档比例下比较完整的 ToDo 和 ToMe。只看 ToDo，在 $1536^2$ 将移除比例从 0.75 提高到 0.89，加速比从 **2.44× 升到 3.04×**，MSE 也从 **0.006247 升到 0.009207**，HPF 从 **4.887 降到 4.733**。保留更少键值，速度收益更大，输出与稠密基线的差距也扩大。这组对照检验了采样稀疏度。论文对“空间下采样”和“保留全量查询”的实验是两项一起替换，只凭这组数字无法分别估计两项设计的贡献。 [论文 §2.2、表 1、图 3](https://arxiv.org/pdf/2402.13573v3#page=3)

### 4.2 邻域特征是否冗余

![图 4。横轴为去噪步 10、25、40，四条线分别跟踪 U-Net 两种深度在上下行路径上的邻域最低余弦相似度。](/todo/fig4-similarity.png)

<p class="note-caption">图 4 · 从不同提示词在 1024 × 1024 下的 10 次生成中提取 token，展示在不同扩散时间步和 U-Net 位置上，3 × 3 区域内 token 之间的最低余弦相似度。时间步以总计 50 步计，表示噪声逐步减少。深度 0 为初始分辨率，深度 1 为经过 2 倍下采样后的分辨率。up/down 表示编码器/解码器块。</p>

规则取样的依据是空间相邻的 token 携带相似信息。作者提取去噪过程中多个位置的 U-Net 特征，计算余弦相似度，考察最相似的前三个 token 落在 $3\times3$ 邻域内的比例，也统计 $3\times3$ 与 $5\times5$ 邻域的最高、平均和最低相似度。图 4 展示其中一项，即 **$3\times3$ 邻域的最低相似度**。第 10 步时，四条曲线大约在 **0.88–0.94**，到第 40 步降到约 **0.68–0.81**。邻近位置在早期更相似，这与作者关于早期组织粗结构、后期细化局部的解释一致。 [论文 §3、图 4](https://arxiv.org/pdf/2402.13573v3#page=3)

这项观察支持将空间邻近作为省去搜索的依据，图 2 和表 1 则检验完整方法对成图的影响。证据范围是 DreamShaper v7、上述分辨率和采样设置。论文对其他注意力生成架构的适用性给出的是后续研究方向。 [论文 §3–4](https://arxiv.org/pdf/2402.13573v3#page=3)

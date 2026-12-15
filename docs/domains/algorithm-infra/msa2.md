---
type: paper
tags: ['Attention', 'LLM', 'Efficiency', 'Infra']
status: reading
summary: 'Sparse attention bounds the number of tokens each query attends to, yet reducing theoretical FLOPs does not automatically translate into end-to-end speedups.'
models: ['MSA2', 'MiniMax-M4']
---

# MiniMax Sparse Attention 2（MSA2）：面向长上下文的稀疏注意力与硬件协同设计

> [arXiv v1](https://arxiv.org/abs/2612.07395v1) · [论文 PDF](https://arxiv.org/pdf/2612.07395v1) · [LaTeX 源码](https://arxiv.org/src/2612.07395v1)
>
> **精读进度**
>
> - 🔄 §1 引言
> - 🔄 §2 方法
> - 🔄 §3 对比实验
> - 🔄 §4 消融实验
> - 🔄 §5 附录

::: tip 发表信息
**预印本首发**　2026 年 12 月 4 日（[arXiv v1](https://arxiv.org/abs/2612.07395v1)）。暂未查到正式发表记录。

```bibtex
@misc{lai2026minimaxsparseattention2,
  title = {MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale},
  author = {Xunhao Lai and Vito Zhang and Yufeng Yang and Weiqi Xu and Xiaoyu He and Xiaolong Li and Yanxi Wu and Haichao Zhu and Qingliang Zhang and Da Chen and Zihang Ma and Xingyi Han and Yulong Ao and Songquan Zhu and Jinkai Hu and Zhaowu Pan and Zekun Li and Jiayao Li and Ziyao Ren and Simin Xiong and Jingkai Zhou and Haohai Sun and Pengyu Zhao},
  year = {2026},
  eprint = {2612.07395},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  note = {Version 1},
  url = {https://arxiv.org/abs/2612.07395v1}
}
```
:::

## §1 引言

**任务是加速长上下文语言模型的训练和推理。** 一个持续工作的智能体可能反复读取代码、浏览网页、调用工具，几百轮交互积累下来的历史可以达到数十万甚至上百万个 token。处理整段输入时，每个位置都要查询它之前的上下文。逐个生成新 token 时，每一步又要从历史的键和值（KV）中读取信息。序列越长，注意力计算和数据搬运占用的时间就越多。

MiniMax-M3 使用的第一代 MiniMax Sparse Attention（MSA）已经把工作分给了两个分支。索引分支先按相关性选出若干个历史块，主分支只对入选块里的 token 做精确注意力。既然每个查询能看的 token 数已经固定，**历史越来越长时，GPU 还在等什么？** [引言](https://arxiv.org/pdf/2612.07395v1#page=3)把问题分成三处。

**一次读入的 KV 能供多少次计算使用？** 在原来的分组查询注意力（GQA）里，同一组只有 16 个查询头共享 KV。为了让 GPU 矩阵单元有足够的工作，MSA 把访问同一块 KV 的多个查询位置凑在一起计算，选块粒度也随之放大到 128 个 token。即使只有其中一小段与当前问题相关，主分支仍要读完整块。MSA2 让同一位置的 128 个查询头共享 KV，让选块粒度缩小到 16 个 token。

**矩阵乘法更快之后，哪些运算开始拖慢注意力？** GPU 上计算指数的特殊函数单元（SFU）与执行低精度矩阵乘法的单元有不同的吞吐上限。随着矩阵乘法提速，softmax 中的指数计算占时变得突出。MSA2 在主分支加宽注意力头，让每次指数计算对应更多有效的矩阵运算。索引分支则直接比较多头打分的最大值，省去选块时逐头归一化的开销。

**选中的数据什么时候能到？** 主分支的预算固定了，索引器仍要扫描历史。若把 KV 缓存移到 GPU 显存之外，每层还要等选块完成才能把数据搬回来。MSA2 先把连续四个索引键合成一个，缩短扫描过程，再提前两层启动选块和预取。训练时，历史分散在多张 GPU 上，作者又根据因果可见范围裁掉多余的传输，把剩下的通信与计算重叠。

论文的三项贡献各有不同的验证方式。

- **稀疏注意力架构。** MSA2 结合共享 KV 的多查询注意力、多头索引、两层前瞻和索引键压缩。与 MiniMax-M3 相比，每个 token 在每层占用的 KV 缓存降至四分之一。表 1–7 分别检查容量、数值精度、选块和检索质量。
- **算子和上下文并行。** 图 13 中，MSA2 的 FP8 预填充与解码稀疏注意力算子吞吐量分别达到 MSA 的 **4.48 倍和 8.00 倍**。训练系统 MagiSparse 在 512K 打包批次上，按因果掩码裁剪后，每层 KV 通信量较全量收集减少 **68.7%**。图 17–18 进一步区分了总流量与跨节点流量。
- **大规模部署。** 参数量为 2.74T 的混合专家模型 MiniMax-M4 在每一层注意力中都使用 MSA2。论文也报告了小模型控制实验和大模型训练中途切换配置的结果，分别用于判断单项设计的效果和继续训练后的恢复情况。

## §2 方法

### MSA2 总体流程（图 1）

![图 1。第 n 层索引器从第 n−2 层的 MoE 前残差提前启动，将索引键池化后用多头最大值选块。第 n 层主分支以共享 KV 对选中的原始 token 做稀疏注意力。](/msa2/fig1-overview.png)

<span class="note-caption">图 1 · MSA2 总览。左侧是两层前瞻，第 $n$ 层的索引分支读取第 $n-2$ 层进入 MoE 前的隐藏状态 $X'_{n-2}$。中间是索引分支，使用 Softmax Pool 压缩键，并基于最大值给块打分。右侧是在入选块上使用共享 KV 的 MQA 计算稀疏注意力。</span>

沿图中的紫色箭头看，第 $n-2$ 层做完注意力和残差相加时，第 $n$ 层的索引器就有了输入。索引器为当前 token 生成 16 个查询头，把历史索引键每 4 个合成 1 个，再给每个 16-token 块打分，选出 128 个块。块编号送到第 $n$ 层的主分支，也可用于解码时提前搬运这一层所需的 KV。[原文 §2.2，PDF 第 5 页](https://arxiv.org/pdf/2612.07395v1#page=5)

右侧黑色路径从第 $n$ 层自己的输入生成主分支 Q 和 KV。128 个查询头共用同一批块，每个头分别对入选块内因果可见的原始 token 做 softmax 注意力，每个查询最多覆盖 **2,048 个 token**。<mark class="hl-key">四合一压缩只作用于索引键，主分支仍能区分块内的每个 token。</mark>每个 token 的 K 和 V 来自同一向量，图中红色的旋转部分参与 K 的计算，V 只取未旋转部分。各头的结果经过输出投影，回到主干残差流。训练时，主分支在这些位置上的注意力权重还会作为教师信号，教索引器怎样给历史打分。[原文图 1，PDF 第 1 页](https://arxiv.org/pdf/2612.07395v1#page=1) · [原文 §3.2.2，PDF 第 10 页](https://arxiv.org/pdf/2612.07395v1#page=10)

### 从 MSA 到 MSA2

第一代 MSA 也先选块、再算块内注意力，但每个 GQA 组单独选块。设 $H_q$ 和 $H_{kv}$ 分别是查询头与 KV 头数，$G=H_q/H_{kv}$ 是每组的查询头数，$\{\mathcal{B}_b\}$ 将序列切成每块连续 $B$ 个 token。对某个组，在查询位置 $i$ 只有一个索引查询头 $\boldsymbol{q}^{I}_{i}\in\mathbb{R}^{d_I}$，所有组共用位置 $j$ 的索引键头 $\boldsymbol{k}^{I}_j\in\mathbb{R}^{d_I}$。每组分别执行下式。[原文 §2.1，PDF 第 4 页](https://arxiv.org/pdf/2612.07395v1#page=4)

$$
s_{i,b} = \max_{j \in \mathcal{B}_b,\, j \le i} \frac{\langle \boldsymbol{q}^{I}_{i}, \boldsymbol{k}^{I}_j \rangle}{\sqrt{d_I}},
\qquad
\mathcal{I}_i = \mathrm{TopK}_{b}\big(s_{i,b},\, k\big),
\tag{1}
$$

索引器计算缩放点积，只在 $j\le i$ 的可见键中取块内最大值 $s_{i,b}$，再按块分数保留前 $k$ 个块编号到 $\mathcal I_i$。含 $i$ 的本地块始终保留。组内每个主查询头在这些块的可见 token 上，用该组的 KV 头做精确 softmax 注意力。Top-$k$ 不可微，索引器用 KL 损失拟合同一组选中 token 上的主注意力头平均分布，其输入与主干切断梯度。

MSA 的每个 KV 头只有 16 个查询头复用，单个位置的头数填不满矩阵乘单元的计算 tile。跨位置聚合查询的 KV-outer 内核需要用 $B=128$ 的大块维持算术强度。多个 KV 头分别存 K 和 V，增加了缓存容量。索引器还要缓存并遍历逐 token 的历史索引键。解码若卸载主 KV，索引打分和搬运入选块又会依次卡在每层注意力前。MSA2 把复用范围扩大到所有主查询头，将块缩到 16 个 token，并分别通过前瞻和索引键压缩缓解等待与扫描开销。[原文 §2.1–2.2，PDF 第 4–5 页](https://arxiv.org/pdf/2612.07395v1#page=4)

### 索引器前瞻

![图 4。普通解码先索引，再等待主 KV 从主机传回 GPU，随后执行本层注意力。两层前瞻把第 n 层的索引和传输移到之前两层执行期间。](/msa2/fig4.png)

<span class="note-caption">图 4 · KV 缓存卸载时第 $n$ 层的解码时间线。(a) 无前瞻时，索引与 KV 加载处于关键路径上。(b) 从第 $n-2$ 层的 MoE 前状态启动两层前瞻时，这两项工作都与前面层的执行重叠。</span>

完整主 KV 可驻留在主机内存或 SSD，只把当前注意力需要的块搬进 GPU 的 HBM，从而为更大的解码批次腾出空间。朴素调度要等本层算出块编号，再等 KV 搬完。原文举了两种减轻等待的做法。HiSparse 在 HBM 保留热缓存以减少搬运量，SparDA 用专门的预测器预报下一层会选哪些块。MSA2 的前瞻把本层索引器的输入换成较早的残差状态，同时保留目标层的索引参数。直接沿用早先层或早先 token 的 Top-$k$ 编号会漏掉目标层需要的块，尤其影响多键检索。较早的残差已经携带相近的上下文表征，目标层仍可用自己的索引器识别本层要找的内容。[原文 §3.3–3.3.1，PDF 第 14–15 页](https://arxiv.org/pdf/2612.07395v1#page=14)

令 $\boldsymbol{x}_n$ 为第 $n$ 层注意力前的残差流，$\boldsymbol{x}'_{n-m}$ 为第 $n-m$ 层注意力残差相加后、进入 MoE 前的残差流。前瞻距离为 $m$，$\mathrm{stopgrad}$ 在训练反传时切断通向输入残差的梯度。第 $n$ 层索引器取下面的归一化结果作为输入。[原文 §3.3.1，PDF 第 15 页](https://arxiv.org/pdf/2612.07395v1#page=15)

$$
\boldsymbol{x}^{I}_n =
\begin{cases}
\mathrm{RMSNorm}_n\big(\mathrm{stopgrad}(\boldsymbol{x}'_{n-m})\big), & n \ge m,\\[2pt]
\mathrm{RMSNorm}_n\big(\mathrm{stopgrad}(\boldsymbol{x}_n)\big), & n < m.
\end{cases}
\tag{14}
$$

MSA2 取 $m=2$，前两层直接用各自的输入。两条路径都用目标层的注意力前归一化 $\mathrm{RMSNorm}_n$。随后索引投影、归一化、RoPE 与选块都属于第 $n$ 层，主分支则仍用 $\mathrm{RMSNorm}_n$ 处理本层的 $\boldsymbol{x}_n$。训练中，第 $n$ 层索引器仍由第 $n$ 层主分支监督。

从第 $n-2$ 层 MoE 前启动，相比从第 $n-1$ 层注意力前启动多跨过一个 MoE，给预取留下两个 MoE 块和一个注意力块的调度窗口。图 4 中，索引计算可与第 $n-2$ 层 MoE 的专家并行（EP）通信重叠，复制引擎则能在前面层计算期间搬运入选 KV。FP8 存储下，16 个 token 的 256 维共享 KV 向量正好占 4 KB，对应一个 SSD 页。以块为单位还使 Top-$k$ 的候选数量变为逐 token 选择的 $1/16$，并保持单次块传输连续。[原文 §3.3.1，PDF 第 15 页](https://arxiv.org/pdf/2612.07395v1#page=15)

### 多头索引器的查询和键

MQA 只剩一个 KV 组，若沿用 MSA 每组一个索引查询头的配置，一个索引头就要覆盖 128 个主查询头的检索需求。MSA2 用 $H_I=16$ 个索引查询头恢复检索容量，它们共用一个 $d_I=128$ 维的索引键头。原文总览以有前瞻的层为例，省略位置下标以及式 (14) 中的停止梯度。[原文 §2.2，PDF 第 5 页](https://arxiv.org/pdf/2612.07395v1#page=5) · [原文 §3.2，PDF 第 9–10 页](https://arxiv.org/pdf/2612.07395v1#page=9)

$$
\boldsymbol{q}^I_h = \mathrm{RoPE}\big(\mathrm{Norm}(\boldsymbol{W}^Q_h \boldsymbol{x}^I)\big),
\qquad
\boldsymbol{k}^I = \mathrm{RoPE}\big(\mathrm{Norm}(\boldsymbol{W}^K \boldsymbol{x}^I)\big),
\qquad
\boldsymbol{x}^I = \mathrm{RMSNorm}_n\big(\boldsymbol{x}'_{n-2}\big).
\tag{4}
$$

归一化后的残差 $\boldsymbol{x}^I$ 分别送入第 $h$ 个查询投影 $\boldsymbol W^Q_h$ 和共享键投影 $\boldsymbol W^K$。投影后分别做 RMSNorm（式中的 $\mathrm{Norm}$），再用和主分支相同配置的 RoPE 编入位置。当前位置的 $\boldsymbol{q}^I_h$ 用于打分，各位置的 $\boldsymbol k^I$ 则进入 Softmax Pool。

### Softmax Pool 索引键压缩

![图 8。左图展示每个 4-token 窗口内，均匀池化压低尖峰，而可学习探针对显著键赋予较高权重。右图展示去掉本地块后，主分支把 token 概率按窗口求和，索引分支先池化键再打分，两者通过窗口级 KL 对齐。](/msa2/fig8.png)

<span class="note-caption">图 8 · 用 Softmax Pool 压缩索引键及窗口级 KL 训练（$C=4$）。(a) 在每个 4-token 窗口内，AvgPool 稀释显著的键，而 Softmax Pool 用探针 $\hat{\boldsymbol q}$ 保留窗口分数，同时把缓存缩至四分之一。(b) 排除本地块以防止信息泄漏后，停止梯度的主分支教师在 softmax 之后池化，通过窗口级 KL 监督压缩后的学生。</span>

主分支只访问选出的 $k$ 个块，索引器却要扫描全部候选历史。未压缩时，所有历史索引键常驻 HBM，每个查询的点积工作量随历史长度线性增长，整段预填充的总工作量二次增长。选块本身以 $B=16$ 个 token 为单位，索引器可以先把块内相邻的键合并，以减少反复读取的向量数。[原文 §3.4，PDF 第 18 页](https://arxiv.org/pdf/2612.07395v1#page=18)

均匀平均会把显著键和普通邻居同等对待。原文对给定索引查询 $\boldsymbol q^I$ 和键 $\{\boldsymbol k_j^I\}$，先得到原始 logit $s_j=\langle\boldsymbol q^I,\boldsymbol k_j^I\rangle/\sqrt{d_I}$ 及概率 $p_j=\mathrm{softmax}_j(s_j)$，再计算块的总概率质量 $P_b=\sum_{j\in\mathcal B_b}p_j$ 和块内重新归一化的分布 $\boldsymbol p_b=\mathrm{softmax}_{j\in\mathcal B_b}(s_j)$。以香农熵 $H(\boldsymbol p)=-\sum_j p_j\log p_j$ 衡量分布是否集中，在按主分支注意力概率质量选出的 oracle 块集合 $\mathcal I^\star$ 上计算下式。[原文 §3.4.1，PDF 第 18–19 页](https://arxiv.org/pdf/2612.07395v1#page=18)

$$
H_{\mathrm{block}}
= \frac{1}{\log B}
\frac{\sum_{b\in\mathcal{I}^\star} P_b H(\boldsymbol{p}_b)}
{\sum_{b\in\mathcal{I}^\star} P_b}.
\tag{16}
$$

分式按各块的索引概率质量 $P_b$ 加权平均块内熵，再除以 $\log B$ 归一化，结果在查询和索引头之间平均。中深层多数 oracle 块的索引概率集中在少数 token 上，块内熵低。这些层的 AvgPool 召回下降也更明显，因为少数高分键被等权平均拉低。[原文 §3.4.1 与图 7，PDF 第 18–19 页](https://arxiv.org/pdf/2612.07395v1#page=18)

Softmax Pool 在每篇文档内，把已做 RoPE 的索引键切成互不重叠的窗口 $\mathcal W_g$，每窗 $C=4$ 个连续 token。每层学习一个 $d_I$ 维探针 $\hat{\boldsymbol q}$，由该层所有窗口共用。[原文 §3.4.2，PDF 第 19 页](https://arxiv.org/pdf/2612.07395v1#page=19)

$$
w_j = \mathrm{softmax}_{j\in\mathcal{W}_g}\!\left(\frac{\langle \hat{\boldsymbol{q}}, \boldsymbol{k}^I_j \rangle}{\sqrt{d_I}}\right),
\qquad
\bar{\boldsymbol{k}}^I_g = \sum_{j\in\mathcal{W}_g} w_j \boldsymbol{k}^I_j.
\tag{17}
$$

探针先用缩放点积给窗内每个键打分，窗口内的 softmax 产生权重 $w_j$，再把 4 个键加权和成一个代表键 $\bar{\boldsymbol k}^I_g$。以 $\boldsymbol w_g=(w_j)_{j\in\mathcal W_g}$ 表示池化权重，以 $\boldsymbol p_g=\mathrm{softmax}_{j\in\mathcal W_g}(s_j)$ 表示实际索引查询的窗内分布。$\|\hat{\boldsymbol q}\|_2=0$ 时等价于均匀平均，探针方向接近索引查询时可让 $\boldsymbol w_g\approx\boldsymbol p_g$，探针范数控制池化温度。原文用 $\hat{\boldsymbol q}=\mathbb E[\boldsymbol q^I]$ 初始化各层探针，即对校准数据的 token 位置和该层所有索引头求平均，使池化起点更接近查询权重、保留低熵窗口的高分。持久索引缓存只留代表键，键存储量和打分计算量均缩至未压缩时的四分之一。窗内 softmax 用于生成代表键，代表键可反复供后续查询扫描。[原文 §3.4.2，PDF 第 19 页](https://arxiv.org/pdf/2612.07395v1#page=19)

### 多头索引器的 Max-Max 选块

先看原文未压缩的写法。对固定查询位置，头 $h$ 与可见键 $j$ 的原始 logit 为 $s_{h,j}=\langle\boldsymbol q^I_h,\boldsymbol k^I_j\rangle/\sqrt{d_I}$。只要某个头对块内某个 token 给出很高的概率，这个块就值得保留。在概率和对数概率上分别取两级最大值，得到同样的排序。[原文 §3.2.1，PDF 第 10 页](https://arxiv.org/pdf/2612.07395v1#page=10)

$$
\max_{h \le H_I}\ \max_{j \in \mathcal{B}_b} \frac{\exp(s_{h,j})}{\sum_{u} \exp(s_{h,u})}
\;\;\Longleftrightarrow\;\;
\max_{h \le H_I}\ \max_{j \in \mathcal{B}_b} \big( s_{h,j} - \mathrm{LSE}_h \big),
\qquad
\mathrm{LSE}_h = \log \sum_{u} \exp(s_{h,u}).
\tag{7}
$$

$u$ 遍历当前查询因果可见的键，$\mathrm{LSE}_h$ 是头 $h$ 的 log-sum-exp 归一化项。单索引头的 MSA 中，同一查询的所有候选共享这个偏移，去掉它不改排序。多头各有自己的偏移，减去它可能改变由哪个头给块打出最高分。原文观察到，两头间的归一化项之差通常小于决定 Top-$k$ 的显著 logit 差距，于是直接取原始 logit 的最大值。

$$
s_b = \max_{h \le H_I}\ \max_{j \in \mathcal{B}_b} s_{h,j}.
\tag{8}
$$

$s_b$ 是未压缩形式的块分数。压缩后，把块内 token 的键换成该块 $B/C$ 个窗口的代表键。查询仍然逐 token 产生，索引器以 FP16 点积打分。

$$
s_{i,b} = \max_{h \le H_I}\ \max_{\mathcal{W}_g \subseteq \mathcal{B}_b} \frac{\langle \boldsymbol{q}^I_{h,i}, \bar{\boldsymbol{k}}^I_g \rangle}{\sqrt{d_I}},
\qquad
\mathcal{I}_i = \mathrm{TopK}_{b}\big(s_{i,b},\ k\big).
\tag{5}
$$

对每个查询位置 $i$，任何一个头在块内任何一个窗口打出的最高分都可以成为 $s_{i,b}$。Top-$k$ 把 $k=128$ 个块编号写入 $\mathcal I_i$，供所有主查询头共享。索引器只生成分数和编号，没有 V，也没有可掩盖指数运算延迟的后续 $PV$ 矩阵乘法。Max-Max 打分因此省去逐查询、逐头的指数与归一化，只做点积和最大值归约。式 (17) 在键入缓存前生成池化权重，训练损失还会使用 softmax。训练对头间归一化项加约束，使推理时的原始 logit 具有可比性。[原文 §2.2，PDF 第 5 页](https://arxiv.org/pdf/2612.07395v1#page=5) · [原文 §3.2–3.2.2，PDF 第 9–12 页](https://arxiv.org/pdf/2612.07395v1#page=9)

### 主分支的共享 KV 多查询注意力

主分支从本层输入生成 $H_q=128$ 个查询头，只配一个 KV 头（$H_{kv}=1$）。每层每个 token 只缓存一个 $d_h=256$ 维的 $\boldsymbol c_j=[\boldsymbol c^R_j;\boldsymbol c^N_j]$。位置 $j$ 的正交旋转矩阵 $\boldsymbol R_j\in\mathbb R^{d_R\times d_R}$ 只作用于其中 $d_R=64$ 维的 $\boldsymbol c^R_j\in\mathbb R^{d_R}$，其余维度为未旋转的切片 $\boldsymbol c^N_j\in\mathbb R^{d_h-d_R}$。[原文 §2.2，PDF 第 5 页](https://arxiv.org/pdf/2612.07395v1#page=5)

$$
\boldsymbol{k}_j = [\boldsymbol{R}_j \boldsymbol{c}^R_j;\ \boldsymbol{c}^N_j]\in \mathbb{R}^{d_h}, \qquad \boldsymbol{v}_j = \boldsymbol{c}^N_j \in \mathbb{R}^{d_h - d_R},
\tag{2}
$$

打分用的键 $\boldsymbol k_j$ 取完整的 256 维，参与加权求和的值 $\boldsymbol v_j$ 直接取未旋转的 $d_v=d_h-d_R=192$ 维。两者复用同一份缓存。接收 $\mathcal I_i$ 后，主分支把入选块展开成原始 token，并筛掉查询位置 $i$ 之后的键。

$$
\mathcal{S}_i=\left\{j : j \leq i,\ j \in \bigcup_{b \in \mathcal{I}_i} \mathcal{B}_b\right\}
$$

$\mathcal S_i$ 是所有主查询头共同访问的位置集合，预算为 $kB=2048$ 个 token。每个头用自己的 $\boldsymbol q_{h,i}$ 对该集合单独归一化。

$$
\boldsymbol{o}_{h,i} = \sum_{j \in \mathcal{S}_i} \mathrm{softmax}_{j \in \mathcal{S}_i}\!\Big( \frac{\langle \boldsymbol{q}_{h,i}, \boldsymbol{k}_j \rangle}{\sqrt{d_h}} \Big)\, \boldsymbol{v}_j ,
\qquad h = 1, \dots, H_q .
\tag{3}
$$

分数是用 $\sqrt{d_h}$ 缩放的查询与键的点积。softmax 只在 $\mathcal S_i$ 上归一化，再用得到的权重加总各位置的 $\boldsymbol v_j$，生成每头的 $\boldsymbol o_{h,i}$。输出维度随 V 缩至每头 192 维，输出投影也相应缩小。训练时，这一步的概率同时给索引分支提供监督。推理仍照式 (3) 计算注意力。[原文 §2.2，PDF 第 5 页](https://arxiv.org/pdf/2612.07395v1#page=5) · [原文 §3.1.3，PDF 第 7 页](https://arxiv.org/pdf/2612.07395v1#page=7)

#### 头数、头宽与 KV 缓存

主分支的设计同时考虑矩阵乘单元的利用率和 softmax 指数运算的成本。令 $F_{\mathrm{MMA}}$ 为矩阵乘的浮点运算量，$\mathrm{IO}$ 为内存传输字节数，$N_{\exp}$ 为指数运算次数。在给定精度下，原文将这两个指标写为下式，$d_h$ 和 $d_v$ 分别是查询／键头维度和值头维度，标准注意力中 $d_v=d_h$。[原文 §3.1.1，PDF 第 6 页](https://arxiv.org/pdf/2612.07395v1#page=6)

$$
\frac{F_{\mathrm{MMA}}}{\mathrm{IO}} \propto G, \qquad \frac{F_{\mathrm{MMA}}}{N_{\exp}} = 2(d_h + d_v).
\tag{6}
$$

$F_{\mathrm{MMA}}/\mathrm{IO}$ 表示每搬一字节能做多少矩阵乘。同一 KV 由更多查询头复用时，这个比例随 $G$ 增大。单纯增宽 $d_h$ 同时增加计算量和 KV 流量，两者都线性增长，因而抵消。$F_{\mathrm{MMA}}/N_{\exp}$ 表示每次指数运算对应的矩阵乘工作量，头更宽时，有更多矩阵乘工作可掩盖较慢的指数运算。

MSA2 从 MSA 的 4 个 KV 头改为单头 MQA，组大小由 16 变为 128，算术强度随之提高 8 倍，单个位置也有足够的查询头填满矩阵乘 tile。$d_h$ 从 128 扩到 256，增加了相对指数运算的矩阵乘工作量，也给同一向量充当 K 和 V 留出更多容量。继续扩大头宽会挤占核内存储，迫使算子缩小 tile 或跨核拆分，损失复用。层内 K、V 共享把总主 KV 缓存降为 MSA 的四分之一，前向时还将相比分存 K、V 的 KV 读取与反量化开销减半，反向时可在片上合并 K、V 梯度，再做全局累加，减少读取与梯度归约流量。[原文 §3.1.1–3.1.2，PDF 第 6–7 页](https://arxiv.org/pdf/2612.07395v1#page=6)

缓存空间同时影响解码批量与跨请求前缀复用。完整缓存卸载后，GPU 只留当前需要的块，主机内存和 SSD 的容量决定能保留多少历史 token。生产流量上的前缀命中率随缓存 token 数呈 S 形，过了收益明显的容量区间后，继续增加缓存的回报下降。这给每层每 token 的 KV 大小留下适中的预算。原文比较了减少 KV 头、层内共用 K/V、跨层复用以及沿序列压缩四个方向。跨层复用摊薄了存储开销，但无法提高单层算术强度，且消融的下游表现较差。最终主分支采用宽头 MQA 和层内共享，沿序列的压缩用在索引键上。[原文 §3.1.1，PDF 第 6–7 页](https://arxiv.org/pdf/2612.07395v1#page=6)

#### Value 只保留未旋转维度

若直接把旋转后的整个键作为值，对位置 $i$ 的查询，注意力权重 $P_{ij}$ 会把 $\sum_j P_{ij}\boldsymbol R_j\boldsymbol c_j^R$ 写进输出的旋转切片，将绝对位置带入残差流。VO-RoPE 对这一切片施加查询位置的逆旋转 $\boldsymbol R_i^\top$。原文用下面的等式说明它在精确算术下只保留相对位置 $j-i$。[原文 §3.1.3，PDF 第 7 页](https://arxiv.org/pdf/2612.07395v1#page=7)

$$
\boldsymbol{R}_i^\top \sum_j P_{ij} \boldsymbol{R}_j \boldsymbol{c}_j^R = \sum_j P_{ij} \boldsymbol{R}_{j-i} \boldsymbol{c}_j^R
$$

RoPE 用 FP32 计算，但注意力输入输出会转为 BF16 或 FP8，两次旋转之间出现舍入。一对旋转坐标 $(a,b)$ 中，若 $|b|=\rho|a|$ 且 $\rho\gg1$，较小的 $a$ 会收到与 $u|b|$ 成比例的误差。单位舍入误差 $u$ 在 BF16 为 $2^{-8}$，在 FP8 E4M3 为 $2^{-4}$。被关注 token 的相对旋转角分散时，$a$ 的相对误差为 $\mathcal O(u)$，角度接近时可放大到 $\mathcal O(\rho u)$。序列后部的低频旋转对在局部注意力中可能进入后一种情形。反传中，因果序列的末 token 只有自身查询能关注它（$i=j$），各频率的角度跨度都为零。原文报告，当 $\rho=10^4$ 时，共享向量梯度 $d\boldsymbol c_j$ 的相对误差在 BF16 超过 $10^3\%$、在 MXFP8 超过 $10^4\%$，不旋转 V 时分别低于 $1\%$ 和 $10\%$。$QK^\top$ 对一对坐标求和，较大的 $|b|$ 主导点积，原文给出的相对 logit 误差仍为 $\mathcal O(u)$。式 (2) 保留 K 的旋转切片，V 只用非旋转切片，从而去掉值路径上的正反旋转及其低精度误差放大。[原文 §3.1.3，PDF 第 7–8 页](https://arxiv.org/pdf/2612.07395v1#page=7)

### 索引分支的 KL 训练与共享 LSE

![图 2。左图对比逐头 LSE 和共享 LSE，两者使用同一份停止梯度的主分支教师。右图展示头间偏置使逐头 softmax 前后的最大值换头，而共享归一化保留了原始分数的排序。](/msa2/fig2.png)

<span class="note-caption">图 2 · 使用共享 LSE 归一化的多头索引分支 KL 训练。(a) 对于同一个已停止梯度的主分支教师 $p_h$，逐头 KL（$\mathcal L_{\mathrm{distill}}$）用 $L_h$ 分别归一化各头，共享 LSE（$\mathcal L_{\mathrm{distill}} + \mathcal L_{\mathrm{head}}$）则在拼接后的各头之间共用一个 $\bar L$。(b) 各头的 logit 偏置会使 softmax 前后的最大值换头，共用 $\bar L$ 则让两种排序保持一致。</span>

#### 用入选位置上的主注意力监督索引头

Top-$k$ 不可微，索引器靠辅助损失学习检索。监督只使用已入选 token 集合 $\mathcal S$ 上主分支本来就会计算的注意力，不额外运行稠密教师。把 $H_q$ 个主查询头按头编号分成 $H_I$ 个连续组 $\mathcal H_1,\dots,\mathcal H_{H_I}$，每组 $|\mathcal H_h|=H_q/H_I$ 个头。每个索引头 $h$ 学习对应组的平均注意力，使不同索引头分工负责不同的主查询头。[原文 §3.2.2，PDF 第 10–11 页](https://arxiv.org/pdf/2612.07395v1#page=10)

$$
p_{h,j} = \frac{1}{|\mathcal{H}_h|} \sum_{\ell \in \mathcal{H}_h} \mathrm{softmax}_{j \in \mathcal{S}}\!\Big( \frac{\langle \boldsymbol{q}_{\ell}, \boldsymbol{k}_j \rangle}{\sqrt{d_h}} \Big),
\qquad
\hat p_{h,j} = \mathrm{softmax}_{j \in \mathcal{S}}\!\big(s_{h,j}\big).
\tag{9}
$$

对一个查询，主查询头 $\ell$ 各自在 $\mathcal S$ 上做 softmax，然后对组内各头的概率取平均。所得 $p_{h,j}$ 是教师在位置 $j$ 上的概率。学生则用索引头 $h$ 的 $s_{h,j}$ 在同一集合上归一化，得到 $\hat p_{h,j}$。

$$
\mathcal{L}_{\mathrm{distill}} = \frac{1}{H_I} \sum_{h=1}^{H_I} D_{\mathrm{KL}}\big(p_h \,\|\, \hat p_h\big)
= \frac{1}{H_I} \sum_{h=1}^{H_I} \sum_{j \in \mathcal{S}} p_{h,j} \log \frac{p_{h,j}}{\hat p_{h,j}}.
\tag{10}
$$

每个头计算从教师 $p_h$ 到学生 $\hat p_h$ 的 KL 散度，再对 $H_I$ 个头平均得到这个查询的蒸馏损失。$p_h$ 和索引器的隐藏状态输入都停止梯度，蒸馏信号更新索引器，不经教师或输入残差传回主干。[原文 §3.2.2 与图 2，PDF 第 11 页](https://arxiv.org/pdf/2612.07395v1#page=11)

#### 约束头间归一化项

在入选集合 $\mathcal S$ 上，头 $h$ 的归一化项是 $L_h=\log\sum_{u\in\mathcal S}\exp(s_{h,u})$，所以 $\hat p_{h,j}=\exp(s_{h,j}-L_h)$。如果把一个头的 logit 全加上 $c_h$，$L_h$ 也增加 $c_h$，而学生概率和式 (10) 都不变。图 2(b) 的例子里，第二个头因为整体偏置在原始分数中胜出，单独归一化后最大概率却在第一个头。训练若只拟合每头概率，就约束不了推理用的跨头原始分数。[原文 §3.2.2，PDF 第 11–12 页](https://arxiv.org/pdf/2612.07395v1#page=11)

原文把各头的 $L_h$ 再做一次 softmax，得到头之间的分布 $\pi$。

$$
\pi_h = \mathrm{softmax}_{h \le H_I}\!\big(L_h\big) = \frac{\exp(L_h)}{\sum_{r=1}^{H_I} \exp(L_r)}, \qquad h = 1, \dots, H_I,
$$

$\pi_h$ 是头 $h$ 在这些归一化项的指数和中所占的份额，$r$ 遍历所有索引头。以均匀分布 $\boldsymbol u_{H_I}=(1/H_I,\dots,1/H_I)$ 为参照，惩罚各头份额的偏离。

$$
\mathcal{L}_{\mathrm{head}} = D_{\mathrm{KL}}\big(\boldsymbol{u}_{H_I} \,\|\, \pi\big)
= \frac{1}{H_I} \sum_{h=1}^{H_I} \log \frac{1 / H_I}{\pi_h}.
\tag{11}
$$

当 $L_1=\dots=L_{H_I}$ 时，$\pi$ 均匀，此项为零。此时，跨头比较时大家减去同一个常数，在同一候选集合上按归一化概率和按原始最大 logit 排序严格等价。训练目标把对齐主注意力和对齐头间尺度这两项加起来。

$$
\mathcal{L}_{\mathrm{KL}} = \mathcal{L}_{\mathrm{distill}} + \mathcal{L}_{\mathrm{head}}.
$$

#### 用一个共享 LSE 实现两项损失

原文用教师每头的概率和 $\sum_{j\in\mathcal S}p_{h,j}=1$，把式 (11) 中每头的一项分摊进式 (10) 的位置求和，再把两个对数并在一起。[原文 §3.2.2，PDF 第 12 页](https://arxiv.org/pdf/2612.07395v1#page=12)

$$
\begin{aligned}
\mathcal{L}_{\mathrm{KL}}
&= \frac{1}{H_I} \sum_{h=1}^{H_I} \sum_{j \in \mathcal{S}} p_{h,j} \log \frac{p_{h,j}}{\hat p_{h,j}} + \frac{1}{H_I} \sum_{h=1}^{H_I} \log \frac{1 / H_I}{\pi_h} \\
&= \frac{1}{H_I} \sum_{h=1}^{H_I} \sum_{j \in \mathcal{S}} p_{h,j} \left( \log \frac{p_{h,j}}{\hat p_{h,j}} + \log \frac{1}{H_I \pi_h} \right) \\
&= \frac{1}{H_I} \sum_{h=1}^{H_I} \sum_{j \in \mathcal{S}} p_{h,j} \log \frac{p_{h,j}}{H_I \pi_h \hat p_{h,j}}.
\end{aligned}
$$

最后一行分母里的 $\tilde p_{h,j}=H_I\pi_h\hat p_{h,j}$ 是合并头间正则后的有效学生分数。把 $\pi_h$ 和 $\hat p_{h,j}=\exp(s_{h,j}-L_h)$ 代入，原文将其写为

$$
\tilde p_{h,j}
= H_I \cdot \frac{\exp(L_h)}{\sum_{r=1}^{H_I} \exp(L_r)} \cdot \frac{\exp(s_{h,j})}{\exp(L_h)}
= \exp\!\left(s_{h,j} - \log\!\Big(\frac{1}{H_I} \sum_{r=1}^{H_I} \exp(L_r) \Big)\right).
$$

头自己的 $\exp(L_h)$ 在分子分母约掉，剩下的 $\bar L=\log\!\left(\frac{1}{H_I}\sum_{r=1}^{H_I}\exp(L_r)\right)$ 对所有头相同。于是用 $\tilde p_{h,j}=\exp(s_{h,j}-\bar L)$ 代替每头各自归一化的 $\hat p_{h,j}$，教师和求和方式照旧。

$$
\mathcal{L}_{\mathrm{KL}} = \frac{1}{H_I} \sum_{h=1}^{H_I} \sum_{j \in \mathcal{S}} p_{h,j} \log \frac{p_{h,j}}{\tilde p_{h,j}}.
\tag{12}
$$

图 2(a) 的实现对每个查询先在 $\mathcal S$ 上得到各头的 $L_h$，再跨 16 个头归约出一个 $\bar L$，交给同一个稀疏 KL 损失算子。共享偏移让学生分数保留原始 logit 的跨头排序。推理选块直接用式 (5) 的原始分数，因此无需计算这些归一化项。[原文 §3.2.2，PDF 第 11–12 页](https://arxiv.org/pdf/2612.07395v1#page=11)

#### 把训练单位从 token 改为窗口

Softmax Pool 启用后，索引器产生窗口 logit，监督也要按窗口对齐。图 8(b) 中，当前查询所在的本地块可能包含未来 token，一并池化会把未来键混入代表键。计算教师和学生分布时，先从选中的 $\mathcal S$ 排除整个本地块。剩下的窗口满足 $\mathcal W_g\subseteq\mathcal S$，压缩索引 logit 为 $\bar s_{h,g}=\langle\boldsymbol q^I_h,\bar{\boldsymbol k}^I_g\rangle/\sqrt{d_I}$。[原文 §3.4.2，PDF 第 19–20 页](https://arxiv.org/pdf/2612.07395v1#page=19)

$$
P_{h,g} = \sum_{j\in\mathcal{W}_g} p_{h,j},
\qquad
\tilde P_{h,g} = \exp\big(\bar s_{h,g} - \bar L\big),
\tag{18}
$$

教师在剩余位置重新按式 (9) 计算分组平均概率，再把窗口内的 $p_{h,j}$ 相加，得到 $P_{h,g}$，对应图中的「先 softmax，后池化」。学生用式 (17) 先池化键，再对窗口打分，由窗口级 $L_h=\log\sum_{\mathcal W_g\subseteq\mathcal S}\exp(\bar s_{h,g})$ 归约成共享 $\bar L=\log\!\big(\frac{1}{H_I}\sum_{r=1}^{H_I}\exp(L_r)\big)$，得到 $\tilde P_{h,g}$。式 (12) 的求和单位随之换成窗口，教师继续停止梯度，训练联合更新探针与索引器 Q/K 投影。推理用已池化的键打分和选块。[原文 §3.4.2 与图 8，PDF 第 19–20 页](https://arxiv.org/pdf/2612.07395v1#page=19)

### 硬件感知设计

选中的 token 少了，GPU 要做的有效计算也少了，但算子耗时还取决于数据能否复用、矩阵单元能否用足，以及 softmax 要花多久。**算术强度**回答的是「每从显存搬一个字节，能做多少次浮点运算」。**吞吐量**用 TFLOP/s 表示，也就是每秒完成多少万亿次浮点运算。GPU 的矩阵单元按规定的形状做矩阵乘加（MMA），填不满 tile 时可能要补齐，padding 和掩码都可能带来额外计算。Yan 等人评估的 NSA 实现在某些配置下有效运算更少，实际却比全注意力慢。[原文 §4.1](https://arxiv.org/pdf/2612.07395v1#page=21) · [Flash Sparse Attention](https://arxiv.org/abs/2508.18224)

**Q/KV 头数比。** GQA 同一查询位置、同一组的查询头共用选中的 KV 块。沿打分矩阵的行方向把这些查询头排在一起，可以让多个头复用同一次 KV 读取。组太小时，行方向可能需要填充才能满足 MMA 的形状要求。MSA2 让主分支的 128 个查询头共享一个 KV 头，取 $G=128$，同时提高 KV 复用率和矩阵 tile 的利用率。

设序列长度为 $N$，查询头数和 KV 头数分别为 $H_q$ 和 $H_{kv}$，GQA 组大小为 $G=H_q/H_{kv}$。在每个查询位置，每组选择 $k$ 个 KV 块，每块 $B$ 个 token。查询和键的维度为 $d_h$，值的维度为 $d_v$。一次乘加计两次浮点运算，前向打分 $QK^\top$ 和按权重聚合 $PV$ 的 FLOP 数分别是式（19）的第一项和第二项。两项都覆盖每个位置、每个查询头和每个入选 KV token，差别是一次乘加沿哪个头维度计算。

$$
\begin{aligned}
F_{\mathrm{MMA}}
&=2H_qNkBd_h+2H_qNkBd_v\\
&=2H_qNkB(d_h+d_v).
\end{aligned}
\tag{19}
$$

式（20）计算前向读写量。第一项按查询头计，每个位置读一次 $Q$、写一次输出 $O$。第二项按 KV 头计，同一组对同一批入选 KV 只读一份。$s_Q$、$s_O$、$s_{\mathrm{KV}}$ 分别是每个查询向量、输出向量和入选 KV token 的字节数，其中 $s_{\mathrm{KV}}$ 按 Shared-KV 的表示计量。

$$
\mathrm{IO}=H_qN(s_Q+s_O)+H_{kv}NkB s_{\mathrm{KV}}.
\tag{20}
$$

如果前向访存主要花在读取入选 KV 上，就用式（21）近似算术强度。在头维度和精度固定时，$G$ 越大，同一份 KV 读取能供越多查询头做矩阵乘加。这项复用发生在注意力前向，训练和推理都能用到。

$$
\frac{F_{\mathrm{MMA}}}{\mathrm{IO}}
\approx \frac{2G(d_h+d_v)}{s_{\mathrm{KV}}}.
\tag{21}
$$

**头维度。** 矩阵单元的吞吐提升比指数运算等非矩阵操作更快。推理改用低精度 MMA 时，矩阵乘加花的时间还能缩短，但指数运算的吞吐不会随之提高，softmax 就更容易成为瓶颈。[FlashAttention-4](https://arxiv.org/abs/2603.05451)

式（22）的 $N_{\exp}$ 统计各位置、各查询头对入选 KV 分数计算指数的次数，每个分数计一次。右式给出每次指数运算对应的矩阵乘加 FLOP 数，包含打分和按权重聚合。在入选 token 数不变时，增大头维度会增加每个分数对应的矩阵计算，指数运算的次数保持不变。

$$
N_{\exp}=H_qNkB,
\qquad
\frac{F_{\mathrm{MMA}}}{N_{\exp}}=2(d_h+d_v).
\tag{22}
$$

训练反向还要在片上同时放下操作数、中间结果和梯度累加器。头维度继续增大时，缓冲区会挤占 tile 空间，可能要改用更小的 tile，降低数据复用率和矩阵吞吐。MSA2 选用 **256 维头**，兼顾 MMA 和指数运算的工作量、训练反向的 tile 尺寸以及推理时的 Shared-KV 复用。

**Shared-KV 与反向遍历顺序。** 训练反向可以按查询分工，也可以按 KV 块分工。Q-outer / KV-inner 给每个工作组一个查询位置上的一组 GQA 头，固定 $Q$ 和输出梯度 $dO$，遍历入选 KV 块，在片上累加 $dQ$。多个查询对同一个 KV 位置产生的梯度要在全局合并。KV-outer / Q-inner 给每个工作组一个逻辑 KV 块，固定 $K,V$，在块内归约该块的梯度。此时需要在全局合并的是多个 KV 块对同一查询的 $dQ$ 贡献。

令 $T=kB$，即每个查询位置上每组读到的 KV token 数。式（23）按三部分统计 Q-outer 的访存量。第一项是读 $Q,dO$ 和写一次片上归约后的 $dQ$。第二项是遍历入选 token 时读 $K,V$。第三项是把 $dK,dV$ 原子加到全局梯度中。按式中的口径，普通读写每个元素计 2 字节，FP32 原子加按一次逻辑读与一次逻辑写共计 8 字节。

$$
\begin{aligned}
\mathrm{IO}_{Q\text{-outer}}
={}&\underbrace{2H_qN(2d_h+d_v)}_{\mathrm{read}\ Q,dO+\mathrm{write}\ dQ}\\
&+\underbrace{2H_{kv}NT(d_h+d_v)}_{\mathrm{read}\ K,V}\\
&+\underbrace{8H_{kv}NT(d_h+d_v)}_{\mathrm{atomic}\ dK,dV}.
\end{aligned}
\tag{23}
$$

式（24）按一个逻辑 KV 块一个任务来计量 KV-outer。第一项是读 $K,V$，并在块内归约后写 $dK,dV$。每个查询命中的 $T/B$ 个块都要各自读一次 $Q,dO$，对应第二项，也都要各自用原子加写回对 $dQ$ 的贡献，对应第三项。

$$
\begin{aligned}
\mathrm{IO}_{KV\text{-outer}}
={}&\underbrace{4H_{kv}N(d_h+d_v)}_{\mathrm{read}\ K,V+\mathrm{write}\ dK,dV}\\
&+\underbrace{2H_qN\frac{T}{B}(d_h+d_v)}_{\mathrm{read}\ Q,dO}\\
&+\underbrace{8H_qN\frac{T}{B}d_h}_{\mathrm{atomic}\ dQ}.
\end{aligned}
\tag{24}
$$

在组大小和入选 token 数固定时，Q-outer 的上述流量不随逻辑块大小改变。KV-outer 重读 $Q,dO$ 和原子累加 $dQ$ 的流量随 $1/B$ 增长。式（25）只比较两种遍历顺序的**内循环操作数读取**，分子是 KV-outer 反复读 $Q,dO$ 的流量，分母是 Q-outer 反复读 $K,V$ 的流量。MSA2 用大 GQA 组和小逻辑块，因此选用 Q-outer 来减少重复读取，并通过稀疏 gather 把多个小块合到一块更大的计算 tile。一个任务只处理一个小 KV 块会限制 MMA 的形状和矩阵吞吐。

$$
\frac{\mathrm{IO}_{\mathrm{read}\ Q,dO}^{KV\text{-outer}}}
{\mathrm{IO}_{\mathrm{read}\ K,V}^{Q\text{-outer}}}
=\frac{G}{B}.
\tag{25}
$$

Q-outer 的主要成本随之转到全局 KV 梯度累加。式（23）中，FP32 原子加的逻辑读改写流量是内循环读取 $K,V$ 的四倍。MSA2 让键和值共用底层张量，先在片上合并两路梯度，再更新一个 FP32 累加器 `dKVAccm`。式（26）比较分别累加 $dK,dV$ 与累加共享梯度的流量。两者沿用相同的读改写口径，共享后流量降为独立 KV 的 $d_h/(d_h+d_v)$，使训练反向能以较低的全局归约成本跨多个逻辑 KV 块复用 $Q,dO$。

$$
\begin{aligned}
\mathrm{IO}_{\mathrm{atomic}}^{\mathrm{separate}}
&=8H_{kv}NT(d_h+d_v),\\
\mathrm{IO}_{\mathrm{atomic}}^{\mathrm{shared}}
&=8H_{kv}NTd_h.
\end{aligned}
\tag{26}
$$

**KV 块大小。** 索引器按 16 个 token 的逻辑块选取历史，稀疏注意力前向和反向都可以把若干逻辑块合成更大的计算 tile。这一块大小兼顾模型质量与 Top-$k$ 的成本。压缩索引键可缩减索引缓存和打分矩阵乘法的开销，Top-$k$ 的候选数量仍由原始序列的分块决定。原文的 1M token 上下文对应 65,536 个候选块，块 ID 可用 16 位表示。块继续缩小会增加候选数量和选择开销，块 ID 也要用更多位。[原文 §4.1](https://arxiv.org/pdf/2612.07395v1#page=23)

### 稀疏注意力算子

前向和反向均先把入选的逻辑 KV 块 gather 到连续的片上计算 tile。训练前向和推理使用这一前向计算流程，训练反向按查询遍历这些 tile 并重算注意力。[原文 §4.2.1](https://arxiv.org/pdf/2612.07395v1#page=24)

**前向。** 图 11 横向画出四个 KV tile 的三条流水线。MMA 交替做打分和输出累加，一个 tile 的 softmax 可以和后一个 tile 的打分或前一个 tile 的 $PV$ 累加重叠。指数运算和输出校正分别调度，中间分数与权重留在片上，处理完入选 tile 后统一归一化输出。

![图 11，四个 KV tile 的前向流水线，矩阵乘加、softmax 和输出重缩放分轨调度，最后写出输出和 LSE](/msa2/fig11.png)

<span class="note-caption">图 11 · MSA2 稀疏注意力前向流水线。Softmax 与 MMA 重叠执行，输出校正单独调度。$P$ 和 $U$ 分别表示未归一化权重与输出累加器。$\alpha$ 是 softmax 缩放系数，$m$、$\ell$、$r$ 分别是逐行归一化的参考值、分母与重缩放因子。</span>

MMA 用查询与每个 tile 的键做乘法得到分数 $S_0$ 至 $S_3$。softmax 对每个 tile 的分数应用缩放系数 $\alpha$，减去该步的逐行参考值，再取指数，得到供 $PV$ 使用的未归一化权重。

$$
\begin{aligned}
S_0 &= QK_0^{\mathsf T}, & P_0 &= \exp(\alpha S_0-m_0),\\
S_1 &= QK_1^{\mathsf T}, & P_1 &= \exp(\alpha S_1-m_1),\\
S_2 &= QK_2^{\mathsf T}, & P_2 &= \exp(\alpha S_2-m_2),\\
S_3 &= QK_3^{\mathsf T}, & P_3 &= \exp(\alpha S_3-m_3).
\end{aligned}
$$

第一个 tile 的 $P_0V_0$ 初始化输出累加器。每个后续 tile 加入前，先把已有的 $U$ 重缩放到当前的归一化参考下，再累加新 tile 的 $PV$。

$$
\begin{aligned}
U &= P_0V_0,\\
U &= r_1U, & U &\mathrel{+}=P_1V_1,\\
U &= r_2U, & U &\mathrel{+}=P_2V_2,\\
U &= r_3U, & U &\mathrel{+}=P_3V_3.
\end{aligned}
$$

最后用末步的逐行分母 $\ell_3$ 把 $U$ 归一化为输出 $O$。末步参考值 $m_3$ 与分母的对数一起构成最终保存的逐行 log-sum-exp（LSE），训练反向用它恢复归一化概率。

$$
O=U/\ell_3,\qquad \mathrm{LSE}=m_3+\log\ell_3.
$$

**反向。** 图 12(a) 按 Q-outer / KV-inner 遍历，使用前向保存的统计量重算注意力，在片上累加 $dQ$。每个工作组也在片上先合并键和值的梯度贡献，再用全局原子加更新同一个 FP32 累加器 `dKVAccm`。MMA、逐元素运算与原子加分开调度，因而能在不同 tile 或梯度分段之间重叠。

![图 12，上方是重算注意力、求梯度与四元素原子加的反向流水线，下方是跨步梯度的连续暂存与原布局恢复](/msa2/fig12.png)

<span class="note-caption">图 12 · MSA2 稀疏注意力反向。(a) 反向流水线。(b) 支持对四个 FP32 元素做向量化原子更新的虚拟累加器布局，以及恢复原始布局的后处理。$P$ 表示归一化概率，$\delta=\operatorname{rowsum}(O\odot dO)$，$C_A,C_B$ 是转置存放的 KV 梯度累加器。</span>

图 12(a) 中，MMA 为 tile 0 重算分数 $S_0$，并用输出梯度 $dO$ 和该 tile 的值 $V_0$ 求权重梯度 $dP_0$。逐元素运算用前向 LSE 重算 $P_0$，此处 $P_0$ 已经归一化。$\delta$ 是输出与输出梯度逐元素相乘后的行和，求 $dS_0$ 时从每行的 $dP_0$ 中减去它，再与该行的概率逐元素相乘，并乘以缩放系数 $\alpha$。与此同时，MMA 可以重算下一 tile 的分数 $S_1$，供后续逐元素运算重算 $P_1$。

$$
\begin{aligned}
\delta &= \operatorname{rowsum}(O\odot dO),\\
S_0 &= QK_0^{\mathsf T}, & dP_0 &= dOV_0^{\mathsf T},\\
P_0 &= \exp(\alpha S_0-\mathrm{LSE}), & dS_0 &= \alpha P_0\odot(dP_0-\delta),\\
S_1 &= QK_1^{\mathsf T}, & P_1 &= \exp(\alpha S_1-\mathrm{LSE}).
\end{aligned}
$$

图中的 A、B 是同一 KV 梯度的两个分段。值路径用 $dO_A$ 或 $dO_B$ 与 $P_0$ 得到梯度贡献，键路径用 $Q_A$ 或 $Q_B$ 与 $dS_0$ 得到另一份贡献。第 A 段先算值路径，第 B 段先算键路径，两段各自在片上合并后转置，原子加到同一个全局累加器的对应区域。$dS_0K_0$ 则是当前 tile 给查询梯度的贡献，留在片上继续累加。

$$
\begin{aligned}
C_A &= dO_A^{\mathsf T} P_0, & C_A &\mathrel{+}=Q_A^{\mathsf T} dS_0,\\
C_B &= Q_B^{\mathsf T} dS_0, & C_B &\mathrel{+}=dO_B^{\mathsf T} P_0,\\
\mathtt{dKVAccm}_{0,A} &\mathrel{+}=C_A^{\mathsf T}, &
\mathtt{dKVAccm}_{0,B} &\mathrel{+}=C_B^{\mathsf T},\\
dQ &= dS_0K_0.
\end{aligned}
$$

分配操作数和流水线缓冲后，共享内存剩余空间不足以暂存 KV 梯度做批量拷贝归约，算子于是把合并后的梯度载入寄存器，再做全局原子加。图 12(b) 的线程—元素（TV）布局中，同一线程负责的四个梯度元素沿头维度跨步分布，例如 $d_0,d_8,d_{16},d_{24}$。<mark class="hl-trick">虚拟累加器布局在保留线程分工的同时，把这四个元素映射到连续且对齐的显存地址，一次做四个 FP32 元素的向量化原子加。</mark> 后处理算子按四元素组从显存向量化读取，经共享内存重排为 $d_0,d_1$ 这样的相邻维度对，再连续写回原始布局。

### Top-$k$ 算子

索引分支在训练和推理的前向都要从候选块中选块。MSA2 以 FP16 计算选择分数，把保持分数顺序的 16 位编码与 16 位块 ID 打包成一个 32 位键。这样既能减少候选存储和访存，也能用原生 32 位比较和子组内归约，同时选出分数与对应的块 ID。

精确选择前，算子先抽样估计过滤阈值，再扫描全体候选验证阈值，必要时继续细化。后续只在过滤后留下的候选上做精确选择，结果仍是相对于输入分数的精确 Top-$k$。[原文 §4.2.2](https://arxiv.org/pdf/2612.07395v1#page=25)

### 稀疏 KL 损失算子

训练时，KL 反向使用主分支和索引器前向各自保存的归一化统计量，重建教师概率和学生权重。索引键压缩时，两边都在入选块上计算归一化量，并排除包含查询的局部块。索引器使用共享 LSE 归一化量，教师分布停止梯度。[原文 §4.2.3](https://arxiv.org/pdf/2612.07395v1#page=25)

反向由一个按查询组织的融合算子完成。它遍历保留块，重算主分支和索引器的分数，并将分配给同一索引头的查询头的教师概率取平均。每个四 token 压缩窗口内的分数梯度先归约，再直接进入梯度矩阵乘法。算子直接读取紧凑布局的索引键，按同一布局写回键梯度。融合使重建的概率和分数梯度留在片上，索引查询梯度在片上累加，来自不同查询的索引键梯度以全局原子更新合并。流水线让矩阵计算和指数运算重叠。[原文 §4.2.3](https://arxiv.org/pdf/2612.07395v1#page=26)

### 上下文并行（MagiSparse）

MSA2 只有一个 KV 头。预训练和后训练都用上下文并行（CP）沿序列切分，比复制 KV 的张量并行更高效。MagiSparse 基于 MagiAttention，针对「索引器选块 → 主分支稀疏注意力 → KL」的训练流程做切分和调度。切分在不补齐 token 的条件下平衡各 rank 的计算，调度通过减少通信量、降低通信对计算单元的占用来把通信藏在计算后面。[原文 §4.3](https://arxiv.org/pdf/2612.07395v1#page=26) · [MagiAttention](https://github.com/SandAI-org/MagiAttention/)

**负载均衡。** 因果掩码下，即使连续切给每个 rank 的 token 同样多，靠后的查询能看到的历史更长，索引器的工作量尤其容易失衡。传统做法把每篇文档等分为 $2\times\mathrm{CP}$ 份再按 zigzag 排布，CP 规模大时可能要补很多 token。MagiSparse 改为按 chunk 分配，同时平衡各 rank 的 token 预算和计算量。最小堆策略按 chunk 的因果掩码面积从大到小处理，每次分给还有 token 容量且当前负载最低的 rank。拓扑感知策略把短文档留在同一个节点，减少跨节点通信。[原文 §4.3.1](https://arxiv.org/pdf/2612.07395v1#page=27)

![图 14，左图沿三篇文档的因果掩码分配查询块，右图展示 CP1 打包四个查询块后，同一文档的两个块共用一段物理 KV 前缀](/msa2/fig14.png)

<span class="note-caption">图 14 · 共享 KV 前缀的均衡上下文并行切分。(a) CP0 和 CP1 各分到 360 个查询 token 和 45,180 个有效的因果查询–键对。(b) CP1 打包四个查询块，通过 `fragment_indices` 找到它们共享的 KV 起点。斜线阴影表示 $c_0$ 和 $c_1$ 复用的前缀，方块和圆点分别标记 KV 起点与有代表性的因果终点。</span>

图 14(a) 表明分配同时考虑查询 token 数和掩码内的有效查询–键对数。图 14(b) 展示分配后如何寻址。算子除了接收打包后的累计边界 `cu_seqlen_q` 和 `cu_seqlen_k`，还为每个 chunk 接收一个 `fragment_indices` 条目，指向打包元数据中同一文档的首个 chunk。这样 $c_0$、$c_1$ 可以使用同一个物理 KV 起点，同时按各自的查询位置确定能读到哪里。

对第 $b$ 个 chunk，式（27）先通过同文档首个 chunk 的索引查得打包后 KV 的左边界 $\ell_b$。右边界 $r_{b,i}$ 是相对该文档 KV 起点的**包含式**偏移。先用该 chunk 的 KV 结束位置减去共享起点，得到该 chunk 对应的 KV 长度。再减掉本 chunk 的查询长度，将查询对齐到该 KV 段的右下角，最后加上 chunk 内从零开始计数的查询位置 $i$。

$$
\begin{aligned}
\ell_b
&= \mathtt{cu\_seqlen\_k}
   [\mathtt{fragment\_indices}[b]],
\\
r_{b,i}
&= \mathtt{cu\_seqlen\_k}[b+1]
\\
&\quad -
   \mathtt{cu\_seqlen\_k}
   [\mathtt{fragment\_indices}[b]]
\\
&\quad -
   \bigl(
       \mathtt{cu\_seqlen\_q}[b+1]
       - \mathtt{cu\_seqlen\_q}[b]
   \bigr) + i.
\end{aligned}
\tag{27}
$$

加回打包后的左边界，就把文档内偏移换回打包坐标。该查询可见的打包 KV token 索引 $k$ 满足

$$
\ell_b\leq k\leq\ell_b+r_{b,i}.
$$

区间包含两端，同文档的 chunk 共用左端点，右端点随查询位置移动，因此重新打包和复用前缀后仍保留原来的因果可见范围。图 14(b) 给出了 CP1 的元数据，其中 `cu_seqlen_q` 和 `cu_seqlen_k` 分别记录打包 Q、KV 的累计边界，`fragment_indices` 的前两项都是 0，表示前两个 chunk 共享起点。

$$
\begin{aligned}
\mathtt{cu\_seqlen\_q}&=[0,90,180,300,360],\\
\mathtt{cu\_seqlen\_k}&=[0,90,240,360,660],\\
\mathtt{fragment\_indices}&=[0,0,2,3].
\end{aligned}
$$

逐块看图上标出的边界，$c_0$、$c_1$ 共用文档 0 从位置 0 开始的 KV，但 $c_1$ 的查询从文档内第 150 个位置（从零计数）开始，右边界比 $c_0$ 多一个 150 的偏移。$c_2$ 从文档 1 的起点开始，$c_3$ 从文档 2 的位置 240 开始。两者各有自己的打包 KV 起点。

$$
\begin{aligned}
\ell_0&=0,   & r_{0,i}&=i,\\
\ell_1&=0,   & r_{1,i}&=150+i,\\
\ell_2&=240, & r_{2,i}&=i,\\
\ell_3&=360, & r_{3,i}&=240+i.
\end{aligned}
$$

**通信与计算重叠。** 两条分支都有可以在远端历史到达前执行的计算。图 15(a) 中，索引 Q/K 投影完成后，索引键交换与主分支 Q/K/V 投影并行。随后主分支交换 KV，索引器用已就绪的键打分并执行 Top-$k$。选块结果和所需的主分支 KV 都到齐后，主分支执行稀疏注意力，再做输出投影。[原文 §4.3.2](https://arxiv.org/pdf/2612.07395v1#page=27)

![图 15，前向和带核心注意力重算的反向分别绘出计算、传输两轨，用箭头标明远端 KV 交换、打分、注意力与梯度归约的就绪依赖](/msa2/fig15.png)

<p class="note-caption">图 15 · MagiSparse 中索引分支与主分支之间的通信与计算重叠。(a) 前向传播中，索引键与主分支 KV 的交换同投影和索引打分重叠执行。(b) 带核心注意力重算的反向传播中，KV 交换与梯度归约同分支的反向计算重叠执行。</p>

图 15(b) 展示带核心注意力重算、未预取 KL 所需数据的反向调度。主分支重算 Q/K/V 投影后即可发起主分支 KV 交换，同时重算索引 Q/K 投影。主分支 KV 到齐后重算稀疏注意力，同时交换索引键。重算结果用于输出投影反向，再执行稀疏注意力反向。主分支的 KV 梯度就绪后开始归约，同时计算索引器的 KL 反向。索引器的 KL 反向产出索引键梯度后，也开始归约，与主分支的 Q/K/V 投影反向重叠。两条分支的投影反向分别等各自的梯度归约完成。图中箭头表示数据依赖和就绪条件。[图 15 原文](https://arxiv.org/pdf/2612.07395v1#page=29)

**减少冗余通信。** KV 的 all-gather 和 reduce-scatter 流量随序列长度线性增长，稀疏注意力每个查询的计算量则受 Top-$k$ 限制。专家并行（EP）还会和跨节点 CP 通信争用带宽。MSA2 的常规 all-gather 在 512K token 以上无法完全被计算覆盖，MagiSparse 用掩码裁剪和分层交换支持 1M token 序列的通信重叠。[原文 §4.3.3](https://arxiv.org/pdf/2612.07395v1#page=27)

- **按注意力掩码裁剪。** 前向和反向分别使用自定义 `all-to-all-v` cast 与 reduce 原语，只在 rank 之间交换变长因果掩码可见的 KV 或归约相应的梯度。进一步按每个 rank 的查询所选 Top-$k$ 块取并集，还能裁掉可见但未入选的 KV。序列长度在 100K token 以下时，该并集已覆盖超过 95% 的可见 KV，继续裁剪收益很小。逐层按它裁剪还需要设备端发起通信，以避免每层 CPU–GPU 同步。因果掩码的通信元数据可在取 batch 时算好并跨层复用。[原文 §4.3.3](https://arxiv.org/pdf/2612.07395v1#page=28)
- **按节点分层交换。** 两阶段交换先合并同一目的节点内多个 GPU 对同一段历史的请求，让该段历史只跨网传一次，再通过节点内互连分发。反向梯度先在节点内归约，再跨网回到持有这段 KV 的 rank。三阶段交换进一步在发送前通过节点内互连分摊流量，让同一节点内的网卡同时发送近似等量的数据。这样持有长文档前部的 rank 不会单独占满一张网卡，关键路径也不会被该网卡拖长。[原文 §4.3.3](https://arxiv.org/pdf/2612.07395v1#page=28)
- **减少通信对计算单元的占用。** EP 交换的是 MoE 中小而不连续的 token 切片，CP 搬运的主要是长而连续的 token 块。节点内搬运交给 GPU 的拷贝引擎，跨节点采用主机发起的单边通信 API，减少通信对 GPU 计算单元的占用。[原文 §4.3.3](https://arxiv.org/pdf/2612.07395v1#page=30)

### 公开实现

#### M4 配置与代码范围

截至 2026 年 12 月 15 日，MiniMax-M4 的公开仓库包含技术报告和配图，README 仍将权重列为待发布。技术报告确认 M4 采用上文的 MSA2 配置，包括主分支的 128 个查询头、1 个共享 KV 头、256 维 K 和 192 维 V，以及索引分支的 16 个 128 维查询头、4-token Softmax Pool、16-token 块与 Top-128。见 [MiniMax-M4 文件树](https://github.com/MiniMax-AI/MiniMax-M4/tree/d9eb072eccf724f68ad96c53d0a57cd887d4843c)、[发布状态](https://github.com/MiniMax-AI/MiniMax-M4/blob/d9eb072eccf724f68ad96c53d0a57cd887d4843c/README.md#L15-L21)、[M4 技术报告 §2.1](https://arxiv.org/html/2612.11484v1#S2.SS1)。

MiniMax 的 `MSA` 主分支 README 将 MSA2 算子指向社区维护的 `nv_dev`。在该分支的 `0fb4f84` 快照中，可定位的训练和推理接口属于 `msa_v1`，另有 M3.1 的高吞吐解码实现。主分支的 Hugging Face 示例也在 `MSA` 小节中，通过 `get_kernel("MiniMaxAI/msa", version=0)` 加载 `sparse_atten_func`。见 [主分支的 MSA2 说明](https://github.com/MiniMax-AI/MSA/blob/3418b9cf6811c501b75efb6a399c42713d65a8f8/README.md#L17-L44)、[`nv_dev` 文件树](https://github.com/MiniMax-AI/MSA/tree/0fb4f84eba9a36a244f8952d6d89dbc33085c121)、[算子文档](https://github.com/MiniMax-AI/MSA/blob/0fb4f84eba9a36a244f8952d6d89dbc33085c121/README.md#L5-L42)和 [Hugging Face kernel 调用示例](https://github.com/MiniMax-AI/MSA/blob/3418b9cf6811c501b75efb6a399c42713d65a8f8/README.md#L65-L79)。

#### 压缩键的块打分

BF16 prefill 的 `BatchPrefillBlockScoreWrapper.plan()` 接收原始 token 单位的序列长度、页表和 `pooling_factor`，`run()` 接收已经投影的查询和已经压缩的分页 K cache。kernel 从当前查询可见的原始 token 数算出已完成的压缩窗口数，跳过尚未完整可见的窗口，再对各块内的有效点积取最大值。最后按「索引头、查询、逻辑块」写出未缩放的 FP32 分数。下列原始片段分别来自[可见窗口计数](https://github.com/MiniMax-AI/MSA/blob/0fb4f84eba9a36a244f8952d6d89dbc33085c121/inference/msa_v1/indexer/prefill/bf16/indexer_gemm_sm100.py#L666-L676)和[块分数写回](https://github.com/MiniMax-AI/MSA/blob/0fb4f84eba9a36a244f8952d6d89dbc33085c121/inference/msa_v1/indexer/prefill/bf16/indexer_gemm_sm100.py#L696-L718)。输入和块内归约见 [prefill 接口](https://github.com/MiniMax-AI/MSA/blob/0fb4f84eba9a36a244f8952d6d89dbc33085c121/inference/msa_v1/indexer/prefill/bf16/interface.py#L496-L542)、[输出约定](https://github.com/MiniMax-AI/MSA/blob/0fb4f84eba9a36a244f8952d6d89dbc33085c121/inference/msa_v1/indexer/prefill/bf16/interface.py#L565-L610)和 [`_pooled_block_max`](https://github.com/MiniMax-AI/MSA/blob/0fb4f84eba9a36a244f8952d6d89dbc33085c121/inference/msa_v1/indexer/prefill/bf16/indexer_gemm_sm100.py#L614-L643)。

```python
completed_end = visible_end // cutlass.Int32(self.pooling_factor)
```

```python
mScore[q_head, q_global, logical_block] = block_max
```

公开算子的逻辑块固定为 128 个原始 token，支持 1、2 或 4 个索引查询头。压缩因子取 4 时，每块打分用 32 个已压缩键，论文的 16-token 块则用 4 个。decode 的 `BatchDecodeBlockScoreWrapper` 同样返回逐头 FP32 块分数，默认只打历史块，也可选择给当前块内已完成的窗口打分。两个入口都止于块内最大值，跨头归约和 TopK 由调用方负责。论文的学习式 Softmax Pool、跨头 Max-Max 和 FP16 选块仍需对照论文阅读。见 [公开算子参数](https://github.com/MiniMax-AI/MSA/blob/0fb4f84eba9a36a244f8952d6d89dbc33085c121/inference/msa_v1/indexer/prefill/bf16/indexer_gemm_sm100.py#L20-L34)、[decode 接口](https://github.com/MiniMax-AI/MSA/blob/0fb4f84eba9a36a244f8952d6d89dbc33085c121/inference/msa_v1/indexer/decode/interface.py#L6-L18)和[索引头数约束](https://github.com/MiniMax-AI/MSA/blob/0fb4f84eba9a36a244f8952d6d89dbc33085c121/inference/msa_v1/indexer/decode/_interface.py#L196-L209)。

#### MFlashKV 的异步读块

M4 的两层 lookahead 在第 $n-2$ 层的 attention 残差连接后，为第 $n$ 层选块，供其主分支提前读取 KV。公开的 MFlashKV CUDA 示例从已构造的 `IoBatch` 开始，提交 4 KiB 块的读取并完成该批请求。`submit_batches` 发起首批请求，`finish_batches` 完成首批并处理余下请求，两者之间可以排入独立工作。块号和设备目标地址由调用方填入。见 [M4 的 SSD 读块调度](https://arxiv.org/html/2612.11484v1#S3.SS3.SSS2.Px1.p1)、[MFlashKV 请求接口](https://github.com/MiniMax-AI/MFlashKV/blob/c21f801c34cb5d8bc10c7c2adfcc605b9f3de3c7/API_IOLINK.md#L13-L23)和 [CUDA 读块示例](https://github.com/MiniMax-AI/MFlashKV/blob/c21f801c34cb5d8bc10c7c2adfcc605b9f3de3c7/examples/cuda/read.cc#L13-L21)。

```cpp
const int rc = mflashkv::cuda::submit_batches(batch, 1, stream, Operation::Read);
return rc ? rc : mflashkv::cuda::finish_batches(batch, 1, stream);
```

从目标层接收前层残差，到用自己的参数执行索引投影和 Softmax Pool，再到将 TopK 块接入 shared-KV MQA，这条端到端路径及窗口级 KL 和共享 LSE 训练在上述代码快照中均未找到对应实现。见 [M4 架构说明](https://arxiv.org/html/2612.11484v1#S2.SS1)、[MSA 公开训练目录](https://github.com/MiniMax-AI/MSA/tree/0fb4f84eba9a36a244f8952d6d89dbc33085c121/training)和 [MSA2 论文](https://github.com/MiniMax-AI/MSA/blob/3418b9cf6811c501b75efb6a399c42713d65a8f8/docs/MiniMax_Sparse_Attention_v2.pdf)。

## §3 对比实验

### 任务与评估口径

模型质量实验同时看通用能力、长上下文检索和语言建模。MMLU 测知识与理解，BBH 测较难的推理任务，GSM8K 测数学文字题，BigCodeBench 测代码生成。RULER 的 24K、32K、128K、256K、512K 指上下文长度。MK 测多键检索，MQ 测多查询检索，MV 测多值检索，QA1、QA2 是两组问答任务，CWE、FWE 分别测常见词和高频词抽取，VT 测变量追踪。图 10 还用 LongBio-512K 评估长传记上下文，用 MRCR-512K 评估在长对话中定位并复现指定回复。这些任务的准确率或得分越高越好。AgentCompany、SWE 和代理轨迹的困惑度（PPL）越低越好，表 5 的代理轨迹 PPL 按字节计。SWE-bench Verified 的 Resolved 是实际解决问题的比例，越高越好，和 SWE 文本上的 PPL 衡量的是不同能力。[原文 §3.1，PDF 第 8–9 页](https://arxiv.org/pdf/2612.07395v1#page=8) · [原文 §3.3–3.4，PDF 第 17–21 页](https://arxiv.org/pdf/2612.07395v1#page=17)

小规模模型用于对照主分支和选块方式，大规模模型用于观察长期训练、免重训替换和训练中途切换。MSA2 用于 2.74T 参数的 MiniMax-M4 的全部注意力层。正文的质量对照主要比较各组件的配置。系统侧分别报告稀疏注意力算子吞吐、分块预填充耗时和训练通信量。算子分 BF16 训练与 FP8 推理两个精度场景。解码前瞻面向完整主分支 KV 缓存卸载到主机内存或 SSD 的场景，由 GPU 拷贝引擎预取选中块。按 256 维共享 KV 向量以 FP8 存储计，16 token 的原始向量数据为 4 KB，对应一个 SSD 页。上下文并行实验用 64 个 rank、8 个节点的配置评估跨节点交换。正文未列出图 13 或表 6 的具体 GPU 型号，也未给出通信实验的网卡型号和链路带宽。[原文 §1，PDF 第 3–4 页](https://arxiv.org/pdf/2612.07395v1#page=3) · [原文 §3.3，PDF 第 14–16 页](https://arxiv.org/pdf/2612.07395v1#page=14) · [原文 §3.4，PDF 第 18 页](https://arxiv.org/pdf/2612.07395v1#page=18) · [原文 §4.2–4.3，PDF 第 26–30 页](https://arxiv.org/pdf/2612.07395v1#page=26)

### 稀疏注意力算子吞吐

图 13 对比 QSA、GLM DSA、DeepSeek-V4-Pro CSA、MSA 和 MSA2，各用其对应模型的头配置。训练测 BF16 前向和反向，推理测 FP8 预填充和逐步解码。吞吐按每秒完成的有效注意力浮点运算计，反向也计入重算注意力概率所需的运算。各项分别把 MSA 的吞吐设为 $1\times$，相对 TFLOP/s 越高，单位时间完成的有效运算越多。[原文 §4.2.4，PDF 第 26 页](https://arxiv.org/pdf/2612.07395v1#page=26)

![四组柱状图比较五种实现，MSA2 在 BF16 前向、反向和 FP8 预填充、解码中均最高，相对 MSA 分别为 3.98、1.54、4.48、8.00 倍](/msa2/fig13.png)

<p class="note-caption">图 13 · QSA、GLM DSA、DeepSeek-V4-Pro Compressed Sparse Attention（CSA）、MSA 和 MSA2 在 BF16 训练与 FP8 推理工作负载下的相对稀疏注意力算子吞吐量（TFLOP/s，以 MSA 为 1 倍）。</p>

按 BF16 前向、BF16 反向、FP8 预填充、FP8 解码的顺序，QSA 为 **0.23 / 0.09 / 0.96 / 0.70 倍**，GLM DSA 为 **2.32 / 0.83 / 2.41 / 3.88 倍**，DeepSeek-V4-Pro CSA 为 **3.57 / 0.96 / 3.26 / 6.30 倍**，MSA2 为 **3.98 / 1.54 / 4.48 / 8.00 倍**。MSA2 在四项均领先，且相对 MSA 的领先幅度随工作负载变化，解码最大，反向最小。[图 13，PDF 第 26 页](https://arxiv.org/pdf/2612.07395v1#page=26)

<mark class="hl-key">图 13 衡量的是各自头配置下，架构与算子实现合在一起的执行效率。</mark> MSA2 的多查询头复用共享 KV、片上合并 KV 梯度和算子流水线都可能影响结果，图中没有逐项关闭这些设计的对照。模型每步需做的有效运算量可以随头配置变化，整模型还要完成索引打分、Top-$k$、KV 搬运和 MoE 等工作，因此解码的 **8.00 倍 TFLOP/s** 不能换算成生成 token/s 或单 token 时延的同等倍数。正文给出了 Top-$k$ 和稀疏 KL 的实现，没有单独报告这两个算子的速度。[原文 §4.1–4.2，PDF 第 21–26 页](https://arxiv.org/pdf/2612.07395v1#page=21)

### 长历史预填充中的索引开销

表 6 固定本次输入为 16K token，改变此前已有的历史长度。测量使用索引键尚未压缩的大规模模型，64K 历史是最短的参照点。索引器耗时和预填充总耗时均以毫秒计，越低越好。占比说明索引器消耗了多少预填充时间，用于判断瓶颈发生在哪里。[原文 §3.4，PDF 第 18 页](https://arxiv.org/pdf/2612.07395v1#page=18)

<p class="note-caption">表 6 · 大规模模型在不同历史长度下的索引器预填充耗时及其占总预填充时间的比例。测量使用 16K token 的输入分块，索引键尚未压缩。</p>

![固定 16K 输入分块，历史从 64K 增至 1008K 时，索引耗时从 27.5 增到 268.3 毫秒，占比从 16.6% 增到 66.0%](/msa2/table6.png)

历史到 **512K** 时，索引器耗时 **141.8 ms**，已占总时间 **279.8 ms** 的 **50.7%**。历史到 **1008K** 时，两项分别为 **268.3 ms** 和 **406.3 ms**，占比升到 **66.0%**。表中各列用总耗时减去索引器耗时，余量均为 **138.0 ms**，所以这组测量里，随着历史变长而增加的时间集中在索引器。主分支有固定的选块预算，索引器仍须给整段历史打分。四合一压缩让待扫描的索引键数量和对应的评分计算量降至四分之一，表 6 只测了压缩前的耗时，无法从中读出压缩后的预填充速度。[表 6，PDF 第 18 页](https://arxiv.org/pdf/2612.07395v1#page=18)

### MagiSparse 的通信量与负载均衡

上下文并行（CP）把训练序列分给多个 rank。对于某个 rank，本地多个查询各有自己的 Top-$k$，将这些选择取并集后，即使单个查询很稀疏，整个 rank 仍可能需要大多数因果可见块。图 16 在 200 个 24K 样本上，用 2K 和 8K 查询分块作对照，以同一 rank 的因果可见块集合为分母。覆盖率越高，逐层按 Top-$k$ 再裁剪的余地越小。阴影是跨层的第 10 到第 90 百分位。[原文 §4.3.3，PDF 第 27–29 页](https://arxiv.org/pdf/2612.07395v1#page=27)

![左图显示一个 CP rank 的因果选块分布，右图随查询分块结束位置比较 2K 与 8K 查询分块累积选中的可见 KV 比例](/msa2/fig16.png)

<span class="note-caption">图 16 · 短上下文中每个 rank 的 Top-$k$ 并集对可见 KV 的覆盖率。（a）单个 CP rank 上的因果 Top-$k$ 图，深色表示强制保留的 sink 块和局部块，浅色表示索引器选中的块。（b）在 200 个 24K 样本上，随查询分块结束位置变化的可见 KV 块覆盖比例。曲线为 68 层均值，阴影为跨层 P10–P90。</span>

在分块结束位置接近 24K 时，8K 查询分块的平均覆盖仍接近 **99%**，2K 查询分块则降到约 **91%**。正文报告在短于 100K 的序列中并集通常已覆盖绝大多数可见 KV，并概括为超过 95%。图 16 显示覆盖率还取决于分块长度与位置，95% 不能作为每种划分的下界。[图 16，PDF 第 29 页](https://arxiv.org/pdf/2612.07395v1#page=29) · [原文 §4.3.3，PDF 第 28 页](https://arxiv.org/pdf/2612.07395v1#page=28)

图 17 在 1,000 个来自训练的 512K 打包微批次中，对比三种交换范围。Full KV set 用全序列 KV all-gather 作为基线。Varlen causal mask 仅交换变长文档的因果掩码允许该 rank 看到的部分。Top-$k$ idx union 进一步限定为该 rank 查询实际选中的块并集。纵轴用千 token 表示每个 rank 的 KV 通信量，同等工作负载下越低越好。[原文 §4.3.3，PDF 第 27–30 页](https://arxiv.org/pdf/2612.07395v1#page=27)

![对 64 个 CP rank 比较全量 KV、变长因果掩码裁剪和 Top-k 并集裁剪，后二者的通信量分别较全量减少 68.7% 和 79.6%](/msa2/fig17.png)

<span class="note-caption">图 17 · $\mathrm{CP}=64$ 时全量 KV 集合（Full KV set）、变长因果掩码（Varlen causal mask）和 Top-$k$ 索引并集（Top-$k$ idx union）的逐 rank KV 通信量。统计为所有层和 1,000 个 512K 打包微批次上的均值与 P10–P90。相对于全量 KV 集合，变长因果掩码和 Top-$k$ 索引并集分别减少 68.7% 和 79.6% 的通信量。</span>

以全量为 100%，掩码裁剪后剩 **31.3%**，按实际选块并集后剩 **20.4%**，相差 **10.9 个百分点**，约为掩码裁剪后剩余流量的 **34.8%**。这部分额外节省要等每层算完 Top-$k$ 才能确定。变长掩码的通信元数据可在取批次时预计算并跨层复用，按并集收发则需要设备发起的通信内核来避免每层 CPU–GPU 同步。图 17 给出了两种裁剪的流量差，原文据此权衡通信与调度开销，采用变长因果掩码。[原文 §4.3.3，PDF 第 28–30 页](https://arxiv.org/pdf/2612.07395v1#page=28)

图 18 在掩码裁剪的基础上只看跨节点发送。直接交换作为基线。两阶段交换合并同一目的节点内多个 rank 对同一 KV 段的请求，跨节点只传一次，再在节点内分发。三阶段交换先通过节点内互连分摊发送量，让同一节点的网卡并发承担跨节点发送。总流量反映去重收益，最忙 rank 对应网卡的发送量反映关键路径上的负载，两者越低越好。[原文 §4.3.3，PDF 第 28–30 页](https://arxiv.org/pdf/2612.07395v1#page=28)

![八个节点的逐 rank 发送曲线显示直接交换峰值最高，两阶段减少重复流量，三阶段继续压低峰值并让发送更均匀](/msa2/fig18.png)

<p class="note-caption">图 18 · 训练中的一个 512K 打包微批次，各 CP rank 在直接交换（橙色）、两阶段分层交换（蓝色）和三阶段分层交换（绿色）下跨节点发送的 KV 量。0–60K 区间沿纵轴放大 4 倍。虚线标出该微批次各方案在所有 rank 中的最大值，点线分隔 CP 组中的八个节点。对 1,000 个微批次，先在每个微批次内取 rank 最大值再求平均，三种方案分别为 266.9K、51.4K 和 39.2K。</p>

- 两阶段去重把每层每 rank 的跨节点平均发送量从 **135.8K** 降到 **31.0K KV token**，对应掩码裁剪之后的总跨节点流量再降 **77.2%**。每批最忙网卡的发送量取平均，从 **266.9K** 降到 **51.4K**，降 **80.8%**。[原文 §4.3.3，PDF 第 29–30 页](https://arxiv.org/pdf/2612.07395v1#page=29)
- 三阶段分摊发送量后，每 rank 均值仍是 **31.0K**，但最忙网卡的平均发送量降至 **39.2K**，比两阶段低 **23.7%**，比直接交换低 **85.3%**。图 18 上标出的 **274.4K、53.2K、39.9K** 是单个示例微批次的峰值，和千批次的平均峰值分开读。[图 18，PDF 第 30 页](https://arxiv.org/pdf/2612.07395v1#page=30)

掩码裁剪改变交换的 KV 范围，两阶段改变跨节点传送次数，三阶段改变发送端的分布，三者分别解释流量与峰值的变化。正文描述了把交换藏在计算后面的调度和低计算单元占用的传输方式。图 16–18 测量的是覆盖率与数据量，缺少通信时间、计算重叠比例和完整训练步时的对照，因而无法量化这些变化在 1M 上下文时能隐藏多少通信。正文也没有单测负载均衡派发或拷贝引擎的耗时收益。[原文 §4.3，PDF 第 26–30 页](https://arxiv.org/pdf/2612.07395v1#page=26)

## §4 消融实验

### 主分支的头宽与层内 KV 共享

表 1 的小规模模型在每项比较内使用相同的骨干、训练数据、批大小和恒定学习率，同训练步的 checkpoint 可直接比较。四个配置对齐每 token 计算量、激活参数量和每层每 token **512 个 KV 元素**。同一头宽下，共享 KV 的配置用两个共享头替代一个分离的 K/V 头所占的预算，因此共享列的 KV 头数是分离列的两倍。通用及检索得分越高越好，语言模型损失和长上下文 PPL 越低越好。[原文 §3.1.4，PDF 第 8–9 页](https://arxiv.org/pdf/2612.07395v1#page=8)

<span class="note-caption">表 1 · 小规模模型消融头维度和层内 KV 共享，对齐计算量、激活参数量和 KV 缓存（每个 token、每层 512 个元素）。$d_h=128$ 时，$H_q=64$，$H_{kv}$ 为分离配置的 2 或共享配置的 4。$d_h=256$ 时，$H_q=32$，$H_{kv}$ 为分离配置的 1 或共享配置的 2。每种头维度内的最优值以粗体标出。</span>

![四列比较 128 维和 256 维下的分离与共享 KV，256 维共享 KV 在该头宽下胜过分离配置的通用与检索得分](/msa2/table1.png)

两个分离 KV 基线中，头宽从 128 增至 256，查询头从 64 减至 32，KV 头从 2 减至 1。32K RULER 的 MK 从 **70.0** 升到 **79.0**，FWE 从 **80.8** 升到 **85.4**，两项 QA 也提高。MMLU、BBH 和 BigCodeBench 略升，GSM8K 从 **35.2** 降至 **34.3**，两项 32K PPL 分别由 **1.238 / 1.154** 变为 **1.239 / 1.156**。这组等预算对照支持把窄头 GQA 换成宽头 MQA 的组合做法，不能把检索变化单独归因于头变宽或 KV 头变少。[表 1，PDF 第 8 页](https://arxiv.org/pdf/2612.07395v1#page=8)

128 维下，共享让 LM 损失持续高 **0.0066**，通用四项和两项 PPL 均变差，但 MK 和 QA1 分别从 **70.0 / 41.8** 升至 **78.2 / 51.2**，通用能力与两项检索指标呈相反变化。256 维下，15K 步时共享相对分离的 LM 损失差为 **−0.0003**。四项通用得分和四项 RULER 得分均略好或更好，其中 FWE 从 **85.4** 升至 **93.4**，两项 PPL 接近。这支持「在被测预算下，增宽可消除层内共享的通用损失差」。正文报告改变查询与输出在初始化时的对齐、值归一化或旋转维度比例，都未消除 128 维的差距。<mark class="hl-spec">窄向量同时承担寻址和内容表示，可能形成容量瓶颈（推断）。</mark> 表 1 同宽时也改变了 KV 头数，且 256 维共享列有两个 KV 头，无法据此独立测出固定头数时绑定 K/V 的效果，或把结果等同于最终 128 查询头、1 KV 头的 MSA2。[原文 §3.1.4，PDF 第 8–9 页](https://arxiv.org/pdf/2612.07395v1#page=8)

正文还比较了在相同 KV 缓存预算下，让相邻层复用组内首层 KV 的 Layer Share，包括添加单 token 滑窗（1-SWA）的配置。即便有 1-SWA，Layer Share 的通用和 RULER-32K 任务分数仍均落后于减少 KV 头数的分离 MQA 和层内共享。跨层复用减少存储，但没有增加一次层内 KV 读取能复用给多少查询头。这个结果支持作者的取舍，适用范围是比较中的共享配置和缓存预算。[原文 §3.1.4，PDF 第 9 页](https://arxiv.org/pdf/2612.07395v1#page=9)

### Rotary-free value

表 2 用具有最终头配置的小规模模型，128 个查询头共享一个 256 维 KV 向量，训练 **300B token**。对照 VO-RoPE 保留 256 维 value，并对输出旋转部分做逆变换。Rotary-free value 去除 64 个旋转维度，只保留 192 维 value，同时缩小输出投影。表中比较通用任务、长上下文检索和 PPL，方向与表 1 一致。[原文 §3.1.3–3.1.4，PDF 第 7–9 页](https://arxiv.org/pdf/2612.07395v1#page=7)

<span class="note-caption">表 2 · 小规模消融模型上 VO-RoPE 与无旋转 value 的对比。模型使用 $H_q=128$ 个查询头和一个共享的 256 维键值向量，训练 300B token。每行最优值以粗体标出。</span>

![VO-RoPE 和无旋转 value 的通用与困惑度结果相近，去掉旋转部分后 MK 从 89.3 降到 82.3，而 FWE 从 61.2 升到 75.8](/msa2/table2.png)

无旋转 value 的 LM 损失低 **0.0009**，通用得分和 PPL 的变化较小，例如 BBH 同为 **38.1**，GSM8K 从 **24.5** 到 **25.5**，两个 PPL 分别升 **0.002** 和 **0.001**。检索指标有明显分化，MK 从 **89.3** 降至 **82.3**，FWE 从 **61.2** 升至 **75.8**，两项 QA 略降。表 2 支持在该配置中移除旋转维度后没有跨任务的系统性退化，同时多键准确率损失仍然可见。数值层面的依据来自旋转与逆旋转之间插入低精度舍入时的误差。移除 value 的旋转切片消除了这条误差路径，而表 2 比较的是整体质量，不能拆分减少 value 宽度与去掉逆旋转各自造成的得分变化，也不测 BF16 或 FP8 的舍入误差幅度。[原文 §3.1.3–3.1.4，PDF 第 7–9 页](https://arxiv.org/pdf/2612.07395v1#page=7)

### Raw Max-Max 与跨头 LSE 正则

表 3 固定一个已用多头 softmax 索引器训练的 68 层模型，从 128K token 提示中导出索引 logits 和主分支注意力分布，再用同一批输出比较两种打分。基线先减去各头自己的 log-sum-exp（LSE）归一化项，再跨头取最大值。Raw Max-Max 直接在原始 logits 上取最大值。每个 query 都选 **128 块**。分数召回率以按主分支头平均注意力质量排序的 oracle Top-$k$ 块为参照，衡量选中的 oracle 块所含注意力概率质量占全部 oracle 块的比例，越高越好。块替换率以基线所选块为分母，衡量有多少块在 Raw Max-Max 下掉出集合，越低越接近基线。分段名次按基线排序。[原文 §3.2.3，PDF 第 12–13 页](https://arxiv.org/pdf/2612.07395v1#page=12)

式（13）中，$\mathcal I$ 和 $\hat{\mathcal I}$ 分别是归一化和直接用原始分数时选出的集合。$m_b$ 是主注意力各头平均后落在块 $b$ 上的概率质量，按它选出的前 $k$ 个块组成 $\mathcal I^\star$。把 $\hat{\mathcal I}$ 代入左式就能评估 Raw Max-Max 的分数召回率。

$$
R_{\mathrm{score}}(\mathcal{I}) = \frac{\sum_{b \in \mathcal{I} \cap \mathcal{I}^\star} m_b}{\sum_{b \in \mathcal{I}^\star} m_b},
\qquad
\Delta_{\mathrm{block}} = 1 - \frac{|\mathcal{I} \cap \hat{\mathcal{I}}|}{|\mathcal{I}|}.
\tag{13}
$$

<span class="note-caption">表 3 · 在 128K token 提示上的代表性浅层、中层和深层，省略逐头 $\mathrm{LSE}_h$ 归一化对 Top-$k$ 选块的影响。按每个查询所选的 128 个块评估。分数召回率衡量基线选块 $\mathcal I$（With LSE）和 Raw Max-Max 选块 $\hat{\mathcal I}$ 捕获的主分支 oracle 注意力质量。换块率衡量 $\mathcal I$ 中未被 $\hat{\mathcal I}$ 保留的块比例，分别统计总体和指定排名区间。</span>

![去掉逐头 LSE 后，全层分数召回率由 90.68% 变为 90.40%，最前与最后 32 个名次的换块率分别为 0.43% 和 39.98%](/msa2/table3.png)

全层换块率 **13.24%**，分数召回率只从 **90.68%** 变为 **90.40%**。第 **1–32** 名的替换率是 **0.43%**，第 **97–128** 名却有 **39.98%**。两项合起来说明变化主要发生在 Top-$k$ 截断边缘。分层时差异仍在，例如 L54 换块 **18.53%**，召回从 **92.60%** 到 **91.49%**，而 L67 召回略升。<mark class="hl-key">保住大部分主分支注意力质量，并不要求保住完全相同的选块集合。</mark> 分数召回是注意力加权的代理指标，不能单独回答所有检索任务是否保住了关键块。[表 3，PDF 第 13 页](https://arxiv.org/pdf/2612.07395v1#page=13)

表 4 将比较推进到端到端任务。在 32K 上下文训练的小规模消融模型上，对照精确逐头 LSE 的选块方式与推理时免指数的 Raw Max-Max。表 4 的端到端比较指任务质量和困惑度。[原文 §3.2.3，PDF 第 13–14 页](https://arxiv.org/pdf/2612.07395v1#page=13)

<p class="note-caption">表 4 · 在以 32K 上下文长度训练的小规模消融模型上，对比精确逐头 LSE 归一化与免指数的原始 logit Max-Max 打分的端到端结果。每行最优值以粗体标出。</p>

![精确 LSE 和 Raw Max-Max 的多键检索与困惑度接近，Raw Max-Max 的两项 RULER 问答分数更高](/msa2/table4.png)

Raw Max-Max 的 MK 从 **83.0** 变为 **82.8**，QA1 从 **36.0** 到 **45.6**，QA2 从 **35.4** 到 **40.0**，FWE 从 **84.9** 到 **83.3**。AgentCompany PPL 同为 **1.236**，SWE PPL 从 **1.155** 到 **1.153**。通用任务有升有降，BBH 从 **40.5** 到 **42.1**，GSM8K 从 **37.4** 到 **36.8**。综合表 3 与表 4，归一化可在这些受控设置下省去，同时保住整体任务表现。小规模质量结果没有回答长期训练中头间尺度能否自行保持稳定。[表 4，PDF 第 14 页](https://arxiv.org/pdf/2612.07395v1#page=14)

图 3 比较大规模预训练中有无跨头 LSE 正则 $\mathcal L_{\mathrm{head}}$ 的表现。只做逐头 KL 时，给某个头的所有 logits 加一个常数，仍可得到相同的头内 softmax 分布，却可能让这个头在跨头最大值中压过其他头。图 3(a) 因此在第 24、48 层按可见键数的对数观察 LSE 随继续训练而发生的位移和形变。LSE 数值本身没有越大越好的方向，此处看分布是否漂移。图 3(b) 看 100B token 期间的 RULER-32K MK、VT 和 QA 得分，越高越好。[原文 §3.2.2–3.2.3，PDF 第 11–14 页](https://arxiv.org/pdf/2612.07395v1#page=11)

![左侧显示未用头间正则时第 24 和 48 层的索引 LSE 在 100B token 后漂移，右侧对比三项 RULER 随训练推进的曲线](/msa2/fig3.png)

<span class="note-caption">图 3 · 跨头 LSE 正则项 $\mathcal L_{\mathrm{head}}$ 对大规模模型在 100B 训练 token 期间训练稳定性的影响。（a）第 24 层和第 48 层的索引 LSE 随因果长度对数 $\ln n$ 的变化，其中 $n$ 为可见键数。未使用 $\mathcal L_{\mathrm{head}}$ 时，训练 100B token 后出现严重漂移。（b）使用与不使用 $\mathcal L_{\mathrm{head}}$ 时的 RULER-32K MK、VT 和 QA 准确率。</span>

无正则的运行中，LSE 随序列位置出现位移和非线性形变。同时，正文所述采用 LSE 估计器且无正则的训练出现选块偏差，图中三项长上下文任务得分下滑。有正则的运行维持了检索能力。该对照支持在这一训练设置下对齐跨头打分尺度。正文也没有给出从 1 个索引头到 16 个索引头的独立任务分数对照，表 3–4 验证的是多头条件下的聚合方式。[原文 §3.2.3，PDF 第 13–14 页](https://arxiv.org/pdf/2612.07395v1#page=13)

### 索引前瞻的输入位置与训练切换

图 5 和表 5 都用原本未训练前瞻的大规模 checkpoint 做免重训推理。无前瞻时，目标层索引器读本层注意力前的残差状态。实验区分了两个动作，一种是拿早层自己算出的选块给目标层用，另一种是把早层残差送进目标层自己的索引器。两种选块重合度均以目标层不前瞻时的 Top-$k$ 为基线，共同选中的块数除以 $k$，越高表示两集合越接近。残差余弦相似度越接近 1，两个表示在方向上越接近。[原文 §3.3.1–3.3.2，PDF 第 15–17 页](https://arxiv.org/pdf/2612.07395v1#page=15)

在未采用前瞻的检查点上，设 $f_n$ 是第 $n$ 层的索引器，$\mathcal I_n=f_n(\boldsymbol x_n)$ 和 $\mathcal I_{n-m}=f_{n-m}(\boldsymbol x_{n-m})$ 是两层各自选出的 $k$ 个块。把早期残差 $\tilde{\boldsymbol x}_{n-m}\in\{\boldsymbol x_{n-m},\boldsymbol x'_{n-m}\}$ 交给目标层索引器，则得到 $\hat{\mathcal I}_n=f_n(\tilde{\boldsymbol x}_{n-m})$。原文用三个指标区分直接复用与用早期表征重新选块。[原文 §3.3.2，PDF 第 16 页](https://arxiv.org/pdf/2612.07395v1#page=16)

$$
\begin{aligned}
\mathrm{overlap}_{\mathrm{layer}}(n, m) &= \frac{|\mathcal{I}_{n-m} \cap \mathcal{I}_n|}{k},
\\
\mathrm{sim}(n, m) &= \frac{\langle \boldsymbol{x}_n, \tilde{\boldsymbol{x}}_{n-m} \rangle}{\|\boldsymbol{x}_n\|_2 \, \|\tilde{\boldsymbol{x}}_{n-m}\|_2},
\\
\mathrm{overlap}_{\mathrm{lookahead}}(n, m) &= \frac{|\hat{\mathcal{I}}_n \cap \mathcal{I}_n|}{k}.
\end{aligned}
\tag{15}
$$

![左图按历史长度比较跨层直接复用的重合度，中图比较三个输入位置的残差相似度，右图比较用目标层索引器重算时的选块重合度](/msa2/fig5.png)

<span class="note-caption">图 5 · 不同前瞻距离下的免训练跨层观测。（a）随查询历史长度变化的跨层 Top-$k$ 重合度 $\mathrm{overlap}_{\mathrm{layer}}(n,m)$，其中 $m\in\{1,2,3,4\}$。（b）$\boldsymbol{x}_n$ 与候选状态 $\tilde{\boldsymbol{x}}_{n-m}$ 的余弦相似度 $\mathrm{sim}(n,m)$。（c）使用第 $n$ 层索引分支时的前瞻 Top-$k$ 重合度 $\mathrm{overlap}_{\mathrm{lookahead}}(n,m)$。</span>

历史到 32K 时，相隔 1–4 层的独立选块重合度仍高于 **60%**，随距离增加而下降。正文报告，直接复用这些选块会让复杂多键检索准确率接近零。改用目标层自己的索引器时，按输入到目标层的距离从近到远依次是前一层注意力前、前两层 MoE 前、前两层注意力前。余弦相似度和前瞻选块重合度随距离增加而下降，但三者在大多数层的选块重合度仍超过 **80%**。保留目标层的索引参数，能保留更多该层特有的检索目标。集合重合度按块计数，少数漏选的块也可能恰好含有多键检索所需的信息，因此还需要看任务得分。[图 5，PDF 第 16 页](https://arxiv.org/pdf/2612.07395v1#page=16)

<p class="note-caption">表 5 · 大规模模型上不同前瞻距离候选配置的免训练质量消融。每列最优值以粗体标出。</p>

![无前瞻和三个提前取残差的位置中，MK 从基线 81.80% 降至 74.80%、70.20% 和 70.00%，其余指标变动较小](/msa2/table5.png)

表 5 对比无前瞻基线与上述三个取状态位置。MK 由 **81.80%** 依次降至 **74.80%**、**70.20%** 和 **70.00%**。字节级 PPL 的最大差值为 **0.00033**，QA2 在 **50.00%–51.00%**、SWE-bench Verified 解决率在 **23.94%–25.76%**，没有与距离一致的下降趋势。相较前一层注意力前，两层前 MoE 前多跨一个 MoE，给预取留下两个 MoE 和一个注意力块的执行窗口，还能把索引计算与专家并行通信放在同一时间段。相较同为前两层的注意力前，MoE 前一档的状态相似度与选块重合度较高。最终选取 $m=2$ 的 pre-MoE，在多键任务的免重训代价和卸载所需的调度窗口间取舍。[原文 §3.3.1–3.3.2，PDF 第 15–17 页](https://arxiv.org/pdf/2612.07395v1#page=15)

图 6 检查同一方案能否在大规模训练中途接入。在 **14.5K 步**将模型切为两层前瞻，保留索引器投影与归一化权重、优化器状态、学习率日程及 KL 对齐系数。切换前的损失、梯度范数和 MK 表现作为参照。LM 损失越低越好，梯度范数用于观察切换后是否有尖峰和能否回到原水平，MK 越高越好。[原文 §3.3.3，PDF 第 17–18 页](https://arxiv.org/pdf/2612.07395v1#page=17)

![切到两层前瞻后，LM 损失继续下降，梯度范数先升后回落，32K 与 128K 多键检索恢复至切换前水平或更高](/msa2/fig6.png)

<span class="note-caption">图 6 · 大规模模型在 14.5K 次迭代时切换到层前瞻（$m=2$，pre-MoE，竖直点线）的训练动态。（a）LM 损失。（b）全局梯度范数。（c）RULER-32K 和 RULER-128K 多键（MK）检索准确率。</span>

在配对训练批次上，切换后的 LM 损失平均仅高 **0.002**，没有尖峰，随后继续下降。全局梯度范数在最初约 **100 次迭代**上升，之后平滑回落到切换前。32K MK 在切换后首次评估的 **15K 步**就追平饱和的无前瞻基线，128K MK 起初略低于切换前，在 **17.5K 步**升至 **99.8%** 并超过基线。图 6 支持该训练轨迹能在切换后恢复检索，无法从中读出解码预取实际藏住了多少传输时间。表 5 与图 6 的基线分别是免重训试验的 checkpoint 和切换训练的近饱和曲线，因此不应把两个基线的 MK 分数当成同一个起点。[图 6 与原文 §3.3.3，PDF 第 17–18 页](https://arxiv.org/pdf/2612.07395v1#page=17)

### 索引键压缩的池化方式与训练切换

图 7 在主分支 oracle 块内测索引器的归一化块内熵。它用各块的索引器概率质量加权，衡量索引概率在块内是均匀分布还是集中在少数 token，接近 1 表示较均匀，越低越集中。对比用原始键的 Baseline 和把窗口内索引键等权平均的 AvgPool。分数召回率沿用表 3 的定义，越高越好。图 7(c) 的召回变化以百分点计，负值表示均值池化漏掉了更多 oracle 注意力质量。[原文 §3.4.1，PDF 第 18–19 页](https://arxiv.org/pdf/2612.07395v1#page=18)

![逐层曲线显示中后层块内索引概率更集中，平均池化在这些层的分数召回下降，散点图给出熵与召回变化的正相关](/msa2/fig7.png)

<p class="note-caption">图 7 · 索引分支的逐层统计。（a）归一化的索引器块内熵。（b）使用原始键（Baseline）和均匀平均池化（AvgPool）时的分数召回率。（c）熵与召回率变化的关系，变化量为 AvgPool 减 Baseline。</p>

多数中层和深层呈低熵，AvgPool 在这些层压低了分数召回率。图中块内熵与召回变化的相关系数为 **0.87**，即熵越低，变化量通常越负。这个结果与关键 token 被邻居平均掉的解释一致，给非均匀池化提供了动机。图 7 检查的是层级统计和注意力召回，未直接测 Softmax Pool 的任务得分。[图 7，PDF 第 19 页](https://arxiv.org/pdf/2612.07395v1#page=19)

表 7 固定压缩训练前的预训练 checkpoint，比较原始索引键与四合一 Softmax Pool。在每层，取校准样本的索引 query 在 token 位置和索引头上的均值来初始化探针，再用其给四个键赋不同权重。比较在推理时直接进行，无额外训练。RULER-24K 每个任务 **500 个样本**，精确匹配准确率越高越好。[原文 §3.4.2–3.4.3，PDF 第 19–20 页](https://arxiv.org/pdf/2612.07395v1#page=19)

<p class="note-caption">表 7 · RULER-24K 上免训练 4 倍压缩的精确匹配准确率，每个任务评估 500 个样本。Softmax Pool 以校准 query 的均值初始化。</p>

![八项 RULER-24K 任务对比未压缩与四合一 Softmax Pool，VT 持平，QA1 和 QA2 略升，FWE 和 MV 略降](/msa2/table7.png)

未压缩到 Softmax Pool 的变化中，MK 为 **98.60% → 99.20%**，QA1 为 **72.00% → 73.40%**，QA2 为 **58.60% → 59.60%**。FWE 从 **99.47%** 到 **98.73%**，MV 从 **97.65%** 到 **96.50%**，VT 都是 **100.00%**。八项差异绝对值均不超过 **1.40 个百分点**，说明用校准均值初始化就能在该长度和 checkpoint 上保持接近未压缩的任务表现。表 7 只有未压缩和 Softmax Pool 两个配置，不能在相同数据、相同压缩率下直接量出它比 AvgPool 好多少。[表 7，PDF 第 20 页](https://arxiv.org/pdf/2612.07395v1#page=20)

图 9 和图 10 跟踪大规模模型中途把未压缩索引器换成 **4 倍 Softmax Pool** 的过程。用校准 query 均值初始化每层探针，在窗口级 KL 目标下继续训练探针和索引投影。横轴以切换位置为零点，单位为十亿 token（B）。图 9 用切换前的损失和梯度范数轨迹为基线，图 10 对照切换前后的评测得分。[原文 §3.4.2–3.4.3，PDF 第 19–21 页](https://arxiv.org/pdf/2612.07395v1#page=19)

![压缩切换后 LM 损失短暂波动并继续下降，全局梯度范数上升后回到切换前水平](/msa2/fig9.png)

<p class="note-caption">图 9 · 切换到 4 倍 Softmax Pool 压缩时的训练动态。竖直点线位于 0B token，左侧为切换前的轨迹。（a）LM 损失。（b）全局梯度范数。</p>

LM 损失只有短暂波动，随后恢复下降。全局梯度范数在适应压缩键时短暂上升，约 **160B token** 内回到切换前水平。[图 9，PDF 第 21 页](https://arxiv.org/pdf/2612.07395v1#page=21)

![RULER-256K、RULER-512K 和 LongBio-512K 得分在切换后先降再恢复，MRCR-512K 整体稳定](/msa2/fig10.png)

<p class="note-caption">图 10 · 切换到 4 倍 Softmax Pool 压缩时，在 256K 和 512K 基准上的长上下文评测。竖直点线位于 0B token，左侧为切换前的基线。（a）RULER-256K 平均分。（b）RULER-512K 平均分。（c）LongBio-512K。（d）MRCR-512K。</p>

RULER-256K、RULER-512K 和 LongBio-512K 在切换后先下降，约 **420B token** 内回到切换前水平或略高。MRCR-512K 整体保持稳定。梯度范数恢复比这三项任务回到原水平更早，因此仅看优化曲线会低估长上下文任务的适应时间。这组实验检验的是均值初始化、四合一池化、窗口级 KL 与继续训练的联合效果。以切换前水平为参照，可以判断切换后的质量是否恢复。要估计单独使用窗口级 KL 的贡献，或与继续训练同等 token 数的未压缩模型比较，还需要对应的对照曲线。[原文 §3.4.3，PDF 第 20–21 页](https://arxiv.org/pdf/2612.07395v1#page=20)

## §5 附录

### A 确定 KV 缓存预算

MSA2 从线上服务的前缀缓存命中率确定主分支的 KV 预算。作者考虑预填充与解码分离的服务集群，前缀 KV 缓存由各卡共享，存放在主机内存和 SSD 上。设集群有 $N$ 张卡，每卡贡献 $M_{\mathrm{card}}$ 字节的缓存空间，每个 token 在所有层合计占用 $s_{\mathrm{tok}}$ 字节。给定总容量 $N M_{\mathrm{card}}$，可缓存的 token 数为

$$
K=\frac{N M_{\mathrm{card}}}{s_{\mathrm{tok}}}.
$$

每个 token 的 KV 大小减半，缓存能容纳的 token 数就翻倍。固定服务负载后，按 token 计的前缀缓存命中率 $h(K)$ 随 $K$ 呈 S 形变化。容量小时，多轮对话或智能体请求还没来得及复用，缓存前缀就已经被淘汰。容量增加到足以留住活跃前缀时，大量未命中转为命中。继续增加容量，命中率趋近于冷未命中所决定的上限 $h_\infty<1$。首次出现的 token 和始终不会被复用的前缀无法靠扩容变成命中。[原文附录 A，PDF 第 36 页](https://arxiv.org/pdf/2612.07395v1#page=36)

![图 19 前缀缓存命中率随可缓存 token 数先缓慢上升、再快速上升，越过 MSA2 选取的拐点后逐渐接近冷未命中上限](/msa2/fig19.png)

<span class="note-caption">图 19 · 前缀缓存命中率 $h$ 与缓存 token 数 $K$ 的关系示意图。在容量受限的一侧，增大 $K$ 会使 $h$ 急剧上升。在收益递减的一侧，$h$ 饱和于冷未命中决定的上限 $h_\infty$，进一步压缩 KV 只能增加少量命中，同时可能损害模型质量。</span>

曲线快速上升时，压缩 KV 能抬高命中率，让预填充少算大量 token。越过拐点 $K^*$ 后，命中率已接近上限，再压缩的命中收益很小，却会削减注意力表征的容量。要用现有空间缓存至少 $K^*$ 个 token，全模型每个 token 最多可占用的字节数为

$$
s_{\max}=\frac{N M_{\mathrm{card}}}{K^*}.
$$

用 $s_{\max}$ 除以模型层数，就得到每层、每 token 的 KV 预算，主分支与索引分支合计计入。论文把 MSA2 的工作点设在这个拐点。$K^*$ 取决于服务负载下的前缀复用情况，图 19 描绘的是曲线形状。

命中的 KV 仍要从缓存池传到预填充卡，所以还要校验单卡读取带宽。设集群每秒接收 $\lambda_{\text{in}}$ 个输入 token，单卡预填充吞吐为 $\mu_p$。每秒仅需重算 $(1-h)\lambda_{\text{in}}$ 个未命中 token，对应的预填充卡数为

$$
N_p=\frac{(1-h)\lambda_{\text{in}}}{\mu_p}.
$$

把命中的 token 转成每秒要搬运的 KV 字节数，再分摊至 $N_p$ 张预填充卡，得到单卡读取量 $b_p$。它必须满足单卡有效网络或 SSD 读取带宽 $B_{\mathrm{io}}$ 的约束。

$$
b_p=\frac{h\lambda_{\text{in}}s_{\mathrm{tok}}}{N_p}
=\frac{h}{1-h}\,\mu_p s_{\mathrm{tok}}
\le B_{\mathrm{io}}.\tag{28}
$$

式（28）中的单卡需求与集群规模无关，但 $h$ 越接近 1，$h/(1-h)$ 上升越快，因而要在 $h(K^*)$ 处直接检查。固定命中率时，$b_p$ 随 $s_{\mathrm{tok}}$ 线性变化。压缩每 token KV 以达到 $K^*$，也能抵消一部分命中率升高带来的读取压力。论文报告 MSA2 在采用这一预算后，$b_p$ 仍低于单卡带宽上限，并留有余量。[原文附录 A，PDF 第 37 页](https://arxiv.org/pdf/2612.07395v1#page=37)

### B 共享 KV 分析

#### B.1 共享 KV 的查询–输出对齐

在采用正文 §3.1.2 的头维度解释前，作者检验过注意力输出向查询方向偏移的归纳偏置能否解释 $d_h=128$ 时共享 KV 的损失差距。[原文附录 B.1，PDF 第 37–38 页](https://arxiv.org/pdf/2612.07395v1#page=37)

**对齐从何而来。** 对一个查询 $\boldsymbol{q}$，$n$ 个向量 $\boldsymbol{c}_1,\ldots,\boldsymbol{c}_n$ 同时用作键和值。头维度 $d_h$ 用于缩放点积，$s_j$ 是第 $j$ 个分数，$p_j$ 是在所有键上取 softmax 后的第 $j$ 项，$\boldsymbol{o}$ 是共享向量的加权和。

$$
s_j=\frac{\langle\boldsymbol{q},\boldsymbol{c}_j\rangle}{\sqrt{d_h}},
\qquad p_j=\operatorname{softmax}_j(s_j),
\qquad \boldsymbol{o}=\sum_j p_j\boldsymbol{c}_j.
$$

同一组向量既决定权重又参与求和，因此 $\boldsymbol{o}$ 可以写成 log-sum-exp 势函数 $\phi$ 对查询的梯度乘上 $\sqrt{d_h}$。输出对查询的雅可比则由共享向量在权重 $p$ 下的协方差给出。

$$
\begin{aligned}
\boldsymbol{o}&=\sqrt{d_h}\,\nabla_{\boldsymbol{q}}\phi(\boldsymbol{q}),
& \phi(\boldsymbol{q})&=\log\sum_j e^{s_j},\\
\frac{\partial\boldsymbol{o}}{\partial\boldsymbol{q}}
&=\frac{1}{\sqrt{d_h}}\operatorname{Cov}_{p}(\boldsymbol{c}).
\end{aligned}\tag{29}
$$

协方差矩阵是对称半正定的。式（29）给出的映射是凸函数的梯度乘上正的常数，所以具有单调性。任取两个查询，输出差与查询差的内积非负。

$$
\langle\boldsymbol{o}(\boldsymbol{q}_1)-\boldsymbol{o}(\boldsymbol{q}_2),\,
\boldsymbol{q}_1-\boldsymbol{q}_2\rangle\ge 0.
$$

键值分离时，雅可比的对应表达式为下式。$\boldsymbol{v}_j$、$\boldsymbol{k}_j$ 分别是第 $j$ 个值和键，$\bar{\boldsymbol{v}}$、$\bar{\boldsymbol{k}}$ 是各自在权重 $p$ 下的均值。这里是键和值之间的交叉协方差，一般没有对称性或半定性。

$$
\frac{\sum_j p_j\boldsymbol{v}_j\boldsymbol{k}_j^{\top}
-\bar{\boldsymbol{v}}\bar{\boldsymbol{k}}^{\top}}{\sqrt{d_h}}.
$$

输出沿查询方向的缩放投影等于分数的 softmax 加权平均。$A(\beta)$ 把权重改为按 $e^{\beta s_j}$ 归一化的分布 $p(\beta)$。$\beta=0$ 时各项等权，$\beta=1$ 时还原注意力权重。$A$ 的导数是该分布下分数的方差，因而非负。

$$
\begin{aligned}
\frac{\langle\boldsymbol{q},\boldsymbol{o}\rangle}{\sqrt{d_h}}
&=\sum_j p_j s_j=A(1),\\
A(\beta)&=\frac{\sum_j s_j e^{\beta s_j}}{\sum_j e^{\beta s_j}},
& A'(\beta)&=\operatorname{Var}_{p(\beta)}(s)\ge 0.
\end{aligned}\tag{30}
$$

因此，相比共享向量的等权平均，注意力输出在查询方向上的投影至少一样大。

$$
\frac{\langle\boldsymbol{q},\boldsymbol{o}\rangle}{\sqrt{d_h}}
\ge\frac{1}{n}\sum_j s_j.
$$

**初始化时的对齐强度。** 初始化时，RMSNorm 将 $\boldsymbol{q}$ 和 $\boldsymbol{c}_j$ 置于半径为 $\sqrt{d_h}$ 的球面上，方向彼此独立且随机，故分数 $s_j$ 近似服从标准正态分布。$n$ 较大时，缩放投影趋近于 1，查询与输出的余弦相似度由下式近似。

$$
\frac{\langle\boldsymbol{q},\boldsymbol{o}\rangle}{\sqrt{d_h}}
\to\frac{\mathbb{E}[s e^s]}{\mathbb{E}[e^s]}=1,
\qquad
\cos(\boldsymbol{q},\boldsymbol{o})\approx
\left(1+\frac{e\,d_h}{n}\right)^{-1/2}.\tag{31}
$$

第一项是对标准正态分数 $s$ 作指数加权后的均值。第二项把各 $\boldsymbol{c}_j$ 分解为沿查询方向的分量与正交分量，正交分量加权和的平方范数近似为

$$
(d_h-1)\sum_j p_j^2\approx\frac{d_h e}{n}.
$$

在 $d_h=128$、$n=8192$ 时，式（31）预测余弦相似度为 0.979。模拟得到共享 KV 为 $0.979\pm0.002$，键值分离为 $-0.003\pm0.089$。两者的缩放投影 $\langle\boldsymbol{q},\boldsymbol{o}\rangle/\sqrt{d_h}$ 分别为 0.992 和 $-0.001$。共享 KV 的输出在初始化时几乎沿着查询方向。

**消融。** 作者在 $d_h=128$ 的小规模模型上测试硬投影、可学习投影和 $\beta$ 平移。LM 损失差以未经修正的共享 KV 为零点，并与同等缓存大小的 Separate KV 比较。

- **硬投影**将输出在查询方向上的分量完全减掉。分母 $\|\boldsymbol{q}\|_2^2$ 将内积换算为沿 $\boldsymbol{q}$ 的投影系数。

  $$
  \boldsymbol{o}\leftarrow\boldsymbol{o}-\alpha
  \frac{\langle\boldsymbol{o},\boldsymbol{q}\rangle}{\|\boldsymbol{q}\|_2^2}\,\boldsymbol{q},
  \qquad \alpha=1.
  $$

- **可学习投影**沿用同一投影式，将 $\alpha$ 改为可学习参数，由训练决定减去多少投影分量。
- **$\beta$ 平移**直接减去查询的一个可学习倍数，修正力度较弱。

  $$
  \boldsymbol{o}\leftarrow\boldsymbol{o}-\beta\boldsymbol{q}.
  $$

![图 20 以累计训练 token 为横轴，硬投影、可学习投影和 β 平移相对未经修正的共享 KV 在早期降低损失，随后收益收窄，同缓存的 Separate KV 损失仍较低](/msa2/fig20.png)

<span class="note-caption">图 20 · $d_h=128$ 的小规模消融模型上，LM 损失差随累计训练 token 数的变化。以未经修正的共享 KV 为基准，按 100 步窗口取平均。图中比较三种查询–输出对齐修正，并以缓存大小相同的 Separate KV 为参照。负值表示损失低于基准。</span>

对齐最强的最初几百步，三种修正都降低了损失。到 2K 步，硬投影与未经修正的共享 KV 基本持平（$+1\times10^{-4}$），可学习投影略差（$+2.3\times10^{-3}$），未经修正的共享 KV 与同缓存的 Separate KV 仍相差 $2.9\times10^{-2}$。$\beta$ 平移的收益持续较久，但到 2K 步只剩 $8.0\times10^{-3}$，到 5K 步只剩 $2.6\times10^{-3}$，此时未经修正的共享 KV 与 Separate KV 仍相差 $1.25\times10^{-2}$。在共享损失差已消失的 $d_h=256$ 下，$\beta$ 平移在一次 200 步的实验中没有带来可见变化。

<mark class="hl-key">查询–输出对齐影响早期训练，但移除对齐后，$d_h=128$ 的损失差距仍大部分存在。</mark> 正文 §3.1.2 中，仅将头维度加倍即可消除该差距。MSA2 未采用这三种修正。[原文附录 B.1，PDF 第 38 页](https://arxiv.org/pdf/2612.07395v1#page=38)

#### B.2 VO-RoPE 精度分析

VO-RoPE 将旋转后的键复用为值，对注意力输出再做一次查询位置的逆旋转。两次旋转之间的低精度存储会引入舍入误差。作者用数值模拟和 GPU 训练核检验这一误差在旋转对的两个分量之间如何传播。[原文附录 B.2，PDF 第 38–41 页](https://arxiv.org/pdf/2612.07395v1#page=38)

**舍入模型。** 含隐含首位在内，设浮点格式的有效数有 $t$ 位。就近舍入把 $x$ 变成 $\hat{x}$，$\eta$ 是相对舍入误差，$u$ 是单位舍入误差。两种格式的 $u$ 不同。

$$
\hat{x}=x(1+\eta),\qquad |\eta|\le u=2^{-t},\qquad
u=2^{-8}\quad(\text{BF16}),\qquad u=2^{-4}\quad(\text{FP8 E4M3}).
$$

若有效数 $m\in[1,2)$ 服从对数均匀分布，给定 $m$ 时将 $\eta$ 视为在 $[-u/m,u/m]$ 上均匀分布。于是舍入误差的均方是 $u^2$ 乘以一个由 $m$ 的分布决定的系数 $\kappa^2$。

$$
\mathbb{E}[\eta^2]=\kappa^2u^2,\qquad
\kappa^2=\frac{1}{3}\mathbb{E}\!\left[m^{-2}\right]=\frac{1}{8\ln 2},
\qquad \kappa\approx0.425.\tag{32}
$$

作者在随机 FP32 数值上测得 $\kappa=0.4249$，并在后续分析中将不同元素的舍入误差视为彼此独立。

**单个旋转对。** RoPE 分别处理每个二维旋转对。固定频率 $\omega$ 后，位置 $j$ 的共享向量在这一对上是 $\boldsymbol{c}_j=(a_j,b_j)$，其旋转角为 $\theta_j$，旋转矩阵为 $\boldsymbol{R}(\theta_j)$。写入 KV 缓存的是旋转后的 $\boldsymbol{x}_j$。

$$
\theta_j=\omega j,\qquad \boldsymbol{x}_j=\boldsymbol{R}(\theta_j)\boldsymbol{c}_j.
$$

查询位置 $i$ 的注意力先用权重 $P_{ij}$ 对缓存值求和，内核写出的结果是 $\boldsymbol{z}_i$。再用查询位置的旋转矩阵的转置施加逆旋转，得到 $\boldsymbol{o}_i$。

$$
\boldsymbol{o}_i=\boldsymbol{R}(\theta_i)^{\top}\boldsymbol{z}_i,
\qquad \boldsymbol{z}_i=\sum_j P_{ij}\,\boldsymbol{x}_j.\tag{33}
$$

精确算术下，每个值经历的两次旋转合为相对角 $\Delta_{ij}$ 的一次旋转。

$$
\boldsymbol{o}_i=\sum_j P_{ij}\,\boldsymbol{R}(\Delta_{ij})\boldsymbol{c}_j,
\qquad \Delta_{ij}=\theta_j-\theta_i.
$$

用二维旋转的第一坐标写出这个参考输出，$a_j$ 乘相对角的余弦，$b_j$ 乘相对角正弦的负值，然后按注意力权重相加。

$$
o_{i,1}=\sum_j P_{ij}\big(a_j\cos\Delta_{ij}-b_j\sin\Delta_{ij}\big).\tag{34}
$$

**旋转往返。** 从单 token 情形 $P_{ii}=1$ 看误差。精确输出应等于 $\boldsymbol{c}_i$。存储 $\boldsymbol{x}_i$ 时，两项分别受到 $\eta_1$ 和 $\eta_2$ 的相对舍入误差，逆旋转把两项误差都投到输出的第一坐标。

$$
\boldsymbol{\delta}=(\eta_1 x_{i,1},\eta_2 x_{i,2}),\qquad
\cos\theta_i\,\delta_1+\sin\theta_i\,\delta_2.
$$

当 $|b|\gg|a|$ 时，旋转后的两个坐标都主要由原本较大的 $b$ 决定。

$$
x_{i,1}\approx-b\sin\theta_i,\qquad x_{i,2}\approx b\cos\theta_i.
$$

于是小坐标 $a$ 在往返后的误差 $\Delta a$ 的均方根为

$$
\operatorname{rms}(\Delta a)=\kappa u\,|b|\,\frac{|\sin 2\theta_i|}{\sqrt{2}}.\tag{35}
$$

正交旋转保持误差向量的范数，但让小坐标分到了大坐标量级的舍入误差。以 $|a|$ 为基准，设 $\rho$ 为原始两坐标的幅值比。

$$
\rho=\frac{|b|}{|a|},\qquad \kappa u\rho\,\frac{|\sin 2\theta_i|}{\sqrt{2}}.
$$

逗号后是相对均方根误差。BF16 下，当 $|\sin 2\theta_i|$ 达到 1 时，相对误差约为 $0.12\rho\%$。图 21(a) 将误差按 $|b|$ 归一化，在整个角度范围比较实测和式（35）的预测。论文给出的例子中，$a=0.00197$、$b=1544$、$\theta=2.524$，旋转后的坐标为

$$
a\cos\theta-b\sin\theta=-894.011.
$$

BF16 在幅值区间 $[512,1024)$ 内的间距是 4，该坐标存为 $-896$，往返后第一坐标变成 3.27，原值为 0.00197。

![图 21 左图测量单对 BF16 旋转往返的小坐标误差，中图对比完整注意力的预测与实测，右图显示最后一个 token 的值路径梯度误差随坐标幅值比增大而上升，值不旋转的基线保持平缓](/msa2/fig21.png)

<span class="note-caption">图 21 · VO-RoPE 的数值精度。(a) 单个旋转对在 BF16 下往返旋转时小坐标的误差（$\times10^{-3}$），比较实测值与解析预测。(b) 完整注意力中各旋转对的相对误差，比较实测与预测（点线表示值不旋转）。(c) GPU 核在 BF16 和 MXFP8 下，最后一个 token 的梯度 $d\boldsymbol{c}_j$ 的相对误差随旋转对幅值比 $\rho$ 的变化。</span>

**完整注意力。** 式（33）的两次旋转之间，有三处舍入。KV 缓存中的 $\boldsymbol{x}_j$，送入 $PV$ 乘法的注意力概率 $P_{ij}$，以及注意力核写出的 $\boldsymbol{z}_i$。设 $e_{i,1}$ 为逆旋转后第一坐标的误差。将三处误差分别传播到该坐标，再用共同的舍入尺度 $\kappa^2u^2$ 归一化误差方差。

$$
\begin{aligned}
\frac{\operatorname{Var}(e_{i,1})}{\kappa^2u^2}
={}&\underbrace{\sum_j P_{ij}^2\left(\cos^2\theta_i\,x_{j,1}^2+\sin^2\theta_i\,x_{j,2}^2\right)}_{\text{KV cache}}\\
&+\underbrace{\cos^2\theta_i\,z_{i,1}^2+\sin^2\theta_i\,z_{i,2}^2}_{\text{attention output}}\\
&+\underbrace{\sum_j P_{ij}^2\left(\cos\theta_i\,x_{j,1}+\sin\theta_i\,x_{j,2}\right)^2}_{\text{probabilities}}.
\end{aligned}\tag{36}
$$

第一项是各缓存坐标的舍入方差经加权求和和逆旋转传到输出的部分，第二项从已求和的注意力输出传播。两项都涉及混入了 $b$ 的旋转坐标。第三项来自注意力概率的舍入，可写成

$$
\sum_j P_{ij}^2\,o_{ij,1}^2.
$$

这里 $o_{ij,1}$ 是 token $j$ 对精确输出的第一坐标贡献中、乘权重前的坐标项，因此第三项与值不旋转时的注意力舍入误差同量级。

为给出闭式近似，作者令各 token 独立，小坐标和大坐标分别服从下列分布，$\sigma$ 是小坐标的标准差。另假定注意力足够局部，使大部分 $P_{i\cdot}^2$ 所在的窗口内有 $\theta_j\approx\theta_i$。

$$
a_j\sim\mathcal{N}(0,\sigma^2),\qquad b_j\sim\mathcal{N}(0,\rho^2\sigma^2).
$$

在此近似下，式（36）中的 KV 缓存项和注意力输出项各自约为

$$
\frac{\rho^2\sigma^2\sin^2(2\theta_i)}{2}\sum_j P_{ij}^2.
$$

式（34）的精确输出则具有如下方差，其中 $b_j$ 对参考输出的影响由相对角的正弦控制。

$$
\sigma^2\sum_j P_{ij}^2\big(\cos^2\Delta_{ij}+\rho^2\sin^2\Delta_{ij}\big).
$$

用 $P_{ij}^2$ 为权重求 $\sin^2\Delta_{ij}$ 的平均，度量注意力覆盖的相对转角分散程度。

$$
\bar{s}_i^{\,2}=\frac{\sum_j P_{ij}^2\sin^2\Delta_{ij}}{\sum_j P_{ij}^2}.
$$

以精确输出的均方根归一化误差的均方根，得到小坐标的相对误差。分子由幅值不均衡 $\rho$ 与查询位置的绝对转角控制，分母反映相对转角混入参考输出的 $b$ 分量。

$$
\varepsilon_i=\frac{\operatorname{rms}(e_{i,1})}{\operatorname{rms}(o_{i,1})}
\approx\kappa u\,\frac{\rho\,|\sin 2\theta_i|}{\sqrt{1+\rho^2\bar{s}_i^{\,2}}}.\tag{37}
$$

- **相对角充分分散**（$\rho\bar{s}_i\gg1$）时，较大的 $b$ 已经显著进入参考输出的小坐标，误差近似式中的 $\rho$ 被抵消，相对误差保持接近 BF16 舍入的量级。作者此前用随机查询、随机键和短上下文做模拟，在许多 token 上求平均看似消除了误差问题，属于这一情形。

  $$
  \varepsilon_i\approx\kappa u\,\frac{|\sin 2\theta_i|}{\bar{s}_i}.
  $$

- **相对角不够分散**（$\rho\bar{s}_i\lesssim1$）时，相对误差趋近于下式。KV 缓存和注意力输出两次写入的方差贡献相当，误差比式（35）中只舍入一次的往返大 $\sqrt{2}$ 倍。

  $$
  \kappa u\rho\,|\sin 2\theta_i|.
  $$

后一情形涉及三点。其一，查询位置的 token 满足 $\Delta_{ii}=0$。自身项可主导输出，序列首 token 就只注意自身，且 $\theta=0$，是原文所举的精确情形。其二，对低频旋转对，在被关注的 token 距离 $\ell$ 上，转角变化很小。

$$
\omega\ell\ll1,\qquad \bar{s}_i\approx\omega\ell.
$$

其三，靠后位置的绝对转角 $\theta_i=\omega i$ 可以很大，即使频率较低，$|\sin 2\theta_i|$ 也可能不小。长上下文训练同时具备这三个条件。以 RoPE 基数 500,000 为例，在查询附近的局部窗口中，多数旋转对转过不到一弧度，而到 32K 之后，这些旋转对可以已经转过多圈。[原文附录 B.2，PDF 第 40 页](https://arxiv.org/pdf/2612.07395v1#page=40)

**数值验证。** 作者模拟式（33），使用 4096 个查询和键、一个维度为 128 的头（其中 64 维参与旋转）、RoPE 基数 500,000，幅值比 $\rho\in\{10,100,1000\}$，分别取 32K 序列的开头和末尾。五种注意力模式为仅注意自身、指数衰减的局部注意力（$\tau=4$ 和 $\tau=64$）、均匀因果注意力、随机查询与键产生的注意力。按模式、幅值比、位置范围和旋转对计，共 960 种组合。

比较实测相对误差和式（36）给出的预测值。预测量以第一坐标舍入误差的标准差作为分子，以该坐标的参考输出均方根作为分母。

$$
\frac{\sqrt{\operatorname{Var}(e_{i,1})}}{\operatorname{rms}(o_{i,1})}.
$$

实测与预测之比在全部组合中的中位数为 1.03，第 5–95 百分位为 0.77–1.31。在实测误差超过 1% 的 390 种组合中，中位数为 1.00，原文报告的区间为 0.79–1.12。对这 390 种组合改用式（37）的闭式近似时，有一半的实测值落在预测值的 0.95–1.14 倍之间。图 21(b) 对照了实测、预测和值不旋转的基线。

KV 缓存与注意力输出的舍入各贡献约一半方差，单独去掉其中一项只能将误差降低约

$$
1-\frac{1}{\sqrt{2}}\approx30\%.
$$

直接消融也显示了这个量级。在 $\rho=1000$、$\tau=4$ 的靠后位置，全部以 BF16 存储时，误差最大的旋转对达到 182%。仅把 KV 缓存改为 FP32，降到 129%。仅把注意力输出改为 FP32，降到 123%。两处都用 FP32 时才降到 0.29%。把逆旋转融合进注意力核的尾部可以省去 $\boldsymbol{z}_i$ 的写入，但单靠这一步无法消除 KV 缓存舍入引起的误差。

**GPU 训练核。** 作者用融合 RoPE 内核和 FlashAttention 验证 BF16 与 MXFP8（E4M3 元素），取 24K 到 32K 位置上的 8192 个 token。16 个查询头共享一个 KV 头，头维度为 128，其中 64 维参与旋转。对各个 $\rho$ 调整查询缩放，使注意力 logits 的方差恒为 1。[原文附录 B.2，PDF 第 41 页](https://arxiv.org/pdf/2612.07395v1#page=41)

BF16 前向比较 VO-RoPE 与值不旋转时误差最大的旋转对。全因果注意力下，$\rho=1000$ 时，两者的输出相对误差接近，分别为 6.2% 和 5.8%。限制为 16 token 的局部窗口后，VO-RoPE 误差随 $\rho$ 线性增长。$\rho=100$、$1000$ 时分别达到 14% 和 113%，而值不旋转时分别是 1.2% 和 3.9%。

反向的值路径呈镜像结构。位置 $j$ 先从所有能关注它的查询位置 $i\ge j$ 收集注意力核输出的梯度 $d\boldsymbol{z}_i$，按 $P_{ij}$ 加权汇总，再按 $j$ 的角度逆旋转，得到共享向量的值路径梯度。

$$
d\boldsymbol{c}_j=\boldsymbol{R}(\theta_j)^{\top}\sum_{i\ge j}P_{ij}\,d\boldsymbol{z}_i.
$$

对序列最后一个 token（$j=N$），因果掩码将求和限制为 $i=N$，因而 $\Delta_{NN}=0$。所有频率的相对转角都失去分散性，直接进入往返误差最严重的情形。图 21(c) 显示，值不旋转时，该 token 的 $d\boldsymbol{c}_j$ 相对误差随 $\rho$ 基本持平，BF16 低于 1%，MXFP8 低于 10%。VO-RoPE 的误差随 $\rho$ 线性增长，到 $\rho=10^4$ 时分别超过 $10^3\%$ 和 $10^4\%$。

#### B.3 跨层 KV 共享

层内共享让同一层的键和值共用表征。跨层共享（Layer Share）把相邻层分组，组内后续层复用第一层算出的 KV 缓存。作者还比较了 Layer Share 加单 token 滑动窗口（1-SWA）的方案。每层只额外保留自身当前 token 的键和值，用极短的窗口增加层间差异，省去标准 SWA 的 KV 缓存与窗口注意力开销。[原文附录 B.3，PDF 第 42 页](https://arxiv.org/pdf/2612.07395v1#page=42)

比较使用小规模消融模型，统一头维度为 256、查询头数为 32，匹配计算量、激活参数量和 KV 缓存大小。Separate KV 是单 KV 头、键值分离的 MQA，Shared KV 在层内共享键值，使用两个 KV 头。Layer Share 每两层一组，每组使用两个键值分离的 KV 头。作者比较训练 LM 损失、32K 困惑度，以及通用和长上下文检索任务的分数。[原文表 8，PDF 第 41 页](https://arxiv.org/pdf/2612.07395v1#page=41)

<span class="note-caption">表 8 · 小规模模型上的层内与跨层 KV 共享对比（$d_h=256$，$H_q=32$，每 token 每层 512 个 KV 元素，计算量和激活参数量匹配）。将表 1 的 Separate KV（$H_{kv}=1$）和 Shared KV（$H_{kv}=2$）与两层一组的 Layer Share（每组两个键值分离的 KV 头）比较，后者分别测试加与不加 1-SWA 两种设置。每行最优值以粗体标出。</span>

![表 8 在匹配缓存的四种方案中，层内 Shared KV 在所有通用与检索任务得分最高。跨层共享加 1-SWA 后，QA1 和 QA2 得分仍低于两种层内基线](/msa2/table8.png)

- **两层 Layer Share** 在 15K 步时比 Separate KV MQA 高 $1.9\times10^{-3}$ LM 损失，32K AgentCompany 的困惑度为 1.240（基线 1.239），SWE 均为 1.156。四项通用任务和四项 RULER-32K 检索任务均降分。例如 RULER-32K QA1、QA2 分别从 44.1、38.0 降到 36.6、31.8。
- **加 1-SWA** 后，15K 步的 LM 损失差缩至 $+3\times10^{-4}$，四项通用任务及 RULER-32K 的 MK、FWE 分数均回升。MK 从 73.2 回到 78.0，FWE 从 78.3 回到 85.1，接近 Separate KV 的 79.0 和 85.4。多跳检索 QA1、QA2 仍未恢复，分数分别为 35.8 和 31.0。

在这组匹配缓存的消融中，<mark class="hl-key">训练损失和 32K 困惑度接近，仍可能伴随通用任务和长上下文检索的明显退化。</mark> 加 1-SWA 后，跨层共享在所测的每项通用和检索任务上仍低于仅减少 KV 头数的 Separate KV MQA 和层内 Shared KV。

### C 无指数运算的索引器备选设计（学习式 LSE 估计器）

> [原文附录 C（PDF 第 42–44 页）](https://arxiv.org/pdf/2612.07395v1#page=42)

这个早期方案保留逐头 KL 蒸馏目标（式 10），用轻量估计器替代选块时逐头计算的 LogSumExp（LSE）。LSE 是索引 logits 经 softmax 归一化时的对数分母。估计器让选块路径保留头间校准，又能省掉扫描历史时为计算精确 LSE 而逐键做的指数运算。最终版采用共享 LSE 训练和原始 logit 的 Max-Max 打分。 [原文 §3.2](https://arxiv.org/pdf/2612.07395v1#page=9)

#### C.1 估计器形式与估计精度

同一个索引头的 LSE 在不同查询间相对集中，因此可以考虑用训练期间的指数移动平均（EMA）为每个头维护一个标量。但对第 $i$ 个查询，因果可见键数为 $n=i$，可见键越多，归一化时参与求和的项也越多。下式的 $s_{h,i,u}$ 表示第 $h$ 个索引头为查询 $i$ 和键 $u$ 算出的 logit。

$$
\mathrm{LSE}_{h,i}=\log\sum_{u\le i}\exp(s_{h,i,u}),\qquad n=i.
$$

初始化时，RMSNorm 和 $1/\sqrt{d_I}$ 缩放使索引 logits 近似服从标准正态分布，其中 $d_I$ 是索引头维度。原文用单项指数的期望近似可见键的指数和，再取对数得到初始化时的 LSE 近似。

$$
z_u=s_{h,i,u}\sim\mathcal{N}(0,1),\qquad
\mathbb{E}[e^{z_u}]=e^{1/2},\qquad
\sum_{u=1}^{n}e^{z_u}\approx n e^{1/2}.
$$

$$
\mathrm{LSE}_{h,i}=\log\sum_{u=1}^{n}e^{z_u}
\approx\log\!\big(n e^{1/2}\big)=\log n+0.5.
$$

初始化近似给出关于 $\log n$ 的截距与斜率，作者让它们在每个索引头上独立学习。下式左边估计该头的归一化项，右边给第 $b$ 个块打分。块 $\mathcal{B}_b$ 内先找每个头的最高分，再在 $H_I$ 个索引头之间取最大值。

$$
\widehat{\mathrm{LSE}}_h(n)=\alpha_h+\beta_h\log n,
\qquad
s^{\mathrm{est}}_{i,b}=\max_{h\le H_I}\ \max_{j\in\mathcal{B}_b}
\Big(s_{h,i,j}-\widehat{\mathrm{LSE}}_h(i)\Big).
\tag{38}
$$

$$
\alpha_h=0.5,\qquad \beta_h=1\qquad\text{（初始化）}.
$$

训练时用辅助 L2 回归让这两个标量拟合精确的全上下文 LSE，KL 蒸馏仍用入选 token 上的精确逐头归一化项。选块时，每个头对同一查询的所有键扣去相同的估计值，因此头内排序保持不变，扣分只调节不同头进入外层最大值比较时的相对分数。各头扣分相同或都为零时，块排序退化为原始 logit Max-Max（式 8）。只有一个头（$H_I=1$）时，所有块都减去 $\widehat{\mathrm{LSE}}_1(i)$，Top-$k$ 排名不变。

图 22 用采用该估计器训练的 68 层、128K 上下文检查点评估误差。在 logits 分布平稳时，估计接近无偏。汇总所有层、头和查询位置，$\widehat{\mathrm{LSE}}-\mathrm{LSE}$ 的均值为 $+0.17$ nats，均方根误差（RMSE）为 $0.64$ nats，各层的偏差在 $\pm0.56$ nats 内。

![图 22 按查询位置画出四组层的估计误差，并显示全体误差分布及逐层偏差和 RMSE](/msa2/fig22.png)

<p class="note-caption">图 22 · 在 128K-token 提示上，闭式 LSE 估计器对一个 68 层检查点的估计精度，单位为 nats。（a）四组层的估计误差随查询位置的变化，阴影带表示不同头和提示之间的波动范围。（b）所有层、头和位置上的误差分布。（c）逐层偏差和 RMSE。</p>

#### C.2 Estimated LSE 的实证评估

表 9 比较按精确逐头 LSE 归一化（式 7）选块的基线与采用式（38）的小规模训练消融，训练上下文均为 32K。总体表现接近，单项各有升降。Estimated LSE 的 RULER-32K 多值检索（MV）从 73.2 升至 92.4，GSM8K 从 40.4 降至 38.0。两项 32K 长上下文困惑度（PPL，越低越好）都只相差 0.001。

<p class="note-caption">表 9 · 在以 32K 上下文长度训练的小规模消融模型上，端到端比较精确逐头 LSE 归一化与学习式对数线性 LSE 估计器。每行的最佳值用粗体标出。</p>

![表 9 比较 Exact LSE 和 Estimated LSE 的四项通用基准、四项 RULER-32K 检索任务和两项 32K 困惑度](/msa2/table9.png)

表 10 在已经用 Estimated LSE 训练的大规模检查点上，只切换推理时的块打分。关闭索引键压缩时，改用 Raw Max-Max 后，RULER-32K 多键检索（MK）准确率从 71.8% 升至 74.6%。开启压缩时从 48.0% 升至 55.0%，改善更明显。结合 Raw Max-Max 无需估计器参数，以及论文报告的分布变化下更好的训练稳定性，MSA2 最终将它与共享 LSE 训练配合使用。

<span class="note-caption">表 10 · 在使用 Estimated LSE 训练的大规模检查点上，免训练比较推理时使用 Estimated LSE 和原始 logit Max-Max 打分（$\alpha_h=\beta_h=0$）的 RULER-32K 多键检索准确率（%）。每行的最佳值用粗体标出。</span>

![表 10 在压缩和不压缩索引键时，Raw Max-Max 的多键检索准确率均高于 Estimated LSE](/msa2/table10.png)

### D 跨层与跨查询的索引复用

> [原文附录 D（PDF 第 44–45 页）](https://arxiv.org/pdf/2612.07395v1#page=44)

相邻层、相邻查询时常选中同一批块。作者据此测试直接复用 Top-$k$ 结果能否省去索引器计算与缓存访问。MSA2 采用的前瞻仍由目标层自己的索引器计算块索引，只把输入换成更早一层的隐藏状态，以便提前启动选块和预取。 [原文 §3.3](https://arxiv.org/pdf/2612.07395v1#page=14)

#### 层索引缓存

图 23 比较任意两层在不同查询历史长度下的平均 Top-$k$ 重合率，图 24 则按跨越的层数汇总。$\mathrm{overlap}_{\mathrm{layer}}(n,m)$ 衡量第 $n$ 层与第 $n-m$ 层的 Top-$k$ 结果有多大比例重合。预填充和解码阶段都可见对角线附近较高的重合率。随层间距或历史长度增长，重合率下降，但相邻层在 32K 历史长度下仍有超过 60% 的重合。

![图 23 按查询历史长度分列的层对重合率热图，预填充和解码的高重合区域都集中于对角线附近](/msa2/fig23.png)

<span class="note-caption">图 23 · 不同查询历史长度下，第 $a$ 层与第 $b$ 层的两两平均 Top-$k$ 重合率。上排为预填充，下排为解码。颜色越深，重合率越高。</span>

![图 24 分别画出预填充和解码时，间隔一至四层的选块重合率随查询历史长度的变化](/msa2/fig24.png)

<span class="note-caption">图 24 · 层间距 $m\in\{1,2,3,4\}$ 时的平均跨层 Top-$k$ 重合率 $\mathrm{overlap}_{\mathrm{layer}}(n,m)$ 随查询历史长度的变化。（a）预填充。（b）解码。</span>

层索引缓存让当前层跳过自身索引计算，直接复用前面一层选出的块。免训练开启此策略后，多项 RULER 任务大幅退化，MK 准确率接近零。<mark class="hl-key">平均重合率超过六成，直接复用仍会漏掉检索依赖的层特定块。</mark>

#### 查询索引缓存

图 25 固定同一层，比较一个锚点查询 token 与其后相距 $\{1,2,4,8\}$ 个 token 的查询所选出的块。查询间隔越大、锚点的查询历史越长，重合率越低。历史达到 32K 时，相邻查询（$\mathrm{span}=1$）的重合率仍超过 60%。

![图 25 按层和按锚点查询历史长度汇总跨查询重合率，相邻查询曲线最高](/msa2/fig25.png)

<span class="note-caption">图 25 · 查询间隔为 $\{1,2,4,8\}$ 个 token 时，跨查询 token 的 Top-$k$ 选择重合率。（a）逐层平均 Top-$k$ 重合率。（b）平均 Top-$k$ 重合率随锚点查询历史长度的变化。</span>

查询索引缓存将相邻查询按每组 $G_q$ 个 token 划分，只让首个 token 运行索引器并载入入选 KV 块。其余 $G_q-1$ 个 token 跳过索引器，复用组首的 Top-$k$ 索引和 KV 块。免训练开启后，检索准确率和下游基准表现都骤降。带着查询缓存训练时，损失陡升且在后续训练中未恢复。两种直接复用策略均未进入 MSA2。

### E 平均池化与 Softmax Pool 的分析

> [原文附录 E（PDF 第 46–47 页）](https://arxiv.org/pdf/2612.07395v1#page=46)

#### Softmax 前后池化与窗口概率的对数比

原文比较同一个窗口通过两条路径得到的概率。一条保留所有原始键，逐 token 做 softmax，再将窗口内的概率加总，作为参考。另一条先将窗口内的索引键加权合成一个，查询再与每个窗口的压缩键打分并做 softmax。两者的差别解释了 AvgPool 为什么会在低熵层漏掉高注意力区域。 [原文 §3.4.1 与图 7](https://arxiv.org/pdf/2612.07395v1#page=18)

索引查询 $\mathbf{q}^I\in\mathbb{R}^{d_I}$ 对所有因果可见键 $\{\mathbf{k}^I_j\}$ 打分。可见键被划分为不重叠的窗口 $\{\mathcal{W}_g\}$，每窗 $C$ 个 token。$s_j$ 是原始 token 的点积 logit，$L$ 汇总所有可见 token 的 logits，$p_j$ 则是以 $L$ 归一化后的 token 概率。

$$
s_j=\frac{\langle\mathbf{q}^I,\mathbf{k}^I_j\rangle}{\sqrt{d_I}},
\qquad p_j=\exp(s_j-L),
\qquad L=\log\sum_u\exp(s_u).
$$

在 softmax 前池化时，$\mathbf{w}_g=(w_j)_{j\in\mathcal{W}_g}$ 是窗口内非负且总和为 1 的权重。压缩键 $\bar{\mathbf{k}}^I_g$ 是原始键的加权平均。点积的线性使它的 logit 等于窗口内原始 logits 的加权平均。

$$
\bar{\mathbf{k}}^I_g=\sum_{j\in\mathcal{W}_g}w_j\mathbf{k}^I_j,
\qquad \sum_{j\in\mathcal{W}_g}w_j=1,
\qquad \bar{s}_g=\frac{\langle\mathbf{q}^I,\bar{\mathbf{k}}^I_g\rangle}{\sqrt{d_I}}
=\sum_{j\in\mathcal{W}_g}w_j s_j.
$$

$P_g$ 是先 softmax 后池化的窗口概率，$\hat P_g$ 是先池化后 softmax 的窗口概率。后者对所有窗口的 $\bar s_g$ 做归一化，$\hat L$ 是窗口级的对数分母。

$$
P_g=\sum_{j\in\mathcal{W}_g}p_j,
\qquad
\hat P_g=\operatorname{softmax}_g\!\Big(\sum_{j\in\mathcal{W}_g}w_j s_j\Big)=\exp(\bar s_g-\hat L).
\tag{39}
$$

$$
\hat L=\log\sum_{g'}\exp(\bar s_{g'}).
$$

$\mathbf{p}_g=(p_{j\mid g})_{j\in\mathcal{W}_g}$ 描述概率在窗口内怎样分配。用 token 的全局概率除以所在窗的总概率，就得到窗口内的条件概率，等价于仅对窗内 logits 做 softmax。对 $j\in\mathcal{W}_g$，原始 logit 可写成窗口总概率、窗内条件概率和全局归一化项三部分。

$$
p_{j\mid g}=\frac{p_j}{P_g}=\operatorname{softmax}_{j\in\mathcal{W}_g}(s_j),
\qquad s_j=\log P_g+\log p_{j\mid g}+L.
$$

比较两个窗口概率时，以 $\log(P_g/\hat P_g)$ 的正负判断压缩后是低估还是高估。将 $\hat P_g$ 的定义代入对数比，可以看到压缩键 logit $\bar{s}_g$ 直接从对数比中扣除。

$$
\log(P_g/\hat P_g)=\log P_g-\bar s_g+\hat L.
$$

把窗内的 $s_j$ 代入加权和，因权重之和为 1，$\log P_g$ 抵消。剩余一项随窗口变化，另一项在所有窗口间共享。

$$
\begin{aligned}
\log\frac{P_g}{\hat P_g}
&=\log P_g-\Big(\log P_g+\sum_{j\in\mathcal{W}_g}w_j\log p_{j\mid g}+L\Big)+\hat L\\
&=H(\mathbf{w}_g,\mathbf{p}_g)+(\hat L-L).
\end{aligned}
\tag{40}
$$

$$
H(\mathbf{w}_g,\mathbf{p}_g)=-\sum_{j\in\mathcal{W}_g}w_j\log p_{j\mid g}.
$$

这里的 $H(\mathbf{w}_g,\mathbf{p}_g)$ 是窗口内的交叉熵，以池化权重去平均各 token 的负对数条件概率。$\hat L-L$ 是两条路径的归一化差，对当前查询的所有窗口相同。两边的窗口概率都归一化，即 $\sum_g P_g=\sum_g\hat P_g=1$。只要交叉熵随窗口变化，对数比就有正有负，有的窗口被低估，有的被高估。

#### 两种极端权重

**均匀权重。** AvgPool 令 $\mathbf{w}_g=\mathbf{u}=(1/C,\dots,1/C)$，窗里每个 token 占同样权重。此时交叉熵由均匀分布的熵和从均匀分布到实际窗内分布的 KL 散度组成。将它代入式（40），各窗口共享的项合并到 $c$ 中。

$$
H(\mathbf{u},\mathbf{p}_g)=\log C+D_{\mathrm{KL}}(\mathbf{u}\,\|\,\mathbf{p}_g).
$$

$$
\log\frac{P_g}{\hat P_g}=D_{\mathrm{KL}}(\mathbf{u}\,\|\,\mathbf{p}_g)-c,
\qquad c=L-\hat L-\log C.
$$

尖峰窗口的概率集中在少数 token 上，实际分布偏离均匀分布。$D_{\mathrm{KL}}(\mathbf{u}\,\|\,\mathbf{p}_g)>c$ 时，$\hat P_g<P_g$，窗口被低估。平坦窗口的 KL 较小，若 $D_{\mathrm{KL}}(\mathbf{u}\,\|\,\mathbf{p}_g)<c$，则 $\hat P_g>P_g$。图 7a 显示高注意力区域通常有尖峰，因此等权平均会相对抬高平坦的背景窗口，压低关键区域。图 7b、c 中低熵层的分数召回率下降，即基准块集中，由索引器保留下来的主分支注意力概率质量占比降低。

**精确窗内权重。** 另一端令 $\mathbf{w}_g=\mathbf{p}_g$，即按当前查询算出的窗内概率来加权。此时交叉熵等于窗内分布的熵，范围从 0 到均匀分布的熵 $\log C$。代入式（40），共享项写为 $c'$。

$$
H(\mathbf{p}_g,\mathbf{p}_g)=H(\mathbf{p}_g)\in[0,\log C].
$$

$$
\log\frac{P_g}{\hat P_g}=H(\mathbf{p}_g)-c',
\qquad c'=L-\hat L.
$$

这一端的偏差方向相反。低熵的尖峰窗口若满足 $H(\mathbf{p}_g)<c'$，则 $\hat P_g>P_g$，窗口被高估。高熵的平坦窗口若满足 $H(\mathbf{p}_g)>c'$，则 $\hat P_g<P_g$。

#### Softmax Pool 与校准均值初始化

两端的偏差方向相反，Softmax Pool 在两者之间学习非均匀权重。键在写入缓存时就要完成压缩，后续查询 $\mathbf{q}^I$ 尚未到达。式（17）的做法是让每层共享一个可学习的探针 $\hat{\mathbf{q}}\in\mathbb{R}^{d_I}$，让探针与窗内的键做点积，再用 softmax 得到窗口内权重。

$$
w_j=\operatorname{softmax}_{j\in\mathcal{W}_g}\!\left(
\frac{\langle\hat{\mathbf{q}},\mathbf{k}^I_j\rangle}{\sqrt{d_I}}\right).
$$

探针范数 $\|\hat{\mathbf{q}}\|_2=0$ 时回到均匀权重 $\mathbf{u}$。将探针对准查询的方向，$\mathbf{w}_g$ 就会朝实际的窗内分布 $\mathbf{p}_g$ 靠近，范数控制池化 softmax 的温度。作者希望初始化时有 $\mathbf{w}_g\approx\mathbf{p}_g$，先保住高注意力的尖峰区域。式（40）的交叉熵可分为池化权重自身的熵与池化权重到窗内分布的 KL 散度。

$$
H(\mathbf{w}_g,\mathbf{p}_g)=H(\mathbf{w}_g)+D_{\mathrm{KL}}(\mathbf{w}_g\,\|\,\mathbf{p}_g),
\qquad H(\mathbf{w}_g)\in[0,\log C].
$$

直接最小化对权重线性的交叉熵会退化为不可微的 one-hot $\arg\max$。原文用各查询位置和全部 $H_I$ 个索引头上的期望 KL 衡量同一组固定权重的失配。对某个查询，$L_g$ 是仅在窗口 $g$ 内计算的 log-sum-exp，从 logit 中减去它就得到该查询下的窗内对数概率。

$$
\log p_{j\mid g}=\frac{\langle\mathbf{q}^I,\mathbf{k}^I_j\rangle}{\sqrt{d_I}}-L_g,
\qquad L_g=\log\sum_{r\in\mathcal{W}_g}\exp\!\left(
\frac{\langle\mathbf{q}^I,\mathbf{k}^I_r\rangle}{\sqrt{d_I}}\right).
$$

令候选权重 $w_j^\star$ 由查询均值 $\mathbb{E}[\mathbf{q}^I]$ 给出。$L_g^\star$ 是这次窗内 softmax 的对数分母，原文用它把均值查询的点积写成对数权重与归一化项。

$$
w_j^\star=\operatorname{softmax}_{j\in\mathcal{W}_g}\!\left(
\frac{\langle\mathbb{E}[\mathbf{q}^I],\mathbf{k}^I_j\rangle}{\sqrt{d_I}}\right),
\qquad \frac{\langle\mathbb{E}[\mathbf{q}^I],\mathbf{k}^I_j\rangle}{\sqrt{d_I}}=\log w_j^\star+L_g^\star.
$$

利用点积的线性和 $\sum_{j\in\mathcal{W}_g}w_j=1$，原文把期望 KL 拆成一个由固定权重决定的散度，以及一个只与查询变化有关的残差。

$$
\begin{aligned}
\mathbb{E}_{\mathbf{q}^I}\!\big[D_{\mathrm{KL}}(\mathbf{w}_g\,\|\,\mathbf{p}_g)\big]
&=\sum_{j\in\mathcal{W}_g}w_j\log w_j
-\sum_{j\in\mathcal{W}_g}w_j\frac{\big\langle\mathbb{E}[\mathbf{q}^I],\,\mathbf{k}^I_j\big\rangle}{\sqrt{d_I}}
+\mathbb{E}_{\mathbf{q}^I}[L_g]\\
&=D_{\mathrm{KL}}(\mathbf{w}_g\,\|\,\mathbf{w}_g^\star)+\mathbb{E}_{\mathbf{q}^I}[L_g]-L_g^\star.
\end{aligned}
\tag{41}
$$

$L_g$ 是查询的线性函数经 log-sum-exp 得到的凸函数。Jensen 不等式保证下式中的残差非负。

$$
\mathbb{E}_{\mathbf{q}^I}[L_g]\ge L_g(\mathbb{E}[\mathbf{q}^I])=L_g^\star,
\qquad \mathbb{E}_{\mathbf{q}^I}[L_g]-L_g^\star\ge 0.
$$

这一残差与 $\mathbf{w}_g$ 无关。式（41）中唯一能由固定权重改变的是第一项，唯一的最小点是 $\mathbf{w}_g=\mathbf{w}_g^\star$，因此用查询均值初始化探针。

$$
\hat{\mathbf{q}}=\mathbb{E}[\mathbf{q}^I].
$$

附录 F 观察到内容 token 与标点的权重有明显区别。校准查询的均值保留了能区分关键 token 和背景的共用方向，单个真实查询的变化则留在无法靠固定权重消除的残差 $\mathbb{E}_{\mathbf{q}^I}[L_g]-L_g^\star$ 中。初始化之后，训练以主分支注意力图为目标，通过窗口级 KL 联合优化探针和索引分支的 Q/K 投影。 [原文 §3.4.2](https://arxiv.org/pdf/2612.07395v1#page=19)

### F 压缩索引器的行为

> [原文附录 F（PDF 第 47–50 页）](https://arxiv.org/pdf/2612.07395v1#page=47)

正文的长上下文基准中，检索目标横跨多个 token，$4\times$ 索引键压缩的表现与未压缩索引器相当。把目标换成单 token 键，压缩后准确率下降，并随目标键的位置呈四 token 周期波动。固定窗口每四个 token 池化一次，平移目标键会改变池化时和它合在一起的邻居，进而改变压缩键的分数和所在块能否入选。 [原文 §3.4.3](https://arxiv.org/pdf/2612.07395v1#page=20)

#### 相位诊断基准

作者构造 1,000 条总长度为 128K 的大海捞针（NIAH）基础提示。提示中间是连续拼接的 `key : value .` 记录，键、冒号、值和句点各占一个 token，记录区两侧用自然文本填充。目标键均匀分布在记录区，且在每条基础提示里都对齐四 token 压缩窗口的第 1 位。对每条提示，作者调节前后填充，把整段记录分别移动 $0,1,\dots,7$ 个 token，记录内容、问题与 128K 总长度保持固定。这给出相位 0–7 共 8,000 条提示，让目标键两次扫过窗口的四个位置。

![图 26 左侧是查找 Manual 对应值的提示模板，右侧逐 token 平移记录区并列出相位 0 至 7 对应的窗口划分](/msa2/fig26.png)

<span class="note-caption">图 26 · 128K 相位诊断 NIAH 基准的构造。将拼接的四 token 记录（`key : value .`）相对固定四 token 窗口平移 0–7 个 token，使目标键 `Manual` 两次遍历窗口的全部四个位置。（a）原始 NIAH 任务的提示模板。（b）将 KV 记录区平移到八种 token 偏移处（相位 0–7）。</span>

在同一个大规模检查点上关闭推理压缩，八个相位的检索准确率都较高，平均为 97.2%。全部 68 层开启 $4\times$ 压缩后，平均降至 68.2%。目标键位于窗口首位时（相位 0、4）准确率最高，靠近窗口末尾时（相位 2、3、6、7）显著降低。作者也用 Qwen3.8-Flash-Next 自己的 tokenizer 按相同的四 token 记录规则构造提示。该模型的索引器使用 $4\times$ AvgPool，测得类似的四 token 周期波动。

![图 27 MSA2 关闭压缩后各相位均维持较高准确率，开启压缩后与 Qwen3.8-Flash-Next 一样每四个相位重复一次波动](/msa2/fig27.png)

<span class="note-caption">图 27 · 128K 上下文中的相位诊断检索准确率。采用固定窗口压缩时，MSA2（$4\times$ Softmax Pool）和 Qwen3.8-Flash-Next（使用自身 tokenizer 的 $4\times$ AvgPool）都呈现四 token 周期波动。（a）同一个检查点开启和关闭压缩的对比。（b）在 Qwen3.8-Flash-Next 上的跨模型观察。</span>

#### 窗口边界怎样改变分数

图 28 固定单条提示在第 12 层、第 1 个头的压缩前键，只改窗口边界。池化作用于 RoPE 之后的索引键，因此压缩键的 logit 是窗内各个原始 token logit 的加权平均（附录 E 的 $\bar{s}_g$）。探针与运行时查询无关，给键、值等内容 token 较高权重，给 `:` 和 `.` 较低权重。四种窗口位置下，标点的 logits 都是负值。

目标键在窗口第 1 或第 2 位时，同窗另一个高权重 token 是该记录自己的值，logit 为正，池化分数为 0.603–0.660。移到第 3 或第 4 位时，同一个高权重位置换成了上一条记录的值，其 logit 为负，权重（38.4%–39.6%）还略高于目标键（37.2%–38.4%），池化分数降到 0.249–0.310。即使探针学会区分内容和标点，窗口边界仍决定哪些内容 token 会互相拉高或压低分数。

![图 28 同一目标键的原始 logit 保持不变，窗口移动后高权重邻居由本条记录的值换成上一条记录的值，压缩得分下降](/msa2/fig28.png)

<p class="note-caption">图 28 · 在单条提示上固定压缩前的键，分析 Softmax Pool 的窗口边界效应（第 12 层、第 1 个头）。左侧显示原始索引 logits 和相位 0 的池化权重，目标键用红色标出。右侧平移四 token 窗口，使目标键依次落在第 1–4 位，改变同窗的相邻 token 和池化 logit。</p>

#### 推理时保留少数层不压缩

作者从 800 条、128K 上下文的单 token 键 NIAH 基准抽取 200 条作为校准子集，逐层做两种干预。记 $A_{\mathrm{comp}}$ 和 $A_{\mathrm{raw}}$ 分别为校准子集在全层压缩和全层不压缩时的准确率。对第 $n$ 层，恢复增益 $\Delta_n^+$ 衡量从全压缩出发只解除该层压缩能找回多少准确率。压缩损失 $\Delta_n^-$ 衡量从全不压缩出发只压该层会损失多少准确率。两项之和 $S_n$ 决定各层的排名。

$$
\begin{aligned}
\Delta_n^+ &= A(\text{only } n \text{ uncompressed})-A_{\mathrm{comp}},\\
\Delta_n^- &= A_{\mathrm{raw}}-A(\text{only } n \text{ compressed}),\\
S_n &= \Delta_n^+ + \Delta_n^-.
\end{aligned}
$$

<span class="note-caption">表 11 · 让选定索引层保持未压缩时的单 token 键 NIAH 准确率（800 条提示，128K 上下文）。推理时按 $S_n=\Delta_n^++\Delta_n^-$ 排名前五的层保持未压缩。</span>

![表 11 全压缩为 596/800，仅第 32、21、15、28、26 层不压缩为 747/800，全部不压缩为 756/800](/msa2/table11.png)

在这套 800 条提示中，只保留 L32、L21、L15、L28 和 L26 不压缩，准确率从 74.50% 回升到 93.38%，接近全不压缩的 94.50%。这五层的键缓存占用与索引计算量略增，无须重新训练。论文在合成单 token 键 NIAH 测试之外未观察到压缩导致的退化，因此默认仍在所有层使用 $4\times$ 压缩。

### G 压缩备选设计（块内 K-means 聚类）

> [原文附录 G（PDF 第 50–52 页）](https://arxiv.org/pdf/2612.07395v1#page=50)

固定窗口只能把相邻键合在一起。块内 K-means 在每个块内部按索引键的相似性分组，以簇中心替代成员键。每个簇可容纳不同数量的 token，使那些容易被窗口平均压低的离群键有机会单独保留。这个备选方案可直接应用于预训练检查点，论文用它检验非均匀压缩对选块的作用。

#### 块分数与最坏情况误差界

原始 Index Branch 给第 $b$ 个块的分数是块内所有 token、所有索引头中最高的 logit。对某个头的查询 $\mathbf{q}^I_h$，看作沿其方向寻找块内投影最高的键，即取块内键集合在该方向的支持函数，再对头取最大值。这里将查询位置下标省略，沿用附录 G 对正文式（8）的写法。

$$
s_b=\max_{h\le H_I}\ \max_{j\in\mathcal{B}_b} s_{h,j}.
$$

给定块 $\mathcal{B}_b$ 内 $B=16$ 个做过 RoPE 的索引键，把它们分成 $R=4$ 个不相交的簇 $\mathcal{C}_1,\ldots,\mathcal{C}_R$，即 $4\times$ 压缩。每个簇只存一个键，即成员键的均值。

$$
\bar{\mathbf{k}}^I_r=\frac{1}{|\mathcal{C}_r|}\sum_{j\in\mathcal{C}_r}\mathbf{k}^I_j.
$$

分簇给定时，$\bar{\mathbf{k}}^I_r$ 是下式关于候选代表向量 $\mathbf{z}$ 的唯一最小点。它位于簇内键的凸包中，因此沿查询方向的投影不会高于该簇原始键的最高投影。

$$
\sum_{j\in\mathcal{C}_r}\|\mathbf{k}^I_j-\mathbf{z}\|_2^2.
$$

记 $j^\star$ 为当前头在块内打分最高的某一个键，$a(j)$ 为键 $j$ 所属的簇。

$$
j^\star\in\operatorname*{arg\,max}_{j\in\mathcal{B}_b}s_{h,j},
\qquad a(j)\in\{1,\ldots,R\}.
$$

原始键最大分减去簇中心最大分是压缩误差。根据柯西–施瓦茨不等式，这个差由查询范数与获胜键离它所在簇中心的距离控制，再由块内所有这样的距离的最大值控制。

$$
\begin{aligned}
0 &\le \max_{j\in\mathcal{B}_b}s_{h,j}
-\max_{r\le R}\frac{\langle\mathbf{q}^I_h,\bar{\mathbf{k}}^I_r\rangle}{\sqrt{d_I}}\\
&\le\frac{\|\mathbf{q}^I_h\|_2}{\sqrt{d_I}}
\big\|\mathbf{k}^I_{j^\star}-\bar{\mathbf{k}}^I_{a(j^\star)}\big\|_2\\
&\le\frac{\|\mathbf{q}^I_h\|_2}{\sqrt{d_I}}
\max_{j\in\mathcal{B}_b}\big\|\mathbf{k}^I_j-\bar{\mathbf{k}}^I_{a(j)}\big\|_2.
\end{aligned}
\tag{42}
$$

式（42）的中间上界说明，获胜的离群键若独占一个簇，则 $|\mathcal{C}_{a(j^\star)}|=1$，$\bar{\mathbf{k}}^I_{a(j^\star)}=\mathbf{k}^I_{j^\star}$。即使其余背景键被粗略合并，该头的块分数误差仍为零。最后一个上界说明，控制最坏的簇内半径能保护任意查询方向上的块分数。

#### 聚类算法与设计取舍

**最远点采样（FPS）。** 每块独立选取初始中心。第一个中心选离块均值最远的键，之后每次选与已有中心的最近距离最大的键，给方向各异的离群点分配独立的初始中心。初始化后以平方欧氏距离做至多八次 Lloyd 迭代，交替分配键和更新均值。分配稳定时提前停止。

**L2 距离。** 带权 RMSNorm 产生的索引键范数各不相同，键的范数直接影响点积 logits。余弦距离所用的单位化会丢掉这一信息，高压缩倍数下的检索效果会下降。

**允许簇大小不均衡。** 均衡 K-means 强制每簇有 $B/R=4$ 个 token，容易像固定窗口 AvgPool 一样把离群的显著键和背景 token 合并。在 RULER-32K MK 消融子集上，改为等大小簇使准确率从 69.2% 降至 13.8%。允许簇大小不均衡时，块内冗余的背景键可以合为一个大簇，把有限的簇中心留给小簇或单键簇中的显著键。

#### 小簇在两轮选择中被放大

作者在 RULER 检索任务上统计了全部 68 层的簇大小。以 $4\times$ 压缩为例，输出簇平均含 4 个 token，多数含 3–5 个。仅约 23% 含 1–2 个 token，单键簇（$|\mathcal{C}_r|=1$）只占 6.8%–7.8%。对可见块进行块内最大值归约、再在非强制保留的块间竞争 Top-$k$ 后，入选块的获胜代表中近 60% 来自 1–2 token 的小簇，约 40% 来自单键簇，获胜簇平均只有约 2.6 个 token。不同层可以形成不同的簇大小分布，且无须逐层调超参数。MK 检索中，第 11、12 层的竞争性 Top-$k$ 获胜代表有超过 99% 来自单键簇。

![图 29 小簇在块内和跨块选优后占比上升，K-means 在三种压缩倍数下的多键检索准确率均高于 AvgPool](/msa2/fig29.png)

<span class="note-caption">图 29 · RULER 多键（MK）任务中，块内 K-means 聚类的作用机制以及随压缩倍数变化的表现。（a）全部簇、可见块的获胜代表、竞争性 Top-$k$ 的获胜代表三者的簇大小分布（$4\times$ 压缩）。（b）选择过程中各层的小簇（1–2 个 token）占比。（c）AvgPool 和 FPS L2 K-means 在 $2\times$、$4\times$、$8\times$ 压缩下免训练评估的 RULER-32K MK 准确率。</span>

#### 免训练比较

表 12 使用图 29c 的同一预训练检查点，在一套 32K 留出集上比较未压缩、固定窗口 AvgPool 和块内 FPS L2 K-means。七项任务包含五项 RULER 任务，以及两项截断到 32K 的 HELMET 问答任务。$4\times$ AvgPool 的 MK 准确率由未压缩的 79.0% 降到 17.0%，七任务宏平均由 62.9% 降到 46.4%。同倍率 K-means 将两项分别恢复到 68.0% 和 59.9%，找回超过八成的损失。即使到 $8\times$，K-means 的 MK 准确率仍有 53.0%，AvgPool 则为 5.0%。

<span class="note-caption">表 12 · 在 32K 留出评测集上，以 $2\times$、$4\times$、$8\times$ 倍率进行免训练压缩。共 685 条提示，RULER-32K MK、MQ、CWE、QA1、QA2 和截断至 32K 的 HELMET HotpotQA 各 100 条，NQ 有 85 条。宏平均对各任务等权。使用与图 29c 相同的预训练检查点。粗体标记每个压缩倍率中较高的分数。</span>

![表 12 从二倍到八倍压缩，K-means 每档的七任务宏平均均高于同档 AvgPool](/msa2/table12.png)

表 13 改用另一套 RULER-24K 基准，比较未压缩索引器、$4\times$ FPS L2 K-means（最多八次迭代）和 $4\times$ Softmax Pool。Softmax Pool 只用校准查询均值初始化探针，无压缩训练。八个任务均接近未压缩基线。最大的下降是 K-means 在 MV 上从 97.65 到 96.30（1.35 个百分点）。Softmax Pool 的 QA1 从 72.00 到 73.40，高出 1.40 个百分点，因此正文所称「每项差值均在 1.35 个百分点以内」与表 13 这一项有出入。

<span class="note-caption">表 13 · RULER-24K 上的免训练 $4\times$ 压缩比较（精确匹配，每项任务 500 个样本）。</span>

![表 13 未压缩索引器、K-means 与仅用校准均值初始化的 Softmax Pool 在八项 RULER-24K 任务上的精确匹配分数](/msa2/table13.png)

#### 训练与系统限制

K-means 的离散分配不可微，不能端到端优化分组边界。缓存键时，每块还要做最远点初始化、反复分配与更新、对可变大小的簇求均值，这些步骤有依赖数据的串行开销。Softmax Pool 在免训练评测中的表现与 K-means 接近，还允许端到端训练，并能在规则的四 token 窗口上融合成单遍执行。MSA2 因此使用 Softmax Pool。 [原文 §3.4.2](https://arxiv.org/pdf/2612.07395v1#page=19)

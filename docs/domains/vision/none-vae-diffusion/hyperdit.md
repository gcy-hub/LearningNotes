---
type: paper
tags: ['Diffusion', 'DiT', 'Flow Matching', 'Attention', 'Representation Alignment']
status: reading
summary: 'To address this issue, we propose HyperDiT, a unified framework establishing Hyper-Connected Cross-Scale Interactions to bridge the semantic and pixel manifold.'
models: ['HyperDiT']
---

# HyperDiT: Hyper-Connected Transformers for High-Fidelity Pixel-Space Diffusion

> **参考来源** · Yu He、Lichen Ma、Zipeng Guo、Xinyuan Shan、Jingling Fu、Dong Chen、Junshi Huang、Yan Li。[arXiv:2605.15741v2](https://arxiv.org/abs/2605.15741v2)（2026 年 6 月 3 日修订） · [论文 PDF](https://arxiv.org/pdf/2605.15741v2) · [原始 LaTeX](https://arxiv.org/src/2605.15741v2)（与本地 `paper/vision/None-VAE-Diffusion/HyperDiT/latex/` 一致）。
>
> **精读进度**
>
> - 🔄 §1 引言 · 任务、动机和贡献
> - 🔄 §2 方法 · Pipeline 与公式
> - 🔄 §3 对比实验
> - 🔄 §4 消融实验

::: tip 发表信息
- **预印本首发**　2026 年 5 月 15 日（[arXiv v1](https://arxiv.org/abs/2605.15741v1)）
- **发表状态**　暂未查到正式发表记录。笔记采用 2026 年 6 月 3 日修订的 [arXiv v2](https://arxiv.org/abs/2605.15741v2)。

**BibTeX**

```bibtex
@misc{he2026hyperdit,
    author = {He, Yu and Ma, Lichen and Guo, Zipeng and Shan, Xinyuan and Fu, Jingling and Chen, Dong and Huang, Junshi and Li, Yan},
    title  = {{HyperDiT}: Hyper-Connected Transformers for High-Fidelity Pixel-Space Diffusion},
    year   = {2026},
    note   = {arXiv:2605.15741v2},
    url    = {https://arxiv.org/abs/2605.15741v2}
}
```
:::

## 1. 引言 · 任务、动机和贡献

**HyperDiT 做类别条件图像生成。** 输入是类别和随机噪声，从噪声生成一张 $256\times256$ 的 ImageNet 风格 RGB 图。加噪、去噪和采样都在像素空间进行，绕开 VAE 编解码可能损失的高频细节。去掉 VAE 后，同一个 Transformer 怎么兼顾整图结构和局部纹理，成了主要问题。 [论文 §1、§5.1](https://arxiv.org/pdf/2605.15741v2#page=2)

![论文图 1。带噪鹦鹉图有三条概念轨迹，大 patch 生成的鸟轮廓清楚但模糊，小 patch 路径产生杂乱纹理，HyperDiT 路径落在示意图的图像流形上。](/hyperdit/fig01-granularity.png)

<p class="note-caption">图 1 · 作者用三条概念轨迹说明粒度两难。大 patch 容易抓住整体轮廓，小 patch 有空间保留局部细节，但缺少全局结构时纹理容易出错。曲线是示意。论文 v2，第 2 页。</p>

HyperDiT 让同一张带噪图走两条分支。大 patch 的语义流建立全图结构，小 patch 的细粒度流负责最终的像素预测。小 patch 通过 **Hyper Connector** 在多个深度用交叉注意力查询语义流，可以按当前位置和内容来选信息。**SA-RoPE** 用统一坐标表示两种 patch 的中心。**Register** 提供一组受 DINOv2 监督的可学习 token，把这项表征监督交给专用槽位，给大 patch 留出建模布局和去噪的空间。ImageNet-256 主表中，HyperDiT-H 和 XL 的 FID 分别为 **1.56** 和 **1.63**。 [论文 §1、表 1](https://arxiv.org/pdf/2605.15741v2#page=7)

## 2. 方法 · Pipeline 与公式

[![论文图 3。带噪图切成大小两组 patch，大 patch 与 registers 经过语义 DiT 向各层 Hyper Connector 提供锚点，小 patch 经过这些连接器后线性投影并还原为像素速度图。右侧画出连接器的条件调制、交叉注意力和 FFN。](/hyperdit/fig03-pipeline.png)](/hyperdit/fig03-pipeline.png)

<p class="note-caption">图 3 · 左侧从同一张带噪图出发，沿上路看语义锚点在哪些深度取出，再沿下路看小 patch 怎样变成像素速度。右侧放大一个 Hyper Connector。论文 v2，第 5 页。</p>

以 XL 和图中的鹦鹉为例。当前带噪图在 Pipeline 记为 $x_t$。**上路**用 $16\times16$ 切出 $16\times16$ 网格的 256 个大 patch token，在序列前拼接 256 个 register，再送入 24 个 DiT 块。每隔 6 块取出一份中间响应，得到四个语义锚点。**下路**用 $8\times8$ 切出 $32\times32$ 网格的 1024 个小 patch token，每经过一个 Hyper Connector 就查询一次对应深度的语义锚点。两路都接收条件嵌入 $c$。最后只有下路接 `Linear → Unpatchify`，恢复成与输入同尺寸的 RGB 速度场 $v_{\mathrm{pred}}$。采样器用这个速度更新整张图，再把更新后的图送回同一个网络，直至干净端。图里语义分支的多个层次属于**一次**网络前向。 [论文 §4.1、图 3、表 5](https://arxiv.org/pdf/2605.15741v2#page=5)

### 2.1 跨尺度连接 · 公式 (5) ★★★★

![论文图 2。从左到右比较 DDT 的大 patch 双路、DeCo 的末层语义到 MLP 加 AdaLN，以及 HyperDiT 各深度通向不同 Hyper Connector 的连线。](/hyperdit/fig02-architectures.png)

<p class="note-caption">图 2 · 对照连线的位置和方向。DDT 图中两路使用同样的大 patch，DeCo 用 MLP 和 AdaLN 接收语义，HyperDiT 用多层交叉注意力跨尺度传递语义。论文 v2，第 4 页。</p>

$s_0$ 是语义流的输入，$s_i$ 是选中的第 $i$ 个中间输出，$i\in\{1,\ldots,n\}$，$n$ 同时是语义锚点和 Hyper Connector 的数目。$f_0$ 是小 patch 嵌入，$f_{i-1}$ 是当前连接器收到的细粒度序列。小 patch 先经条件自适应层归一化（AdaLN），再由 $W_Q$ 投影成查询 $Q=W_Q\cdot\operatorname{AdaLN}(f_{i-1})$。同层语义锚点经 $W_K$、$W_V$ 得到键 $K=W_Ks_i$ 和值 $V=W_Vs_i$。三个 $W$ 是各自的可学习投影。给有空间坐标的查询和键施加 SA-RoPE 后，交叉注意力（CA）为每个小 patch 从整条语义序列汇集信息。 [论文 §4.1–4.3](https://arxiv.org/pdf/2605.15741v2#page=4)

$$
f_i=f_{i-1}+\alpha_1\cdot\operatorname{CA}(Q,K,V). \tag{5}
$$

式 (5) 写的是交叉注意力的残差更新。$\alpha_1$ 来自条件嵌入 $c$，控制这次语义注入的强度，序列仍按小 patch 网格排列。图 3 还画出同一块里的第二段更新。条件 MLP 产出两组缩放与平移 $\gamma_1,\beta_1$ 和 $\gamma_2,\beta_2$，分别调节交叉注意力前和前馈网络（FFN）前的特征。FFN 输出经门值 $\alpha_2$ 加回第一段的结果，再送下一块。<mark class="hl-key">交叉注意力负责从哪些语义 token 取信息。AdaLN 和门控仍负责条件调制及残差强度。</mark> [论文式 (5)、图 3](https://arxiv.org/pdf/2605.15741v2#page=5)

### 2.2 SA-RoPE · 公式 (7) ★★★★

![论文图 4。上排展示两个网格的同一索引 (0,1) 对应不同物理区域，下排用同一坐标表示大 patch 与小 patch 的中心。](/hyperdit/fig04-sa-rope.png)

<p class="note-caption">图 4 · 先看上排红叉的两个 (0,1)，再看下排同一只狗上的 patch 中心。图注用 8 示意共享坐标单位，ImageNet 实验使用 4。论文 v2，第 5 页。</p>

两种网格各自从左上角编号时，编号相同也可能指向不同像素区域。SA-RoPE 先选共享的坐标单位 $p_{\mathrm{base}}$。原文令图像长边 $L=\max(H,W)$，其中 $H,W$ 是图像高宽。用大、小 patch 边长 $p_l,p_s$ 在长边上各自能切出的格数作为分母，计算 $n=\lfloor\log_2(L/(L/p_s+L/p_l))\rfloor$，再取 $p_{\mathrm{base}}=2^n$。这里的 $n$ 是坐标单位的指数。ImageNet 配置的 $p_l,p_s,p_{\mathrm{base}}$ 分别为 16、8、4。 [论文 §4.2、§5.1](https://arxiv.org/pdf/2605.15741v2#page=5)

$$
i'=\frac{i\cdot p+p/2}{p_{\mathrm{base}}},\qquad
j'=\frac{j\cdot p+p/2}{p_{\mathrm{base}}}. \tag{7}
$$

$p$ 取 $p_l$ 或 $p_s$，$(i,j)$ 是 token 在原网格中的行列编号。式 (7) 先找物理 patch 的中心坐标，再换算成共享单位。例如实际配置下，左上角大 patch 的中心坐标是 $(2,2)$，左上角小 patch 是 $(1,1)$。用换算后的位置旋转小 patch 的 $Q$ 和大 patch 的 $K$，计算点积时便能体现同一坐标系下的相对位移 $\Delta=(i'_{\mathrm{query}}-i'_{\mathrm{key}},j'_{\mathrm{query}}-j'_{\mathrm{key}})$。几何对齐发生在打分里，注意力仍可读取远处的语义。论文没有给出旋转频率表或注意力权重随距离单调衰减的条件。 [论文 §4.2](https://arxiv.org/pdf/2605.15741v2#page=6)

### 2.3 Register 与密集语义对齐

拼接 $s_0=\operatorname{concat}(s_r,s_l)$，其中 $s_r$ 是可学习的 register 序列，$s_l$ 是当前带噪图的大 patch 嵌入。Register 本身没有空间位置编码，但会与大 patch 一起穿过语义 DiT，并随不同深度的 $s_i$ 提供给下路。训练时用预训练 DINOv2 的特征监督 register 表征。大 patch 继续为去噪提供含布局的上下文，默认不直接接受 REPA 约束。采样图中只使用模型学得的 register。 [论文 §4.3、图 3、表 3](https://arxiv.org/pdf/2605.15741v2#page=6)

### 2.4 像素流匹配、联合损失与采样 · 公式 (1)–(4)、(6)

训练先在干净 RGB 图 $x_0$ 与同形状的标准高斯噪声 $\epsilon\sim\mathcal{N}(0,I)$ 之间取一点。正文预备知识把这个点记为 $z_t$，对应图 3 的带噪输入 $x_t$。$t\in[0,1]$，$t=0$ 是噪声端，$t=1$ 是干净端，表 5 的时间采样列记为 `lognorm`。式 (1) 给出输入，式 (2) 给出同一次插值的目标速度，逐像素、逐通道计算。 [论文 §3、附录 A.1](https://arxiv.org/pdf/2605.15741v2#page=3)

$$
z_t=tx_0+(1-t)\epsilon. \tag{1}
$$

$$
\frac{dz_t}{dt}=x_0-\epsilon. \tag{2}
$$

式 (3) 用平方误差监督模型预测的速度。$\theta$ 是网络参数，$v_\theta(z_t,t)$ 是位置和时间对应的速度场，期望对采样的图像、时间和噪声取平均。下面保留原文记号。式 (3) 写成 $z_0$，但目标按紧邻的式 (2) 及附录式 (8) 应理解为干净图 $x_0$ 减噪声。按式 (1) 的端点定义，轨迹在时间零的 $z_t$ 是噪声。 [论文式 (1)–(3)、(8)](https://arxiv.org/pdf/2605.15741v2#page=16)

$$
\mathcal{L}_{\mathrm{FM}}(\theta)=\mathbb{E}_{t,z_0,\epsilon}\left[\left\|v_\theta(z_t,t)-(z_0-\epsilon)\right\|_2^2\right]. \tag{3}
$$

训练把三项损失相加。$\mathcal L_{\mathrm{FM}}$ 管整张 RGB 图的速度。$\mathcal L_{\mathrm{FreqFM}}$ 是论文引用 DeCo 的频域流匹配损失。$\mathcal L_{\mathrm{REPA}}$ 为 DINOv2 与 register 之间的表征对齐提供训练信号。$\lambda_1=1.0$、$\lambda_2=0.5$ 分别是频域项和对齐项的权重。 [论文 §4.1、§4.3](https://arxiv.org/pdf/2605.15741v2#page=5) · [DeCo](https://arxiv.org/abs/2511.19365) · [REPA](https://arxiv.org/abs/2410.06940)

$$
\mathcal{L}=\mathcal{L}_{\mathrm{FM}}+\lambda_1\mathcal{L}_{\mathrm{FreqFM}}+\lambda_2\mathcal{L}_{\mathrm{REPA}}. \tag{6}
$$

推理从像素高斯噪声出发，以 Heun 方法沿速度场积分。使用无分类器引导（CFG）时，在同一 $z_t,t$ 分别算有条件 $c$ 和空条件 $\emptyset$ 的预测，取两者差值，乘引导强度 $w\geq1$，加回无条件预测。所得 $\tilde v_\theta$ 是给采样器的速度。$w=1$ 时回到普通条件预测。图 3 中条件嵌入送入两条分支。表 5 的默认引导区间是 $[0.1,1.0]$。 [论文 §3、附录 A.1–A.2](https://arxiv.org/pdf/2605.15741v2#page=4)

$$
\tilde v_\theta(z_t,t,c)=v_\theta(z_t,t,\emptyset)+w\cdot\bigl(v_\theta(z_t,t,c)-v_\theta(z_t,t,\emptyset)\bigr). \tag{4}
$$

### 2.5 直接预测速度还是干净图 · 附录 B，公式 (8)–(9)

**$v$-pred** 让网络直接输出像素速度，按真实速度 $x_0-\epsilon$ 监督。这是主架构图所画的 $v_{\mathrm{pred}}$ 路径。式 (8) 与式 (3) 的训练目标对应，附录明确使用 $x_0$ 表示干净图。 [论文图 3、附录 B](https://arxiv.org/pdf/2605.15741v2#page=16)

$$
\mathcal L_{v\text{-pred}}=\mathbb E_{t,x_0,\epsilon}\left[\left\|v_\theta(z_t,t)-(x_0-\epsilon)\right\|_2^2\right]. \tag{8}
$$

**$x$-pred** 让同一个位置上的网络输出改为干净图估计 $x_\theta(z_t,t)$。先用估计图减当前带噪图 $z_t$，再除以剩余时间 $1-t$，把位移换算成速度。式 (9) 监督的依然是速度误差。附录指出，这相当于给干净图预测的平方误差乘 $1/(1-t)^2$。越接近干净端，小的像素预测误差越容易被放大。作者把连接两路的反传不稳作为解释，比较曲线见图 11。论文未给出端点的数值处理。 [论文附录 B](https://arxiv.org/pdf/2605.15741v2#page=16)

$$
\mathcal L_{x\text{-pred}}=\mathbb E_{t,x_0,\epsilon}\left[\left\|\frac{x_\theta(z_t,t)-z_t}{1-t}-(x_0-\epsilon)\right\|_2^2\right]. \tag{9}
$$

::: warning 实现细节的公开范围
截至可核实的公开材料，论文附带的清单只说明将开源，未找到可归属作者的 HyperDiT 源码。正文和附录未展开 $\mathcal L_{\mathrm{FreqFM}}$、$\mathcal L_{\mathrm{REPA}}$ 的本论文计算式，也未给出 register 对齐的监督层、投影与 token 匹配规则，或 CFG 的空条件训练比例。DeCo、REPA 和 JiT 是论文引用的来源，无法据此确定 HyperDiT 的具体实现。 [论文 §4.1、§4.3、开放代码清单](https://arxiv.org/pdf/2605.15741v2#page=21)
:::

## 3. 对比实验

### 3.1 数据、指标和比较口径

任务是 **ImageNet $256\times256$ 类别条件生成**。表 1 的指标均按 50,000 张生成样本评估，比较使用 CFG 的结果。基线分三组。Latent diffusion 包含 DiT、SiT、REPA、LightningDiT、DDT、RAE。像素空间的非扩散基线为 JetFormer、FractalMAR。像素扩散包含 ADM-G、RIN、SiD、PixelFlow、PixNerd、JiT、PixelGen、DiP、DeCo。表内参数量按推理计，对 latent 方法计入 VAE 或 RAE 解码器。整体排名跨论文比较，训练轮数、模型大小和 NFE 并未统一。 [论文 §5.1–5.2、表 1](https://arxiv.org/pdf/2605.15741v2#page=7)

| 指标 | 看什么 |
| --- | --- |
| FID ↓ | 真实图与生成图在 Inception 特征上的分布距离。 |
| sFID ↓ | 使用保留空间结构的 Inception 特征比较分布。 |
| IS ↑ | 生成图分类是否明确、总体类别是否多样。 |
| Precision ↑ / Recall ↑ | 生成分布有多少落在真实分布附近 / 真实分布有多少被生成分布覆盖。 |
| NFE | 函数评估次数，反映采样调用量。不同大小的模型每次调用成本不同。 |

<p class="note-caption">表 5 · B、XL、H 的结构、训练和采样设置。横向比较时关注 DiT 深度、宽度和 CFG。论文 v2，第 13 页。</p>

[![论文表 5。HyperDiT-B、XL、H 分别有 8、24、28 个语义 DiT 块，隐藏宽度 768、1152、1280，均配 4 个 Hyper Connector。下半部分列出训练和采样超参数。](/hyperdit/table05-settings.png)](/hyperdit/table05-settings.png)

三档均用 4 个 HC、16 个注意力头和 256 个 register，训练设为 600 epochs、Adam、总 batch 1024、学习率 $5\times10^{-5}$、预热 5 epochs，之后保持固定学习率，EMA 衰减 0.9999。论文报告使用 8 张 B200。默认采样为 Heun 50 步，B 的 CFG 为 3.2，XL 与 H 为 2.9，三档区间均为 $[0.1,1.0]$。主表的 XL/H 标为 `100×2` NFE，可结合默认的每步两次速度评估和 CFG 的条件/空条件预测来读。 [论文 §5.1、附录 A.1](https://arxiv.org/pdf/2605.15741v2#page=13)

### 3.2 主结果

<p class="note-caption">表 1 · 主比较原表。看像素扩散组时可横向对照 DeCo、DiP、JiT 和 HyperDiT，latent 组给出带解码器的参照。论文 v2，第 7 页。</p>

[![论文表 1。ImageNet-256 的类别条件生成结果按 latent diffusion、非扩散像素模型、像素扩散三组排列，包含参数量、训练轮数、NFE、FID、IS、sFID、Precision 和 Recall。](/hyperdit/table01-main.png)](/hyperdit/table01-main.png)

<p class="note-caption">表 1 摘录 · HyperDiT、几组主要像素扩散对照，以及 latent 组中 FID 最低的 RAE。保留这些行的全部指标，破折号沿用原表。</p>

| 模型 | Params | Epochs | NFE | FID ↓ | IS ↑ | sFID ↓ | Precision ↑ | Recall ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| JiT-G/16 | 2B | 600 | 100×2 | 1.82 | 292.6 | — | — | — |
| DiP-XL/16 | 631M | 600 | 100×2 | 1.79 | 281.9 | 4.59 | 0.80 | 0.63 |
| DeCo-XL/16 | 682M | 600 | 100×2 | 1.69 | 304.0 | 4.59 | 0.79 | 0.63 |
| HyperDiT-XL | 676M | 600 | 100×2 | 1.63 | 304.2 | 4.76 | 0.80 | 0.62 |
| HyperDiT-H | 952M | 600 | 100×2 | 1.56 | 306.5 | 4.73 | 0.80 | 0.64 |
| RAE-XL/2 | 839+415M | 800 | — | 1.13 | 262.6 | — | 0.78 | 0.67 |

HyperDiT-H 的 FID 是表内像素模型最低值。参数规模相近的 HyperDiT-XL 与 DeCo 都列为 600 epochs、`100×2` NFE，XL 的 FID 从 DeCo 的 1.69 降到 1.63，但 sFID 从 4.59 升到 4.76，Recall 从 0.63 降到 0.62。HyperDiT-H 的 Precision 为 0.80，低于表中 ADM-G 的 0.82。Latent 组的 RAE、DDT、LightningDiT、REPA 的 FID 仍更低。论文的定量覆盖限于 ImageNet-256，未报告文生图或更高分辨率基准。 [论文表 1](https://arxiv.org/pdf/2605.15741v2#page=7)

::: warning XL 的 FID 口径
v2 的 §5.2 正文写 1.65，表 1、引言和附录 A.2 的 CFG 曲线最优值均写 1.63。此处采用表 1 的 1.63。 [论文 §5.2、表 1](https://arxiv.org/pdf/2605.15741v2#page=7) · [图 8](https://arxiv.org/pdf/2605.15741v2#page=13)
:::

![论文图 7。左侧是 HyperDiT-XL 样本网格，右侧是 HyperDiT-H 样本网格，两侧均包含动物、物体和场景。](/hyperdit/fig07-samples.png)

<p class="note-caption">图 7 · 左为 XL，右为 H。样例可以用来看局部纹理与物体轮廓在同一张图里的呈现。论文 v2，第 8 页。</p>

![论文图 13。HyperDiT-XL 的更多 256×256 生成样例，包含鸟类、建筑、食物与交通工具。](/hyperdit/fig13-xl-samples.png)

<p class="note-caption">图 13 · 附录的 XL 生成样例。论文 v2，第 17 页。</p>

![论文图 14。HyperDiT-H 的更多 256×256 生成样例，包含动物、室内外场景和器物。](/hyperdit/fig14-h-samples.png)

<p class="note-caption">图 14 · 附录的 H 生成样例。附录 D 首句提到 LiWi-100k，图 13、14 的图注描述为 HyperDiT 的 256×256 生成图，原文没有交代 LiWi-100k 与主实验的关系。论文 v2，第 18 页。</p>

## 4. 消融实验

除另有说明，§5.3 在 ImageNet-256 从零训练 HyperDiT-XL 50 epochs，Heun 50 步，CFG 3.2、区间 $[0.1,1.0]$。短训 FID 衡量该消融设置下的效果，主表采用 600 epochs。 [论文 §5.3.1](https://arxiv.org/pdf/2605.15741v2#page=7)

### 4.1 Patch、连接密度、register 数量

<p class="note-caption">表 2 · v2 从左到右为 (a) 大小 patch 组合、(b) Hyper Connector 数目、(c) register 数目。论文 v2，第 8 页。</p>

[![论文表 2。子表 (a) 列出四组大小 patch 组合，(b) 列出四种语义取层间隔和连接器数目的参数量与分数，(c) 列出五种 register 数量的 FID 和 IS。](/hyperdit/table02-design.png)](/hyperdit/table02-design.png)

- **表 2a · 两条分支各用多大的 patch。** 131M 的 HyperDiT-B 固定小 patch 为 16，把大 patch 从 32 缩至 16，FID 从 112.51 降到 92.34。再固定大 patch 为 16，把小 patch 从 16 缩至 8，FID 降到 66.28，IS 从 16.58 增至 28.61。论文报告 `16–8` 为 43 GFLOPs，小 patch 为 4 时出现显存不足。默认组合是当前训练条件下的质量和计算折中。 [论文 §5.3.2](https://arxiv.org/pdf/2605.15741v2#page=8)
- **表 2b · 语义信息多久传一次。** 固定上路 24 个 DiT 块，取层间隔 $m$ 与连接器数 $n$ 满足 $m\times n=24$。连接器数按 2、3、4、6 增加时，FID 按 5.98、5.19、4.27、4.08 下降，参数量同时从 628M 增至 724M。论文选 4 个（676M），实验同时改变了连接密度与参数量。 [论文 §5.3.3](https://arxiv.org/pdf/2605.15741v2#page=8)
- **表 2c · 需要多少可学习槽位。** 从无 register 的 6.22 出发，4、16、64、256 个对应 FID 5.27、4.98、5.35、4.27。256 在测试点里最好，IS 为 212.7。64 比 16 差，表中没有单调递增的数量收益。 [论文 §5.3.4](https://arxiv.org/pdf/2605.15741v2#page=9)

### 4.2 对齐目标与逐步加组件

<p class="note-caption">表 3 · 只改变语义流中接受 REPA 的 token。两列勾选分别对应大 patch 与 register。论文 v2，第 9 页。</p>

![论文表 3。无 REPA、仅 register、仅大 patch、两者都对齐，对应 FID 5.64、4.27、4.92、5.23。](/hyperdit/table03-repa.png)

只对齐 register 时 FID 和 IS 最好（4.27、212.7）。仅对齐大 patch 得 4.92，同时约束两类 token 得 5.23，弱于分别只约束一种，但仍好于无 REPA 的 5.64。作者把差距归因于噪声与布局表征要同时承担语义对齐的压力。表 3 直接测的是不同监督目标下生成指标的变化。 [论文 §5.3.5](https://arxiv.org/pdf/2605.15741v2#page=9)

<p class="note-caption">表 4 · 各行在上一行上继续增配。SA-RoPE 的比较是已有跨尺度交叉注意力时的增量。论文 v2，第 9 页。</p>

![论文表 4。从 DeCo 起依次加入多层连接、Hyper Connector、SA-RoPE、register、REPA，FID 为 8.95、7.74、7.04、6.22、5.01、4.27。](/hyperdit/table04-components.png)

从 DeCo 的末层语义调制出发，让下路收到多个深度的语义，FID **8.95 → 7.74**。换成小 patch 主动查询语义的 Hyper Connector，FID **7.74 → 7.04**。在交叉注意力里加 SA-RoPE，FID **7.04 → 6.22**。加 register 再加 REPA，FID **6.22 → 5.01 → 4.27**。这是给定顺序的累积对照，论文没有报告全部组合或各增量的独立效应。表 3 的无 REPA 行为 5.64，表 4 的 `+ Registers` 行为 5.01，原文未交代这两个无对齐对照的设置差别。 [论文 §5.3.5–5.3.6](https://arxiv.org/pdf/2605.15741v2#page=9)

### 4.3 两条流和 register 分别学到什么

![论文图 5。左图是大 patch token 的二维 t-SNE 投影，不同颜色互相交叠，右图的 register token 分为多个相对分离的簇。](/hyperdit/fig05-tsne-tokens.png)

<p class="note-caption">图 5 · 比较大 patch 和 register 投影的簇间重叠。两类 token 分别做 k-means 再做 t-SNE，颜色对应各自的聚类。论文 v2，第 6 页。</p>

![论文图 10。上排大 patch、下排 register，从 DiT Block 0 到 12 的 t-SNE 可视化，register 在较深层出现明显分簇。](/hyperdit/fig10-tsne-depths.png)

<p class="note-caption">图 10 · 从左到右读 Block 0、4、8、12。register 的分簇是在语义流中逐渐形成的。论文 v2，第 15 页。</p>

附录 A.4 从 ImageNet 抽 10 类，每类 160 张，分别提取大 patch 和 register 的特征。K-means 分组后再用 t-SNE 投影到二维。图 5 和图 10 显示 register 后层投影更容易分簇。聚类颜色并未对照真实类别标签，也没有量化 token 的去噪程度。 [论文 §4.3、附录 A.4](https://arxiv.org/pdf/2605.15741v2#page=15)

![论文图 6。左右两组分别为没有和有 register 的示例，每组从左到右显示语义流 PCA、细粒度流 PCA 和最终生成图。](/hyperdit/fig06-registers-pca.png)

<p class="note-caption">图 6 · 左右对照有无 register。沿两组各自的语义图、细粒度图和生成样例，观察物体区域与边界。论文 v2，第 6 页。</p>

![论文图 9。四个样例分别展示从噪声端到干净端的特征变化，每个样例上排是语义流，下排是细粒度流，右侧为生成图。](/hyperdit/fig09-pca-timesteps.png)

<p class="note-caption">图 9 · 每个样例上排看语义流的区域变化，下排看细粒度流的边界与细节。时间从左向右由 0 到 1。论文 v2，第 14 页。</p>

PCA 从两路最后一块取空间特征 $X\in\mathbb R^{H\times W\times D}$，这里 $H,W$ 是 token 网格高宽，$D$ 是通道宽度。展平得到 $X'\in\mathbb R^{N\times D}$（$N=H\times W$），取前三个主成分得到 $Y\in\mathbb R^{N\times3}$，每列独立做最小–最大归一化到 $[0,1]$，再还原网格画成 RGB。图 9 中后期语义图更平滑，细粒度图仍显示边缘。图 6 给出有 register 时物体更连贯的样例。这些是表征与输出的定性证据，原文没有独立报告伪影发生率或频带分工的量化结果。 [论文图 6、附录 A.3](https://arxiv.org/pdf/2605.15741v2#page=14)

### 4.4 CFG、预测形式和训练曲线

![论文图 8。HyperDiT-XL 与 H 的 FID 随 CFG 增大先下降后趋平，在 2.9 时标记为 1.63 与 1.56。](/hyperdit/fig08-cfg.png)

<p class="note-caption">图 8 · XL、H 从零训练 600 epochs。看 CFG 为 1 时的起点，以及 2.9 附近趋于平坦的曲线。论文 v2，第 13 页。</p>

无引导的 $w=1.0$ 时，两条 FID 曲线均在 10 左右。随着引导增大，FID 先快速降低，测得最低点在 2.9，XL 为 **1.63**、H 为 **1.56**。继续增大没有额外收益。这个扫描来自两档 ImageNet-256 模型。 [论文附录 A.2](https://arxiv.org/pdf/2605.15741v2#page=13)

![论文图 11。x-pred 的 FID 在前 100 epochs 下降很快，之后趋平；v-pred 在后期降到更低。](/hyperdit/fig11-prediction-target.png)

<p class="note-caption">图 11 · 预测参数化对照。两组都是从零训练的 XL，移除 register 和 REPA。论文 v2，第 15 页。</p>

两组分别用式 (8) 和式 (9) 训练。$x$-pred 在约 100 epochs 时下降更快，但后期在 FID 约 **2.2–2.3** 附近趋平。$v$-pred 后段继续改善，曲线末端约 **1.8–1.9**（按图估读）。作者用式 (9) 在靠近干净端时的误差放大解释差异，论文未给出梯度测量，比较范围限于去掉 register 与 REPA 的 XL。 [论文附录 B](https://arxiv.org/pdf/2605.15741v2#page=16)

![论文图 12。HyperDiT-XL 与 H 的 FID 在前 200 epochs 快速下降，后段 H 低于 XL。](/hyperdit/fig12-training-fid.png)

<p class="note-caption">图 12 · 完整模型的训练曲线。看前 200 epochs 的共同下降与后段 H 的优势。论文 v2，第 15 页。</p>

附录 C 的完整模型曲线显示，XL 和 H 在前 200 epochs 下降最快，后续下降较缓，H 在后段的 FID 更低。图的横轴超过 600 epochs，主表结论按表 1 的 600 epochs 栏读取。 [论文附录 C](https://arxiv.org/pdf/2605.15741v2#page=16)

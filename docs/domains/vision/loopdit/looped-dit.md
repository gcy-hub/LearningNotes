---
type: paper
tags: ['Diffusion', 'DiT', 'Flow Matching', 'T2I', 'Attention', 'Efficiency']
status: reading
summary: 'In this work, we explore an alternative way to scale computation by repeatedly running shared Transformer blocks within each denoising step, effectively increasing computational depth while keeping the parameter count fixed.'
models: ['Looped-DiT', 'MiniT2I']
---

# Looped Diffusion Transformer

> **参考来源** · Yong Xien Chng、Tianyi Chen、Wenwen Tong 等，[arXiv:2609.40305v1](https://arxiv.org/abs/2609.40305v1)（2026 年 9 月 30 日） · [论文 PDF](https://arxiv.org/pdf/2609.40305v1) · [项目页](https://looped-dit.github.io/) · [官方代码 `18ad35c`](https://github.com/OpenSenseNova/Looped-DiT/tree/18ad35c0e35857fd3de8ba2fa8be8e0ac27eb341)
>
> **精读进度**
>
> - 🔄 §1 引言 · 任务、动机和贡献
> - 🔄 §2 方法 · Pipeline、逐式讲解与官方实现
> - 🔄 §3 对比实验 · 参数、算力和生成效果
> - 🔄 §4 消融实验 · 深度监督、自调节注意力与提前退出

::: tip 发表信息
- **预印本首发**　2026 年 9 月 30 日（[arXiv v1](https://arxiv.org/abs/2609.40305v1)）
- **发表状态**　暂未查到正式发表记录。

**BibTeX**

```bibtex
@misc{chng2026looped,
    author = {Chng, Yong Xien and Chen, Tianyi and Tong, Wenwen and Diao, Haiwen and Cai, Zhongang and Yang, Lei and Liu, Ziwei and Lu, Lewei and Lin, Dahua and Huang, Gao},
    title  = {Looped Diffusion Transformer},
    year   = {2026},
    note   = {arXiv:2609.40305v1},
    url    = {https://arxiv.org/abs/2609.40305v1}
}
```
:::

## 1. 引言 · 任务、动机和贡献

**任务是像素空间文生图。** Looped-DiT 以 MiniT2I 的多模态扩散 Transformer（MMDiT）为骨干，直接处理带噪 RGB 图，在 $512\times512$ 分辨率上生成图像。本文研究的是把一部分模型层在**每个去噪步内部**多跑几遍，让同一份权重反复处理当前图文特征。[论文 §1–2](https://arxiv.org/pdf/2609.40305v1#page=2)

![图 1，给出 Looped-DiT 的推理效率、复杂文生图得分和随循环变化的样例。](/looped-dit/fig-1.png)

<p class="note-caption">图 1 · CoReBench 与 PRISM 的得分分别比 InternVL-U 高 5.3 和 3.5 分。下方样例按循环深度展示同一句海报文字的改进，右侧给出参数、计算和延迟。<a href="https://arxiv.org/pdf/2609.40305v1#page=1">论文第 1 页</a></p>

加宽、加深通常需要更多权重。显式文本 CoT 会增加推理序列。作者想让模型利用额外计算处理构图、计数和多对象关系，选择在隐藏状态上复用骨干中段，保持参数量和序列长度不变。<mark class="hl-key">循环深度控制单步内做多少次特征更新，去噪步数控制采样轨迹走多少步。</mark> 这两个计算量旋钮可以独立调节。[论文 §1](https://arxiv.org/pdf/2609.40305v1#page=2)

![图 3，朴素循环的文生图分数与图像 token 的坐标探针。](/looped-dit/fig-3.png)

<p class="note-caption">图 3 · 朴素循环的分数随循环加深先涨后回落。右图用岭回归从图像 token 读出其二维 patch 坐标，第 1 至第 8 轮的 R² 从 0.865 降至 0.562。<a href="https://arxiv.org/pdf/2609.40305v1#page=3">论文第 3 页</a></p>

直接重复中段块有两个问题。只监督最终输出时，前几轮的训练信号要经过后续循环才能传回。注意力反复写入残差流时，局部位置也变得更难从特征中线性读出。论文分别用 **Deep Supervision** 给各轮中间结果直接的训练信号，用 **Self-Modulating Attention** 调节循环块的注意力输出。位置探针测到的是线性可读性，作者据此提出重复更新可能削弱局部信息。[论文 §1–2](https://arxiv.org/pdf/2609.40305v1#page=3)

论文的贡献落在三组实验上。约 260M 参数的 B/16 在六项均分上超过 1.7B 的 InternVL-U，并降低了该对比中的推理计算量。B/32 在匹配推理计算量的实验中，把预算分给循环比单纯增加去噪步更有效。定性图展示了随循环加深修正文字、物体关系和数量的现象，论文将其作为隐藏状态逐步细化的行为证据。[论文 §1、§3](https://arxiv.org/pdf/2609.40305v1#page=3)

## 2. 方法 · Pipeline、逐式讲解与官方实现

![图 2，中央是三段式循环骨干，左侧是注意力调节，右侧是中间轮次的共享解码和流匹配监督。](/looped-dit/fig-2.png)

<p class="note-caption">图 2 · 从中央读单个去噪步，再看左右两侧。橙框复用同组中间块。右侧上方的中间解码仅用于训练，左侧调节器位于注意力计算与输出投影之间。<a href="https://arxiv.org/pdf/2609.40305v1#page=2">论文第 2 页</a></p>

### 2.1 三段骨干与内外两层迭代 · 式 (1)

输入是同一个外层步的带噪 RGB 图 $x_t$ 和提示词 $y$。图像切 patch 后嵌入，文本由冻结的 FLAN-T5-Large 编码，再经两层文本前置块。图像与文本各有自己的投影和前馈网络，在联合注意力中交互。两路 token 先经过前段 $\mathcal A$，再通过循环段 $\mathcal B$，最后经后段 $\mathcal C$ 和输出头还原为整张干净像素预测。公开实现沿用 MiniT2I 的预归一化、Q/K 归一化和 RoPE。网络前向没有显式 timestep 条件，训练损失和采样器会使用 $t$。[论文附录 A.1](https://arxiv.org/pdf/2609.40305v1#page=16) · [官方文本编码](https://github.com/OpenSenseNova/Looped-DiT/blob/18ad35c0e35857fd3de8ba2fa8be8e0ac27eb341/looped_dit/pipeline.py#L16-L33) · [官方 patch 嵌入](https://github.com/OpenSenseNova/Looped-DiT/blob/18ad35c0e35857fd3de8ba2fa8be8e0ac27eb341/looped_dit/model.py#L127-L139)

$$
h^{(0)}=\mathcal A(h_{\mathrm{input}}),\qquad
h^{(r)}=\mathcal B(h^{(r-1)}),\quad r=1,\ldots,N,\qquad
\hat x_0=\mathcal C(h^{(N)}). \tag{1}
$$

$h_{\mathrm{input}}$ 表示两路输入 token，$h^{(r)}$ 是第 $r$ 轮后的两路隐藏状态。每轮把前一轮输出接回同一个 $\mathcal B$。$N$ 轮结束后，$\mathcal C$ 读取最后一轮预测干净图 $\hat x_0$。本轮内部的状态更新都发生在同一个 $x_t$ 上。外层 Euler 采样器用本次预测更新像素状态，然后才进入下一个去噪步。[论文 §2](https://arxiv.org/pdf/2609.40305v1#page=3) · [官方 Euler 采样](https://github.com/OpenSenseNova/Looped-DiT/blob/18ad35c0e35857fd3de8ba2fa8be8e0ac27eb341/looped_dit/diffusion.py#L85-L115)

<p class="note-caption">表 6 · B/32 与 B/16 的主要差别在 patch 尺寸及其带来的图像 token 数。<a href="https://arxiv.org/pdf/2609.40305v1#page=16">论文第 16 页</a></p>

![表 6，B/32 和 B/16 的结构及参数配置。](/looped-dit/table-6.png)

两版都用 17 个独立 MMDiT 块，按 **6 / 5 / 6** 切段。训练时五个中间块重复四轮，每个去噪步总计应用 32 次 MMDiT 块。B/32 用 256 个图像 token，B/16 用 1024 个，两版的隐藏宽度都为 768，注意力都有 12 个头，每头 64 维。源码的 `loop_blocks(r)` 在共享模式下总是返回同一段块。`share_loop_weights=False` 则让不同轮次读取各自的一段权重，用于 Deeper 对照。`decode` 最后把图像 token 投影回 RGB patch 并拼回整图。[官方模型](https://github.com/OpenSenseNova/Looped-DiT/blob/18ad35c0e35857fd3de8ba2fa8be8e0ac27eb341/looped_dit/model.py#L304-L384)

```python
for r in range(1, n + 1):
    for block in self.loop_blocks(r):
        img, txt = block(img, txt)
    if r in exits:
        states[r] = (img, txt)
out = self.decode(img, txt)
if not exits:
    return out
return out, {r: self.decode(*states[r]) for r in exits}
```

### 2.2 深度监督与像素流匹配 · 式 (2)–(3)、(8)–(9)

训练时，每轮结束的状态都能交给同一个后段和预测头。论文用下面这条未编号式描述第 $n$ 轮的预测。所有轮次面对的是同一个带噪输入、时间和干净监督图。[论文 §2.1](https://arxiv.org/pdf/2609.40305v1#page=4)

$$
\hat x_0^{(n)}=\mathcal C(h^{(n)}).
$$

附录式 (8) 对应正文未编号的加噪式。附录用 $x$ 记干净图，正文用 $x_0$。$t$ 从 logit-normal 分布采样，参数是 $\mu=-0.8$、$\sigma=0.8$。噪声 $\epsilon\sim\mathcal N(0,4I)$，标准差为 2。$t$ 越靠近 1，$x_t$ 越接近原图。[论文附录 A.1](https://arxiv.org/pdf/2609.40305v1#page=16)

$$
x_t=t x+(1-t)\epsilon. \tag{8}
$$

式 (9) 把像素预测写成流匹配需要的速度。真实速度 $v$ 用原图和 $x_t$ 的差，预测速度 $\hat v$ 用当前轮的预测图和 $x_t$ 的差。两者除同一个分母。分母在干净端截到 0.05，以免放大得过多。训练最小化两种速度的均方误差。[论文附录 A.1](https://arxiv.org/pdf/2609.40305v1#page=16)

$$
v=\frac{x-x_t}{\max(1-t,0.05)},\qquad
\hat v=\frac{\hat x_0-x_t}{\max(1-t,0.05)}. \tag{9}
$$

正文式 (2) 直接写每轮的像素损失。$d_x$ 是图像元素总数，把平方和变成按元素平均。$c(t)$ 在靠近干净端时由 $\tau$ 截断，正文用一般记号，附录及代码取 0.05。期望对采样的训练数据、时间和噪声求平均。[论文 §2.1](https://arxiv.org/pdf/2609.40305v1#page=4)

$$
\ell_n=\mathbb E\left[
\frac{\|\hat x_0^{(n)}-x_0\|_2^2}{d_x\,c(t)^2}
\right],\qquad c(t)=\max\{1-t,\tau\}. \tag{2}
$$

式 (3) 把各轮损失按非负权重 $w_n$ 相加。四轮的 **Final + Mean** 取 $(1/3,1/3,1/3,1)$，让前三轮的平均损失和最终损失各占一份。**Exponential** 在论文中取 $(1/8,1/4,1/2,1)$，较早的预测权重更低。公开代码将权重总和统一缩放到 2，保持各轮相对权重，Final + Mean 的值因此与论文相同。[论文 §2.1、附录 A.1](https://arxiv.org/pdf/2609.40305v1#page=17) · [官方出口权重](https://github.com/OpenSenseNova/Looped-DiT/blob/18ad35c0e35857fd3de8ba2fa8be8e0ac27eb341/looped_dit/diffusion.py#L13-L39)

$$
\mathcal L=\sum_{n=1}^{N}w_n\ell_n,\qquad w_n\geq 0. \tag{3}
$$

实现从一次前向取得末轮与中间轮输出，然后对每个预测调用同一个 `flow_loss`。中间损失通过共享的后段直接回传到相应循环状态。常规推理只解码选定的最终轮。深度监督增加训练时的后段计算，复用原有参数。[官方训练损失](https://github.com/OpenSenseNova/Looped-DiT/blob/18ad35c0e35857fd3de8ba2fa8be8e0ac27eb341/looped_dit/diffusion.py#L42-L81)

```python
x_t = images * t + noise * (1.0 - t)
velocity_scale = (1.0 - t).clamp_min(0.05)
target = (images - x_t) / velocity_scale

def flow_loss(pred_x0: torch.Tensor) -> torch.Tensor:
    return ((pred_x0 - x_t) / velocity_scale - target).pow(2).mean(dim=(1, 2, 3)).mean()
```

<p class="note-caption">表 7 · 训练配置。B/32 预训练 250K 步、微调 40K 步。B/16 分别为 500K 与 80K 步。<a href="https://arxiv.org/pdf/2609.40305v1#page=17">论文第 17 页</a></p>

![表 7，批量、学习率、噪声、优化器和监督权重。](/looped-dit/table-7.png)

::: warning 论文和公开配置的数据口径
v1 附录 A.1 写的是 CC12M 预训练，并在 BLIP3o-60K、DALL-E 3、ShareGPT-4o-Image 的混合数据上微调。公开 B/16 配置还加入 FLUX-Reason-6M 预训练，微调使用 Std-120K 和 Fine-T2I 各 50%。两处披露有出入，主表成绩按论文记录。[论文附录 A.1](https://arxiv.org/pdf/2609.40305v1#page=17) · [官方预训练配置](https://github.com/OpenSenseNova/Looped-DiT/blob/18ad35c0e35857fd3de8ba2fa8be8e0ac27eb341/configs/b16_pretrain.yml#L21-L27) · [官方微调配置](https://github.com/OpenSenseNova/Looped-DiT/blob/18ad35c0e35857fd3de8ba2fa8be8e0ac27eb341/configs/b16_finetune.yml#L21-L37)
:::

### 2.3 自调节注意力 · 式 (4)–(6)、(10)–(19) ★★★★

**先算普通注意力，再调节每个头写回去的内容。** 式 (10) 中，$i$ 是得到更新的 token，$j$ 遍历图文联合序列，$h$ 是头索引。权重 $\alpha_{ij,h}$ 乘源 token 的值 $v_{j,h}$，求和得到该头原始输出 $o_{i,h}$。[论文 §2.2、附录 A.3](https://arxiv.org/pdf/2609.40305v1#page=19)

$$
o_{i,h}=\sum_j\alpha_{ij,h}v_{j,h}. \tag{10}
$$

正文把两种调节统写成未编号式 $z_{i,h}=G_{i,h}o_{i,h}$。$G$ 可以是标量或线性投影。式 (11) 将所有头调节后的输出按通道拼接，再由 $W_O$ 得到写入残差流的更新 $\Delta_i$。调节放在注意力权重已经算完之后，并且仅在循环段 $\mathcal B$ 使用。[论文附录 A.3](https://arxiv.org/pdf/2609.40305v1#page=19) · [官方注意力与调节位置](https://github.com/OpenSenseNova/Looped-DiT/blob/18ad35c0e35857fd3de8ba2fa8be8e0ac27eb341/looped_dit/model.py#L202-L235)

$$
\Delta_i=W_O\operatorname{Concat}(z_{i,1},\ldots,z_{i,H}). \tag{11}
$$

**Gated Attention 让同一个头在不同位置写入不同强度。** 式 (4) 取当前归一化 token $u_i$，通过该头的权重 $w_{g,h}$ 与偏置 $b_{g,h}$ 得到一个 logit，再用 sigmoid $\sigma$ 压到 0 与 1 之间。图像、文本各自使用一套门控参数。参数跨轮共享，输入状态随循环变化，因此门值也能随轮次变化。

$$
G_{i,h}^{\mathrm{gate}}=\sigma(w_{g,h}^{\top}u_i+b_{g,h}). \tag{4}
$$

附录式 (12) 重写同一个门控，式 (13) 将门值乘上该头所有输出通道。源码先用 `img_gate` 和 `txt_gate` 对每个 token 产生 12 个标量，再沿头的通道维广播相乘。[论文附录 A.3](https://arxiv.org/pdf/2609.40305v1#page=20) · [官方模态门控](https://github.com/OpenSenseNova/Looped-DiT/blob/18ad35c0e35857fd3de8ba2fa8be8e0ac27eb341/looped_dit/model.py#L202-L235)

$$
G_{i,h}^{\mathrm{gate}}=\sigma(w_{g,h}^{\top}u_i+b_{g,h}). \tag{12}
$$

$$
z_{i,h}^{\mathrm{gate}}=G_{i,h}^{\mathrm{gate}}o_{i,h}. \tag{13}
$$

**Exclusive Self Attention（XSA）把沿本 token 自身 value 的分量拿掉。** 式 (5) 先把 $v_{i,h}$ 归一化为单位方向 $\hat v_{i,h}$，再用单位矩阵 $I$ 减去沿该方向的投影。$G_{i,h}^{\mathrm{xsa}}$ 因此保留与自身 value 垂直的部分。这个方向来自当前轮的 value，调节本身无需可训练参数。[论文 §2.2](https://arxiv.org/pdf/2609.40305v1#page=5)

$$
G_{i,h}^{\mathrm{xsa}}=I-\hat v_{i,h}\hat v_{i,h}^{\top},\qquad
\hat v_{i,h}=\frac{v_{i,h}}{\lVert v_{i,h}\rVert_2}. \tag{5}
$$

式 (6) 把结果写成其余 token 的加权和经过投影。注意 $\alpha_{ij,h}$ 仍来自整条联合序列的普通 softmax，公式没有对 $j\ne i$ 重新归一化。[论文 §2.2](https://arxiv.org/pdf/2609.40305v1#page=5)

$$
z_{i,h}^{\mathrm{xsa}}=G_{i,h}^{\mathrm{xsa}}\sum_{j\ne i}\alpha_{ij,h}v_{j,h}. \tag{6}
$$

附录把式 (5) 拆成归一化的式 (14) 和正交投影的式 (15)，式 (16) 则给出实际计算顺序：先对完整注意力输出做一次投影。官方代码逐 token、逐头计算点积并减掉平行分量，省去显式构建投影矩阵。点积和归一化在 float32 中完成，结果转回输入类型。[论文附录 A.3](https://arxiv.org/pdf/2609.40305v1#page=20) · [官方 XSA](https://github.com/OpenSenseNova/Looped-DiT/blob/18ad35c0e35857fd3de8ba2fa8be8e0ac27eb341/looped_dit/model.py#L112-L120)

$$
\hat v_{i,h}=\frac{v_{i,h}}{\lVert v_{i,h}\rVert_2}. \tag{14}
$$

$$
G_{i,h}^{\mathrm{xsa}}=I-\hat v_{i,h}\hat v_{i,h}^{\top}. \tag{15}
$$

$$
z_{i,h}^{\mathrm{xsa}}=G_{i,h}^{\mathrm{xsa}}o_{i,h}. \tag{16}
$$

```python
v_hat = F.normalize(v.float(), dim=-1)
out_f = out.float()
return (out_f - (out_f * v_hat).sum(dim=-1, keepdim=True) * v_hat).to(out.dtype)
```

式 (17) 给出式 (6) 能去掉 $j=i$ 项的原因：自己的 value 整体在被去掉的方向上。式 (18) 将投影分配到各个来源项，说明其他 token 的 value 若在这个方向上有分量，也会一起被拿掉。式 (19) 约束的是输出投影之前单个头的范数，证明这个投影不会放大该头的输出范数。[论文附录 A.3](https://arxiv.org/pdf/2609.40305v1#page=20)

$$
G_{i,h}^{\mathrm{xsa}}v_{i,h}=0. \tag{17}
$$

$$
\begin{aligned}
z_{i,h}^{\mathrm{xsa}}
&=G_{i,h}^{\mathrm{xsa}}\sum_j\alpha_{ij,h}v_{j,h}\\
&=\sum_{j\ne i}\alpha_{ij,h}G_{i,h}^{\mathrm{xsa}}v_{j,h}.
\end{aligned} \tag{18}
$$

$$
\left\|z_{i,h}^{\mathrm{xsa}}\right\|_2\leq\left\|o_{i,h}\right\|_2. \tag{19}
$$

### 2.4 自适应循环 · 式 (7)

主模型训练给每轮都留下可解码的状态，这让不同样本可以用不同循环数。论文在循环结束状态上用 4 个可学习查询做交叉注意力，再用 MLP 预测第 $r$ 轮之后继续计算的收益 $\hat y_r$。式 (7) 枚举每个后续出口 $k$，将误差降低量 $\ell_r-\ell_k$ 除以多花的轮数 $k-r$，取最大的每轮平均收益。若后续出口都没有变好，监督目标是 0。$\ell_k$ 在这一节表示第 $k$ 轮预测对真实图的重建误差。[论文 §3.3](https://arxiv.org/pdf/2609.40305v1#page=9)

$$
y_r=\max\left\{0,\max_{k=r+1,\ldots,N}\frac{\ell_r-\ell_k}{k-r}\right\},\qquad
r=1,2,\ldots,N-1. \tag{7}
$$

推理时如果 $\hat y_r>\lambda$ 就继续循环，否则在本轮退出。调节阈值 $\lambda$ 可以连续改变平均计算量。固定提交的公开采样入口支持 `num_loops`，自适应门控训练与逐样本退出逻辑在该版本中未见公开实现。[官方采样入口](https://github.com/OpenSenseNova/Looped-DiT/blob/18ad35c0e35857fd3de8ba2fa8be8e0ac27eb341/looped_dit/sample.py#L18-L39)

## 3. 对比实验 · 参数、算力和生成效果

### 3.1 主表 · 与 14 个文生图基线比较

B/16 主表的六列都越高越好。**GenEval** 评估计数、颜色、空间关系等对象级组合。**DPG-Bench** 检查包含多个对象、属性和关系的密集提示词。**PRISM-Bench** 覆盖复杂提示对齐与推理，**T2I-CoReBench** 聚焦多步组合推理，**SpatialGenEval** 测密集场景中的空间理解，**TIIF-Short** 测短提示的细粒度指令遵循。主表均分取六项。后面的 B/32 对照和消融只平均 DPG、PRISM、CoRe、Spatial 四项。[论文 §3、附录 A.1](https://arxiv.org/pdf/2609.40305v1#page=17)

论文用各基线的官方推理设置比较主表。Looped-DiT 默认是 EMA 权重、100 个 Euler 步、CFG 6.0、4 轮，报告三次独立随机种子评估的均值。延迟实验在单张 H100、batch size 1 上去掉预热，再取接下来 100 次生成的平均值。[论文附录 A.1](https://arxiv.org/pdf/2609.40305v1#page=18)

<p class="note-caption">表 1 · 包含同骨干 MiniT2I-B/16、L/16，其他非 CoT 文生图基线，以及 GoT-R1、T2I-R1、Uni-CoT 三个显式 CoT 系统。<a href="https://arxiv.org/pdf/2609.40305v1#page=5">论文第 5 页</a></p>

![表 1，Looped-DiT 与文生图基线的六项分数、参数量和均分。](/looped-dit/table-1.png)

Looped-DiT B/16 的均分为 **71.5**，高于 InternVL-U 的 **69.0**、MiniT2I-B/16 的 **66.4** 和 Uni-CoT 的 **66.8**。对同骨干 MiniT2I-B/16，看 PRISM 的 **55.6 → 67.0** 和 CoRe 的 **44.0 → 53.5**。GenEval 则是 **87.5 → 87.4**，表中最高值来自 UniLiP-3B（**90.3**）。Looped-DiT 在其余五项领先。[论文表 1](https://arxiv.org/pdf/2609.40305v1#page=5)

![图 4，B/16 的循环数、步数、推理 FLOPs、延迟和六项均分。](/looped-dit/fig-4.png)

<p class="note-caption">图 4 · 横轴分别是单张图推理量和延迟，均使用对数刻度。蓝点表示同一 B/16 改变循环数或去噪步数得到的工作点。<a href="https://arxiv.org/pdf/2609.40305v1#page=6">论文第 6 页</a></p>

图 1 的 **4.9 倍计算量差、3.2 倍延迟差** 对应 InternVL-U 与 Looped-DiT B/16 的对比，分别是 **732 对 150 TFLOPs/图**、**2.1 对 0.65 秒/图**。表 2 会用 B/32 给出更严格的等预算对照。图 5 的几列则展示同一模型采用不同循环深度后的生成结果，可以观察健身房布局、标识文字和五只茶碗的颜色与数量如何变化。这些样例展示了逐轮修正这种行为。[论文图 1、4、5](https://arxiv.org/pdf/2609.40305v1#page=6)

![图 5，循环深度不同的 B/16 与原版 B/16、InternVL-U、Uni-CoT 的生成样例。](/looped-dit/fig-5.png)

<p class="note-caption">图 5 · 前四列比较同一模型的 1 至 4 轮，右三列是无循环同骨干、更大模型和显式 CoT 模型。<a href="https://arxiv.org/pdf/2609.40305v1#page=6">论文第 6 页</a></p>

### 3.2 同参数、同计算量对照

<p class="note-caption">表 2 · B/32 对照。训练 GFLOPs 以单样本的完整训练步计，推理 GFLOPs 以单次去噪前向计。<a href="https://arxiv.org/pdf/2609.40305v1#page=7">论文第 7 页</a></p>

![表 2，MiniT2I、加深、加宽、加深加监督和 Looped-DiT 的计算与质量对照。](/looped-dit/table-2.png)

| 对照条件 | 基线做法 | 四项均分 |
| --- | --- | ---: |
| 同参数 | 260M MiniT2I B/32，17 层各运行一次 | 55.2 |
| 近似同推理量 | Deeper，20 个互不共享的中间块，473M，267 GFLOPs | 57.7 |
| 近似同推理量 | Wider，宽度从 768 提到 1056，489M，268 GFLOPs | 58.6 |
| 同训练量与推理量 | Deeper 加深度监督，1,246 / 267 GFLOPs | 58.1 |
| Looped-DiT B/32 | 260M、32 次块应用，1,246 / 267 GFLOPs | **59.1** |

等推理量时，Looped-DiT 对最强非循环基线的优势为 **0.5 分**。训练和推理计算都对齐时，对 Deeper + DeepSup 的优势为 **1.0 分**。表 2 比较的是完整 Looped-DiT 与不同计算分配方案。要单独读注意力和中间监督各自的贡献，需看表 4–5。[论文 §3.2](https://arxiv.org/pdf/2609.40305v1#page=7)

![图 6，在同等单图 FLOPs 下比较将预算分给循环深度或去噪步数。](/looped-dit/fig-6.png)

<p class="note-caption">图 6 · 蓝色是 4 轮。两条单轮曲线分别使用同一个 looped checkpoint 和从头训练的无循环模型，通过更多采样步匹配单图 FLOPs。<a href="https://arxiv.org/pdf/2609.40305v1#page=7">论文第 7 页</a></p>

图 6 用同 checkpoint 的单轮推理控制了模型权重和训练历史。另一条基线控制了主干结构，但从一开始就无循环训练。在对应 4 轮模型 **25 至 50 个去噪步**的预算范围内，四项基准都更受益于多轮内部更新。这个结论对应图中的 B/32、采样预算和四项评测。[论文 §3.2](https://arxiv.org/pdf/2609.40305v1#page=7)

### 3.3 循环与文本 CoT

<p class="note-caption">表 3 · 分数为相对「非循环模型 + 原提示」的增益。CoT 指用 Qwen3 改写提示，Both 同时启用提示改写和循环。<a href="https://arxiv.org/pdf/2609.40305v1#page=8">论文第 8 页</a></p>

![表 3，循环与文本 CoT 的增益按均分及子任务列出。](/looped-dit/table-3.png)

CoT、Looping、Both 的四项均分增益为 **+2.1、+4.0、+5.5**。在 CoRe 的多关系子任务，循环的 **+8.3** 大于 CoT 的 **+1.2**。在 CoRe 的规则泛化子任务，CoT 的 **+22.2** 大于循环的 **+7.5**。这些子项体现了两种方法各自擅长的任务，一种反复调整图像与文本的内部表征，另一种把隐含要求写进提示。[论文 §3.2、表 3](https://arxiv.org/pdf/2609.40305v1#page=8)

## 4. 消融实验 · 深度监督、自调节注意力与提前退出

### 4.1 哪些模块推动了分数

<p class="note-caption">表 4 · B/32 逐项对照朴素循环、两种深度监督、两种注意力调节及完整组合。<a href="https://arxiv.org/pdf/2609.40305v1#page=8">论文第 8 页</a></p>

![表 4，循环、DeepSup、Gated 和 XSA 的组件消融。](/looped-dit/table-4.png)

固定四项均分，**无循环 55.2 → 朴素循环 56.2**。只有深度监督时，Exponential 到 **57.1**，Final + Mean 到 **57.5**。只有注意力调节时，Gated 到 **56.6**，XSA 到 **58.5**。完整的 Final + Mean + XSA 达到 **59.1**，CoRe 为 **44.5**。仅加 XSA 的 PRISM 单项 **54.5** 略高于完整模型的 **54.4**。[论文表 4](https://arxiv.org/pdf/2609.40305v1#page=8)

<p class="note-caption">表 8 · 深度监督增加训练步内的中间解码计算，推理 GFLOPs 按选定出口一次解码计。<a href="https://arxiv.org/pdf/2609.40305v1#page=18">论文第 18 页</a></p>

![表 8，以训练步和去噪前向分别报告成本。](/looped-dit/table-8.png)

训练开销从朴素循环的 **809** 增到加深度监督的 **1,246 GFLOPs**，推理前向同为 **267 GFLOPs**。XSA 在表中未改变报告的 GFLOPs 或参数数值。与单次前向 **146 GFLOPs** 的同参数 MiniT2I 相比，四轮模型的单步推理量依然更高。[论文表 8](https://arxiv.org/pdf/2609.40305v1#page=18)

### 4.2 深度监督改善提前退出，自适应门控分配轮数

![图 7，有无深度监督在 1 至 8 轮推理下的分数。](/looped-dit/fig-7.png)

<p class="note-caption">图 7 · 黑色虚线标出训练使用的 4 轮，水平线是无循环基线。读图时同时看 1 轮出口与超过 4 轮的区间。<a href="https://arxiv.org/pdf/2609.40305v1#page=9">论文第 9 页</a></p>

深度监督模型在第一轮已经能给出较好的结果，超出训练的四轮后分数也比无深度监督的变体稳定。这个实验支持把各轮结果当成实际可用的出口，并给按样本分配循环深度提供了基础。[论文图 7](https://arxiv.org/pdf/2609.40305v1#page=9)

![图 8，固定轮数和按样本自适应轮数的样例与性能曲线。](/looped-dit/fig-8.png)

<p class="note-caption">图 8 · 左图两条提示的自适应平均轮数分别约为 2.84 和 1.03。右图按单张图平均轮数比较固定与自适应方案。<a href="https://arxiv.org/pdf/2609.40305v1#page=9">论文第 9 页</a></p>

在平均 **1.25 轮**的低预算处，自适应方案相对高预算的性能降幅约减半。到平均 **2.70 轮**，曲线已接近较高轮数的性能平台。这里的成本横轴是平均循环轮数，论文未在图 8 报告门控方案的实测延迟。[论文 §3.3、图 8](https://arxiv.org/pdf/2609.40305v1#page=9)

### 4.3 XSA 的收益为何在循环模型中更明显

<p class="note-caption">表 5 · 在各自对照设置内启用 XSA。三组分别为同参数非循环、同计算量非循环及循环模型。<a href="https://arxiv.org/pdf/2609.40305v1#page=10">论文第 10 页</a></p>

![表 5，三个对照设置下 XSA 的均分和增益。](/looped-dit/table-5.png)

同参数非循环模型启用 XSA 后为 **55.2 → 55.1**，同计算量非循环深模型为 **58.1 → 58.8**，循环模型为 **57.5 → 59.1**。最大的增益出现在重复应用同一套块的设置中。[论文表 5](https://arxiv.org/pdf/2609.40305v1#page=10)

![图 9，位置线性探针、相对注意力更新幅度以及气球数被改坏的例子。](/looped-dit/fig-9.png)

<p class="note-caption">图 9 · 左上测图像坐标的线性可读性，右上测注意力更新范数相对残差流范数；下图比较同一去噪步上后续轮次对四个白气球的修改。<a href="https://arxiv.org/pdf/2609.40305v1#page=10">论文第 10 页</a></p>

在匹配 DeepSup 的曲线间，XSA 的相对更新范数更低，位置探针的 $R^2$ 更高，Gated 多数时候居中。下方样例第一轮已有四个气球，后续无 XSA 的分支添加了第五个，有 XSA 的分支保留了原数量。表 5 和图 9 分别给出了分数差异、特征更新和生成行为三个层面的证据。[论文 §3.3](https://arxiv.org/pdf/2609.40305v1#page=10)

::: info 结果适用范围
论文主要验证了约 260M 参数、512 像素的 MiniT2I 系列，训练只采用 6 / 5 / 6 切分与四轮。论文把逐轮修正解释为与潜在视觉推理一致的行为，机制分析主要来自坐标探针和注意力更新范数。[论文附录 A.4](https://arxiv.org/pdf/2609.40305v1#page=21)
:::

---
type: paper
tags: ['Diffusion', 'DiT', 'Flow Matching']
status: done
summary: 'To address these issues, we propose PixelDiT, a single-stage, end-to-end model that eliminates the need for the autoencoder and learns the diffusion process directly in the pixel space.'
models: ['PixelDiT']
---

# PixelDiT: Pixel Diffusion Transformers for Image Generation

- **作者**　Yongsheng Yu、Wei Xiong、Weili Nie、Yichen Sheng、Shiqiu Liu、Jiebo Luo
- **来源**　[arXiv:2511.20645v2](https://arxiv.org/abs/2511.20645v2) · [论文 PDF](https://arxiv.org/pdf/2511.20645v2)
- **精读范围**　正文 §1–5，以及附录中与 REPA、编辑保真、计算成本和训练稳定性相关的实验。

## Part 1 · 为什么回到像素空间（§1–2）

LDM 先通过自编码器把 RGB 图像压到 latent，在较短的序列上完成去噪，再用解码器还原图像。这让高分辨率训练和推理更可行。代价在编辑任务上尤其直观：原图上的小字可能经过一次 VAE 编解码就变形，编辑模型还没开始改图，原本想保留的细节已经丢了。论文在 Fig. 1(b) 把 VAE 直接重建和编辑结果并排展示，读图时可以先看墙上的字，再看自行车变成摩托车的区域。[PDF Fig. 1(b)、§4.4](https://arxiv.org/pdf/2511.20645v2#page=1)

去掉 VAE 后，扩散状态留在 RGB 像素空间。一张 $256\times256$ 的图若每个像素都是 token，就有 65,536 个位置，全局注意力会为每对位置计算交互。直接用大 patch 又会把一块区域折进一个向量，缺少专门处理逐像素变化的路径。PixelDiT 把语义和细节分给两条分支，并让像素分支只在执行全局注意力时临时压短序列。论文报告的 ImageNet 类条件生成 gFID 为 256 分辨率 **1.61**、512 分辨率 **1.81**。[正文 §1–2、Table 1–2](https://arxiv.org/pdf/2511.20645v2#page=5)

## Part 2 · 两条分支怎样协作（§3.1–3.2）

沿 Fig. 2 从左往右看，同一张带噪图像进入两条路径。上路把 $p\times p$ 个像素打成一个 patch token，整张图有 $L=(H/p)(W/p)$ 个 token。经过 DiT 后得到 $L$ 个有全局上下文的语义 token。下路用 $1\times1$ 像素嵌入，每个空间位置都保留自己的窄向量。上路输出加上时间步嵌入后，作为下路各 PiT block 的条件。最终由像素分支输出像素空间的速度预测。[PDF Fig. 2、§3.1](https://arxiv.org/pdf/2511.20645v2#page=3)

```text
带噪 RGB 图像
  ├─ p×p patch → patch DiT → 每块一个语义 token ─┐
  └─ 逐像素嵌入 → 像素 token ─────────────────→ PiT → 像素速度场
```

### 同一块里的像素怎么得到不同的更新

Fig. 3 的三个方案共享一条思路：用条件信号控制归一化后的缩放、平移和残差门控。差别在于这些参数在哪个空间粒度上生成。

| Fig. 3 | 调制参数如何分配 |
|---|---|
| A · 全局调制 | 整张图共用一套参数 |
| B · Patch-wise AdaLN | 每块有自己的条件，同一块里的像素共用参数 |
| C · Pixel-wise AdaLN | 每块的语义 token 投影成 $p^2$ 套参数，对应块内各像素 |

式 (7) 把一个 $D$ 维的语义条件投影为 $p^2\times6D_{\mathrm{pix}}$。六组来自注意力与前馈模块各自的缩放、平移和门控。这里值得记住的是，**像素之间共享语义来源，但每个位置可以有不同的调制参数**。[PDF Fig. 3、Eq. (6)–(7)](https://arxiv.org/pdf/2511.20645v2#page=4)

### 像素注意力为什么不会吃掉显存

PiT 把一块里的 $p^2$ 个像素向量展平，用可学习的线性层压成一个 token。跨块注意力在 $L$ 个紧凑 token 上执行，再通过线性层展开回逐像素更新，写回像素残差流。Fig. 2 右侧的 **Linear Compress → MHSA → Linear Expand** 都在同一个 block 内，像素残差流贯穿整个像素分支。

当 $p=16$，$256\times256$ 图像的注意力序列从 65,536 缩到 256。注意力矩阵的元素数变为原来的 $1/65{,}536$，这只描述这一项的序列开销。整模型还有投影、前馈和 patch 分支，实际前向成本要看 Table 6。[§3.2、§4.5.2，PDF pp. 4–5、8–9](https://arxiv.org/pdf/2511.20645v2#page=4)

## Part 3 · 文本怎样进模型，训练信号从哪来（§3.3–3.4、§4.1）

文生图版用冻结的 Gemma-2 把 prompt 编成文本 token，送到 **patch 分支**的 MM-DiT。图像和文本流分别做 QKV 投影，在 patch 层融合。像素分支接收融合后的语义 token 和时间条件，文本 token 不直接进入 PiT。读 Fig. 7 时，顺着文本箭头追到 patch 层，再看语义条件如何接到像素层。[§3.3、附录 Fig. 7](https://arxiv.org/pdf/2511.20645v2#page=13)

训练用两种信号。**Rectified Flow** 让模型对带噪像素图 $x_t$ 预测目标速度 $v_t$。**REPA** 让 patch 分支中间层的表示贴近冻结的 DINOv2 图像特征。DINOv2 在这里提供辅助监督，生成过程的扩散状态仍在 RGB 空间。ImageNet 设置在 patch 分支第 8 个 block 做特征对齐，权重为 0.5。[§3.4、§4.1](https://arxiv.org/pdf/2511.20645v2#page=6)

$$
\mathcal{L}=\underbrace{\mathbb{E}_{t,x,\varepsilon}\big[\lVert f_\theta(x_t,t,y)-v_t\rVert_2^2\big]}_{\mathcal{L}_{\mathrm{diff}}}+\lambda_{\mathrm{repa}}\mathcal{L}_{\mathrm{repa}}.
$$

ImageNet 的 XL 配置用 26 层 patch block 和 4 层 PiT。$512\times512$ 的结果从 $256\times256$ 训练 320 epoch 的权重继续微调 530 epoch。1.3B 文生图版以约 2600 万图文对训练，先在 $512^2$ 训练 40 万步，再在 $1024^2$ 微调 10 万步。论文默认采样步数分别为 ImageNet 100 步、文生图 25 步，比较质量和速度时要带上任务设置。[§4.1、Table 3](https://arxiv.org/pdf/2511.20645v2#page=6)

## Part 4 · 实验分别证明了什么（§4.2–4.5）

### 主结果要和对照一起读

| 设置 | PixelDiT | 同表对照 | 出处 |
|---|---|---|---|
| ImageNet 256，gFID ↓ | 1.61（320 epoch） | PixelFlow-XL 1.98、PixNerd-XL 1.93、latent RAE-XL 1.13 | Table 1 |
| ImageNet 512，gFID ↓ | 1.81 | JiT-H 1.94、PixNerd-XL 2.84、latent RAE-XL 1.13 | Table 2 |
| 文生图 512，GenEval ↑ / DPG ↑ | 0.78 / 83.7 | PixNerd 0.73 / 80.9 | Table 4 |
| 文生图 1024，GenEval ↑ / DPG ↑ | 0.74 / 83.5 | FLUX-schnell 0.71 / 84.8 | Table 4 |

PixelDiT 在表中超过多种像素模型。和 latent 模型的相对位置取决于具体指标：ImageNet 上 RAE-XL 的 gFID 更低，1024 文生图里 PixelDiT 的 GenEval 高于 FLUX-schnell、DPG 则低一些。Table 4 还报告了单张 A100、FP16 的吞吐，PixelDiT 在 512 和 1024 分别是 1.07 和 0.33 张/秒。读表时应保留各方法的训练与采样设置，避免把这个系统比较当成 VAE 的单变量消融。[Table 1–4](https://arxiv.org/pdf/2511.20645v2#page=5)

### 哪个设计解决哪道瓶颈

| ImageNet 256 消融（80 epoch） | gFID ↓ |
|---|---:|
| 像素空间 Vanilla DiT/16 | 9.84 |
| 加 RoPE、RMSNorm | 8.53 |
| 加双层结构与 patch-wise AdaLN，像素注意力不压缩 | OOM |
| 加 Pixel Token Compaction | 3.50 |
| 改为 Pixel-wise AdaLN | 2.36 |

**压缩先解决可训练性，逐像素调制再提升质量。** Table 6 里未压缩版本估计需要 82,247 GFLOPs，并在训练时 OOM，完整模型是 311 GFLOPs。把 PiT 的注意力整支删掉可降至 279 GFLOPs，但 80 epoch gFID 变为 2.56，160 epoch 则为 2.22（完整模型为 1.97）。这组结果给了保留紧凑注意力的理由。另一条重要对照来自附录 Table 11：同一架构去掉 REPA，80 epoch gFID 从 2.36 变成 6.58，说明训练侧的表征对齐也承担了相当一部分收益。[Table 5–6](https://arxiv.org/pdf/2511.20645v2#page=8) · [附录 Table 11](https://arxiv.org/pdf/2511.20645v2#page=14)

### 编辑实验把“保留细节”测到了哪一步

Fig. 1(b) 以墙上的小字说明 VAE 重建环节可能引入失真。附录 Table 14 再用 **281 对 FlowEdit 样本**做量化，用 SAM3 定位编辑框，只在框外比较编辑结果与原图。PixelDiT 的背景 MSE / SSIM 为 **0.001522 / 0.8628**，FLUX 为 0.009105 / 0.8254，SD3 为 0.004349 / 0.8400。这两个指标回答的是**背景保留程度**。要单独评价编辑指令是否完成，还需要编辑区域或指令对齐的证据。[§4.4](https://arxiv.org/pdf/2511.20645v2#page=8) · [附录 Table 14](https://arxiv.org/pdf/2511.20645v2#page=16)

## Part 5 · 取舍、局限与待追问（§5、附录 E/G/I）

- **分辨率仍然有代价。** 附录 Table 16 中，同一个 XL、$p=16$，从 $256^2$ 到 $1024^2$ 的前向估计成本从 311.19 涨到 7147.17 GFLOPs。增大 patch 能省计算，但 ImageNet 512 的附录消融里，$p=32$ 在 120 epoch 的 FID 是 3.78，$p=16$ 为 2.23。[附录 Table 13–16，PDF pp. 16–17](https://arxiv.org/pdf/2511.20645v2#page=16)
- **高分辨率像素训练仍有 loss spike。** 作者在附录 G/I 记录了较深模型和长训练里的不稳定。尝试预测干净图像再换算速度可以缓解尖峰，在本文设置中没有超过直接预测速度的效果。1.3B 文生图模型也会在手部和复杂建筑上失手。[附录 G.3、I](https://arxiv.org/pdf/2511.20645v2#page=18)
- **待验证的解释。** 我的理解是，PixelDiT 的关键取舍在于把全图交互放到较短的序列，同时给高频细节保留一条逐像素更新路径。Table 5–6 支持这两套机制在该架构里的分工。要估计单独去掉 VAE 能解释多少编辑保真收益，可以追加同预算的像素与 latent 对照，并分别记录重建、编辑目标达成和背景保留。[§4.4–4.5](https://arxiv.org/pdf/2511.20645v2#page=8)

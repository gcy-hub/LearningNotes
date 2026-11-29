---
type: paper
tags: ['Diffusion', 'DiT', 'Flow Matching']
status: reading
summary: 'To address these issues, we propose PixelDiT, a single-stage, end-to-end model that eliminates the need for the autoencoder and learns the diffusion process directly in the pixel space.'
models: ['PixelDiT']
---

# PixelDiT: Pixel Diffusion Transformers for Image Generation

> **参考来源**：[PixelDiT: Pixel Diffusion Transformers for Image Generation](https://arxiv.org/abs/2511.20645v2)（arXiv:2511.20645v2，Yongsheng Yu、Wei Xiong、Weili Nie、Yichen Sheng、Shiqiu Liu、Jiebo Luo） · [论文 PDF](https://arxiv.org/pdf/2511.20645v2) · [官方代码](https://github.com/NVlabs/PixelDiT)
>
> **精读进度**
>
> - ✅ §1 通俗理解
> - ✅ §2 方法与官方实现
> - ✅ §3 实验结果与消融

::: tip 发表信息
- **预印本首发**　2025 年 11 月 25 日（[arXiv v1](https://arxiv.org/abs/2511.20645v1)）
- **正式发表**　2026 年 6 月，[IEEE/CVF Conference on Computer Vision and Pattern Recognition（CVPR 2026）](https://openaccess.thecvf.com/content/CVPR2026/html/Yu_PixelDiT_Pixel_Diffusion_Transformers_for_Image_Generation_CVPR_2026_paper.html)，pp. 14273–14282

**BibTeX**

```bibtex
@InProceedings{Yu_2026_CVPR,
    author    = {Yu, Yongsheng and Xiong, Wei and Nie, Weili and Sheng, Yichen and Liu, Shiqiu and Luo, Jiebo},
    title     = {PixelDiT: Pixel Diffusion Transformers for Image Generation},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2026},
    pages     = {14273-14282}
}
```
:::

## 1. 通俗理解

常见的 latent diffusion 先把图像压缩成 latent，在 latent 上去噪，再解码成图像。这样能省下大量计算，但细节可能在编解码时就发生变化。论文的编辑例子里，砖墙上的小字经过 SD3 和 FLUX 的 VAE 重建后已经变形。此时编辑指令还没起作用。

![PixelDiT 论文 Fig. 1 原图。上半部分是约 1024×1024 的文生图样本，下半部分比较原图、SD3、FLUX 与 PixelDiT 把自行车换成摩托车时对墙面小字的保留效果。](/pixeldit/fig1-teaser.png)

<p class="note-caption">图 1 · 先看下排放大的墙面文字，再看车辆是否按指令改变。上排展示 PixelDiT 直接在像素空间生成的文生图样本。<a href="https://arxiv.org/pdf/2511.20645v2#page=1">论文原图</a></p>

PixelDiT 直接在 RGB 图上加噪和去噪。它先把带噪图切成小块，用 patch 分支判断整张图的大体结构，再把这些信息交给 pixel 分支逐像素更新。逐像素处理并不要求让每个像素都和全图像素算注意力。像素分支在计算全局注意力前把每块压成一个 token，算完再展开结果。

::: info 全局交互按块算，最后的更新落到像素
Patch 分支给出每块的语义上下文。Pixel 分支用这份上下文调节块里各个位置，并保留从输入到输出的逐像素残差路径。
:::

## 2. 方法与官方实现

以下 Python 代码为 NVlabs 官方实现节选，链接固定到提交 `f7d7c35`。[代码许可（NSCLv1）](/pixeldit/LICENSE.txt)

![论文 Fig. 2。左侧展示输入同时进入 DiT 与 PiT，右侧展示 PiT 中逐像素调制和压缩注意力的计算路径。](/pixeldit/fig2-architecture.png)

<p class="note-caption">图 2 · 左侧从带噪图像分别追踪 patch token 和像素 token。右侧沿 Linear Compress、MHSA 和 Linear Expand 追到像素残差。<a href="https://arxiv.org/pdf/2511.20645v2#page=3">论文原图</a></p>

### 2.1 Patch DiT 生成语义条件

以 ImageNet-256 的 PixelDiT-XL 为例，设 batch 里只有一张 RGB 图。模型采用边长 16 的 patch，patch 分支宽度为 1152，共 26 层。像素分支每个位置宽 16，共 4 层。两条分支从同一张带噪图像出发。代码先跑完整个 patch 分支，再把最终语义条件交给每一层 PiT。[论文 Table 3、§4.5.3](https://arxiv.org/pdf/2511.20645v2#page=6)

<p class="note-caption">形状示例 · ImageNet-256 的 PixelDiT-XL，batch size 为 1。</p>

| 张量 | 一张 256×256 图的形状 | 位置含义 |
| --- | --- | --- |
| 输入 $x_t$ | `[1, 3, 256, 256]` | 每个空间位置有三个带噪 RGB 值 |
| `x_patches` | `[1, 256, 768]` | 每个 token 包含 $16\times16\times3$ 个原始值 |
| `s`（patch 分支输出） | `[1, 256, 1152]` | 每块一个已融合全图上下文的语义向量 |
| `x_pixels`（PiT 输入） | `[256, 256, 16]` | 第一维枚举 256 个 patch，第二维枚举块内的 256 个像素 |

对 $B\times C\times H\times W$ 的带噪图像，`unfold` 以相同的窗口大小和步幅 $p$ 取出不重叠的 patch，形成 $L=(H/p)(W/p)$ 个 token。`s_embedder` 将每块映射到宽度 $D$。类别与时间步嵌入共同调节 patch blocks，其中注意力在这些 patch 上计算全图关系。最后的语义 token 还会加上时间步嵌入，供 PiT 使用。论文 §3.1 把这一条件简写成 $s_N+t$，实际代码接着用了 SiLU。[官方 `PixDiT.forward`](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/pixeldit_c2i.py#L249-L263)

```python
x_patches = torch.nn.functional.unfold(x, kernel_size=self.patch_size, stride=self.patch_size).transpose(1, 2)
t_emb = self.t_embedder(t.view(-1)).view(B, -1, self.hidden_size)
y_emb = self.y_embedder(y).view(B, 1, self.hidden_size)
c = nn.functional.silu(t_emb + y_emb)
if s is None:
    s = self.s_embedder(x_patches)
    for block in self.patch_blocks:
        s = block(s, c, pos, mask)
    s = nn.functional.silu(t_emb + s)
```

`c` 形状为 `[B, 1, D]`，同一张图的 patch 共用这份类别和时间调制，通过广播作用到各位置。各 patch 有自己的输入内容和 2D RoPE 位置，经过全局注意力后仍按位置输出语义向量。传给 PiT 时，`s_cond` 重排为 `[B*L, D]`，与像素分支第一维的 patch 顺序对齐。[官方 `AugmentedDiTBlock.forward`](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/pixeldit_c2i.py#L22-L38)

### 2.2 Pixel-wise AdaLN ★★★★

像素分支将每个 RGB 像素映射为一个 $D_{\rm pix}$ 维向量，再按 patch 重排为 `[B*L, p², D_pix]`。[官方 `PixelTokenEmbedder.forward`](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/pixeldit_c2i.py#L74-L92)

```python
x = inputs.permute(0, 2, 3, 1).contiguous()
x = self.proj(x)
if self.use_pixel_abs_pos:
    pos_full = self._fetch_pixel_pos_image(H, W, inputs.device, inputs.dtype)
    pos_full = pos_full.view(H, W, self.hidden_size_output)
    x = x + pos_full.unsqueeze(0)
x = x.view(B, Hs, patch_size, Ws, patch_size, self.hidden_size_output)
x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
x = x.view(B * Hs * Ws, P2, self.hidden_size_output)
```

同一块只有一个语义 token，`adaLN_modulation` 将它投影成 `p²` 组参数。代码中的 `BL` 是 $B\times L$，`P2` 是 $p^2$。论文 Fig. 3(C) 对应下面的六参数路径。注意力和 MLP 各有一组缩放、平移和残差门控。<mark class="hl-key">同一块的像素共享语义来源，各位置可以得到不同的调制。</mark> [官方 `PiTBlock.forward`](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/pixeldit_c2i.py#L145-L153)

```python
n_mod = 4 if self.adaln_post_modulation else 6
cond_params = self.adaLN_modulation(s_cond).view(BL, P2, n_mod * self.pixel_dim)
if self.adaln_post_modulation:
    scale1, shift1, scale2, shift2 = torch.chunk(cond_params, 4, dim=-1)
    x_norm = self.norm1(x)
else:
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = torch.chunk(cond_params, 6, dim=-1)
    x_norm = apply_adaln(self.norm1(x), shift_msa, scale_msa)
```

在六参数路径中，每块的 1152 维语义向量经线性层产生 `[256, 96]` 的调制参数，其中 $96=6\times16$。每个像素的六组向量分给注意力与 MLP。以注意力为例，先对像素向量做 RMSNorm，然后逐通道施加 `norm(x) * (1 + scale) + shift`，得到 `x_norm`。注意力结果展开后，再由同一像素的 `gate_msa` 控制写回幅度。

![论文 Fig. 3。比较全图共享参数、每块共享参数和每个像素使用独立调制参数。](/pixeldit/fig3-adaln.png)

<p class="note-caption">图 3 · 看右侧参数网格。B 在同一个块内重复同一套参数。C 的参数在块内也会变化。<a href="https://arxiv.org/pdf/2511.20645v2#page=4">论文原图</a></p>

### 2.3 Pixel Token Compaction ★★★★

<mark class="hl-trick">每块先展平再线性压缩，在 patch 序列上做全局注意力，最后线性展开回逐像素更新。</mark> `x_comp` 形状为 `[B, L, attn_dim]`，所以 $256\times256$、$p=16$ 时，全局注意力只处理 256 个序列位置。展开后恢复 `[B*L, p², D_pix]`，六参数路径用 `gate_msa` 将更新加回原像素残差。最后一层将每个像素的向量投影回通道数，`fold` 将各块拼回图像形状，供速度预测损失使用。 [官方压缩与展开](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/pixeldit_c2i.py#L154-L168) · [官方输出投影](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/pixeldit_c2i.py#L262-L272)

```python
x_flat = x_norm.view(BL, P2 * self.pixel_dim)
x_comp = self.compress_to_attn(x_flat).view(B, L, self.attn_dim)
pos_comp = self._fetch_pos(Hs, Ws, x.device)
attn_out = self.attn(x_comp, pos_comp, mask)
attn_flat = self.expand_from_attn(attn_out.view(B * L, self.attn_dim))
attn_exp = attn_flat.view(BL, P2, self.pixel_dim)
```

这一段的形状依次是 `[256, 256, 16]` → `[256, 4096]` → `[1, 256, 1152]` → `[256, 256, 16]`。压缩层把一块内的空间位置和通道一起投影。注意力的 2D RoPE 使用 `16×16` 的 patch 网格。展开层为每个像素输出一个 16 维更新向量。

```python
x = x + gate_msa * attn_exp
mlp_out = self.mlp(apply_adaln(self.norm2(x), shift_mlp, scale_mlp))
x = x + gate_mlp * mlp_out
```

这三行把跨块信息写回像素，再在每个像素上应用同一个 MLP。残差 `x` 始终保留逐像素形状。压缩与展开只发生在注意力支路。以本例的序列长度计算，注意力矩阵每个头的元素数从 $65{,}536^2$ 降到 $256^2$。整网的成本还包含线性投影、MLP 和 patch 分支，论文报告的 GFLOPs 见表 6。[官方像素残差更新](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/pixeldit_c2i.py#L154-L168)

### 2.4 文本条件如何进入双层网络

文生图版用冻结的 Gemma-2 编码 prompt。MM-DiT 在 patch 分支给图像和文本各自做 QKV 投影，再把 Q、K、V 分别拼成联合序列做注意力。经过这层交互的图像语义 token 再调节像素分支，PiT 接收的是融合后的语义与时间条件。 [官方 `MMDiTJointAttention.forward`](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/pixeldit_t2i.py#L60-L95) · [官方文生图前向](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/pixeldit_t2i.py#L286-L309)

```python
q_joint = torch.cat([qy, qx], dim=2)
k_joint = torch.cat([ky, kx], dim=2)
v_joint = torch.cat([vy, vx], dim=2)

out_joint = F.scaled_dot_product_attention(q_joint, k_joint, v_joint, dropout_p=0.0, attn_mask=attn_mask)
```

拼接沿序列维发生。输出的前 `Ny` 个位置归文本流，余下 `Nx` 个归图像流。两者分别通过自己的输出投影，进入下一个 MM-DiT block。图像的第 $i$ 个 patch 在吸收文本信息后，仍对应原图第 $i$ 块的像素，因此可以直接复用 PiT 的调制路径。[官方联合注意力输出切分](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/pixdit_core/pixeldit_t2i.py#L82-L95)

![论文 Fig. 7。文本与图像 token 在 patch 层做联合注意力，图像语义 token 再调制 PiT。](/pixeldit/fig7-text-to-image.png)

<p class="note-caption">图 7 · 文本 token 在 patch 层与图像 token 交互。流入 PiT 的条件来自图像语义 token。<a href="https://arxiv.org/pdf/2511.20645v2#page=13">论文原图</a></p>

### 2.5 Rectified Flow 与 REPA ★★★

**Rectified Flow** 在 RGB 空间沿噪声到干净图像的线性路径构造 $x_t$，并监督模型预测路径速度。官方 `LinearScheduler` 用 $\alpha=t$、$\sigma=1-t$，因此在该约定下目标速度是干净图像减噪声。 [官方调度器](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/c2i/src/diffusion.py#L52-L63) · [官方目标构造](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/c2i/src/diffusion.py#L461-L471)

```python
x_t = alpha * x + noise * sigma
v_t = dalpha * x + dsigma * noise
```

**REPA** 从 patch 分支的指定层取表示，投影并对齐空间尺寸后，与冻结 DINOv2 从干净图像提取的特征做余弦对齐。训练损失是速度回归加上加权的对齐损失。论文的 ImageNet XL 设置在 patch 分支第 8 个 block 用 $\lambda_{\rm REPA}=0.5$。 [论文 §3.4–4.1](https://arxiv.org/pdf/2511.20645v2#page=6) · [官方 `REPATrainer`](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/c2i/src/diffusion.py#L473-L511)

```python
cos_sim = torch.nn.functional.cosine_similarity(src_feature, dst_feature, dim=-1)
cos_loss = 1 - cos_sim

weight = self.loss_weight_fn(alpha, sigma)
fm_loss = weight * (out - v_t) ** 2
out = dict(
    fm_loss=fm_loss.mean(),
    cos_loss=cos_loss.mean(),
    loss=fm_loss.mean() + self.feat_loss_weight * cos_loss.mean(),
)
```

带噪图 `x_t` 进入 PixelDiT，最终返回与 RGB 形状相同的速度场，与 `v_t` 计算回归损失。这次前向也通过 hook 取出中间层的 patch token。干净图像走冻结的 DINOv2，为同一张图提供特征目标，调用放在 `torch.no_grad()` 内。速度损失经输出层传回两条分支。余弦对齐损失沿特征投影直接传回被 hook 的 patch 层及其上游。[官方训练前向与损失](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/c2i/src/diffusion.py#L469-L511)

## 3. 实验结果与消融

### 3.1 类条件生成与文生图

<p class="note-caption">表 1–2 · ImageNet 类条件生成，选列来自论文 Table 1–2。gFID 与 sFID 越低越好，IS 越高越好。<a href="https://arxiv.org/pdf/2511.20645v2#page=5">论文原表</a></p>

| 分辨率 | 方法 | gFID ↓ | sFID ↓ | IS ↑ |
| --- | --- | ---: | ---: | ---: |
| 256 | PixelFlow-XL | 1.98 | 5.83 | 282.1 |
| 256 | PixNerd-XL | 1.93 | — | 298.0 |
| 256 | EPG-XXL/16 | 1.81 | — | 294.6 |
| 256 | PixelDiT-XL，80 epoch | 2.36 | 5.11 | 282.3 |
| 256 | **PixelDiT-XL，320 epoch** | **1.61** | 4.68 | 292.7 |
| 256 | RAE-XL（latent） | 1.13 | — | 262.6 |
| 512 | PixNerd-XL | 2.84 | 5.95 | 245.6 |
| 512 | JiT-H | 1.94 | — | 309.1 |
| 512 | **PixelDiT** | **1.81** | 5.61 | 278.6 |
| 512 | RAE-XL（latent） | 1.13 | — | 259.6 |

PixelDiT 的 gFID 优于表中多种像素空间基线，RAE-XL 的 gFID 仍更低。PixelDiT 的 512 结果来自 256 分辨率的 320-epoch checkpoint，再微调 530 epoch。[论文 §4.1–4.2](https://arxiv.org/pdf/2511.20645v2#page=6)

<p class="note-caption">表 4 · 文生图主结果选列。吞吐为单张 A100、FP16 下的样本数／秒。<a href="https://arxiv.org/pdf/2511.20645v2#page=7">论文原表</a></p>

| 分辨率 | 方法 | GenEval ↑ | DPG ↑ | 速度 ↑ |
| --- | --- | ---: | ---: | ---: |
| 512 | PixelFlow | 0.60 | 77.9 | 0.05 |
| 512 | PixNerd | 0.73 | 80.9 | 1.04 |
| 512 | **PixelDiT-T2I** | **0.78** | **83.7** | 1.07 |
| 1024 | SDXL | 0.55 | 74.7 | 0.15 |
| 1024 | FLUX-schnell | 0.71 | 84.8 | 0.50 |
| 1024 | **PixelDiT-T2I** | **0.74** | 83.5 | 0.33 |

### 3.2 编辑时背景能保留多少

<p class="note-caption">表 14 · 281 对 FlowEdit 样本。用 SAM3 定位编辑框，只在框外计算背景 MSE 和 SSIM。<a href="https://arxiv.org/pdf/2511.20645v2#page=16">论文原表</a></p>

| 方法 | 背景 MSE ↓ | 背景 SSIM ↑ |
| --- | ---: | ---: |
| FLUX | 0.009105 | 0.8254 |
| SD3 | 0.004349 | 0.8400 |
| **PixelDiT** | **0.001522** | **0.8628** |

::: warning 这组数字只评估编辑框外
这组指标衡量背景保留。编辑目标是否完成，需要读 Fig. 1(b) 的编辑区域或用指令对齐指标另行评估。
:::

### 3.3 架构与训练消融 ★★★★

<p class="note-caption">表 5 · ImageNet 256 的累进架构消融，均摘取 80 epoch 行。<a href="https://arxiv.org/pdf/2511.20645v2#page=8">论文原表</a></p>

| 配置 | gFID ↓ |
| --- | ---: |
| Vanilla DiT/16 | 9.84 |
| ＋ RoPE、RMSNorm | 8.53 |
| ＋ 双层结构与 patch-wise AdaLN，未压缩像素注意力 | OOM |
| ＋ Pixel Token Compaction | 3.50 |
| 改用 Pixel-wise AdaLN | **2.36** |

<p class="note-caption">表 6 · 同为 ImageNet 256，比较压缩和像素分支注意力的计算成本与收敛结果。<a href="https://arxiv.org/pdf/2511.20645v2#page=9">论文原表</a></p>

| 配置 | GFLOPs | 80 epoch FID ↓ | 160 epoch FID ↓ |
| --- | ---: | ---: | ---: |
| PixelDiT-XL | 311 | **2.36** | **1.97** |
| 去掉 Pixel Token Compaction | 82,247 | OOM | OOM |
| 去掉像素分支注意力 | 279 | 2.56 | 2.22 |

<p class="note-caption">表 11、13 · REPA 和 patch 大小是两个独立消融。分别在 ImageNet 256 和 ImageNet 512 上比较。<a href="https://arxiv.org/pdf/2511.20645v2#page=14">REPA 原表</a> · <a href="https://arxiv.org/pdf/2511.20645v2#page=16">patch 大小原表</a></p>

| 比较 | 配置 | 80 epoch FID ↓ | 后续 FID ↓ |
| --- | --- | ---: | ---: |
| REPA，256 | 有 REPA | **2.36** | **1.97**（160 epoch） |
| REPA，256 | 无 REPA | 6.58 | 4.33（160 epoch） |
| Patch 大小，512 | $p=16$ | **2.97** | **2.23**（120 epoch） |
| Patch 大小，512 | $p=32$ | 4.66 | 3.78（120 epoch） |

Fig. 5(b) 固定 $p=16$，在 20 万步比较模型容量。B、L、XL 的 gFID 分别为 15.1、4.95、2.95。Fig. 5(a) 则显示，缩小 patch 对小模型的收敛帮助更大，XL 的 $p=8$ 和 $p=16$ 最终都接近 2.0。[论文 Fig. 5、§4.5.3](https://arxiv.org/pdf/2511.20645v2#page=8)

::: tip 一句话总结
压缩使像素分支的全局注意力能够训练，逐像素调制与 REPA 分别改善了架构消融和训练目标消融中的 FID。
:::

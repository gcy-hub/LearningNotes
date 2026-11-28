---
type: paper
tags: ['Diffusion', 'DiT']
status: reading
summary: 'To address these issues, we propose PixelDiT, a single-stage, end-to-end model that eliminates the need for the autoencoder and learns the diffusion process directly in the pixel space.'
models: ['PixelDiT']
---

# PixelDiT: Pixel Diffusion Transformers for Image Generation

- **作者**：Yongsheng Yu、Wei Xiong、Weili Nie、Yichen Sheng、Shiqiu Liu、Jiebo Luo
- **论文**：[arXiv:2511.20645](https://arxiv.org/abs/2511.20645)

PixelDiT 去掉预训练自编码器，在像素空间直接端到端学习扩散过程。模型采用两级 Transformer：patch-level DiT 捕捉全局语义，pixel-level DiT 细化局部纹理。

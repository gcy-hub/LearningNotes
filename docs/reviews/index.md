# 📅 研习复盘与周报时光机 (Review & Synthesis)

> 本模块用于沉淀每周或特定周期的**高维学术复盘**。由 AI Agent（Claude Code / DeepSeek 等）自动扫描当前周期更新的笔记、提取核心公式与实验结论，把分散的知识点串联为真正的学术综述。

---

## 🌟 历史周报归档

<NoteList folder="reviews" />

---

## 🤖 如何让 Agent 为你自动生成复盘周报？

你不需要自己动手摘抄汇总，在终端中直接对你的 Agent 说：

> 🗣️ **向 Agent 下达指令示例**：
> - *“帮我复盘本周的所有笔记，总结核心收获，生成本周研习周报。”*
> - *“总结我今天记录的所有推导，在 docs/reviews/ 下生成一篇今日研习小结。”*

Agent 将依据 [`.agent/specs/review-summary.md`](/guide/) 规范，提取核心公式、归纳跨模态启发，并在 `docs/reviews/` 下生成对应周报。

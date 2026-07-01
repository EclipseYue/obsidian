# Lab 05: Deep Learning Systems

## 目标

从系统层建立性能分析框架，而不是只看单个算子。

## 建议扩展方向

1. 比较 fused 和 unfused 的中间结果写回次数
2. 记录 eager 与 lazy 两种执行方式的差异
3. 模拟 buffer reuse
4. 观察 activation checkpointing 的时间和内存权衡

## 推荐记录模板

- 场景描述
- 输入规模
- 中间 tensor 数量
- kernel 次数
- memory peak
- 最终结论

## 学习重点

- 系统问题往往不是单点问题
- memory 和 execution strategy 经常比纯算力更关键

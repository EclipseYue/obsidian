# 深度学习系统：从“会用框架”到“理解框架为什么这样设计”

## 为什么这部分重要

很多人能写模型，但一讨论系统层问题就只会说：

- 显存不够
- 速度不够快
- compile 有时快有时慢

而深度学习系统这部分，正是在解释这些现象背后的结构原因。

## 这章必须掌握什么

### 1. operator fusion

多个操作如果能合并：

- kernel launch 变少
- 中间张量落地次数变少
- 内存带宽压力变小

这通常是 compile 系统的重要收益来源。

### 2. memory optimization

系统层最重要的问题之一不是“能不能算”，而是“能不能在有限内存下高效地算”。

典型主题包括：

- activation 保存与释放
- buffer reuse
- in-place 策略
- recomputation tradeoff

### 3. lazy execution

lazy execution 的核心思想是：

- 不急着立刻执行
- 先积累图，再统一优化和调度

它的好处是有更大的优化空间，代价是实现复杂度和调试成本增加。

## 学习时要建立的直觉

### 直觉 1：系统优化经常比单点优化更值钱

不是某个 kernel 快 5%，而是整个执行链路减少了大量中间开销。

### 直觉 2：性能瓶颈要分层看

至少分三层：

- 图层：有没有多余算子、可不可以 fusion
- kernel 层：launch 和并行组织是否合理
- memory 层：访存和 buffer 生命周期是否合理

## 推荐实验

看 `labs/05-dl-systems/README.md`。

后续可以把它扩成一组小实验：

- unfused vs fused 的访存对比
- eager vs lazy 的执行对比
- activation checkpointing 的内存/时间权衡

## 学习完成标准

- 能用系统视角解释为什么 compile 可能提速。
- 能解释 memory optimization 为什么经常和 autograd 绑在一起。
- 能理解 lazy execution 在优化空间和调试体验上的取舍。

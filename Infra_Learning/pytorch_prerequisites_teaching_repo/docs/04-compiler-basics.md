# 编译器基础：看懂 compile 的钥匙

## 为什么 PyTorch compile 会卡住很多人

因为大家熟悉的是“执行模型”，不熟悉的是“表示模型”。

一旦进入 `torch.compile` 相关内容，讨论就会变成：

- graph
- IR
- lowering
- fusion

如果这些词没有建立稳固语义，就很容易感觉“每个词都懂，但拼起来完全不懂”。

## 这章必须掌握什么

### 1. IR

IR 是中间表示。

你可以把它理解成：

- 比 Python 代码更适合分析
- 比机器码更保留结构信息
- 方便做优化、变换和 lowering

对 PyTorch 来说，IR 的价值在于：

- 把动态图中的操作抽出来
- 用更可分析的形式表达依赖和算子

### 2. graph lowering

lowering 的本质是：

把一个高层表示改写为另一个更贴近目标执行的表示。

例如：

- 从高层图到更底层算子图
- 从框架级表示到更适合 codegen 的表示

### 3. fusion

fusion 的目标通常有两个：

- 减少 kernel 数量
- 减少中间内存读写

它并不是总能提升性能，但在许多 elementwise 或局部可组合场景里很关键。

## 学习时要建立的直觉

### 直觉 1：compile 不是“把 Python 变快”这么简单

它是在找一个更适合目标硬件执行的程序表示。

### 直觉 2：优化前先要“抓住结构”

没有 IR，就很难系统性做分析和 rewrite。

## 推荐实验

看 `labs/04-compiler/README.md`。

这个目录当前先放实验设计，不急着塞进复杂实现。推荐后续逐步加：

- expression tree
- graph rewrite
- dead code elimination
- 简单 fusion 原型

## 学习完成标准

- 能说清 IR 为什么存在。
- 能解释 lowering 是跨抽象层变换，不只是“翻译语法”。
- 能理解 fusion 的主要收益通常来自更少的 launch 和更少的访存。

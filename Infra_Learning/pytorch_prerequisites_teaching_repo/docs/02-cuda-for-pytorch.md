# CUDA：至少能读 kernel

## 为什么要学到“能读”

PyTorch 很多性能问题最后都会落到 CUDA 执行层：

- kernel launch 是否合理
- 线程组织是否匹配数据布局
- global memory 访问是否连续
- 有没有不必要的 memory traffic

如果完全不懂 CUDA，就很难判断问题到底发生在模型、框架还是 kernel。

## 这章必须掌握什么

### 1. kernel launch

你要知道：

- host 端如何发起 kernel
- grid / block 的基本关系
- 一个线程通常如何映射到一个元素或一段数据

关键问题：

- 为什么 block 大小会影响性能。
- 为什么有些 kernel 看起来代码很短，但 launch 配置非常关键。

### 2. memory layout

重点是：

- global memory
- shared memory

你要理解：

- global memory 容量大，但延迟高
- shared memory 更快，但容量小，需要协作使用

在 PyTorch 视角下最重要的不是“记概念”，而是理解：

- 访存模式常常决定性能上限。
- fusion 的价值之一是减少中间结果写回 global memory。

### 3. warp / block

必须建立线程执行模型的基本感觉：

- warp 是硬件调度的重要粒度
- block 是线程协作和 shared memory 共享的基本单位

你要能回答：

- 为什么分支发散会有代价。
- 为什么不同 shape 的张量在同一个 kernel 上表现不同。

## 学习时要建立的直觉

### 直觉 1：GPU 优化经常是在优化“搬运”，不只是优化“计算”

很多算子并不是算不动，而是搬数据太贵。

### 直觉 2：同一个数学表达式，不同 kernel 写法性能可能差很多

所以后面的 compile、fusion、lowering 才有价值，它们经常在为更好的执行形态服务。

## 推荐实验

看 `labs/02-cuda/vector_add.cu`。

这个样例很基础，但它适合训练三件事：

- 看懂 launch 语法
- 理解 thread index 如何映射数据索引
- 理解 host/device 内存流转的最小路径

## 学习完成标准

- 能读懂一个向量加法 kernel。
- 能解释 grid、block、thread 的关系。
- 能说出 global memory 和 shared memory 的区别。
- 能理解为什么 memory access pattern 会影响算子速度。

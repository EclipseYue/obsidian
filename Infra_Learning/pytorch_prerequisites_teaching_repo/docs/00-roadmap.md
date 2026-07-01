# 路线总览

## 为什么先学这些，再学 PyTorch

很多人学 PyTorch 会有一种错觉：

“我会写训练脚本，所以我已经懂 PyTorch 了。”

但一旦开始看源码，通常会卡在三个地方：

- 看不懂 C++ 和模板。
- 看不懂 CUDA kernel 和并行执行模型。
- 知道 backward 会算梯度，但不知道 graph 是怎么组织和传播的。

进一步看 `torch.compile` 时，还会继续卡在：

- 不理解 IR 是什么。
- 不理解 graph lowering/fusion 为什么能提速。
- 不理解深度学习系统为什么总在讨论 memory、schedule、lazy execution。

所以正确顺序不是“直接硬啃 PyTorch 源码”，而是先补它依赖的语言、运行时和系统抽象。

## 按重要性排序的前置知识

### 1. 必备，不然直接卡死

#### 1.1 C++

重点不是“会写算法题”，而是能读现代 C++ 工程代码。

必须掌握：

- 模板 `template`
- RAII
- 智能指针
- dispatch pattern

它们在 PyTorch 里的意义：

- 模板：支撑泛型 tensor/operator 代码。
- RAII：管理 tensor storage、锁、guard、临时资源。
- 智能指针：管理对象生命周期，尤其是共享对象和 graph 节点。
- dispatch pattern：决定同一个算子最后落到 CPU、CUDA、Autograd 还是其他后端实现。

#### 1.2 CUDA

目标不是成为 CUDA 专家，而是至少能读懂 kernel。

必须掌握：

- kernel launch
- memory layout：global/shared memory
- warp / block

它们在 PyTorch 里的意义：

- 为什么同一个算子不同 shape 性能差很多。
- 为什么 memory access pattern 经常比纯算力更关键。
- 为什么 fusion 往往能减少 memory traffic。

#### 1.3 自动微分

这是 PyTorch 的核心理论底盘。

必须掌握：

- 反向传播
- computational graph

它们在 PyTorch 里的意义：

- 明白 `requires_grad`、`grad_fn`、leaf tensor 到底在表示什么。
- 明白 backward 不是“神秘黑盒”，而是图上的链式法则传播。

### 2. 进阶，决定你能不能看懂 compile

#### 2.1 编译器基础

必须掌握：

- IR
- graph lowering
- fusion

它们在 PyTorch 里的意义：

- `torch.compile` 做的不是“魔法优化”，而是把动态图转成更适合优化和执行的表示。
- lowering 本质上是在不同抽象层之间搬运和改写图。

#### 2.2 深度学习系统

必须掌握：

- operator fusion
- memory optimization
- lazy execution

它们在 PyTorch 里的意义：

- 解释为什么系统层优化经常比单个 kernel 优化更有收益。
- 解释为什么 compile/runtime 设计会深度影响训练吞吐。

#### 2.3 Python C++ 绑定

重点是 `pybind11`。

它在 PyTorch 里的意义：

- 让你理解 Python API 和底层 C++ 实现怎么接起来。
- 让你能自己写 extension，把自定义逻辑接进 PyTorch。

## 推荐学习节奏

### 阶段 1：建立阅读能力

- 先看 `01-cpp-for-pytorch.md`
- 再看 `02-cuda-for-pytorch.md`
- 再看 `03-autograd.md`

完成标准：

- 能看懂一个简单 C++ dispatch 示例。
- 能解释一个简单 CUDA kernel 的线程组织。
- 能手写一个 mini autograd 示例。

### 阶段 2：建立系统视角

- 看 `04-compiler-basics.md`
- 看 `05-dl-systems.md`

完成标准：

- 知道 graph rewrite / lowering / fusion 的目标分别是什么。
- 能用“计算量、访存、调度”三种视角解释性能。

### 阶段 3：建立扩展能力

- 看 `06-pybind11.md`
- 尝试自己写 Python 调 C++ 的最小例子

完成标准：

- 知道 extension 的最短链路是什么。
- 知道从 Python 到 C++ 再到 kernel 的调用路径大概长什么样。

## 读源码时的映射关系

当你回去读 PyTorch 源码时，可以带着这张脑图：

- C++：看类型系统、对象生命周期、dispatcher
- CUDA：看 kernel、TensorIterator、launch config
- 自动微分：看 graph node、saved tensors、backward engine
- 编译器：看 FX graph、AOT、Inductor lowering
- 深度学习系统：看 fusion、buffer reuse、execution planning
- pybind11：看 Python exposed API 和 extension binding

如果这六块打通，看 PyTorch 就不再是“看天书”，而是“看一个大型工程系统怎么把这些知识拼起来”。

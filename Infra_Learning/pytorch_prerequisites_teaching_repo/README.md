# PyTorch Prerequisites Teaching Repo

这个教学仓库面向一个明确目标：

先吃透 PyTorch 需要的前置知识，再回头看 PyTorch 源码、dispatch、autograd、compile 和 extension 机制。

它不是一本“百科全书”，而是一套可学习、可实验、可追加样例、可长期迭代的训练路径。

## 你会得到什么

- 一条按重要性排序的学习路线，而不是平铺知识点。
- 每个主题对应的讲解文档，强调“为什么它和 PyTorch 强相关”。
- 每个主题对应的 `labs/` 实验目录，方便后续补充代码、截图、性能对比和 debug 记录。
- 一套从“能读代码”到“能改代码”再到“能扩展 PyTorch”的成长结构。

## 学习顺序

### 第一层：必备，不然直接卡住

1. C++
2. CUDA
3. 自动微分

### 第二层：进阶，决定你能不能真正看懂 compile

4. 编译器基础
5. 深度学习系统
6. Python C++ 绑定（pybind11）

## 目录结构

```text
.
├── README.md
├── docs/
│   ├── 00-roadmap.md
│   ├── 01-cpp-for-pytorch.md
│   ├── 02-cuda-for-pytorch.md
│   ├── 03-autograd.md
│   ├── 04-compiler-basics.md
│   ├── 05-dl-systems.md
│   ├── 06-pybind11.md
│   └── 07-iteration-guide.md
└── labs/
    ├── 01-cpp/
    │   ├── README.md
    │   └── dispatch_demo.cpp
    ├── 02-cuda/
    │   ├── README.md
    │   └── vector_add.cu
    ├── 03-autograd/
    │   ├── README.md
    │   └── micrograd_demo.py
    ├── 04-compiler/
    │   └── README.md
    ├── 05-dl-systems/
    │   └── README.md
    └── 06-pybind11/
        └── README.md
```

## 怎么用这个仓库

### 用法 1：纯学习

按 `docs/00-roadmap.md` 读完总路线，然后从 `01` 到 `06` 依次推进。

### 用法 2：边学边实验

每看完一章，就进入对应的 `labs/`，自己补全代码、打印结果、记录问题。

### 用法 3：为看 PyTorch 源码做准备

读文档时，把每一章映射到 PyTorch 中的典型位置：

- C++ -> Tensor/ATen/c10/dispatcher
- CUDA -> CUDA kernel / TensorIterator / memory access
- 自动微分 -> autograd engine / graph / backward
- 编译器基础 -> FX / AOTAutograd / Inductor / lowering
- 深度学习系统 -> fusion / memory planning / execution strategy
- pybind11 -> Python API 到 C++ extension 的桥

## 推荐学习目标

### 第一阶段：能读

- 能读 C++ 模板和智能指针
- 能看懂简单 CUDA kernel
- 能手写一个 mini autograd

### 第二阶段：能定位

- 遇到 PyTorch 某个算子，知道它可能经过哪些层
- 知道 dispatcher、autograd、compile 分别在解决什么问题

### 第三阶段：能做实验

- 能自己写一个小 extension
- 能做一个简单 fusion 或 graph rewrite 的原型
- 能分析一个性能问题到底是 kernel、memory 还是 graph 层的问题

## 后续迭代建议

可以继续往这个仓库里加：

- 每章配套习题
- 更贴近 PyTorch 的源码阅读索引
- benchmark 脚本
- 常见面试题和源码题
- 从 easy issue 出发的源码练习路径

具体扩展方式见 `docs/07-iteration-guide.md`。

这个仓库现在先把“骨架 + 核心讲解 + 最小实验样例”搭起来，适合作为后续长期迭代的基础。

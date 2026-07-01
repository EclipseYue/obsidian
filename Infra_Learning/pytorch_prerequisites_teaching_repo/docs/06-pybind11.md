# pybind11：Python 和 C++ 之间的桥

## 为什么这块值得单独学

PyTorch 用户大多数工作都在 Python 层，但性能关键路径和很多底层扩展都在 C++/CUDA 层。

要把两边连起来，最实用的一条路径就是：

- Python
- C++ extension
- pybind11

## 这章必须掌握什么

### 1. 基本绑定概念

你需要理解：

- 如何暴露一个 C++ 函数给 Python
- Python 参数如何映射到 C++ 参数
- 返回值如何回到 Python

### 2. 为什么它和 PyTorch 强相关

它能帮助你：

- 理解很多 Python API 背后怎么接到底层实现
- 写自己的 C++ extension
- 逐步过渡到自定义 operator 或自定义后端实验

### 3. 学习时要注意什么

重点不是背 API，而是打通这条认知链：

- Python 前端发起调用
- 绑定层做参数转换和函数暴露
- C++ 实现真正工作
- 结果回到 Python

## 学习时要建立的直觉

### 直觉 1：很多“框架能力”其实都依赖边界层设计

边界层做得好，Python 易用性和底层性能才能兼得。

### 直觉 2：extension 是理解框架架构的捷径

你自己写一遍，往往比只读源码更容易建立整体感觉。

## 推荐实验

看 `labs/06-pybind11/README.md`。

后续建议补充：

- 一个最小 `add(a, b)` 绑定
- 一个接收 tensor 的 extension
- 一个把 C++ 逻辑封成 Python 模块的例子

## 学习完成标准

- 能解释 pybind11 的职责。
- 知道 Python/C++ 边界发生了什么。
- 知道 extension 是怎样接入实验链路的。

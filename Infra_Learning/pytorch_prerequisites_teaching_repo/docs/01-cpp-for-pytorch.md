# C++：为了读懂 PyTorch，而不是为了刷题

## 为什么 C++ 是第一优先级

PyTorch 的核心运行时、tensor 抽象、dispatcher、autograd 的很多关键逻辑都在 C++ 里。

如果你看 C++ 的心智模式还停留在：

- `class` + `new/delete`
- 看不懂模板
- 不熟悉对象生命周期

那读 PyTorch 基本会寸步难行。

## 这章必须掌握什么

### 1. 模板 `template`

PyTorch 大量使用模板来表达“同一种逻辑支持多种 dtype / device / policy”。

你需要看懂：

- 函数模板
- 类模板
- 模板特化
	- ```
	  template <>
		bool zero<bool>() {
		    return false;
		}
	  ```
- 类型推导
	- 推导

为什么重要：

- 同一套 operator 实现经常面向多种数据类型。
- 泛型写法能减少重复代码，但阅读门槛会提高。

### 2. RAII

RAII 的核心是：

资源获取即初始化，资源释放绑定对象生命周期。

guard

使用其析构机制

必须是栈对象 MyGuard g;

你需要理解：

- 构造函数获取资源
- 析构函数释放资源
- 为什么异常发生时 RAII 特别重要

为什么 PyTorch 依赖它：

- 锁和 guard 需要可靠释放。
- 临时切换 device/stream/grad mode 需要自动恢复。
- 底层资源对象的生存期需要稳定管理。

### 3. 智能指针

重点理解：

- `std::unique_ptr` 独占所有权 实现state
- `std::shared_ptr` 可以被引用 实现node‘s graph
- `std::weak_ptr` 用于观察 解决循环引用

为什么重要：

- autograd graph node 这类对象通常不是简单栈对象。
- 多个组件共享对象时，要明确谁拥有生命周期。

### 4. dispatch pattern

这是理解 PyTorch operator 路由的关键。

一个高频问题是：

“为什么我调用同一个 API，最后能走到不同设备、不同后端、不同 autograd 逻辑？”

答案就是 dispatch。

你需要理解：

- 根据输入类型/设备/上下文路由到不同实现
- 接口与实现分离
- 注册机制和查表式分发思路

## 学习时要建立的直觉

### 直觉 1：PyTorch 不是一个“单函数库”

它更像一个多后端、多 dtype、多层抽象共享同一接口的大系统。

### 直觉 2：C++ 在这里不是炫技，而是在做工程约束管理

- 模板负责泛型
- RAII 负责资源安全
- 智能指针负责生命周期
- dispatch 负责可扩展路由

## 推荐实验

看 `labs/01-cpp/dispatch_demo.cpp`。

这个样例没有复刻 PyTorch 全部 dispatcher，只做一件事：

- 用最小代码演示“同一个前端调用，根据 device 路由到不同实现”。

如果你能把这个例子吃透，再回头看 PyTorch 的 dispatcher，理解成本会大幅下降。

## 学习完成标准

- 能解释为什么 RAII 比手写 `new/delete` 稳定。
- 能说清 `unique_ptr` 和 `shared_ptr` 的差别。
- 能看懂一个模板函数和一个简单模板类。
- 能理解“前端算子接口”和“后端实现”的分离。

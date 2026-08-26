
```text
c10 解决“设备如何存在和运行”
ATen 解决“Tensor 和算子如何表达、分发、执行”
torch 解决“如何给 Python 用户使用”
DLC 是在这三层分别接入的一个设备后端
```

整体调用链大致是：

```text
Python:
torch.empty(..., device="dlc")
torch.add(x, y)

        ↓

Torch C++ / Python 绑定层
torch/csrc/dlc

        ↓

PyTorch Dispatcher
aten::add + DLC DispatchKey

        ↓

ATen DLC 后端
aten/src/ATen/dlc
aten/src/ATen/native/dlc

        ↓

C10 DLC 设备基础层
c10/dlc

        ↓

DLC Runtime / Driver / Hardware
```

---

# 一、标准 PyTorch 的整体结构

## 1. `c10`：底层基础库

目录：

```text
c10/
```

`c10` 是 PyTorch 最底层的公共基础库。它尽量不依赖高层 Tensor 算子。

主要内容：

```text
c10/core/
├── Device
├── DeviceType
├── DispatchKey
├── TensorImpl
├── StorageImpl
├── Allocator
├── Stream
└── Generator

c10/util/
├── 类型工具
├── 异常
├── intrusive_ptr
├── Optional
└── 基础容器
```

它负责描述：

- 设备是什么；
- 当前设备是什么；
- Tensor 底层实现是什么；
- 内存如何分配；
- stream 如何表示；
- generator 如何表示；
- 算子应该分发到哪个后端。

例如：

```cpp
c10::Device
c10::DeviceType
c10::DispatchKey
c10::Allocator
c10::Stream
c10::GeneratorImpl
```

可以把 `c10` 理解成：

> PyTorch 的设备、内存、类型和调度基础设施。

---

## 2. `ATen`：Tensor 和算子库

目录：

```text
aten/
aten/src/ATen/
```

ATen 是 PyTorch 的核心 Tensor 库。

它负责：

- `Tensor`；
- Tensor 创建；
- Tensor 运算；
- size/stride/storage；
- dtype；
- 算子声明；
- backend dispatch；
- autograd 需要的底层算子接口。

### Tensor 的几层对象

用户看到的是：

```cpp
at::Tensor
```

它本质上是一个智能指针，内部指向：

```cpp
c10::TensorImpl
```

`TensorImpl` 保存：

```text
dtype
device
sizes
strides
storage_offset
DispatchKeySet
Storage
```

Storage 再指向实际内存：

```text
Tensor
  ↓
TensorImpl
  ↓
StorageImpl
  ↓
DataPtr
  ↓
CPU/GPU/DLC memory
```

所以 Tensor 的“形状”和“实际内存”是分开的：

```text
sizes/strides       逻辑视图
Storage/DataPtr     物理内存
```

---

## 3. `aten/src/ATen/native`：算子实现

目录：

```text
aten/src/ATen/native/
```

这里放 PyTorch 原生算子的具体实现，例如：

```text
BinaryOps.cpp
TensorShape.cpp
ReduceOps.cpp
LinearAlgebra.cpp
```

典型算子：

```python
torch.add(x, y)
torch.sum(x)
torch.reshape(x, ...)
torch.matmul(x, y)
```

它们通常有一个统一 schema，声明在：

```text
aten/src/ATen/native/native_functions.yaml
```

例如 schema 描述了：

```text
算子名
输入参数
输出参数
inplace/out 变体
是否支持 autograd
```

标准 PyTorch 的代码生成器 `torchgen` 根据这些 schema 生成：

```text
算子 C++ 声明
算子 wrapper
Dispatcher 注册代码
Autograd 代码
每算子头文件
```

---

## 4. `aten/src/ATen/ops`：生成的算子接口

目录：

```text
aten/src/ATen/ops/
```

这里大量文件是自动生成的，通常不是人工实现 kernel 的地方。

例如：

```text
aten/src/ATen/ops/add.h
aten/src/ATen/ops/add_native.h
aten/src/ATen/ops/add_compositeexplicitautograd_dispatch.h
```

它们主要提供：

```cpp
at::add(...)
at::_ops::add_Tensor::call(...)
```

以及不同 dispatch 路径使用的声明。

要注意：

```text
ATen/ops        更偏“生成的算子接口”
ATen/native     更偏“手写的通用算子实现”
```

---

## 5. `DispatchKey` 和 Dispatcher

PyTorch 不会在 Python 层写一大串：

```python
if tensor.device == "cpu":
    ...
elif tensor.device == "cuda":
    ...
```

而是使用 Dispatcher。

一次算子调用：

```python
torch.add(x, y)
```

会对应一个 operator schema：

```text
aten::add
```

Dispatcher 根据输入 Tensor 的 `DispatchKeySet` 选择实现：

```text
CPU Tensor       → CPU
CUDA Tensor      → CUDA
DLC Tensor       → DLC
Autograd Tensor  → Autograd
Functionalize    → Functionalize
```

伪代码：

```text
aten::add
    ↓
检查输入 Tensor 的 DispatchKeySet
    ↓
选择最高优先级 DispatchKey
    ↓
调用对应 backend kernel
```

DLC 后端使用：

```text
DispatchKey::DLC
```

因此 DLC Tensor 的关键不是 Python 类型，而是它的：

```text
device type + DispatchKeySet
```

---

# 二、DLC 在 PyTorch 中增加了哪些层

DLC 不是只增加一个算子目录，而是同时接入：

```text
c10
ATen
ATen native
torch/csrc
torch/dlc
构建系统
代码生成
```

对应结构：

```text
c10/dlc/
    DLC 设备基础设施

aten/src/ATen/dlc/
    DLC Tensor、Storage、Graph、RNG、copy 等 ATen 适配

aten/src/ATen/native/dlc/
    大量 DLC 算子的具体 kernel

torch/csrc/dlc/
    C++ 到 Python 的绑定

torch/dlc/
    Python 用户 API
```

---

# 三、`c10/dlc`：DLC 的设备基础层

目录：

```text
c10/dlc/
```

这里不应该放具体的 `add`、`relu`、`matmul` 算子逻辑，而是负责设备运行所需的基础能力。

## 1. 设备和 runtime

主要文件：

```text
DLCFunctions.cpp/.h
DLCDeviceContextManager.cpp/.h
DLCMiscFunctions.cpp/.h
driver_api.cpp/.h
```

负责封装 DLC runtime：

```text
获取设备数量
设置当前设备
设备同步
设备属性
runtime 初始化
底层 driver 调用
```

上层 ATen 代码可以调用：

```cpp
c10::dlc::current_device()
c10::dlc::set_device(...)
c10::dlc::getCurrentDLCStream()
```

而不需要每次直接操作底层 DLC driver API。

---

## 2. Stream

主要文件：

```text
c10/dlc/DLCStream.cpp
c10/dlc/DLCStream.h
```

stream 可以理解为设备上的任务队列：

```text
stream:
  kernel A → copy B → kernel C
```

同一个 stream 内任务按顺序执行。

DLC 算子启动时，一般会把工作提交到当前 stream：

```cpp
c10::dlc::getCurrentDLCStream()
```

---

## 3. Device Guard

主要文件：

```text
c10/dlc/DLCGuard.cpp
c10/dlc/DLCGuard.h
c10/dlc/impl/DLCGuardImpl.cpp
```

它负责临时切换当前设备：

```cpp
c10::OptionalDeviceGuard guard(device);
```

例如在 device 1 上创建 Tensor 或执行 copy 时，先确保当前设备正确。

---

## 4. Allocator

主要文件：

```text
DLCAllocator.cpp/.h
DLCDeviceCachingAllocator.cpp/.h
DLCCachingAllocator.cpp/.h
DLCMallocAsyncAllocator.cpp
DLCAllocatorConfig.cpp/.h
```

负责 DLC device memory：

```text
分配
释放
缓存
统计
内存池
异步分配
Graph 专用 memory pool
```

普通分配路径可以理解成：

```text
at::empty(...)
    ↓
DLC Tensor 创建
    ↓
DLC allocator
    ↓
dlcMalloc / caching allocator
```

Caching allocator 的意义是：

```text
Tensor 释放
    ↓
不一定立刻 dlcFree
    ↓
放入缓存
    ↓
后续分配复用
```

这样可以减少频繁申请和释放设备内存的开销。

---

## 5. Event

主要文件：

```text
c10/dlc/DLCFunctions.cpp
aten/src/ATen/dlc/DLCEvent.h
torch/csrc/dlc/Event.cpp
```

Event 是设备执行进度的标记：

```text
stream:
  kernel A → record event E → kernel B
```

其他 stream 可以等待：

```text
wait E
```

Event 被用于：

- stream 间同步；
- allocator 判断内存是否仍在使用；
- host-device 异步 copy；
- 计算耗时；
- Graph capture；
- caching allocator 回收。

---

# 四、`aten/src/ATen/dlc`：DLC 的 Tensor 和框架适配层

这个目录是 DLC 后端的核心框架层：

```text
aten/src/ATen/dlc/
```

它关注的是：

```text
PyTorch Tensor 如何成为 DLC Tensor
DLC Tensor 如何分配、复制和调整
DLC 算子如何启动
DLC Graph 如何工作
DLC RNG 如何工作
```

---

## 1. DLC Tensor 创建

主要文件：

```text
EmptyTensor.cpp
EmptyTensor.h
DLCStorageImpl.h
DLCTensorImpl.h
```

创建一个 DLC Tensor 时，需要：

```text
创建 DLC storage
设置 DLC device
设置 data pointer
设置 sizes/strides
设置 DispatchKey
```

逻辑结构：

```text
at::empty(..., DeviceType::DLC)
    ↓
DLC empty 实现
    ↓
DLCStorageImpl
    ↓
DLC allocator
    ↓
DLCTensorImpl
    ↓
at::Tensor
```

---

## 2. `DLCTensorImpl`

文件：

```text
aten/src/ATen/dlc/DLCTensorImpl.h
```

它继承自：

```cpp
c10::TensorImpl
```

作用是保存 DLC Tensor 的特殊行为，例如：

```text
DLC layout
DLC dim0/dim1
padding
物理存储大小
DLC contiguous 判断
resize
```

普通 PyTorch 只关注：

```text
sizes
strides
storage_offset
```

DLC 还要关注：

```text
dlc_layout_
dlc_dim0_
dlc_dim1_
dlc_dim0_padded_
dlc_size_bytes_
```

因此：

```text
逻辑 Tensor shape
不一定等于
DLC 物理内存布局
```

---

## 3. `DLCStorageImpl`

文件：

```text
aten/src/ATen/dlc/DLCStorageImpl.h
```

它保存 DLC 设备内存的相关元数据。

可以把它理解成：

```text
StorageImpl
    +
DLC 专用物理布局描述
```

DLC 硬件可能要求：

```text
对齐
padding
二维物理布局
特殊 layout
```

所以底层实际分配空间可能大于逻辑 Tensor 所需空间。

---

## 4. Tensor copy 和 kernel launch

主要文件：

```text
DLCKernelLaunch.cpp
DLCKernelLaunch.h
```

这个文件负责：

- 构造 DLC kernel 参数；
- 启动 DLC 自定义 kernel；
- Tensor copy；
- reshape copy；
- slice copy；
- expand copy；
- strided copy；
- permute copy；
- CPU fallback；
- layout 和 offset 处理。

典型启动：

```cpp
auto k = at::dlc::KernelDesc();
k.input(src);
k.output(dst);
k.scalar(value);
k.launch("custom_kernel");
```

对于复杂 Tensor view：

```text
非连续 Tensor
    ↓
分析 stride/offset
    ↓
生成 copy plan
    ↓
必要时 materialize contiguous
    ↓
启动 DLC kernel
    ↓
写回目标 Tensor
```

这部分是“PyTorch Tensor 语义”和“DLC kernel 参数约束”之间的适配层。

---

## 5. ATen 算子 kernel

例如：

```text
CdistKernel.cpp
CdistBackwardKernel.cpp
```

它们是具体算子与 DLC 的连接。

以 `cdist` backward 为例：

```text
aten::_cdist_backward
    ↓
cdist_backward_stub
    ↓
DLC kernel implementation
    ↓
custom_cdist_backward
```

如果 dtype 不支持 DLC：

```text
DLC kernel 不支持
    ↓
Tensor 拷贝到 CPU
    ↓
调用 CPU _cdist_backward
    ↓
结果返回
```

---

# 五、`aten/src/ATen/native/dlc`：具体算子 kernel 层

这是你目录示意中最重要的一层：

```text
aten/src/ATen/native/dlc/
```

这里放的是大量 DLC 算子的具体实现。

例如当前仓库中有：

```text
Activation.cxx
BinaryOps.cpp
BinaryOpsKernel.cxx
Blas.cxx
Copy.cpp
Dropout.cxx
LinearAlgebra.cpp
Normalization.cpp
ReduceOps.cpp
SoftMax.cxx
TensorFactories.cpp
TensorShape.cpp
UnaryOps.cpp
```

可以把它理解为：

```text
aten/src/ATen/dlc/
    DLC 后端框架和工具

aten/src/ATen/native/dlc/
    DLC 具体算子实现
```

## `.cpp` 和 `.cxx` 大致区别

这个仓库中两种后缀混用，不能单纯认为语义不同，但通常可以粗略理解：

```text
.cpp
    更像 ATen native wrapper、注册、通用 C++ 逻辑

.cxx
    更像 DLC kernel 适配、设备侧执行或特定实现
```

实际需要看每个文件和 CMake。构建文件已经把它们分别收集：

```cmake
file(GLOB_RECURSE native_dlc_cpp "native/dlc/*.cpp")
file(GLOB native_dlc_cxx "native/dlc/*.cxx")
```

这些文件最终被加入 ATen DLC 构建目标。

一个算子典型结构是：

```text
aten/src/ATen/native/xxx
    ↓
xxx_stub
    ↓
aten/src/ATen/native/dlc/xxx.cpp
    ↓
DLC kernel / DLC runtime
```

例如标准 ATen 代码可能定义 dispatch stub：

```cpp
DECLARE_DISPATCH(...)
```

DLC 文件再注册：

```cpp
REGISTER_DLC_DISPATCH(...)
```

或者实现对应的 backend kernel。

---

# 六、标准算子从 Python 到 DLC 的完整路径

以：

```python
y = torch.add(x, z)
```

为例。

## 第一步：Python API

Python 代码最终调用 C++ operator：

```text
torch.add
```

对应 schema：

```text
aten::add
```

schema 来源：

```text
aten/src/ATen/native/native_functions.yaml
```

---

## 第二步：Dispatcher

Dispatcher 查看 `x`、`z` 的 DispatchKeySet：

```text
x.device = DLC
x.DispatchKeySet 包含 DLC
```

于是选择：

```text
DispatchKey::DLC
```

---

## 第三步：DLC backend wrapper

进入 DLC backend 的 `add` 注册实现。

这个注册可能由 PyTorch 代码生成完成，也可能由 DLC 侧生成/注册。

构建相关位置：

```text
aten/src/ATen/CMakeLists.txt
cmake/Codegen.cmake
```

---

## 第四步：DLC native kernel

进入：

```text
aten/src/ATen/native/dlc/BinaryOps.cpp
aten/src/ATen/native/dlc/BinaryOpsKernel.cxx
```

这些文件完成：

```text
shape 检查
dtype 检查
输出分配
参数准备
启动设备计算
```

---

## 第五步：提交当前 stream

最终把 kernel 放入：

```cpp
at::dlc::getCurrentDLCStream()
```

此时 Python 线程通常只是完成了“提交”，设备可能还在异步执行。

---

## 第六步：结果 Tensor

返回一个由：

```text
DLCStorageImpl
DLCTensorImpl
```

组成的 DLC Tensor。

---

# 七、DLC 的异步执行机制

DLC 和 CUDA 一样，很多操作是异步的。

```python
y = torch.add(x, z)
```

并不一定意味着 CPU 等设备完全计算完。

更接近：

```text
CPU:
  构造参数
  把 kernel 放进 stream
  返回 Tensor

DLC:
  按 stream 顺序执行 kernel
```

只有在以下场景可能同步：

```python
y.cpu()
y.item()
torch.dlc.synchronize()
event.synchronize()
```

因此 DLC 代码经常需要处理：

```text
stream
event
non_blocking
allocator 生命周期
```

---

# 八、Pinned Host Memory

主要文件：

```text
aten/src/ATen/dlc/CachingHostAllocator.cpp
aten/src/ATen/dlc/PinnedMemoryAllocator.cpp
```

CPU 内存如果要高效地异步传到设备，通常需要 pinned/page-locked memory。

普通流程：

```text
CPU pageable memory
    ↓
可能需要临时拷贝
    ↓
DLC memory
```

Pinned memory：

```text
CPU pinned memory
    ↓ 异步 copy
DLC memory
```

缓存分配器的逻辑是：

```text
free host block
    ↓
如果 stream 上还有异步 copy
    ↓
记录 event
    ↓
event 完成后才能复用
```

否则会出现：

```text
旧 copy 还没读完
内存已经被新 Tensor 改写
```

这会造成数据错误。

---

# 九、DLC Graph

主要文件：

```text
aten/src/ATen/dlc/DLCGraph.cpp
aten/src/ATen/dlc/DLCGraph.h
torch/csrc/dlc/Graph.cpp
torch/dlc/graphs.py
```

Graph 是提前录制的一组设备操作。

普通执行：

```text
CPU 提交 A
CPU 提交 B
CPU 提交 C
```

Graph 执行：

```text
第一次：
  capture A → B → C

之后：
  replay 整个 Graph
```

流程：

```cpp
graph.capture_begin();

执行 DLC 算子;

graph.capture_end();

graph.replay();
```

DLC Graph 同时要协调：

```text
DLC Runtime Graph
DLC allocator memory pool
DLC RNG
stream capture status
```

所以 Graph 不是简单的一个容器，而是：

```text
操作录制
+
内存池管理
+
随机数状态管理
+
stream 约束
```

---

# 十、DLC RNG 和 Philox

主要文件：

```text
aten/src/ATen/dlc/DLCGeneratorImpl.h
aten/src/ATen/dlc/DLCGeneratorImpl.cpp
aten/src/ATen/dlc/PhiloxDlcState.h
```

随机数状态可以简化为：

```text
seed + offset
```

其中：

```text
seed
    决定随机序列

Philox offset
    决定当前使用到随机序列的哪个位置
```

一个随机 kernel 执行前：

```text
读取旧 offset
推进 offset
把旧 offset 给当前 kernel
```

这样不同 kernel 使用不同随机数区间。

Graph capture 还要保证每次 replay 使用新的区间：

```text
第 1 次 replay：offset [0, N)
第 2 次 replay：offset [N, 2N)
第 3 次 replay：offset [2N, 3N)
```

---

# 十一、`torch/csrc/dlc` 和 `torch/dlc`

## `torch/csrc/dlc`

这是 C++ 到 Python 的绑定层：

```text
torch/csrc/dlc/Stream.cpp
torch/csrc/dlc/Event.cpp
torch/csrc/dlc/Graph.cpp
torch/csrc/dlc/Module.cpp
```

例如：

```cpp
struct THDLCPStream : THPStream {
  at::dlc::DLCStream dlc_stream;
};
```

它把：

```cpp
c10::dlc::DLCStream
```

包装成 Python 可用对象。

---

## `torch/dlc`

这是用户侧 Python API：

```text
torch/dlc/__init__.py
torch/dlc/streams.py
torch/dlc/graphs.py
torch/dlc/memory.py
torch/dlc/random.py
```

用户写：

```python
torch.dlc.Stream()
torch.dlc.Event()
torch.dlc.DLCGraph()
torch.dlc.synchronize()
```

调用链：

```text
torch.dlc.Stream()
    ↓
torch/csrc/dlc/Stream.cpp
    ↓
c10::dlc::DLCStream
    ↓
DLC Runtime stream
```

---

# 十二、DLC 代码的三种重要类型

读代码时，可以先判断一个文件属于哪种类型。

## 1. 设备基础设施

位置：

```text
c10/dlc/
```

关键词：

```text
device
stream
allocator
event
guard
driver
runtime
```

例如：

```text
DLCStream
DLCAllocator
DLCGuard
DLCFunctions
```

## 2. ATen 后端框架

位置：

```text
aten/src/ATen/dlc/
```

关键词：

```text
TensorImpl
StorageImpl
Graph
Generator
copy
empty
kernel launch
```

例如：

```text
DLCTensorImpl
DLCStorageImpl
DLCGraph
DLCGeneratorImpl
DLCKernelLaunch
```

## 3. 具体算子 kernel

位置：

```text
aten/src/ATen/native/dlc/
```

关键词：

```text
add
activation
reduce
linear algebra
dropout
normalization
softmax
```

---

# 十三、最重要的机制之间如何配合

## Tensor 创建

```text
at::empty
    ↓
DLC Tensor factory
    ↓
DLCStorageImpl
    ↓
c10::dlc allocator
    ↓
DLC device memory
```

## 算子执行

```text
torch.add
    ↓
aten::add
    ↓
Dispatcher
    ↓
DLC dispatch
    ↓
ATen native DLC kernel
    ↓
current DLC stream
```

## 异步 copy

```text
Tensor.copy_
    ↓
DLC copy implementation
    ↓
current stream
    ↓
event / allocator record
    ↓
确保内存不会提前复用
```

## Graph

```text
capture_begin
    ↓
stream capture
    ↓
allocator 使用 Graph memory pool
    ↓
capture_end
    ↓
instantiate
    ↓
replay
```

## RNG

```text
DLCGeneratorImpl
    ↓
seed + Philox offset
    ↓
随机算子获取 offset
    ↓
Graph replay 时整体推进 offset
```

---

# 十四、建议的阅读顺序

你是从 PyTorch 简单应用开始学习，建议不要一上来读所有 2000 个算子文件。

推荐顺序：

## 第一阶段：先理解标准 PyTorch

1. `c10/core/Device.h`
2. `c10/core/DispatchKey.h`
3. `c10/core/TensorImpl.h`
4. `aten/src/ATen/core/TensorBody.h`
5. `aten/src/ATen/native/native_functions.yaml`
6. `aten/src/ATen/ops/`
7. Dispatcher 相关代码

目标是理解：

```text
Tensor 是什么
schema 是什么
Dispatcher 如何选后端
```

## 第二阶段：理解 DLC 基础层

1. [`c10/dlc/DLCStream.h`](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch/c10/dlc/DLCStream.h)
2. [`c10/dlc/DLCAllocator.h`](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch/c10/dlc/DLCAllocator.h)
3. [`c10/dlc/DLCGuard.h`](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch/c10/dlc/DLCGuard.h)
4. [`c10/dlc/DLCFunctions.h`](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch/c10/dlc/DLCFunctions.h)

目标是理解：

```text
DLC 设备如何切换、分配内存、创建 stream
```

## 第三阶段：理解 DLC Tensor

1. [`aten/src/ATen/dlc/DLCStorageImpl.h`](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch/aten/src/ATen/dlc/DLCStorageImpl.h)
2. [`aten/src/ATen/dlc/DLCTensorImpl.h`](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch/aten/src/ATen/dlc/DLCTensorImpl.h)
3. `aten/src/ATen/dlc/EmptyTensor.cpp`
4. `aten/src/ATen/dlc/DLCKernelLaunch.cpp`

目标是理解：

```text
DLC Tensor 如何创建
DLC 物理布局和普通 Tensor 有何不同
```

## 第四阶段：理解一个简单算子

建议选择：

```text
aten/src/ATen/native/dlc/BinaryOps.cpp
```

或：

```text
aten/src/ATen/dlc/CdistKernel.cpp
```

沿着：

```text
schema
    ↓
stub
    ↓
DLC registration
    ↓
kernel implementation
    ↓
stream launch
```

完整读一遍。

## 第五阶段：再看高级机制

顺序建议：

```text
Caching allocator
    ↓
Event
    ↓
Pinned host memory
    ↓
Graph
    ↓
Generator / Philox RNG
```

---

# 十五、最终地图

```text
PyTorch Python API
        │
        ▼
torch/csrc
Python 与 C++ 绑定
        │
        ▼
Dispatcher
aten::operator + DispatchKey
        │
        ▼
ATen
├── Tensor / TensorImpl
├── Storage
├── native operator schema
├── generated ops API
└── backend dispatch
        │
        ├── CPU
        ├── CUDA
        └── DLC
              │
              ├── aten/src/ATen/dlc
              │     ├── DLCTensorImpl
              │     ├── DLCStorageImpl
              │     ├── EmptyTensor
              │     ├── KernelLaunch
              │     ├── Graph
              │     └── Generator
              │
              ├── aten/src/ATen/native/dlc
              │     └── 具体 DLC 算子 kernel
              │
              └── c10/dlc
                    ├── Device
                    ├── Stream
                    ├── Event
                    ├── Allocator
                    ├── Guard
                    └── Runtime API
                              │
                              ▼
                       DLC Runtime / Hardware
```

最重要的认知是：

```text
c10/dlc 不是算子实现，而是 DLC 设备基础设施；
ATen/dlc 不是所有算子，而是 DLC Tensor 和执行框架；
ATen/native/dlc 才是大量具体算子 kernel；
torch/csrc/dlc 和 torch/dlc 负责让 Python 能调用这些能力。
```

当你阅读任意一个 DLC 文件时，可以先问三个问题：

```text
它是在描述设备？
它是在管理 Tensor/Storage/stream/Graph？
还是在实现一个具体算子？
```

通常这样就能快速判断它应该属于：

```text
c10/dlc
ATen/dlc
ATen/native/dlc
torch/csrc/dlc
torch/dlc
```



 请举一个简单的计算例子，结合dlc的python api dispatcher backend wapper native kernel以及
  stream memory allocator，通过追溯具体文件的具体代码，讲解这一流程，以及某算子的定义codegen
  下发到kernel的细致过程


下面用一个最简单的例子贯穿：

```python
import torch

x = torch.tensor([1.0, 2.0], device="dlc")
z = torch.tensor([10.0, 20.0], device="dlc")

y = torch.add(x, z)
```

逻辑结果是：

```text
y = [11.0, 22.0]
```

整体路径可以概括为：

```text
Python torch.add
    ↓
ATen generated operator API
    ↓
Dispatcher
    ↓
DLC backend wrapper
    ↓
structured_add_out_dlc::impl
    ↓
aten/src/ATen/native/dlc/BinaryOps.cpp
    ↓
KernelDesc
    ↓
DLC runtime / custom_foreach_add_tensor
    ↓
当前 DLC stream
    ↓
DLC 设备 kernel
```

同时，输出 Tensor 的内存路径是：

```text
输出 Tensor 创建
    ↓
DLCTensorImpl
    ↓
DLCStorageImpl
    ↓
DLC allocator
    ↓
缓存 block 或 dlcMalloc
```

## 1. Python API 层

用户代码：

```python
y = torch.add(x, z)
```

`torch.add` 通常不是直接调用 `torch/dlc` 中的某个 Python 函数。它最终通过 PyTorch 的标准 operator 机制进入 ATen。

生成文件：

[add.h](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch/build/aten/src/ATen/ops/add.h:25)

其中有类似代码：

```cpp
inline at::Tensor add(
    const at::Tensor& self,
    const at::Tensor& other,
    const at::Scalar& alpha) {
  return at::_ops::add_Tensor::call(self, other, alpha);
}
```

这里的 `at::_ops::add_Tensor::call(...)` 是 codegen 生成的 C++ operator API。

它仍然没有执行加法，只是把调用交给 Dispatcher。

## 2. 算子定义：native_functions.yaml

标准算子 schema 位于：

[native_functions.yaml](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch/aten/src/ATen/native/native_functions.yaml:965)

```yaml
- func: add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
  structured_delegate: add.out
  variants: function, method
```

`add.out` 的定义大约在：

[native_functions.yaml](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch/aten/src/ATen/native/native_functions.yaml:1001)

```yaml
- func: add.out(
    Tensor self,
    Tensor other,
    *,
    Scalar alpha=1,
    Tensor(a!) out
  ) -> Tensor(a!)
  structured: True
  structured_inherits: TensorIteratorBase
  dispatch:
    DLC: add_out_dlc
```

这里有两个关键点。

第一，`add.Tensor` 委托给 `add.out`：

```text
add.Tensor
    ↓ structured_delegate
add.out
```

第二，`add.out` 对 DLC 后端指定了：

```text
DLC: add_out_dlc
```

意思是：当输入 Tensor 的 DispatchKey 是 `DLC` 时，调用名为 `add_out_dlc` 的实现。

## 3. codegen 生成了什么

执行 PyTorch codegen 后，会生成几类代码。

### 3.1 生成 operator API

文件：

[add.h](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch/build/aten/src/ATen/ops/add.h:25)

生成：

```cpp
at::_ops::add_Tensor::call(...)
```

它是 ATen C++ 侧的统一调用入口。

### 3.2 生成 DLC native 声明

文件：

[add_native.h](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch/build/aten/src/ATen/ops/add_native.h:25)

其中声明类似：

```cpp
struct TORCH_API structured_add_out_dlc
    : public at::meta::structured_add_Tensor {
  ...
};
```

这个结构体是 codegen 为 structured operator 生成的基类/接口。

### 3.3 生成 DLC Dispatcher wrapper

文件：

[RegisterDLC.cpp](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch/build/aten/src/ATen/RegisterDLC.cpp:2369)

核心代码类似：

```cpp
struct structured_add_out_dlc_functional
    : public at::native::structured_add_out_dlc {
  void set_output_strided(...) override {
    outputs_[output_idx] = create_out(sizes, strides, options);
  }

  std::array<Tensor, 1> outputs_;
};
```

真正的 wrapper：

```cpp
at::Tensor wrapper_DLC_add_Tensor(
    const at::Tensor& self,
    const at::Tensor& other,
    const at::Scalar& alpha) {
  structured_add_out_dlc_functional op;

  op.meta(self, other, alpha);
  op.impl(self, other, alpha, op.outputs_[0]);

  return std::move(op.outputs_[0]);
}
```

这里分成两个阶段：

```text
op.meta(...)
    ↓
计算输出 shape、dtype、stride、device

op.impl(...)
    ↓
真正执行 DLC 加法
```

最后，生成代码把 wrapper 注册给 Dispatcher：

[RegisterDLC.cpp](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch/build/aten/src/ATen/RegisterDLC.cpp:29314)

```cpp
m.impl("add.Tensor", TORCH_FN(wrapper_DLC_add_Tensor));
m.impl("add.out", TORCH_FN(wrapper_DLC_add_out_out));
m.impl("add_.Tensor", TORCH_FN(wrapper_DLC_add__Tensor));
```

因此，Dispatcher 的实际关系是：

```text
DispatchKey::DLC
    + aten::add.Tensor
    ↓
wrapper_DLC_add_Tensor
```

## 4. 输出 Tensor 如何分配内存

`wrapper_DLC_add_Tensor` 中的：

```cpp
op.meta(self, other, alpha);
```

会计算输出尺寸。对于本例：

```text
self.size()  = [2]
other.size() = [2]
out.size()   = [2]
out.dtype()  = float
out.device() = DLC
```

随后 `set_output_strided()` 调用 `create_out(...)` 创建输出 Tensor。

DLC Tensor 创建逻辑位于：

[EmptyTensor.cpp](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch/aten/src/ATen/dlc/EmptyTensor.cpp:12)

核心代码：

```cpp
at::globalContext().lazyInitDLC();

const auto device = device_or_default(device_opt);
const DeviceGuard device_guard(device);

auto* allocator = at::dlc::getDLCDeviceAllocator();
```

然后计算 DLC 特有的存储大小：

```cpp
auto dlc_storage_size =
    compute_storage_nbytes_contiguous_dlc(
        size,
        dtype,
        memory_format_opt.value_or(MemoryFormat::Contiguous),
        min_usage);
```

DLC 设备内存可能有 padding，例如最低维需要按照硬件要求对齐。因此：

```text
PyTorch 逻辑大小
    不一定等于
DLC 实际申请的物理大小
```

接着创建 `DLCStorageImpl`：

[EmptyTensor.cpp](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch/aten/src/ATen/dlc/EmptyTensor.cpp:70)

```cpp
auto storage_impl = c10::make_intrusive<DLCStorageImpl>(
    ...,
    allocator,
    true,
    dlc_storage_size);
```

再创建 DLC TensorImpl：

```cpp
auto tensor = detail::make_tensor_base<DLCTensorImpl>(
    std::move(c10::Storage(storage_impl)),
    ks,
    scalarTypeToTypeMeta(dtype));
```

其中 DispatchKey 是：

```cpp
constexpr c10::DispatchKeySet ks(
    c10::DispatchKey::DLC);
```

因此，一个 DLC Tensor 的内部结构大致是：

```text
Tensor
  ↓
DLCTensorImpl
  ↓
DLCStorageImpl
  ↓
DataPtr
  ↓
DLC device memory
```

### allocator 的作用

DLC allocator 位于：

[DLCCachingAllocator.cpp](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch/c10/dlc/DLCCachingAllocator.cpp:3588)

其 `allocate` 逻辑会结合当前 stream：

```cpp
DLCStream stream = dlc::getCurrentDLCStream(device);
```

当缓存中有合适的 block 时：

```text
直接复用缓存 block
```

否则：

```text
调用 dlcMalloc
```

代码中可以看到：

```cpp
C10_DLC_CHECK(dlcMalloc(&devPtr, size));
```

所以 allocator 不执行加法，它只负责：

```text
申请内存
缓存内存
复用内存
释放内存
记录 stream 相关的生命周期
```

## 5. Dispatcher 进入 DLC native 实现

生成 wrapper 的：

```cpp
op.impl(self, other, alpha, op.outputs_[0]);
```

最终会调用人工编写的 DLC native 实现：

[BinaryOps.cpp](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch/aten/src/ATen/native/dlc/BinaryOps.cpp:875)

```cpp
TORCH_IMPL_FUNC(add_out_dlc)
(
    const at::Tensor& self,
    const at::Tensor& other,
    const at::Scalar& alpha,
    const at::Tensor& out) {
```

这个函数就是 DLC backend 对 `add.out` 的实现。

先处理空 Tensor：

```cpp
if (out.numel() == 0) {
  return;
}
```

然后构造 DLC 执行路径：

```cpp
auto custom_foreach_add_tensor = [&]() -> bool {
  if (self.device() == at::kCPU ||
      other.device() == at::kCPU) {
    return add_out_dlc_scalar(self, other, alpha, out);
  } else {
    return add_out_dlc_tensor(self, other, alpha, out);
  }
};
```

对于本例：

```text
self.device()  = DLC
other.device() = DLC
```

因此进入：

```cpp
add_out_dlc_tensor(...)
```

## 6. native 实现如何选择具体 kernel

[BinaryOps.cpp](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch/aten/src/ATen/native/dlc/BinaryOps.cpp:752)

```cpp
inline bool add_out_dlc_tensor(
    const at::Tensor& self,
    const at::Tensor& other,
    const at::Scalar& alpha,
    const at::Tensor& out) {
```

如果两个输入都是 Float：

[BinaryOps.cpp](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch/aten/src/ATen/native/dlc/BinaryOps.cpp:765)

```cpp
if (self.dtype() == at::kFloat &&
    other.dtype() == at::kFloat) {
  auto k = at::dlc::KernelDesc();

  k.input(self);
  k.input(other);
  k.output(out);
  k.scalar(alpha.to<float>());

  k.launch("custom_foreach_add_tensor");
  return true;
}
```

这段代码完成了四件事：

```text
1. 创建 kernel 描述对象
2. 添加输入 Tensor
3. 添加输出 Tensor
4. 添加 alpha 参数
5. 使用 kernel 名称提交执行
```

可以把它理解为构造：

```text
kernel = {
    name: "custom_foreach_add_tensor",
    inputs: [x, z],
    outputs: [y],
    scalars: [1.0],
    stream: current_dlc_stream
}
```

如果是其他 dtype，则选择不同 kernel，例如：

```cpp
custom_foreach_add_f32_bf16
custom_foreach_add_tensor_f32_i32
custom_foreach_add_tensor_bf16
custom_foreach_add_tensor_i32
custom_foreach_add_tensor_AllLong
```

因此，`BinaryOps.cpp` 还承担了 DLC backend 的 dtype dispatch 和 kernel 名称选择。

## 7. `KernelDesc` 如何下发到设备

`KernelDesc` 定义在：

[DLCKernelLaunch.h](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch/aten/src/ATen/dlc/DLCKernelLaunch.h:730)

```cpp
struct KernelDesc : public syn::dlc::KernelDesc {
  std::vector<at::Tensor> tensor_refs;

  using syn::dlc::KernelDesc::KernelDesc;
};
```

`k.input(self)` 不只是保存一个 Tensor，它还会提取：

```text
device pointer
dtype
shape
stride
storage offset
DLC layout
padding 信息
```

并把这些信息转换成 DLC runtime 能理解的 Tensor 参数。

`k.scalar(...)` 则把 `alpha` 转换成对应 C/C++ 标量表示。

随后调用：

[DLCKernelLaunch.h](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch/aten/src/ATen/dlc/DLCKernelLaunch.h:982)

```cpp
inline void launch(const char* kernel_name) & {
  auto s = at::dlc::getCurrentDLCStream();

  syn::dlc::KernelDesc::launch(kernel_name, s);
}
```

这一步非常重要：

```text
KernelDesc::launch()
    ↓
获取当前 DLC stream
    ↓
调用 syn::dlc::KernelDesc::launch()
    ↓
DLC runtime 查找 kernel 名称
    ↓
把任务放入 stream
```

当前 stream 的实现位于：

[DLCStream.cpp](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch/c10/dlc/DLCStream.cpp:323)

```cpp
DLCStream getCurrentDLCStream(DeviceIndex device_index)
```

因此，`torch.add` 通常只是把计算任务加入 stream，并不代表 CPU 线程已经等待设备计算完成。

## 8. stream 与 kernel 的关系

可以把 stream 理解为 DLC 设备上的一个命令队列：

```text
当前 stream:
    [分配/拷贝任务]
    [add kernel]
    [后续 matmul kernel]
    [后续 copy]
```

本例中：

```text
k.launch("custom_foreach_add_tensor")
```

大致等价于：

```text
把 custom_foreach_add_tensor(x, z, y, alpha=1)
提交到当前 DLC stream
```

如果之后又执行：

```python
w = y * 2
```

那么乘法 kernel 通常也会进入同一个当前 stream：

```text
add kernel
    ↓
mul kernel
```

同一个 stream 可以保证提交顺序。

## 9. `DLC_CHECK_RESULT` 做了什么

`add_out_dlc` 最后并不是直接调用 lambda，而是：

[BinaryOps.cpp](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch/aten/src/ATen/native/dlc/BinaryOps.cpp:905)

```cpp
auto dlc_out = std::make_tuple(out);

DLC_CHECK_RESULT(
    custom_foreach_add_tensor,
    dlc_out);
```

这个宏定义在：

[DLCKernelLaunch.h](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch/aten/src/ATen/dlc/DLCKernelLaunch.h:684)

它负责：

```text
获取当前 stream
    ↓
创建 profiler Guard
    ↓
执行 DLC kernel
    ↓
如果 DLC 不支持，则 CPU fallback
    ↓
必要时比较 CPU 与 DLC 结果
```

因此，DLC native 实现实际上有两条路径：

```text
DLC kernel 支持
    ↓
提交 custom_foreach_add_tensor

DLC kernel 不支持
    ↓
self.to(CPU)
other.to(CPU)
at::add(...)
结果必要时拷回 DLC
```

CPU fallback 代码在 `add_out_dlc` 内部：

```cpp
auto custom_foreach_add_tensor_cpu = [&]() {
  auto self_cpu = self.to(at::kCPU);
  auto other_cpu = other.to(at::kCPU);
  auto out_cpu = at::add(self_cpu, other_cpu, alpha);

  return std::make_tuple(out_cpu);
};
```

## 10. `BinaryOpsKernel.cxx` 的真实作用

当前文件：

[BinaryOpsKernel.cxx](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch/aten/src/ATen/native/dlc/BinaryOpsKernel.cxx:83)

目前主要是：

```cpp
namespace at::native {

// void minimum_kernel_dlc(...) {
// }

// REGISTER_DISPATCH(minimum_stub, &minimum_kernel_dlc);

}
```

也就是说，当前仓库的 `add` 并不是通过：

```cpp
REGISTER_DISPATCH(add_stub, ...)
```

进入 DLC kernel。

标准 PyTorch 的 `add_stub` 位于：

[BinaryOps.h](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch/aten/src/ATen/native/BinaryOps.h:56)

```cpp
DECLARE_DISPATCH(
    structured_binary_fn_alpha,
    add_stub);
```

但 DLC 版本的 `add_out_dlc` 没有调用这个 `add_stub`，而是直接使用：

```cpp
at::dlc::KernelDesc
```

和字符串 kernel 名称：

```cpp
"custom_foreach_add_tensor"
```

所以要区分：

```text
标准 CPU/CUDA 路径：
add_stub
    ↓
REGISTER_DISPATCH
    ↓
CPU/CUDA kernel 函数

当前 DLC 路径：
add_out_dlc
    ↓
KernelDesc
    ↓
"custom_foreach_add_tensor"
    ↓
DLC runtime/custom kernel
```

## 11. “算子定义经过 codegen 下发到 kernel”准确地说是什么

对于本例，真实过程不是：

```text
native_functions.yaml 自动生成完整设备 kernel
```

而是：

```text
native_functions.yaml
    ↓ torchgen
生成 operator API、native 声明、Dispatcher wrapper
    ↓
人工实现 BinaryOps.cpp
    ↓
人工决定 dtype、layout、kernel 名称
    ↓
KernelDesc 封装 Tensor 和标量参数
    ↓
DLC runtime 根据字符串找到设备 kernel
```

也就是说：

### codegen 负责

```text
算子 schema
函数签名
structured operator 框架
meta 阶段
输出 Tensor 创建流程
Dispatcher 注册
DLC wrapper
```

### 人工 DLC backend 代码负责

```text
DLC 支持哪些 dtype
如何处理广播
如何处理 layout 和 padding
选择哪个 custom kernel 名称
何时 CPU fallback
如何填充 KernelDesc
```

### DLC runtime / kernel 库负责

```text
custom_foreach_add_tensor
custom_foreach_add_f32_bf16
...
```

这些字符串对应的真正设备实现并不在 `native_functions.yaml` 中，也不由 PyTorch torchgen 自动生成。当前 PyTorch 仓库中能看到调用名称，但具体底层 kernel 实现通常位于 DLC runtime 或配套算子库。

最终可以记成一句话：

> PyTorch codegen 生成的是“如何把 `aten::add.Tensor` 接到 DLC backend”；`BinaryOps.cpp` 决定“如何调用 DLC”；真正的逐元素加法由 DLC runtime 根据 kernel 名称下发到设备 kernel 执行。


我是一个只会最简单应用pytorch的程序员，现在要读pytorch-npu标准结构，请先给我自顶向下讲解pytorch标准结构

请举一个简单的计算例子，结合dlc的python api dispatcher backend wapper native kernel以及stream memory allocator，通过追溯具体文件的具体代码，讲解这一流程，以及某算子的定义codegen 下发到kernel的细致过程
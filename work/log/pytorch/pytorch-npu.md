这个仓库是 Ascend NPU 对 PyTorch 的适配插件，核心形态是：

```text
用户 Python 代码
    │
    ├─ import torch
    └─ import torch_npu
          │
          ├─ Python 适配层：设备、分布式、Dynamo、AMP、Profiler
          └─ C++ 扩展：torch_npu._C
                    │
                    └─ libtorch_npu.so
                          │
                          ├─ PyTorch ATen/Dispatcher
                          ├─ CANN ACL/ACLNN
                          ├─ HCCL
                          └─ Ascend NPU Runtime
```

## 一、仓库主要入口

### 1. Python 入口：`torch_npu/__init__.py`

用户通常通过：

```python
import torch
import torch_npu
```

进入仓库。

`torch_npu/__init__.py` 的初始化流程是：

```text
_check_device_conflict()
    │
_load_core_modules()
    │
_register_components()
    │
_apply_all_patches()
    │
_initialize_runtime_lifecycle()
    │
_enable_optional_features()
```

对应文件：

- [torch_npu/__init__.py](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch-npu/torch_npu/__init__.py)
- `torch_npu/_init/core/module_loader.py`
- `torch_npu/_init/registry/registry_manager.py`
- `torch_npu/_init/patches/patch_manager.py`
- `torch_npu/_init/core/runtime_lifecycle.py`

### 2. C++ 扩展入口：`torch_npu/csrc/InitNpuBindings.cpp`

`setup.py` 中定义了 Python 扩展：

```python
CppExtension(
    'torch_npu._C',
    sources=["torch_npu/csrc/InitNpuBindings.cpp"],
    libraries=["torch_npu"],
)
```

因此：

```text
torch_npu._C
    └─ Python/C++ 绑定层
         └─ 链接 libtorch_npu.so
```

`torch_npu._C` 提供：

- `_cd`
- `_profiler`
- `_distributed_c10d`
- `_flops_count`
- `_npurt`
- `_logging`
- `_initExtension`
- NPU 设备、内存、流、事件等底层接口

### 3. 构建入口：`setup.py`

源码安装或构建 wheel 时，主要流程是：

```text
setup.py
  ├─ 检查并初始化 git submodule
  ├─ 生成 torch_npu/version.py
  ├─ 执行 generate_code.sh
  ├─ 生成 ATen/NPU 算子绑定代码
  ├─ 调用 CMake
  ├─ 编译 libtorch_npu.so
  ├─ 编译 torch_npu._C
  └─ 打包 Python 模块和动态库
```

主要文件：

- [setup.py](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch-npu/setup.py)
- [CMakeLists.txt](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch-npu/CMakeLists.txt)
- [generate_code.sh](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch-npu/generate_code.sh)

此外，`build_libtorch_npu.py` 用于构建不依赖 Python 的 LibTorch 场景。

---

## 二、初始化链路

### 1. 加载 C++ 子模块

`torch_npu/_init/core/module_loader.py` 会初始化：

```text
torch_npu._C._profiler
torch_npu._C._distributed_c10d
torch_npu._C._cd
torch_npu._C._logging
torch_npu._C._flops_count
torch_npu._C._npurt
```

然后加载：

- `torch_npu.npu`
- `torch_npu.npu.aclnn`
- `torch_npu.op_plugin`
- `torch_npu.optim`
- 自定义算子
- AFD 算子
- Meta 注册逻辑

### 2. 注册 NPU 后端

`torch_npu/_init/registry/backend.py` 的核心动作：

```python
torch.utils.rename_privateuse1_backend("npu")
torch._register_device_module("npu", torch_npu.npu)
torch.utils.generate_methods_for_privateuse1_backend(...)
```

也就是说，TorchNPU 使用 PyTorch 的 `PrivateUse1` 扩展机制，将其重命名为：

```text
PrivateUse1 → npu
```

最终支持：

```python
tensor.npu()
torch.npu
torch.device("npu")
```

### 3. 注册分布式和编译器集成

初始化时还会注册：

- `hccl` 分布式后端
- `lccl` 分布式后端
- Dynamo backend
- Dynamo trace rules
- RPC NPU backend
- Checkpoint 默认设备类型为 `npu`

---

## 三、C++ 模块组成

CMake 在 [CMakeLists.txt](/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch-npu/CMakeLists.txt) 中将各模块汇总为 `torch_npu_objs`，最终生成：

```text
libtorch_npu.so
```

### 1. `torch_npu/csrc/aten`

ATen 算子后端，是算子适配的核心区域。

主要职责：

- NPU 算子实现
- ATen 算子注册
- Dispatcher 调度
- Autograd fallback
- Autocast
- Tensor 创建、拷贝、Shape、索引等基础算子
- `PrivateUse1` / `AutogradPrivateUse1` 注册

典型注册方式：

```cpp
TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)
TORCH_LIBRARY_IMPL(_, AutogradPrivateUse1, m)
```

### 2. `torch_npu/csrc/core`

NPU 核心运行时抽象：

- NPU Stream
- NPU Event
- NPU Graph
- NPU Guard
- NPU Allocator
- Host Allocator
- Storage/TensorImpl
- 设备上下文
- 内存池和缓存分配器

这是 PyTorch 设备抽象与 Ascend Runtime 之间的底层桥梁。

### 3. `torch_npu/csrc/framework`

算子执行框架：

- `OpCommand`
- 算子参数构造
- Kernel 调度
- Tensor preparation
- contiguous 优化
- 算子执行辅助工具
- 异步任务队列相关逻辑

算子通常通过这一层将 PyTorch Tensor 转换成 CANN/ACLNN 可以接受的参数格式。

### 4. `torch_npu/csrc/inductor`

PyTorch Inductor、AOTInductor 和 NPU 编译后端：

- Inductor NPU lowering
- AOTInductor C Shim
- C++ wrapper
- DVM
- MLIR
- Kernel cache
- 运行时支持
- 静态 ACLNN kernel

对应 Python 侧主要是：

```text
torch_npu/_inductor
torch_npu/dynamo
```

### 5. `torch_npu/csrc/distributed`

分布式训练底层实现：

- ProcessGroupHCCL
- ProcessGroupLCCL
- HCCL 通信算子
- Reducer
- RPC
- TensorPipe
- 对称内存
- 通信监控和错误处理

Python 侧对应：

```text
torch_npu/distributed
torch_npu/distributed/rpc
torch_npu/distributed/fsdp
torch_npu/distributed/tensor
torch_npu/distributed/pipelining
```

### 6. `torch_npu/csrc/npu`

Python NPU API 对应的 C++ 实现：

- 设备管理
- Stream/Event
- Generator
- Graph
- 内存管理
- lazy initialization
- NPU runtime 操作

Python 接口位于：

```text
torch_npu/npu
```

常见 API 包括：

```python
torch.npu.current_device()
torch.npu.set_device()
torch.npu.synchronize()
torch.npu.Stream()
torch.npu.Event()
torch.npu.memory_allocated()
```

### 7. `torch_npu/csrc/profiler`

性能分析底层实现：

- NPU profiler
- 算子时间统计
- 内存和通信分析
- CANN profiling 数据接入
- Python profiler hook

Python 侧为：

```text
torch_npu/profiler
```

### 8. `torch_npu/csrc/utils`

公共工具和 Python 辅助绑定：

- Tensor 类型转换
- autocast
- 错误码
- NPU 工具函数
- Python 扩展辅助代码

### 9. `torch_npu/csrc/inductor` 与 `flopcount`

分别承担：

- Inductor/AOT 编译支持
- FLOPs 统计和算力分析

### 10. `custom_dtype`

自定义数据类型支持，例如：

- Ascend 特有低精度类型
- HiFloat8 等数据类型
- Python 侧 `torch_npu.HiFloat8Tensor`

---

## 四、Python 模块组成

### 1. `torch_npu/npu`

NPU 用户 API 层：

```text
设备、流、事件、随机数、内存、Graph、AMP、ACLNN
```

重要子模块：

- `npu/amp`：自动混合精度、GradScaler
- `npu/aclnn`：ACLNN Python 封装
- `npu/_npugraph_handlers`：NPUGraph 处理
- `npu/backends.py`：NPU backend 配置
- `npu/random.py`：NPU 随机数
- `npu/streams.py`：流管理

### 2. `torch_npu/_inductor`

TorchInductor 的 NPU 后端：

- NPU 图优化
- FX pass
- kernel 生成
- kernel cache
- runtime
- Triton/Ascend 扩展
- AOTInductor 支持

### 3. `torch_npu/dynamo`

TorchDynamo 集成：

- 注册 NPU 编译 backend
- 指定 NPU API 的 trace rules
- 识别设备、Stream、Memory、Random 等调用
- 支持动态图捕获

### 4. `torch_npu/distributed`

分布式 Python API：

- HCCL/LCCL
- FSDP
- DTensor
- RPC
- Pipeline Parallel
- 分布式 rendezvous
- 分布式算子

### 5. `torch_npu/profiler`

性能分析 Python API：

- Profiler 调度器
- 动态 profiling
- 采集结果解析
- 各类 Profiler Bean
- 算子、内存、通信、PMU 数据解析

### 6. `torch_npu/asd`

异常和静默故障检测：

- ASD 检测
- Matmul checksum
- Silent Fault Data
- 异步错误监控

### 7. `torch_npu/_afd`

AFD 相关功能：

- 调度上下文
- 异步故障检测/处理
- AFD 自定义算子绑定

### 8. `torch_npu/utils`

通用工具：

- 环境采集
- 序列化
- DLPack
- Tensor 操作
- 确定性控制
- Dynamo/Inductor 辅助
- C++ 扩展
- 错误码和日志
- 优化器辅助

### 9. `torch_npu/onnx`

ONNX 适配：

- ONNX 算子包装
- NPU 自定义 ONNX 算子
- ONNX 导出过程适配

### 10. `torch_npu/optim`、`contrib`、`jit`

分别用于：

- 优化器扩展
- 用户侧迁移和功能增强
- JIT 与融合相关适配

---

## 五、代码生成模块

`torchnpugen` 是本仓库的重要构建期模块，不是普通业务代码。

主要职责：

```text
PyTorch native_functions.yaml / ATen schema
              │
              ├─ 生成 NPU 算子声明
              ├─ 生成 NPU dispatch 注册
              ├─ 生成 Autograd 代码
              ├─ 生成 Functionalization 代码
              ├─ 生成 AOTInductor C Shim
              └─ 生成自定义算子包装
```

主要文件：

- `torchnpugen/custom_functions.py`
- `torchnpugen/codegen_ops_info.py`
- `torchnpugen/gen_backend_stubs.py`
- `torchnpugen/gen_functionalization_type.py`
- `torchnpugen/gen_npu_c_shim.py`
- `torchnpugen/autograd`
- `torchnpugen/templates`

`generate_code.sh` 会在构建前调用这些生成器，生成诸如：

```text
RegisterNPU.cpp
NPUNativeFunctions.h
CustomFunctions.cpp
CustomRedispatch.cpp
Functionalization 相关代码
AOTInductor C Shim
```

---

## 六、第三方依赖

关键依赖位于 `third_party/`：

| 依赖 | 作用 |
|---|---|
| `op-plugin` | PyTorch/NPU 算子插件和大量算子实现 |
| `acl` | Ascend ACL/CANN 运行时库 |
| `hccl` | 多卡、多机集合通信 |
| `torchair` | 图模式和 Ascend 图编译能力 |
| `Tensorpipe` | RPC 通信 |
| `dvm` | 动态虚拟机/编译运行时 |
| `fmt` | C++ 格式化库 |
| `googletest` | C++ 测试 |
| `nlohmann` | JSON 解析 |
| `torch-mlir` | MLIR 相关能力 |

CMake 最终链接的主要 CANN 库包括：

```text
libhccl.so
libascendcl.so
libacl_op_compiler.so
libge_runner.so
libgraph.so
```

---

## 七、测试与示例

### 测试

`test/` 主要是 Python 功能测试，覆盖：

- 设备管理
- Tensor 和算子
- Autograd
- AMP
- Dynamo/FX/JIT
- 分布式
- 内存分配
- Profiler
- Sparse Tensor
- 多 NPU
- 序列化和工具 API

C++ 测试通过 CMake 的 `BUILD_GTEST` 构建。

### 示例

`examples/` 包括：

- LibTorch ResNet
- LibTorch NPU 推理
- HCCL AllReduce
- Triton Ascend Runtime
- C++ NPU 调用示例

---

## 八、最重要的调用路径

以：

```python
x = torch.randn(2, 2).npu()
y = x.mm(x)
```

为例：

```text
torch.randn()
    │
    └─ 创建 CPU Tensor

.npu()
    │
    └─ torch.npu / PrivateUse1 后端
          │
          └─ NPU Tensor 创建、分配器、Storage

x.mm(x)
    │
    └─ PyTorch Dispatcher
          │
          └─ DispatchKey::PrivateUse1
                │
                ├─ torch_npu/csrc/aten
                ├─ framework/OpCommand
                ├─ op-plugin / ACLNN
                └─ CANN → Ascend NPU
```

分布式场景则是：

```text
torch.distributed.init_process_group("hccl")
    │
    └─ torch_npu/_init/registry/distributed.py
          │
          └─ ProcessGroupHCCL
                │
                └─ C++ ProcessGroupHCCL
                      │
                      └─ HCCL
```

## 总结

这个仓库可以分成五层：

1. `torch_npu/__init__.py`：运行时初始化入口。
2. `torch_npu/npu`、`distributed`、`dynamo`、`profiler`：Python 框架适配层。
3. `torch_npu/csrc`：设备、算子、内存、通信和编译器的 C++ 实现。
4. `torchnpugen`：构建期代码生成系统。
5. `third_party`：op-plugin、CANN、HCCL、TorchAir、TensorPipe 等外部组件。

真正的核心执行链是：

```text
PyTorch API
 → PrivateUse1/NPU Dispatcher
 → torch_npu ATen 后端
 → OpCommand / ACLNN / op-plugin
 → CANN
 → Ascend NPU
```
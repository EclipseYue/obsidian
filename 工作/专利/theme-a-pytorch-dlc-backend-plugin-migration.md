# 主题 A：PyTorch DLC Backend 插件化算子迁移方法

> 状态：专利交底草稿  
> 假设前提：项目文档、迁移计划、算子清单、测试日志、代码追踪材料均可在后续补齐  
> 适用对象：PyTorch DLC Backend、DLC Runtime、DLCSynapse、DLC Custom Kernel  
> 说明：本文为技术交底草稿，不是正式权利要求书。

## 1. 拟定题目

一种 PyTorch DLC Backend 的插件化算子迁移方法、装置、电子设备及存储介质。

## 2. 摘要草稿

本方案公开一种将 PyTorch fork 内置的 PyTorch DLC Backend 算子迁移为独立插件算子的方法。该方法通过 PyTorch `PrivateUse1` 机制承接 ATen 算子 dispatch，在插件侧建立标准 ATen 算子的注册表，将原 PyTorch DLC Backend 中基于 `KernelDesc` 的算子实现适配为插件侧 `TPUKernelDesc` 实现，并将标准 ATen 算子与 DLC 私有算子分层注册。标准 ATen 算子注册到 `aten::` 的 `PrivateUse1` 后端，DLC 私有或模型专用算子注册到独立自定义 namespace。通过该方法，可以在保持 PyTorch public API 语义兼容的同时，将原 fork 内部 DLC 算子迁移为可独立构建、测试和发布的插件实现。

## 3. 背景技术

原有 PyTorch DLC Backend 以 PyTorch fork 形式存在，DLC 相关代码散布在 PyTorch 内部目录，例如 ATen native DLC 实现、DLC dispatch key、运行时接口、Python 设备模块和分布式通信模块等。

该模式的主要问题包括：

1. 与 PyTorch 主仓库耦合强，升级 PyTorch 版本时需要重复合并大量后端改动。
2. DLC 后端难以作为独立 wheel 或插件交付。
3. 标准 ATen 算子、DLC 私有算子和模型专用算子边界容易混淆。
4. 原 fork 内使用 `c10::DeviceType::DLC` 或类似后端 key，而插件化后需要使用 PyTorch 提供的扩展机制。
5. 直接参考其他插件的 CANN/AclOp 算子实现无法满足 DLC KernelDesc launch protocol。

## 4. 要解决的技术问题

本方案要解决的问题是：

如何将 PyTorch fork 内的 PyTorch DLC Backend 算子迁移为独立插件形式，同时保持 PyTorch 标准 ATen API 语义、DLC Custom Kernel 发射能力和后续自定义算子扩展能力。

更具体地说：

- 如何从 fork 内置 dispatch 迁移到插件 `PrivateUse1` dispatch。
- 如何将 `KernelDesc` 风格算子实现迁移到插件侧描述符。
- 如何防止 DLC 私有算子污染标准 ATen namespace。
- 如何支持后续代码生成、Autograd、AMP 和模型专用算子扩展。

## 5. 技术方案

### 5.1 算子分类

迁移前先将算子分成两类：

1. 标准 ATen 算子：PyTorch public API 已有 schema，语义应与 CPU Reference 保持一致，例如 `add`、`sub`、`relu`、`softmax`、`layer_norm`。
2. DLC 私有算子：没有标准 ATen schema，或语义面向特定模型、推理原语、DLC Attention Backend、vLLM DLC Custom Op，例如平台专用 attention、KV cache 操作、融合推理算子。

标准 ATen 算子迁移到 `aten::` 的 `PrivateUse1` 实现；DLC 私有算子注册为 `torch.ops.tpu.*` 或其他平台自定义 namespace。

### 5.2 插件后端注册

插件加载时执行：

1. 注册 PyTorch `PrivateUse1` backend 的用户可见名称。
2. 注册 device guard、allocator、storage factory 和 hooks。
3. 暴露基础 Python 设备 API。
4. 确保 `torch.Tensor.to("tpu")`、`torch.empty(..., device="tpu")` 等 public API 可以进入插件 runtime。

### 5.3 标准 ATen 算子迁移

对每个标准 ATen 算子执行以下步骤：

1. 从原 PyTorch DLC Backend 的 `aten/src/ATen/native/dlc/` 中确定源实现。
2. 将原 fork 内的 DLC device type 适配为 `PrivateUse1`。
3. 将原 `at::dlc::KernelDesc` 适配为插件侧 `TPUKernelDesc`。
4. 将原 DLC 头文件路径改为插件内路径。
5. 保持 PyTorch schema、C++ 函数签名和 overload 名称一致。
6. 使用 `TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)` 注册实现。
7. 对 `.out`、`Scalar`、`Tensor`、inplace 等变体分别确认 dispatch 和输出语义。

### 5.4 DLC 私有算子迁移

对没有标准 ATen schema 的算子，不强行放入 `aten::`，而是：

1. 在插件侧定义 custom schema。
2. 通过 `TORCH_LIBRARY(tpu, m)` 注册为 `torch.ops.tpu.*`。
3. 使用同一套 `TPUKernelDesc` 或 DLC Kernel Launch Protocol 发射 DLC Custom Kernel。
4. 在 Python 侧按模型、框架或推理路径显式调用。

### 5.5 代码生成适配

迁移后的代码生成系统负责：

1. 从插件侧 YAML 读取 supported/autograd/custom 条目。
2. 生成 `RegisterTPU.cpp`、`TPUNativeFunctions.h`、`RegisterAutogradTPU.cpp` 等文件。
3. 校验生成产物不再包含旧 fork 或旧 NPU 兼容 include 路径。
4. 为后续 Autograd、AMP 和自定义算子提供统一入口。

## 6. 实施例

### 6.1 `add.Tensor` 迁移实施例

用户调用：

```python
out = torch.add(a_tpu, b_tpu)
```

执行链路：

```text
torch.add
  -> aten::add.Tensor
  -> PrivateUse1 dispatch
  -> plugin add_tensor implementation
  -> TPUKernelDesc input/output/scalar packing
  -> DLCSynapse launch custom add kernel
  -> Real DLC Hardware execution
```

迁移时将原 DLC fork 中的 `add` 语义保持为 PyTorch `self + alpha * other`，并根据 dtype 选择对应 DLC Custom Kernel。

### 6.2 DLC 私有算子实施例

某个模型专用 attention 或 KV cache 更新操作不是标准 ATen schema。该操作不注册为 `aten::attention_xxx`，而是注册为：

```python
torch.ops.tpu.some_private_attention_op(...)
```

这样可以避免修改 PyTorch 标准 API，同时让模型适配层显式依赖平台能力。

## 7. 技术效果

本方案至少具有以下效果：

1. 将 PyTorch DLC Backend 从 fork 模式迁移为独立插件模式。
2. 保持标准 ATen 算子的 public API 兼容性。
3. 将标准算子与 DLC 私有算子分层，降低 API 污染风险。
4. 避免直接复用 CANN/AclOp 风格算子实现，保持 DLC KernelDesc launch protocol。
5. 支持后续按批次迁移基础算子、神经网络算子、高级算子和自定义算子。

## 8. 可选权利要求骨架

### 独立权利要求草稿

一种 PyTorch DLC Backend 的插件化算子迁移方法，包括：

1. 在 PyTorch 插件中注册 `PrivateUse1` 后端；
2. 将标准 ATen 算子的后端实现注册到所述 `PrivateUse1` 后端；
3. 将原 PyTorch fork 内的 DLC 算子实现适配为插件侧实现；
4. 将所述插件侧实现中的输入 tensor、输出 tensor 和 scalar 参数打包为面向 DLC Custom Kernel 的 kernel descriptor；
5. 通过 DLC Runtime 或 DLCSynapse 发射所述 DLC Custom Kernel；
6. 将非标准 ATen 的 DLC 私有算子注册到独立自定义 namespace。

### 从属权利要求候选

- 所述适配包括将 DLC device type 映射为 `PrivateUse1`。
- 所述适配包括将 fork 内 `KernelDesc` 替换为插件侧 `TPUKernelDesc`。
- 所述自定义 namespace 为 `torch.ops.tpu.*`。
- 所述方法通过代码生成系统生成 ATen 注册文件和 native function 声明。
- 所述方法对 `.out` 变体验证调用方提供的输出 tensor 被写入。

## 9. 项目文档证据清单

在项目文档完全完成后，本主题需要引用：

- 迁移总方案。
- P1 operator layer 方案。
- 标准 ATen 算子和 DLC 私有算子分类表。
- `PrivateUse1` 注册链路图。
- `TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)` 注册截图或代码片段。
- `TORCH_LIBRARY(tpu, m)` 自定义算子注册示例。
- 从原 PyTorch DLC fork 到插件路径的文件映射表。
- 典型算子迁移前后代码 diff。

## 10. 风险和边界

- `PrivateUse1` 是 PyTorch 已有机制，不能作为单独创新点。
- 创新点应强调 DLC Backend fork-to-plugin 迁移、KernelDesc 适配、标准/私有算子分层和真实硬件执行链路的组合。
- 如果正式申请，要避免把还未完成的 P1-T04/P1-T05 算子写成已实现事实；可以写成可扩展实施例。


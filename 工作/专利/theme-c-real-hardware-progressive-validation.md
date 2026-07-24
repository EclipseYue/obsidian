# 主题 C：基于真实硬件 gate 的渐进式算子迁移验证方法

> 状态：专利交底草稿  
> 假设前提：项目文档、CI gate、测试日志、dispatch trace、launch counter 和硬件环境记录均可补齐  
> 适用对象：PyTorch DLC Backend、Real DLC Hardware、DLC Runtime、DLCSynapse  
> 说明：本文为技术交底草稿，不是正式权利要求书。

## 1. 拟定题目

一种 AI 加速器 PyTorch 后端算子迁移的真实硬件渐进验证方法。

## 2. 摘要草稿

本方案公开一种用于 PyTorch DLC Backend 插件化迁移的真实硬件渐进验证方法。该方法定义 scoped runtime build，仅构建基础算子迁移所需的最小真实硬件数据通路；通过 PyTorch public API 触发 ATen `PrivateUse1` dispatch；通过 dispatch table、kernel launch counter、DLC Runtime 调用和 CPU Reference 结果比较，确认算子在 Real DLC Hardware 上执行。该方法允许在 full runtime 尚未完全恢复的情况下，分批验证基础算子、dtype、shape、`.out` 变体和 composite 算子，避免仅编译通过、host fallback 或 mock runtime 造成的误判。

## 3. 背景技术

AI 加速器后端插件化迁移通常面临 full runtime 复杂度高的问题。除了基础 tensor 和算子 dispatch，还可能包含 distributed、profiler、graph、compiler、Autograd、AMP 等子系统。如果等待所有子系统恢复后再验证算子，会导致基础算子迁移长期阻塞。

同时，普通单元测试可能只验证：

- 编译通过。
- Python import 通过。
- fake tensor 路径通过。
- host fallback 结果正确。

这些不能证明算子真实运行在 Real DLC Hardware 上。

## 4. 要解决的技术问题

如何在 full runtime 未完全恢复时，对 PyTorch DLC Backend 的基础算子迁移进行真实硬件验证，并确认 public API 调用确实进入 DLC Custom Kernel 发射路径。

## 5. 技术方案

### 5.1 scoped runtime build

定义 P1 算子迁移专用的 scoped runtime build，例如 `TPU_P1_RUNTIME_BUILD=TRUE`。

该 build 只纳入：

- 插件初始化。
- `PrivateUse1` 注册。
- 基础 device API。
- allocator。
- CPU ↔ device copy。
- P1 storage/layout descriptor。
- `TPUKernelDesc`。
- DLC Runtime / DLCSynapse launch wrapper。
- 当前批次基础算子实现。

不纳入或不作为硬前置：

- distributed。
- profiler。
- graph。
- compiler。
- full Python `_C` surface。
- 完整 memory / stream / event 高级能力。

### 5.2 public API 触发

测试必须通过 PyTorch public API 触发，例如：

```python
actual = torch.add(left_cpu.to("tpu"), right_cpu.to("tpu")).to("cpu")
expected = torch.add(left_cpu, right_cpu)
```

而不是直接调用内部 C++ helper。

### 5.3 dispatch 追踪

对关键算子检查 dispatch table，确认 `aten::<op>` 的 `PrivateUse1` kernel 注册到插件实现文件。

示例：

```python
torch._C._dispatch_dump_table("aten::add.Tensor")
```

预期可观察到 `PrivateUse1` 注册项。

### 5.4 launch counter 追踪

在插件侧提供 launch counter 或类似观测端口，例如：

```python
before = torch_tpu._C._tpu_p1LaunchedKernelOps()
actual_tpu = torch.add(a_tpu, b_tpu)
torch_tpu.tpu.synchronize()
after = torch_tpu._C._tpu_p1LaunchedKernelOps()
assert after > before
```

该计数用于证明发生了 DLC Custom Kernel 发射。

### 5.5 CPU Reference 比较

测试执行：

1. CPU tensor 生成输入。
2. CPU -> device copy。
3. Real DLC Hardware 执行。
4. device -> CPU copy。
5. 与 CPU Reference 或 Hardware-Aware Reference 比较。

对于 DLC Precision Difference，使用预期容差，而不是误判为 bug。

### 5.6 分批 gate

按照算子迁移阶段建立 gate：

- P0 gate：import、device_count、empty、copy、clone。
- P1 readiness gate：storage desc、kernel launch smoke、D2D/D2H 校验。
- P1-T03 gate：基础 arithmetic/unary/activation/reduce/logical/bitwise。
- 后续 gate：神经网络算子、Autograd、AMP、高级算子。

## 6. 实施例

### 6.1 `add.Tensor` 验证

验证目标：

- `torch.add` public API。
- `PrivateUse1` dispatch。
- DLC Custom Kernel launch。
- CPU Reference 一致。

测试步骤：

1. 构造 CPU float32 tensor。
2. 拷贝到 device。
3. 调用 `torch.add`。
4. 同步 device。
5. 检查 launch counter 增加。
6. 拷回 CPU。
7. 与 `torch.add` CPU 结果比较。

### 6.2 `.out` 变体验证

验证目标：

- 调用方提供的 output tensor 在 Real DLC Hardware 路径被写入。

测试步骤：

1. 在 device 上创建 `out_tpu`。
2. 调用 `torch.add(a_tpu, b_tpu, out=out_tpu)`。
3. 比较 returned tensor 和 out tensor 的 CPU 回拷结果。
4. 确认二者均匹配 CPU Reference。

### 6.3 composite 算子验证

以 `addcmul` 为例：

1. 发射 `mul` kernel 生成 device temporary。
2. 发射 `mul_scalar` kernel 缩放 temporary。
3. 发射 `add` kernel 得到最终输出。
4. 检查 launch counter 增量符合多 kernel 发射预期。
5. 最终结果与 CPU Reference 比较。

## 7. 技术效果

本方案至少具有以下效果：

1. 在 full runtime 未完成时推进基础算子迁移。
2. 防止 host fallback 被误认为硬件算子通过。
3. 建立 public API 到 Real DLC Hardware 的端到端证据链。
4. 支持按算子族、dtype、shape、overload 渐进扩展。
5. 将迁移风险从“大而全 full build”拆成可验证小闭环。

## 8. 可选权利要求骨架

### 独立权利要求草稿

一种 AI 加速器 PyTorch 后端算子迁移的真实硬件渐进验证方法，包括：

1. 构建包含基础算子迁移所需运行时组件的 scoped runtime build；
2. 通过 PyTorch public API 触发待验证 ATen 算子的执行；
3. 检查所述 ATen 算子的 dispatch 表，以确认其进入插件后端；
4. 通过 kernel launch 计数确认发生 AI 加速器 kernel 发射；
5. 将 Real DLC Hardware 执行结果回拷至 CPU；
6. 将回拷结果与 CPU Reference 或 Hardware-Aware Reference 比较；
7. 根据比较结果将所述算子纳入或排除迁移 gate。

### 从属权利要求候选

- 所述 scoped runtime build 不包含 distributed、profiler 或 compiler 子系统。
- 所述验证包括 `.out` 变体写入调用方提供的 output tensor。
- 所述验证包括 composite 算子的多 kernel launch 计数。
- 所述验证包括 dtype、shape、scalar overload 和 padded layout 的组合矩阵。
- 所述 Hardware-Aware Reference 用于处理 DLC Precision Difference。

## 9. 项目文档证据清单

在项目文档完全完成后，本主题需要引用：

- `ci/check_p0_acceptance.sh --require-hardware` 日志。
- `ci/check_p1_readiness.sh` 日志。
- `ci/check_p1_t03_basic_ops.sh` 日志。
- Real DLC Hardware `device_count` 输出。
- dispatch table 示例。
- launch counter 示例。
- `add`、`logical_xor`、`addcmul` 三个典型路径 trace。
- gate 覆盖算子列表和测试数量演进记录。

## 10. 风险和边界

- 单纯“用 CI 测试硬件”创新性弱；应强调 scoped runtime、dispatch trace、launch counter、CPU Reference 和迁移 gate 的组合。
- 真实硬件 gate 的具体命令和文件名可作为实施例，不应限制权利要求范围。
- 如果后续 full runtime 恢复，scoped runtime 仍可作为验证分区，不应写成临时 hack。


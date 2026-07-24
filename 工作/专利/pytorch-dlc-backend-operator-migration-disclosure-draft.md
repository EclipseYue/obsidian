# PyTorch DLC Backend 算子插件化迁移与真实硬件渐进验证技术交底初稿

> 状态：内部专利挖掘初稿  
> 日期：2026-07-09  
> 适用范围：PyTorch DLC Backend、DLC Runtime、DLCSynapse、DLC Custom Kernel、Real DLC Hardware  
> 说明：本文是技术交底思路，不是正式专利权利要求书，也不构成法律结论。正式申请前需要由专利代理人检索现有技术并重写权利要求。

## 1. 一句话方案

在将 PyTorch DLC Backend 从 PyTorch fork 模式迁移为独立插件的过程中，构建一种面向 Chipltech-Family Accelerator 的算子迁移、参数描述、DLC Custom Kernel 发射和真实硬件渐进验证方法：通过 PyTorch `PrivateUse1` 承接 ATen dispatch，通过插件侧 `TPUKernelDesc` 统一打包 tensor、output、scalar 和 DLC padded layout 元数据，再经 DLC Runtime / DLCSynapse 发射命名 DLC Custom Kernel，并用 scoped runtime build 与真实硬件 gate 将算子迁移从 full runtime 依赖中解耦。

## 2. 背景问题

原有 PyTorch DLC Backend 位于 PyTorch fork 内部，标准 ATen 算子通常直接在 `aten/src/ATen/native/dlc/` 中接入 DLC 实现。该方式存在几个工程问题：

1. 后端实现与 PyTorch 主仓库耦合重，升级 PyTorch 版本和交付独立 wheel 成本高。
2. 原 fork 内部使用 DLC dispatch key，而插件化后需要接入 PyTorch `PrivateUse1` 扩展机制。
3. Chipltech-Family Accelerator 的 tensor 物理布局、2D padded storage、dtype descriptor、PyTorch dim 与 SynShape/kernel dim 反向等约束，不能简单沿用 CPU/CUDA 或 CANN/AclOp 方案。
4. full runtime 中还包含 distributed、profiler、graph、compiler 等子系统，如果等待 full build 完全恢复再迁移算子，会拖慢基础算子闭环。
5. DLC 私有算子、模型专用算子和标准 ATen 算子边界不清时，容易把私有能力硬塞进 `aten::`，导致 PyTorch API 语义污染。

## 3. 可挖掘的核心创新点

### 3.1 基于 scoped runtime 的算子迁移解耦机制

技术思路：

- 不以 fully non-minimal build 作为 P1 基础算子迁移的硬前置。
- 定义 `TPU_P1_RUNTIME_BUILD=TRUE` scoped runtime build，只纳入 P1 算子迁移需要的最小真实硬件数据通路。
- scoped runtime 覆盖：
  - PyTorch `PrivateUse1` backend 注册。
  - 基础 tensor storage / allocator / copy。
  - `TPUKernelDesc` 参数打包。
  - DLC padded layout descriptor。
  - DLC Runtime / DLCSynapse launch。
  - CPU ↔ Real DLC Hardware 数据回拷校验。

可主张效果：

- 将基础算子迁移从 distributed、profiler、compiler 等高级子系统中解耦。
- 允许先把 ATen 基础算子的真实硬件路径跑通，再逐步扩展 full runtime。
- 减少大规模后端插件化迁移时的阻塞依赖。

可能权利要求方向：

- 一种用于 AI 加速器 PyTorch 后端插件化迁移的分区构建方法。
- 一种基于最小运行时闭环的 ATen 算子真实硬件验证方法。

### 3.2 `PrivateUse1 -> TPUKernelDesc -> DLC Custom Kernel` 的统一算子发射链路

技术思路：

标准 ATen 算子的运行路径被统一为：

```text
PyTorch public API
  -> aten::<op> schema
  -> PrivateUse1 dispatch
  -> plugin-side ATen implementation
  -> TPUKernelDesc tensor/output/scalar packing
  -> DLC Runtime / DLCSynapse launch
  -> named DLC Custom Kernel
  -> Real DLC Hardware
```

关键点：

- 插件侧将原 `c10::DeviceType::DLC` 迁移为 `c10::DeviceType::PrivateUse1`。
- 将原 fork 中 `at::dlc::KernelDesc` 适配为插件内 `at_tpu::native::TPUKernelDesc`。
- 通过 `TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)` 注册标准 ATen 算子。
- 对 public API 真实调用进行 dispatch table 和 kernel launch counter 追踪，验证不是 host fallback。

可主张效果：

- 保留 PyTorch 标准 API 语义，同时将底层执行切换为 DLC Custom Kernel。
- 允许同一套 KernelDesc launch protocol 服务 PyTorch DLC Backend、vLLM DLC Custom Op 等不同框架集成。

可能权利要求方向：

- 一种基于 PyTorch `PrivateUse1` 的 DLC Custom Kernel 发射方法。
- 一种将 fork 内置 AI 加速器后端迁移为独立插件的 dispatch 适配方法。

### 3.3 面向 DLC padded layout 的 tensor descriptor 打包方法

技术思路：

PyTorch 逻辑 tensor 保持 sizes、strides、storage_offset 等语义；插件侧额外维护面向 Chipltech-Family Accelerator 的 storage descriptor，例如：

- 逻辑 shape / stride。
- 物理 storage shape。
- 2D padded layout 类型。
- padded dim0。
- dtype 对应的 DLC descriptor，例如 bf16、bool、int32。
- HBM 物理字节数。

在 `TPUKernelDesc` 打包时，将 PyTorch tensor 转成 DLC Custom Kernel 期望的 `DLCTensor` / scalar 元数据。对 dim 类参数，执行 PyTorch dim 到 SynShape/kernel dim 的反向转换。

可主张效果：

- 解决 PyTorch 逻辑布局与 Chipltech-Family Accelerator 物理布局不一致的问题。
- 使同一 ATen 算子实现可以处理不同 dtype、output tensor、scalar 参数和 composite 中间 tensor。
- 为 bool output、bf16 unary、int32 binary 等路径提供统一 descriptor 扩展点。

可能权利要求方向：

- 一种将 PyTorch tensor 元数据转换为 AI 加速器 kernel descriptor 的方法。
- 一种支持 2D padded storage 的 ATen 算子参数打包方法。

### 3.4 使用 DLC Custom Kernel 组合实现 ATen 复合语义的方法

技术思路：

当底层 DLC Custom Kernel 没有直接对应某个 ATen 语义，或已有 kernel 可以组合表达时，在设备侧保持中间 tensor，组合多个 DLC Custom Kernel 完成 PyTorch 语义。例如：

- `sub` 通过 add kernel + negative alpha 表达。
- `minimum` 通过 `neg + maximum + neg` 表达。
- `addcmul` 通过 `mul + mul_scalar + add` 表达。
- `addcdiv` 通过 `div + mul_scalar + add` 表达。
- `lerp` 通过 `sub/add + mul + add` 表达。
- bfloat16 activation 可复用 threshold、hardtanh 等语义相近 kernel。

关键点：

- 中间结果保持在 DLC device tensor，不回拷 CPU。
- 每一步仍通过 `TPUKernelDesc` 打包并发射命名 DLC Custom Kernel。
- 测试通过 CPU Reference 或 Hardware-Aware Reference 校验最终 public API 结果。

可主张效果：

- 在 DLC Custom Kernel 覆盖尚未完全一一对应 ATen schema 时，快速扩展标准 PyTorch 算子覆盖。
- 保持 Real DLC Hardware 数据通路，避免 host-assisted smoke 伪通过。

可能权利要求方向：

- 一种基于已有 AI 加速器 kernel 的 PyTorch ATen 复合算子实现方法。
- 一种保持设备中间结果的多 kernel 链式发射方法。

### 3.5 标准 ATen 算子与 DLC 私有算子的分层注册方法

技术思路：

迁移时将算子分为两类：

1. 标准 ATen 算子：语义对应 PyTorch public API，注册到 `aten::` 的 `PrivateUse1` 实现。
2. DLC 私有或模型专用算子：没有标准 ATen schema，或语义属于特定模型/推理原语，注册到 `torch.ops.tpu.*` 形式的自定义 namespace。

可主张效果：

- 避免将 DLC 私有语义污染到 PyTorch 标准 ATen API。
- 保持 PyTorch eager API、autograd、测试体系和框架扩展点的边界清晰。
- 为后续 LLM 推理原语、DLC Attention Backend、vLLM DLC Custom Op 提供独立演进空间。

可能权利要求方向：

- 一种 AI 加速器 PyTorch 插件中标准算子与私有算子的分层注册方法。
- 一种在保持 ATen 语义兼容的同时暴露平台私有算子的插件方法。

### 3.6 基于真实硬件 launch 计数和 public API 的迁移验收方法

技术思路：

P1-T03 当前不是只看编译或 import，而是通过 public API 发起真实计算，检查：

- `torch.add` 等 PyTorch public API 是否进入 `PrivateUse1` dispatch。
- dispatch table 是否显示目标 kernel 注册到插件文件。
- `_tpu_p1LaunchedKernelOps()` 等观测接口是否递增。
- Real DLC Hardware 上执行后，D2H 回拷与 CPU Reference 对齐。
- `.out` 变体是否写入调用方提供的 DLC output tensor。

可主张效果：

- 避免只验证 host fallback 或 fake tensor 路径。
- 能够确认算子迁移真正经过 DLC Runtime / DLCSynapse / Real DLC Hardware。
- 可对 dtype、shape、out tensor、scalar overload 逐步形成硬件 gate。

可能权利要求方向：

- 一种用于 PyTorch 后端算子迁移的真实硬件路径验收方法。
- 一种结合 dispatch 追踪、kernel launch 计数和 CPU Reference 的 AI 加速器算子验证方法。

## 4. 当前实现事实

截至当前仓库状态：

- P0 已完成，并通过 Real DLC Hardware 验收。
- P1-T01 代码生成 gate 已完成，覆盖 `RegisterTPU.cpp`、`TPUNativeFunctions.h`、`RegisterAutogradTPU.cpp` 等生成产物。
- P1-T02 `TPUKernelDesc` / kernel launch baseline 已完成。
- P1-T03 基础计算算子迁移进行中。
- 当前 P1-T03 gate：`ci/check_p1_t03_basic_ops.sh`。
- 当前 P1-T03 覆盖：
  - 196 个真实 DLC 硬件测试。
  - `torch_tpu/csrc/P1BasicOps.cpp` 中约 167 个 ATen `m.impl(...)` 注册入口。
  - 去重后约 74 个基础算子族。

已覆盖的主要算子族：

- 基础 arithmetic：`add`、`sub`、`mul`、`div`。
- binary / pointwise：`maximum`、`minimum`、`pow`、`atan2`、`hypot`、`logaddexp`、`xlogy`、`fmod`、`remainder`、`floor_divide`、`addcmul`、`addcdiv`、`lerp`、`clamp`。
- unary：`abs`、`neg`、`sqrt`、`exp`、`log`、`log1p`、`log2`、`log10`、`sigmoid`、`tanh`、`acos`、`atan`、`asinh`、`atanh`、`erfinv`、`tan`、`sinh`、`sin`、`cos`、`reciprocal`、`rsqrt`、`floor`、`ceil`、`round`、`trunc`、`sign`、`frac`、`nan_to_num`。
- activation：`relu`、`silu`、`hardswish`、`hardsigmoid`、`leaky_relu`、`gelu`、`mish`、`hardtanh`、`threshold`、`elu`、`softplus`。
- reduce：`min`、`max`、`sum`、`prod`、`mean`。
- softmax / shape-sensitive op：`_softmax`、`_log_softmax`、`glu`。
- logical / bitwise：`logical_not`、`logical_and`、`logical_or`、`logical_xor`、`bitwise_and`、`bitwise_or`、`bitwise_xor`、`bitwise_right_shift`、`bitwise_not`。

仍待处理或暂缓的 P1-T03 范围：

- 比较类 `gt`、`lt`、`eq` 等 bool output 路径。
- `where` 的 bool condition descriptor/layout。
- `all`、`any`、`std`、`var` 等 reduce 统计类。
- `reshape/view/squeeze/unsqueeze/permute/transpose/cat/stack/chunk/split` 等 shape 类算子的完整 gate。
- `index/index_put/gather/scatter` 等 indexing。
- `fill_/zeros/ones/arange` 等 fill/factory。
- `batch_norm/layer_norm/group_norm` 等 normalization。

## 5. 建议拆分成的专利主题

### 主题 A：PyTorch DLC Backend 插件化算子迁移方法

重点保护：

- fork 内 DLC dispatch 到插件 `PrivateUse1` dispatch 的迁移。
- `KernelDesc` 到插件侧 `TPUKernelDesc` 的适配。
- 标准 ATen 算子与 DLC 私有算子的分层注册。

适合标题：

- 一种 PyTorch DLC Backend 的插件化算子迁移方法、装置及存储介质。

### 主题 B：面向 AI 加速器 padded layout 的算子参数描述方法

重点保护：

- PyTorch logical tensor 到 DLC padded physical descriptor 的转换。
- dtype、shape、output、scalar、dim reversal 的统一打包。
- bool/bf16/int32 等特殊 dtype descriptor 扩展。

适合标题：

- 一种面向 Chipltech-Family Accelerator 的张量描述符生成和算子发射方法。

### 主题 C：基于真实硬件 gate 的渐进式算子迁移验证方法

重点保护：

- scoped runtime build。
- public API + dispatch table + launch counter + CPU Reference 的组合验证。
- 不依赖 full runtime 的基础算子迁移闭环。

适合标题：

- 一种 AI 加速器后端算子迁移的真实硬件渐进验证方法。

### 主题 D：基于 DLC Custom Kernel 的 ATen 复合算子设备侧实现方法

重点保护：

- 使用已有 DLC Custom Kernel 组合实现 ATen 复合语义。
- 中间 tensor 留在 device HBM。
- 按 dtype 和 overload 选择不同 kernel 或 composite 策略。

适合标题：

- 一种基于多 DLC Custom Kernel 链式发射的 PyTorch 复合算子实现方法。

## 6. 推荐优先写的第一篇

建议第一篇优先写 **主题 C + 主题 A 的组合**：

**题目暂定：一种 PyTorch DLC Backend 插件化算子迁移及真实硬件渐进验证方法。**

原因：

- 它覆盖当前团队正在做的主线工作。
- 有明确的工程证据：P0/P1 gate、真实硬件测试、dispatch 注册、launch counter。
- 相比单个算子实现，更容易体现系统性技术方案。
- 后续可以从中拆出 layout descriptor 和 composite lowering 两篇子专利。

## 7. 第一篇技术方案草稿

### 7.1 技术问题

如何在不等待完整 PyTorch DLC Backend runtime 全量恢复的情况下，将原 PyTorch fork 内的 DLC ATen 算子迁移为独立插件算子，并确保迁移后的算子真实运行在 Chipltech-Family Accelerator 硬件上，而不是停留在 host fallback、mock runtime 或仅编译通过状态。

### 7.2 技术方案

提出一种算子插件化迁移与真实硬件渐进验证方法，包括：

1. 在 PyTorch 插件中注册 `PrivateUse1` backend，并将用户可见设备名映射到该 backend。
2. 为 ATen 标准算子建立插件侧 `PrivateUse1` dispatch 注册表。
3. 将原 PyTorch DLC Backend 中基于 `KernelDesc` 的算子实现迁移为插件侧 `TPUKernelDesc` 实现。
4. 在 `TPUKernelDesc` 中统一打包输入 tensor、输出 tensor、scalar 参数、dtype descriptor、padded layout descriptor 和 dim 转换信息。
5. 通过 DLC Runtime / DLCSynapse 发射命名 DLC Custom Kernel。
6. 设置 scoped P1 runtime build，只编译基础算子迁移所需运行时表面。
7. 通过 public API 测试触发 ATen dispatch，并结合 dispatch table、kernel launch counter 和 CPU Reference 结果比较，确认算子经过 Real DLC Hardware 数据通路。
8. 对 DLC 私有算子或模型专用算子，不注册到 `aten::`，而注册为 `torch.ops.tpu.*` 自定义算子。

### 7.3 技术效果

- 降低 PyTorch DLC Backend 从 fork 模式迁移到插件模式的复杂度。
- 在 full runtime 未完全恢复时，仍可推进基础算子真实硬件迁移。
- 保持 PyTorch 标准 ATen API 语义与 DLC 私有扩展边界。
- 通过真实硬件 gate 提高迁移可信度，减少 host fallback 误判。
- 为后续神经网络核心算子、Autograd、DLC Attention Backend 和 vLLM DLC Custom Op 提供稳定基础。

## 8. 证据和代码位置

PyTorch DLC Backend 插件仓库：

- 迁移计划：`docs/tpu/migration_plan/README.md`
- P1 计划：`docs/tpu/migration_plan/phase1_operator_layer.md`
- 当前 P1 执行边界：`docs/tpu/migration_plan/phase1_operator_layer.current.md`
- 当前任务状态：`docs/tpu/migration_plan/task_overview.current.md`
- P1-T03 gate：`ci/check_p1_t03_basic_ops.sh`
- P1 基础算子实现：`torch_tpu/csrc/P1BasicOps.cpp`
- `TPUKernelDesc`：`torch_tpu/csrc/framework/TPUKernelDesc.cpp`
- DLC Runtime wrapper：`torch_tpu/csrc/core/tpu/interface/SynapseInterface.cpp`
- P1 hardware tests：`test/tpu/test_p1_basic_ops.py`

Obsidian / 知识库相关：

- 术语表：`../chipltech-knowledge-base/CONTEXT.md`
- 算子接入指南：`../chipltech-knowledge-base/pytorch-dlc-backend/operator-integration-guide.md`

## 9. 后续补充材料清单

申请前建议补齐：

1. 当前 P1-T03 的完整测试日志，包含 Real DLC Hardware `device_count=8`。
2. `aten::add.Tensor` 等典型算子的 dispatch table 输出。
3. `_tpu_p1LaunchedKernelOps()` 前后变化截图或日志。
4. 典型算子链路图：`torch.add -> PrivateUse1 -> P1BasicOps -> TPUKernelDesc -> DLCSynapse -> DLC Custom Kernel`。
5. 一个 composite 算子例子，例如 `addcmul` 或 `minimum`，展示多个 DLC Custom Kernel 串联且中间结果不回 CPU。
6. 一个 bool descriptor 问题反例，说明现有难点和本方案中 descriptor 扩展的重要性。
7. 与旧 PyTorch fork 模式的对比表。
8. 与 pytorch_tpu CANN/AclOp 方案的对比表，强调本方案使用 DLC KernelDesc launch protocol，不复用 AclOp。

## 10. 暂定权利要求骨架

### 权利要求 1：方法独立权利要求草稿

一种 PyTorch DLC Backend 的插件化算子迁移与真实硬件验证方法，其特征在于，包括：

1. 在 PyTorch 插件中注册 `PrivateUse1` 后端，并将 PyTorch public API 产生的 ATen 算子请求路由到所述 `PrivateUse1` 后端；
2. 在插件侧为标准 ATen 算子建立 dispatch 注册项；
3. 将所述 ATen 算子的输入 tensor、输出 tensor 和 scalar 参数转换为面向 Chipltech-Family Accelerator 的 kernel descriptor；
4. 通过所述 kernel descriptor 调用 DLC Runtime 或 DLCSynapse 发射对应的 DLC Custom Kernel；
5. 使用 scoped runtime build 构建基础算子验证运行时；
6. 通过 public API、dispatch 表、kernel launch 计数和 CPU Reference 比较确认所述 ATen 算子在 Real DLC Hardware 上执行。

### 从属权利要求候选

- 所述 kernel descriptor 包含 DLC padded layout、dtype descriptor、物理 storage 字节数和 PyTorch dim 到 kernel dim 的转换信息。
- 所述 scoped runtime build 不包含 distributed、profiler、compiler 子系统。
- 所述方法对 `.out` 变体验证调用方提供的 output tensor 是否被 Real DLC Hardware 写入。
- 所述方法对无法一一映射的 ATen 算子，通过多个 DLC Custom Kernel 链式发射实现，并保持中间 tensor 位于 device HBM。
- 所述方法将标准 ATen 算子注册到 `aten::`，将 DLC 私有算子注册到独立自定义 namespace。

## 11. 风险与边界

需要注意：

- `PrivateUse1` 本身是 PyTorch 已有机制，不能单独作为创新点；创新点应落在 DLC Backend 插件化迁移、KernelDesc 参数打包、scoped hardware gate 和 Chipltech-Family Accelerator layout 适配组合上。
- `KernelDesc` 思路在原 PyTorch DLC Backend 中已有，专利点应强调迁移到插件化、`PrivateUse1`、scoped runtime 和真实硬件渐进验证的组合。
- 单个 arithmetic 算子实现通常创新性弱；系统性的迁移和验证方法更适合作为第一篇。
- CANN/AclOp 不是本方案技术来源，文档中应避免把 pytorch_tpu 原 `ops` 路径写成 DLC 算子迁移来源。
- 当前 bool output、where condition、shape/indexing/fill/normalization 尚未完整完成，不应在正式材料里写成已全部落地。

## 12. 给团队讨论的问题

1. 是否将第一篇聚焦为“迁移和验证方法”，而不是“算子实现方法”？
2. 是否需要把 `TPUKernelDesc` 改名为更中性的 `DlcKernelDesc`，避免正式材料中出现迁移期命名？
3. 是否能补一张真实硬件执行链路图？
4. 是否能提供原 fork 模式与插件模式的构建/维护成本对比？
5. 是否已有对外公开文档或论文披露过同样的 scoped runtime hardware gate 思路？
6. 团队成员贡献边界如何记录，后续发明人排序需要提前整理。


# PyTorch DLC Backend 插件文档索引

更新时间：2026-08-06  
适用范围：当前 `pytorch-tpu` 仓库中与项目介绍、架构、迁移进度、缺陷、验证和测试相关的文档。  
维护原则：当前状态看“权威入口”，历史过程看“快照/日报”，逐项结论看“inventory/evidence”，不要用工作笔记中的旧数字替代最新状态。

## 1. 新人推荐阅读顺序

如果只需要快速理解项目和当前状态，按以下顺序阅读：

1. [README_zh.md](../../README_zh.md)：仓库用途、WIP 边界和基本能力。
2. [CONTRIBUTING.md](../../CONTRIBUTING.md)：项目架构、构建和贡献入口。
3. [迁移文档入口](migration_plan/README.md)：迁移文档的权威关系和统计口径。
4. [当前状态与收尾计划](migration_plan/current.md)：迁移阶段、当前 blocker 和验收门禁。
5. [初版插件可用基线](../mine/initial-plugin-baseline.md)：PyTorch 2.12 插件当前可用边界和固定复验命令。
6. [`test_tpu` 运行进度](../mine/test-tpu-progress.md)：测试 case 状态、问题池和测试 runner 口径。
7. [PyTorch 2.12 问题清单](../mine/3.12problems.md)：2.12 兼容、Runtime、AOTI、Profiler、MoE 等剩余问题。
8. [P1 缺陷账本](evidence/p1-defect-ledger.md)：逐项缺陷、状态、复现命令和证据。
9. [端到端功能验收指南](end-to-end-validation-guide.md)：从环境、构建、安装到硬件验收的完整流程。

## 2. 文档状态和权威层级

| 层级 | 主要入口 | 用途 | 使用规则 |
| --- | --- | --- | --- |
| 当前权威状态 | [migration_plan/current.md](migration_plan/current.md) | 阶段状态、剩余任务、迁移验收口径 | 迁移阶段和源算子总体状态以此为准 |
| 当前插件基线 | [initial-plugin-baseline.md](../mine/initial-plugin-baseline.md) | PyTorch 2.12 可用插件门禁 | 判断“初版插件可用”时使用，不等于完整生态支持 |
| 当前测试状态 | [test-tpu-progress.md](../mine/test-tpu-progress.md) | `test_tpu` case 状态、失败池、DEFERRED | 测试问题池和 runner 结果以此为准 |
| 逐项清单 | [inventories/](inventories/) | ATen、Autograd、Custom Op 的逐项状态 | 统计只能按各 inventory 的适用范围解释 |
| 缺陷证据 | [evidence/](evidence/) | 复现命令、日志、硬件证据和根因 | fixed/blocked/mitigated 必须以证据为依据 |
| 阶段历史 | [daily_reports/consolidated.md](daily_reports/consolidated.md) | P0-P2 日报合并记录 | 只用于追溯，不覆盖当前状态 |
| 工作快照 | [docs/mine/](../mine/README.md) | 开发过程中的总结、测试批次和调用路径 | 必须检查快照日期，不能自动当作最新结论 |
| 原始计划 | [migration_plan_original/](migration_plan_original/task_overview.md) | 原计划任务和阶段目标 | 只说明计划来源，不作为当前完成数字 |

当前文档中同时存在 2026-07-23、2026-07-27、2026-07-31 等不同快照日期；例如迁移总览数字和 `test_tpu` 运行数字服务于不同对象，不应直接相加或互相替代。

## 3. 项目介绍和架构

### 3.1 对外/仓库级介绍

| 文档 | 内容 |
| --- | --- |
| [README.md](../../README.md) | 英文项目概述、WIP 状态、目标能力和快速开始 |
| [README_zh.md](../../README_zh.md) | 中文项目概述和目标能力 |
| [CONTRIBUTING.md](../../CONTRIBUTING.md) | 项目架构、构建、测试、贡献流程 |
| [docs/mine/README.md](../mine/README.md) | 内部技术文档集入口和阅读导航，快照日期 2026-07-22 |
| [docs/tpu/plugin_requirements/README.md](plugin_requirements/README.md) | 插件需求文档总入口和模块要求 |
| [plugin_requirements/00_overview.md](plugin_requirements/00_overview.md) | 插件总体目标、阶段边界和能力分层 |

### 3.2 插件需求和模块边界

以下文档是按模块组织的需求基线，适合确认“应该支持什么”：

| 文档 | 主题 |
| --- | --- |
| [01_build_system.md](plugin_requirements/01_build_system.md) | 构建、依赖和 wheel |
| [02_core_runtime.md](plugin_requirements/02_core_runtime.md) | device、allocator、storage、stream/event、Runtime |
| [03_operator_framework.md](plugin_requirements/03_operator_framework.md) | ATen dispatch、KernelDesc、layout 和算子框架 |
| [04_codegen.md](plugin_requirements/04_codegen.md) | native functions、生成注册和测试信息 |
| [05_distributed.md](plugin_requirements/05_distributed.md) | ProcessGroup 和 DLCCL |
| [06_compiler_backend.md](plugin_requirements/06_compiler_backend.md) | Dynamo、Inductor、AOTI |
| [07_python_api.md](plugin_requirements/07_python_api.md) | Python API、设备模块和用户入口 |
| [08_testing_ci.md](plugin_requirements/08_testing_ci.md) | 测试矩阵、CI、验收和失败分类 |
| [09_profiler.md](plugin_requirements/09_profiler.md) | Profiler 和 trace 能力 |

### 3.3 现有代码审计

以下文档描述迁移前的代码结构和风险，属于设计/审计参考，不等同于当前实现状态：

| 文档 | 主题 |
| --- | --- |
| [01_core_device_dispatch_registration.md](existing_code_audit/01_core_device_dispatch_registration.md) | PrivateUse1、device dispatch 和注册链 |
| [02_c10_dlc_runtime.md](existing_code_audit/02_c10_dlc_runtime.md) | c10、Runtime、stream/event、allocator |
| [03_aten_dlc_backend.md](existing_code_audit/03_aten_dlc_backend.md) | 原生产 PyTorch DLC Backend |
| [04_native_operators.md](existing_code_audit/04_native_operators.md) | native operator 和 kernel 接入 |
| [05_python_bindings_package.md](existing_code_audit/05_python_bindings_package.md) | Python package、bindings 和 API |
| [06_distributed_communication_dlccl.md](existing_code_audit/06_distributed_communication_dlccl.md) | 分布式和 DLCCL |
| [07_build_system_codegen.md](existing_code_audit/07_build_system_codegen.md) | build、codegen 和发布 |
| [08_tests_documentation.md](existing_code_audit/08_tests_documentation.md) | 测试目录、测试框架和文档现状 |
| [DLC_adaptation_plan.md](existing_code_audit/DLC_adaptation_plan.md) | 原有 DLC 适配方案和风险拆分 |

### 3.4 当前调用路径和专项说明

| 文档 | 主题 |
| --- | --- |
| [device-usage.md](../mine/device-usage.md) | DLC Platform 环境和设备使用 |
| [build-and-release-chain.md](../mine/build-and-release-chain.md) | YAML/codegen、CMake、wheel 和验证链 |
| [data-transfer-and-hbm-layout.md](../mine/data-transfer-and-hbm-layout.md) | H2D/D2H/D2D 和 padded-row layout |
| [distributed-training-call-path.md](../mine/distributed-training-call-path.md) | DDP/FSDP/DTensor 到 ProcessGroup/DLCCL |
| [compiler-call-path.md](../mine/compiler-call-path.md) | Dynamo、Inductor、extern lowering、AOTI |
| [profiler-call-path.md](../mine/profiler-call-path.md) | Profiler public API、Runtime 和 trace |
| [runtime-synapse-abi.md](../mine/runtime-synapse-abi.md) | DLCSynapse/DLC Runtime ABI 和调用约束 |
| [pytorch_npu_structure.md](pytorch_npu_structure.md) | 历史 pytorch_npu 目录结构参考，非当前实现基线 |
| [standard_pytorch_wheel_quickstart.md](standard_pytorch_wheel_quickstart.md) | 标准 PyTorch wheel 安装和最小启动 |
| [docs/api/torch_tpu_apis.md](../api/torch_tpu_apis.md) | 历史 API 对照表，使用前需确认当前实现 |

## 4. 当前进度和迁移计划

### 4.1 当前状态

| 文档 | 状态/作用 |
| --- | --- |
| [migration_plan/README.md](migration_plan/README.md) | 迁移文档总入口；明确 current、traceability、matrix、evidence 的分工 |
| [migration_plan/current.md](migration_plan/current.md) | 迁移阶段和当前收尾计划的唯一权威入口 |
| [migration_plan/original-plan-traceability.md](migration_plan/original-plan-traceability.md) | 原始 P0-P3 任务到实现、证据和 blocker 的逐项溯源 |
| [migration_plan/builtin-dlc-to-plugin-backend.md](migration_plan/builtin-dlc-to-plugin-backend.md) | Built-in Backend 到 PrivateUse1 插件的长期架构决策 |
| [migration_plan/pytorch-2.12-plugin-compatibility.md](migration_plan/pytorch-2.12-plugin-compatibility.md) | PyTorch 2.12 ABI/API、C++20、HostAllocator、AOTI 等兼容矩阵 |
| [daily_reports/consolidated.md](daily_reports/consolidated.md) | P0-P2 历史日报和阶段收口过程 |

### 4.2 原始计划和历史要求

这些文件保留原始任务来源，不能替代 `migration_plan/current.md`：

| 文档 | 主题 |
| --- | --- |
| [task_overview.md](migration_plan_original/task_overview.md) | 原始任务总览 |
| [phase0_scaffold_and_runtime.md](migration_plan_original/phase0_scaffold_and_runtime.md) | P0 runtime 和工程骨架 |
| [phase1_operator_layer.md](migration_plan_original/phase1_operator_layer.md) | P1 算子层 |
| [phase2_distributed_and_advanced.md](migration_plan_original/phase2_distributed_and_advanced.md) | P2 分布式和高级能力 |
| [phase3_ecosystem.md](migration_plan_original/phase3_ecosystem.md) | P3 生态和发布 |

### 4.3 工作区进度快照

| 文档 | 快照性质 |
| --- | --- |
| [progress.md](../mine/progress.md) | 迁移进度摘要，明确状态来源为 `current.md`，快照日期 2026-07-23 |
| [initial-plugin-baseline.md](../mine/initial-plugin-baseline.md) | 2026-07-31 初版插件可用基线、固定脚本和硬件 gate |
| [3.12problems.md](../mine/3.12problems.md) | PyTorch 2.12 问题池和已解除/仍存在的适配边界，更新日期 2026-07-31 |
| [test-tpu-progress.md](../mine/test-tpu-progress.md) | `test_tpu` 的当前问题池和状态表，最后更新 2026-07-31 |

## 5. 缺陷、阻塞和风险

### 5.1 缺陷权威入口

| 文档 | 内容 |
| --- | --- |
| [evidence/p1-defect-ledger.md](evidence/p1-defect-ledger.md) | P1 缺陷逐项账本：现象、状态、复现命令、处理、Real DLC Hardware 证据 |
| [inventories/blocked-incompatible-operator-checklist.md](inventories/blocked-incompatible-operator-checklist.md) | ATen、Autograd、Canonical Custom 的完整 blocked 条目清单 |
| [evidence/blocked-operator-handling.md](evidence/blocked-operator-handling.md) | blocker 分类、owner、ABI、恢复条件和处理手册 |
| [evidence/kernel-command-completion-root-cause.md](evidence/kernel-command-completion-root-cause.md) | kernel command completion 卡死/超时的根因证据 |
| [dlc-driver-remediation.md](dlc-driver-remediation.md) | DLC driver、Runtime、queue/completion 相关的整改记录 |

### 5.2 证据和复现资料

| 文档/目录 | 内容 |
| --- | --- |
| [evidence/post-p1-validation-2026-07-15.md](evidence/post-p1-validation-2026-07-15.md) | P1 后验证阶段快照 |
| [evidence/p2a-tpuccl-process-group-2026-07-16.md](evidence/p2a-tpuccl-process-group-2026-07-16.md) | TPUCCL ProcessGroup 证据 |
| [evidence/p2a-tpuccl-utils-2026-07-16.md](evidence/p2a-tpuccl-utils-2026-07-16.md) | TPUCCL 工具和辅助路径证据 |
| [evidence/](evidence/) | markdown 证据、validation run JSON、日志索引和硬件结果；机器生成的逐批 JSON 不在本索引中逐个列出 |
| [inventories/](inventories/) | 逐算子 inventory、yaml 原始数据和 blocked 清单 |

### 5.3 测试相关缺陷审计

| 文档 | 内容 |
| --- | --- |
| [test_tpu-change-audit.md](../mine/test_tpu-change-audit.md) | `test_tpu` 阶段性改动审计，记录 runner、容差、domain 和 DEFERRED 变化 |
| [test_tpu-review-2026-08-06.md](../mine/test_tpu-review-2026-08-06.md) | 当前 `test_tpu` 复审，重点是测试语义、覆盖范围和评测影响 |
| [test-tpu-progress.md](../mine/test-tpu-progress.md) | 当前测试问题池、FAILED/DEFERRED 口径和固定基线入口 |
| [3.12problems.md](../mine/3.12problems.md) | PyTorch 2.12 适配缺陷和未关闭能力边界 |
| [qwen3-32B推理测试.md](../mine/qwen3-32B推理测试.md) | Qwen3-32B 端到端推理环境和历史结果记录 |
| [vllm跑推理模型.md](../mine/vllm跑推理模型.md) | vLLM 模型推理、算子替换和性能/精度观察记录 |

## 6. 测试、验证和评测

### 6.1 测试入口和运行说明

| 文档 | 内容 |
| --- | --- |
| [test/README.md](../../test/README.md) | 仓库标准测试框架、测试目录和运行方式 |
| [plugin_requirements/08_testing_ci.md](plugin_requirements/08_testing_ci.md) | 测试/CI 需求、门禁和结果分类 |
| [end-to-end-validation-guide.md](end-to-end-validation-guide.md) | 从环境准备到 wheel、Real DLC Hardware 和发布验收 |
| [background-validation.md](background-validation.md) | ATen/Autograd/Custom inventory 后台验证和 shard 运行方法 |
| [existing_code_audit/08_tests_documentation.md](existing_code_audit/08_tests_documentation.md) | 测试体系现状和历史测试目录关系 |
| [test-tpu-progress.md](../mine/test-tpu-progress.md) | `test_tpu` 当前测试结果的唯一工作快照 |
| [test_tpu-review-2026-08-06.md](../mine/test_tpu-review-2026-08-06.md) | `test_tpu` 改动对评测结果的影响审计 |
| [tools/pytorch212/README.md](../../tools/pytorch212/README.md) | PyTorch 2.12 插件构建、硬件 gate 和批量测试入口 |

### 6.2 `test_tpu` 内部操作文档

这些文档位于测试目录顶层，描述旧测试体系的使用方式和调试方法：

| 文档 | 内容 |
| --- | --- |
| [1.0 setup.md](../../test_tpu/1.0%20setup.md) | 测试环境和初始设置 |
| [1.1 environ.md](../../test_tpu/1.1%20environ.md) | 环境变量和运行环境 |
| [2.0 insert kernel to pytorch.md](../../test_tpu/2.0%20insert%20kernel%20to%20pytorch.md) | 将 kernel 接入 PyTorch 测试链 |
| [2.1 native_functions.md](../../test_tpu/2.1%20native_functions.md) | native functions 配置和生成 |
| [3.0 add unit tests.md](../../test_tpu/3.0%20add%20unit%20tests.md) | 添加单元测试 |
| [3.1 debug unit tests.md](../../test_tpu/3.1%20debug%20unit%20tests.md) | 单元测试调试 |
| [4.0 debug models.md](../../test_tpu/4.0%20debug%20models.md) | 模型级调试 |

### 6.3 测试资产、矩阵和结果数据

| 资产 | 内容 |
| --- | --- |
| [inventories/p1-forward-registration-coverage.md](inventories/p1-forward-registration-coverage.md) | P1 forward registration 覆盖 |
| [inventories/p1-full-aten-inventory.md](inventories/p1-full-aten-inventory.md) | ATen 全量适用项和逐项状态 |
| [inventories/p1-full-custom-schema-inventory.md](inventories/p1-full-custom-schema-inventory.md) | Custom schema 全量状态 |
| [inventories/source-to-plugin-functional-matrix.md](inventories/source-to-plugin-functional-matrix.md) | 原 Backend 到插件的 source-to-plugin 功能矩阵 |
| [docs/mine/test-tpu-batch-results.jsonl](../mine/test-tpu-batch-results.jsonl) | `test_tpu` 历史逐 case 批次结果；必须结合状态、scope、timeout 和日期解释 |
| `test/` | PyTorch 标准单元测试、distributed、profiler、compiler、allocator 等测试集 |
| `test_tpu/` | ATen、copy、distributed、vLLM、SGLang、Transformers 和 stuck 专项测试 |
| `tools/pytorch212/` | PyTorch 2.12 构建、runner diagnostics、baseline 和批量结果工具 |

## 7. 构建、环境和发布辅助文档

这些文档不是进度/缺陷/测试的主入口，但执行验证时经常需要：

| 文档 | 内容 |
| --- | --- |
| [standard_pytorch_wheel_quickstart.md](standard_pytorch_wheel_quickstart.md) | 标准 PyTorch wheel 的安装和启动 |
| [ci/docker/README.md](../../ci/docker/README.md) | CI Docker 运行和构建说明 |
| [docs/mine/dlc_base每日镜像docker.md](../mine/dlc_base每日镜像docker.md) | DLC base 镜像和开发容器说明 |
| [docs/mine/dlc环境配置更新各个仓,.md](../mine/dlc环境配置更新各个仓,.md) | 多仓源码、依赖和容器环境更新说明 |
| [docs/mine/CLTech-Init用户使用说明.md](../mine/CLTech-Init用户使用说明.md) | CLTech-Init、硬件检测和初始化工具 |
| [docs/DLCs/docker.md](DLCs/docker.md) | DLC 容器说明 |
| [docs/DLCs/persisd.md](DLCs/persisd.md) | 持久化/环境辅助说明 |

## 8. 其他文档的使用边界

以下文件可以查阅，但不应作为当前项目状态的主要依据：

- [docs/RELEASENOTE_zh/RELEASENOTE.md](../RELEASENOTE_zh/RELEASENOTE.md) 和英文 release note：历史 FrameworkPTAdapter 发布说明，不代表当前 `torch_tpu` 插件状态。
- [docs/api/torch_tpu_apis.md](../api/torch_tpu_apis.md)：历史 Ascend API 对照表，需结合当前代码确认，不能单独作为 API 契约。
- `migration_plan_original/`：原始计划，不是当前完成数字来源。
- `docs/mine/` 中未标注当前状态的调用路径、环境和模型笔记：作为工程背景或历史经验使用，先核对日期和当前代码。
- [qwen3-32B推理测试.md](../mine/qwen3-32B推理测试.md) 和 [vllm跑推理模型.md](../mine/vllm跑推理模型.md) 中的模型结果是历史实验记录；性能、输出异常和环境分支信息不能直接当作当前基线，需按记录中的环境和提交复验。
- `docs/tpu/evidence/p1-validation-runs/` 等机器生成 JSON：作为逐项证据使用，不能只按文件名推断最终状态；应通过 inventory、ledger 或当前状态文档聚合。

## 9. 文档维护建议

1. 阶段状态只更新 [migration_plan/current.md](migration_plan/current.md)，不要在多个摘要文档中复制新的总数字。
2. `test_tpu` 状态只更新 [test-tpu-progress.md](../mine/test-tpu-progress.md)，批次明细保留在 JSONL 和日志目录。
3. 缺陷先写入 [p1-defect-ledger.md](evidence/p1-defect-ledger.md) 或对应 evidence，再在 current/progress 摘要中引用。
4. 新的测试改动审计写入 [test_tpu-review-2026-08-06.md](../mine/test_tpu-review-2026-08-06.md)，不要把迁移名称兼容、测试语义变化和硬件缺陷混成一条状态。
5. 新增文档应标注更新时间、状态来源、适用环境和“当前结论/历史证据”边界。
6. 修改迁移状态、inventory、evidence 或测试状态后，运行仓库已有的 docs/inventory consistency gate（如 `ci/check_tpu_docs.py` 所覆盖的检查）。

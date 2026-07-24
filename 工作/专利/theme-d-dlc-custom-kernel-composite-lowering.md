# 主题 D：基于 DLC Custom Kernel 的 ATen 复合算子设备侧实现方法

> 状态：专利交底草稿  
> 假设前提：项目文档、composite lowering 表、kernel launch trace、数值验证日志均可补齐  
> 适用对象：PyTorch DLC Backend、DLC Custom Kernel、TPUKernelDesc、Real DLC Hardware  
> 说明：本文为技术交底草稿，不是正式权利要求书。

## 1. 拟定题目

一种基于多 DLC Custom Kernel 链式发射的 PyTorch ATen 复合算子实现方法。

## 2. 摘要草稿

本方案公开一种在 PyTorch DLC Backend 中实现 ATen 复合算子的方法。对于底层 DLC Custom Kernel 未直接提供一一对应实现的 ATen 算子，插件侧根据 PyTorch 语义将该算子拆解为多个已有 DLC Custom Kernel 的链式发射过程，并在 Real DLC Hardware 的 device memory 中保存中间 tensor。该方法通过 `TPUKernelDesc` 为每一步发射打包输入、输出、scalar 和 dtype/layout descriptor，并通过 CPU Reference 或 Hardware-Aware Reference 校验最终结果。该方法可以在不等待所有专用 DLC Custom Kernel 完成的情况下扩展 ATen 算子覆盖。

## 3. 背景技术

PyTorch ATen 算子语义丰富，包含大量 overload、`.out` 变体、scalar 参数和 dtype 组合。DLC Custom Kernel 仓库中的底层 kernel 不一定与每个 ATen schema 一一对应。

如果每个 ATen 算子都等待专用 DLC Custom Kernel，会导致：

1. 算子覆盖推进慢。
2. 基础模型 forward 所需算子链路难以快速闭环。
3. 已有 DLC Custom Kernel 的能力无法复用。
4. 部分 PyTorch 语义实际上可以由已有 kernel 等价组合表达。

## 4. 要解决的技术问题

如何在保持 PyTorch ATen 语义的前提下，通过已有 DLC Custom Kernel 组合实现缺少直接 kernel 的 ATen 算子，并确保中间结果不回退到 CPU。

## 5. 技术方案

### 5.1 建立 ATen 到 DLC kernel 的 lowering 规则

对每个 ATen 算子建立 lowering 规则：

- 直接 lowering：ATen 算子直接映射到单个 DLC Custom Kernel。
- 参数变换 lowering：通过 scalar 改写或 alpha 改写复用已有 kernel。
- composite lowering：通过多个 DLC Custom Kernel 串联实现。
- 暂缓 lowering：由于 descriptor/layout/dtype 问题暂不纳入 gate。

### 5.2 设备侧 temporary tensor

对于 composite lowering：

1. 在 device 上创建 temporary tensor。
2. 为 temporary tensor 生成 `TPUKernelDesc` output descriptor。
3. 上一步 output 作为下一步 input。
4. 中间结果保持在 HBM，不进行 CPU 回拷。

### 5.3 多 kernel 链式发射

每一步执行：

1. 检查输入 dtype、shape 和 device。
2. 创建或校验 output tensor。
3. 打包 input/output/scalar。
4. 发射对应 DLC Custom Kernel。
5. 将输出传递给下一步。

### 5.4 PyTorch 语义保持

对每个 composite 规则显式保持 PyTorch 语义，例如：

- `add(self, other, alpha)` 表示 `self + alpha * other`。
- `sub(self, other, alpha)` 表示 `self - alpha * other`。
- `addcmul(self, t1, t2, value)` 表示 `self + value * t1 * t2`。
- `lerp(start, end, weight)` 表示 `start + weight * (end - start)`。

### 5.5 数值验证

最终输出与 CPU Reference 或 Hardware-Aware Reference 比较。对 bf16、近似 unary 或 reciprocal 类路径使用预期容差。

## 6. 实施例

### 6.1 `sub` 使用 add kernel 实现

PyTorch 语义：

```text
sub(self, other, alpha) = self - alpha * other
```

lowering：

```text
custom_add_tensor(self, other, alpha = -alpha)
```

效果：

- 无需单独实现 sub kernel。
- 保持 `.out` 变体写入 output tensor。

### 6.2 `minimum` 使用 `neg + maximum + neg`

数学关系：

```text
min(a, b) = -max(-a, -b)
```

lowering：

```text
tmp1 = custom_neg(a)
tmp2 = custom_neg(b)
tmp3 = custom_maximum(tmp1, tmp2)
out = custom_neg(tmp3)
```

可根据实现优化为减少 temporary 或复用 output。

### 6.3 `addcmul` 链式发射

PyTorch 语义：

```text
out = self + value * tensor1 * tensor2
```

lowering：

```text
product = custom_mul(tensor1, tensor2)
scaled = custom_mul_scalar(product, value)
out = custom_add(self, scaled)
```

中间 `product` 和 `scaled` 均为 device tensor。

### 6.4 `lerp` 链式发射

PyTorch 语义：

```text
out = start + weight * (end - start)
```

lowering：

```text
delta = custom_add(end, start, alpha=-1)
scaled = custom_mul(delta, weight)
out = custom_add(start, scaled)
```

当 weight 为 scalar 或 tensor 时选择不同 DLC Custom Kernel。

## 7. 技术效果

本方案至少具有以下效果：

1. 在底层 DLC Custom Kernel 不完全覆盖 ATen schema 时快速扩展算子覆盖。
2. 复用已有 DLC Custom Kernel，降低 kernel 开发量。
3. 中间结果保留在 Real DLC Hardware device memory，避免 CPU fallback。
4. 支持 dtype/overload 差异化选择 lowering 规则。
5. 为后续自动 lowering 表、代码生成和融合优化提供基础。

## 8. 可选权利要求骨架

### 独立权利要求草稿

一种基于多 DLC Custom Kernel 链式发射的 PyTorch ATen 复合算子实现方法，包括：

1. 接收 PyTorch ATen 复合算子的执行请求；
2. 根据所述复合算子的 schema、dtype 和 overload 选择 lowering 规则；
3. 在 AI 加速器 device memory 中创建 temporary tensor；
4. 使用 kernel descriptor 依次打包并发射多个 DLC Custom Kernel；
5. 将前一 DLC Custom Kernel 的输出作为后一 DLC Custom Kernel 的输入；
6. 将最终输出作为所述 ATen 复合算子的结果返回。

### 从属权利要求候选

- 所述 lowering 规则包括通过 alpha 取负复用 add kernel 实现 sub。
- 所述 lowering 规则包括通过 `neg + maximum + neg` 实现 minimum。
- 所述 lowering 规则包括通过 `mul + mul_scalar + add` 实现 addcmul。
- 所述 temporary tensor 不回拷 CPU。
- 所述方法通过 kernel launch 计数确认多 kernel 发射。
- 所述方法根据 dtype 选择 float32、bfloat16 或 int32 kernel。

## 9. 项目文档证据清单

在项目文档完全完成后，本主题需要引用：

- composite lowering 表。
- `addcmul`、`addcdiv`、`minimum`、`lerp` 的实现代码。
- 对应 test case 和真实硬件日志。
- launch counter 增量，证明多 kernel 发射。
- device temporary tensor 创建和释放路径。
- 与 CPU fallback 实现的性能/数据流对比。
- bf16 复合算子的容差说明。

## 10. 风险和边界

- 数学等价关系本身可能属于公知内容；专利点应强调在 PyTorch DLC Backend 插件、DLC Custom Kernel launch protocol、device temporary 和真实硬件 gate 中的工程组合。
- 如果后续底层提供单 kernel 实现，composite lowering 仍可作为 fallback 或过渡策略。
- 需要注意数值差异，特别是 bf16、多步近似和 rounding 行为。


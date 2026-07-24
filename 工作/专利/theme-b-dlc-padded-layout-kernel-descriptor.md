# 主题 B：面向 DLC padded layout 的算子参数描述方法

> 状态：专利交底草稿  
> 假设前提：项目文档、layout 设计文档、descriptor 字段说明、测试样例和 failure case 均可补齐  
> 适用对象：PyTorch DLC Backend、KernelDesc、TPUKernelDesc、DLC Custom Kernel  
> 说明：本文为技术交底草稿，不是正式权利要求书。

## 1. 拟定题目

一种面向 Chipltech-Family Accelerator 的张量描述符生成和算子发射方法。

## 2. 摘要草稿

本方案公开一种将 PyTorch 逻辑 tensor 转换为面向 Chipltech-Family Accelerator 的 DLC Custom Kernel 参数描述符的方法。该方法在保持 PyTorch tensor 逻辑 sizes、strides、storage_offset 语义的基础上，生成包含 dtype descriptor、2D padded layout、物理 storage 字节数、输出 tensor 信息、scalar 参数和 dim 转换信息的 kernel descriptor。该 descriptor 用于通过 DLC Runtime 或 DLCSynapse 发射命名 DLC Custom Kernel，从而解决 PyTorch 逻辑布局与 Chipltech-Family Accelerator 物理执行布局不一致的问题。

## 3. 背景技术

PyTorch tensor 以逻辑 shape、stride 和 storage 表达数据布局。Chipltech-Family Accelerator 的 DLC Custom Kernel 执行时可能需要不同于 PyTorch 逻辑布局的物理布局，例如 2D padded layout、按 dtype 对齐的 dim0、HBM 物理字节数、bool/bf16/int32 等不同 dtype descriptor。

如果只把 PyTorch 的 logical sizes 直接传给 DLC Custom Kernel，可能出现：

1. padded 区域未正确处理。
2. bool output 写入错位。
3. bf16/int32 dtype descriptor 与 kernel 预期不一致。
4. PyTorch dim 与 SynShape/kernel dim 顺序不一致。
5. `.out` 变体输出 tensor 的物理布局与输入不一致。

## 4. 要解决的技术问题

如何在 PyTorch DLC Backend 插件中，将 PyTorch tensor 的逻辑元数据可靠转换为 DLC Custom Kernel 可消费的参数描述，并支持不同 dtype、output tensor、scalar overload、dim 参数和 composite 中间 tensor。

## 5. 技术方案

### 5.1 逻辑 tensor 与物理 descriptor 分离

对每个 PyTorch tensor 保留其逻辑语义：

- logical sizes。
- logical strides。
- storage offset。
- dtype。
- device。

同时生成 DLC 执行所需的物理 descriptor：

- base sizes。
- base strides。
- physical storage sizes。
- 2D padded layout 类型。
- padded dim0。
- HBM physical bytes。
- DLC dtype descriptor。
- tensor role：input、output 或 temporary。

### 5.2 2D padded layout 计算

对于需要 padded layout 的 tensor，根据 dtype 的 element size 计算对齐粒度。例如：

```text
align_elems = alignment_bytes / itemsize
padded_dim0 = round_up(logical_dim0, align_elems)
physical_bytes = padded_dim0 * product(logical_sizes[1:]) * itemsize
```

该计算结果写入 storage descriptor，并在 `TPUKernelDesc` 打包时传入 DLC Custom Kernel。

### 5.3 dtype descriptor 生成

根据 PyTorch dtype 生成 DLC dtype descriptor，例如：

- `torch.float32` -> DLC fp32 descriptor。
- `torch.bfloat16` -> DLC bf16 descriptor。
- `torch.int32` -> DLC int32 descriptor。
- `torch.bool` -> DLC bool descriptor。

该字段用于保证 DLC Custom Kernel 按正确元素宽度和布尔语义解释 HBM 数据。

### 5.4 dim 参数转换

当 PyTorch 算子包含 `dim` 参数时，对 dim 做规范化和反向转换：

```text
normalized_dim = maybe_wrap_dim(py_dim, tensor_dim)
kernel_dim = tensor_dim - 1 - normalized_dim
```

该转换用于适配 PyTorch shape 与 SynShape/kernel 维度顺序相反的情况。

### 5.5 scalar 参数打包

对 scalar 参数区分：

- full scalar。
- scalar lite。
- int scalar。
- float scalar。
- bool scalar。
- scalar list。

并按照 DLC Custom Kernel 的 main 参数顺序打包。

### 5.6 `.out` 和 temporary tensor 处理

对于 `.out` 变体：

1. 检查输出 tensor device、dtype、shape 是否满足要求。
2. 使用调用方提供的 output tensor 生成 output descriptor。
3. 发射 kernel 后验证 output tensor 被写入。

对于 composite 算子：

1. 生成 device temporary tensor。
2. 为 temporary tensor 生成同样的 descriptor。
3. 中间结果不回拷 CPU。

## 6. 实施例

### 6.1 softmax dim 转换

用户调用：

```python
torch.nn.functional.softmax(x_tpu, dim=1)
```

插件侧执行：

1. 规范化 PyTorch dim。
2. 将 PyTorch dim 反向转换为 DLC kernel dim。
3. 将输入 tensor、输出 tensor、dim scalar 打包到 `TPUKernelDesc`。
4. 发射 `custom_softmax`。

### 6.2 bool output descriptor

对于 `logical_xor(bool)`：

1. 输入 tensor dtype 为 bool。
2. 输出 tensor dtype 为 bool。
3. descriptor 中写入 bool dtype。
4. 发射 bool binary DLC Custom Kernel。
5. D2H 回拷后与 CPU Reference 的 bool tensor 比较。

### 6.3 bfloat16 unary descriptor

对于 `torch.sin(x_bfloat16_tpu)`：

1. descriptor 中写入 bf16 dtype。
2. 输出 tensor 保持 bf16。
3. 测试容差按 Hardware-Aware Reference 或 DLC Precision Difference 设置。

## 7. 技术效果

本方案至少具有以下效果：

1. 解耦 PyTorch logical tensor 与 DLC physical tensor。
2. 支持 2D padded layout 下的算子发射。
3. 为 bool、bf16、int32 等 dtype 提供统一 descriptor 扩展点。
4. 支持 `.out` 变体和 composite temporary tensor。
5. 降低 shape、stride、dim、dtype 造成的算子错误。

## 8. 可选权利要求骨架

### 独立权利要求草稿

一种面向 Chipltech-Family Accelerator 的张量描述符生成方法，包括：

1. 获取 PyTorch tensor 的逻辑 sizes、strides、storage offset 和 dtype；
2. 根据所述 dtype 和逻辑 sizes 计算物理 padded layout 信息；
3. 根据所述 dtype 生成 DLC dtype descriptor；
4. 将输入 tensor、输出 tensor、scalar 参数和 layout 信息打包为 kernel descriptor；
5. 通过所述 kernel descriptor 发射 DLC Custom Kernel。

### 从属权利要求候选

- 所述 padded layout 信息包括 padded dim0 和 physical bytes。
- 所述方法包括将 PyTorch dim 转换为 DLC kernel dim。
- 所述方法支持 bool output descriptor。
- 所述方法支持 bfloat16 descriptor 和 DLC Precision Difference 容差验证。
- 所述方法支持调用方提供的 `.out` tensor。
- 所述方法支持 composite 算子的 device temporary tensor descriptor。

## 9. 项目文档证据清单

在项目文档完全完成后，本主题需要引用：

- DLC padded layout 设计文档。
- `TPUKernelDesc` 字段说明。
- `TPUStorageDesc` / storage descriptor 字段说明。
- dtype descriptor 映射表。
- dim reversal 规则说明。
- bool output failure 与修复前后对比。
- bf16 unary 测试结果。
- `.out` 变体写入验证日志。

## 10. 风险和边界

- 2D padded layout 本身如果在旧 DLC fork 中已有，需要强调本方案在 PyTorch 插件、`PrivateUse1`、`TPUKernelDesc` 和真实硬件 gate 中的组合使用。
- bool output、where condition 等当前仍有待完善项，正式材料中应区分已实现和可扩展实施例。
- 不应使用 CUDA thread/block 模型解释本方案。


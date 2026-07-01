# Lab 02: CUDA Vector Add

## 目标

建立最小 CUDA 执行链路直觉：

- host 发起 kernel launch
- kernel 内部用 thread index 访问数据
- device 结果回传 host

## 建议实验步骤

1. 先通读 `vector_add.cu`
2. 修改 `block_size`
3. 打印不同输入规模下的行为
4. 尝试加入越界保护和注释理解执行逻辑

## 重点观察

- `blockIdx.x * blockDim.x + threadIdx.x` 的含义
- 为什么需要边界判断
- host/device 内存拷贝在整个流程中的位置

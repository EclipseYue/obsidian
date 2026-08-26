DLC对应文档主要在这几处：

  - 旧 DLC fork 机制说明：docs/tpu/existing_code_audit/03_aten_dlc_backend.md:180
  - 旧 DLC copy 机制说明：docs/tpu/existing_code_audit/04_native_operators.md:478
  - 插件化要求概览：docs/tpu/plugin_requirements/00_overview.md:785
  - P0 迁移方案：docs/tpu/migration_plan/phase0_scaffold_and_runtime.md:760

  当前代码实际对应：

  - storage desc 字段：torch_tpu/csrc/core/TPUStorageImpl.h:13
  - layout 常量和 padded dim0 计算：torch_tpu/csrc/framework/TpuLayoutHelper.h:8、torch_tpu/csrc/framework/
    TpuLayoutHelper.cpp:36

  - layout 推断：torch_tpu/csrc/framework/TpuLayoutInfer.cpp:7
  - desc 初始化：torch_tpu/csrc/framework/StorageDescHelper.cpp:233
  - padded tensor 检查和 contiguous 处理入口：torch_tpu/csrc/framework/utils/NpuUtils.cpp:31

  机理简化说就是：PyTorch 逻辑 tensor 仍有 sizes/strides/storage_offset，但 TPU storage 额外保存 TpuStorageDesc：

  base_sizes_      // PyTorch 逻辑 size
  base_strides_    // PyTorch 逻辑 stride
  storage_sizes_   // 物理 storage 视角 size
  tpu_layout_      // 0=contiguous, 1=2d_padded
  tpu_dim0_        // padded 后的 dim0

  2D padded 的意思是：硬件不是简单按 numel * itemsize 线性理解，而是把张量压成二维视角，dim0 按对齐粒度补齐，实际存
  储近似是：

  physical_bytes = padded_dim0 * product(sizes[1:]) * itemsize

  当前代码里的 padded dim0 计算是：

  align_elems = 128 / itemsize
  padded_dim0 = round_up(sizes[0], align_elems)

  位置在 torch_tpu/csrc/framework/TpuLayoutHelper.cpp:56。

  但要注意一个现状：文档描述的是旧 DLC fork 的完整机制，里面提到 int8/int16/int32/int64 有不同 layout spec；当前仓
  库迁移代码还比较 P0/占位，FormatHelper::GetStorageSizes 目前直接返回原始 size，没有真正把 padded dim0 写进
  storage_sizes_，见 torch_tpu/csrc/framework/FormatHelper.h:60。所以“字段、接口、检查路径”已经在，但完整物理
  padding 行为还没有完全落成。
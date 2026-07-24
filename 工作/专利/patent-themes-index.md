# PyTorch DLC Backend 专利主题索引

> 状态：内部索引  
> 日期：2026-07-09

## 已拆分主题

1. [[theme-a-pytorch-dlc-backend-plugin-migration|主题 A：PyTorch DLC Backend 插件化算子迁移方法]]
2. [[theme-b-dlc-padded-layout-kernel-descriptor|主题 B：面向 DLC padded layout 的算子参数描述方法]]
3. [[theme-c-real-hardware-progressive-validation|主题 C：基于真实硬件 gate 的渐进式算子迁移验证方法]]
4. [[theme-d-dlc-custom-kernel-composite-lowering|主题 D：基于 DLC Custom Kernel 的 ATen 复合算子设备侧实现方法]]

## 推荐申请顺序

1. 主题 C：真实硬件渐进验证方法。
2. 主题 A：插件化算子迁移方法。
3. 主题 B：padded layout 和 descriptor。
4. 主题 D：composite lowering。

## 推荐理由

主题 C 和主题 A 最贴近当前团队主线，容易用现有 P0/P1 文档、CI gate、真实硬件日志和 dispatch trace 支撑。主题 B 和主题 D 更偏具体技术机制，适合在 layout 文档、descriptor 文档和 composite lowering 表完整后再细化。

## 与综合草稿关系

综合草稿保留在：

[[pytorch-dlc-backend-operator-migration-disclosure-draft]]

该文件适合做专利挖掘总览；四个主题文件适合分别交给代理人展开。


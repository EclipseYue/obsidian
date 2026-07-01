# Lab 01: C++ Dispatch Demo

## 目标

用最小示例理解三件事：

- RAII 如何管理资源生命周期
- 接口如何按 device 做 dispatch
- 为什么这种模式能映射到 PyTorch 的 operator 路由

## 建议实验步骤

1. 先读 `dispatch_demo.cpp`
2. 手动增加一种新的 `DeviceType`
3. 给新设备注册一个实现
4. 观察前端 `run_add` 是否不用改动

## 重点观察

- 前端接口不变
- 后端实现可扩展
- guard 对象析构时自动清理资源

# 后续迭代指南

## 这个仓库下一步怎么长

现在这套内容已经适合做入门到进阶的教学骨架，但如果目标是长期用于学习 PyTorch 源码、做实验、沉淀笔记，建议按下面顺序继续扩。

## 第一优先级：把每章都补成“讲解 + 实验 + 习题”闭环

当前每章已经有讲解和实验目录，下一步建议补：

- 3 到 5 道小题
- 1 个最小可运行实验
- 1 个和 PyTorch 对应的源码观察点

例如：

- C++ 章补模板、RAII、智能指针判断题和代码改造题
- CUDA 章补 thread mapping 和 memory access 分析题
- autograd 章补手推计算图和梯度传播题

## 第二优先级：建立“知识点 -> PyTorch 源码位置”的索引

这是从学基础过渡到读源码的关键层。

建议每章新增一个小节：

- 这个知识点在 PyTorch 里主要出现在哪些目录
- 初读时应该看什么，不应该一开始就看什么

例如可以增加这样的索引字段：

- 主题
- 对应模块
- 推荐入口文件
- 初读目标
- 常见卡点

## 第三优先级：增加实验记录模板

建议每个 `labs/` 目录都增加一个 `notes.md`，统一记录：

- 实验目标
- 环境信息
- 关键现象
- 失败记录
- 结论

这样后续做 compile、fusion、extension 相关实验时，更容易积累可复用认知。

## 第四优先级：加入 benchmark 思维

很多知识点看起来“懂了”，但一跑性能实验才会真正形成系统直觉。

建议后续补充：

- 不同 shape 的运行对比
- fused vs unfused 对比
- eager vs compiled 对比
- 保存 activation vs checkpointing 对比

## 第五优先级：往 PyTorch extension 和 compile 原型推进

当 C++、CUDA、autograd、compiler 这些基础打通后，可以开始做两个综合项目：

### 项目 1：最小 PyTorch extension

目标：

- Python 调 C++
- C++ 调自定义逻辑
- 跑通一条最短扩展链路

### 项目 2：最小 graph rewrite / fusion 原型

目标：

- 手写一个小图表示
- 做一次 pattern match
- 实现一次 rewrite 或 fusion

这两个项目会把前面的前置知识真正串起来。

## 推荐仓库演化路线

可以按下面顺序逐步迭代：

1. 当前骨架版
2. 每章补习题
3. 每章补 PyTorch 源码索引
4. 每章补实验记录模板
5. 加入 benchmark 脚本
6. 加入 extension 项目
7. 加入 compile/fusion 原型项目

## 一个判断标准

如果这个仓库迭代得足够好，你最终应该能做到三件事：

- 遇到 PyTorch 某段源码，知道它依赖哪些前置知识
- 遇到性能问题，知道是 graph、kernel 还是 memory 层问题
- 遇到功能扩展需求，知道该从 Python、C++、CUDA 还是 compile 层切入

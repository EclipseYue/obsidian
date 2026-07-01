# Lab 04: Compiler Basics

## 目标

先不直接实现复杂 compiler，而是明确实验路线。

## 建议扩展方向

1. 表达式树
2. 图遍历和拓扑排序
3. 常量折叠
4. 简单 graph rewrite
5. 两个逐元素操作的手工 fusion 原型

## 推荐最小实验

- 定义一个 `Node`
- 表示 `z = relu(x + y)`
- 打印原始图
- 做一次 rewrite
- 打印 rewrite 后的图

## 学习重点

- 表示先于优化
- rewrite 依赖模式匹配
- lowering 是朝更具体执行形态收缩

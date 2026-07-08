# Git 提交记录与工作日志

## 上游基线

| Commit | 分支 | 作者 | 时间 | 说明 |
| --- | --- | --- | --- | --- |
| `8bc154843ca910fa561cf57ea5eefed8a04dde41` | `origin/master`, `origin/HEAD`, `master` | qingluo `<qingluo@chipltech.com>` | 2026-04-16 10:33:21 +0800 | 上游 master 基线 |

## Phase 0 / TPU 迁移记录

| Commit | 分支 | 作者 | 说明 |
| --- | --- | --- | --- |
| `96a0c2805abb05df274d5e4eae03951ac396fe05` | - | root `<eclipseyue196@gmail.com>` | Complete P0-T06 TPU allocator SDK migration with some of ACL's remaining |
| `0fd442c24c1630f9b2fb4705083bf477137ba1dc` | - | root `<eclipseyue196@gmail.com>` | T07 first check pass |
| `c846364bff056dd4b87fe56fa22c13edb31d66ec` | - | root `<eclipseyue196@gmail.com>` | feature: after T06 modify T00 |
| `fa4ca0c70db2e2cb2b4af38f1aaf5e74cc1d4ed3` | - | - | AI-assert refinish T06 |
| `8c0a379b072e56768eca652658db20fe81fbf99a` | - | root `<eclipseyue196@gmail.com>` | T07 |
| `9a4ab6b15876741d4f2aae371bfc8400d2042db7` | `HEAD -> feature/phase0_T06` | root `<eclipseyue196@gmail.com>` | T08 static pass |

## 时间线摘要

- `P0-T06`：完成 TPU allocator SDK 迁移，并处理部分 ACL 残留。
- `T06`：经过 AI assert 返工后继续修正。
- `T07`：完成首轮检查并形成独立提交。
- `T08`：静态检查通过，当前 HEAD 位于 `feature/phase0_T06`。

## 后续记录建议

新增记录时建议使用以下格式，便于后续按任务阶段追踪：

```text
YYYY-MM-DD
- branch: <branch-name>
- commit: <sha>
- task: <P0-Txx / P2b / other>
- summary: <一句话说明>
- verify: <测试或检查命令>
```

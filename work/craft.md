  uv pip install --offline --no-deps --force-reinstall dist/vllm-0.2.8.dev9601+ge4710a46f.d20260430.dlc-cp310-cp310-linux_x86_64.whl

python -m vllm.entrypoints.openai.api_server --model mnt/jfs/models/Llama-2-7b-chat-hf --enforce-eager --dtype bfloat16 --device dlc --block-size 256 --max-num-seqs 4 --gpu-memory-utilization 0.6



{
    // Use IntelliSense to learn about possible attributes.
    // Hover to view descriptions of existing attributes.
    // For more information, visit: https://go.microsoft.com/fwlink/?linkid=830387
    "version": "0.2.0",
    "configurations": [
        {
            "name": "Debug vLLM API Server",
            "type": "python",
            "request": "launch",
            "python": "/home/heiling/snap/snapd-desktop-integration/heilingWork/.venv/bin/python",
            "module": "vllm.entrypoints.openai.api_server",
            "cwd": "/tmp",
            "args": [
                "vllm.entrypoints.openai.api_server",
                "--model", "/mnt/jfs/models/Llama-2-7b-chat-hf",
                "--enforce-eager",
                "--dtype", "bfloat16",
                "--block-size", "256",
                "--max-num-seqs", "1",
                "--gpu-memory-utilization", "0.6"
            ],
            "env": {
                "DLC_VISIBLE_DEVICES": "3",
                "DEBUG": "1"
            },
            "console": "integratedTerminal"
        }
    ]
}


ln -sf /home/heiling/snap/snapd-desktop-integration/heilingWork/.venv/lib/python3.10/site-packages/vllm/_C.so /home/heiling/snap/snapd-desktop-integration/heilingWork/vllm/vllm/_C.so

ls -l /home/heiling/snap/snapd-desktop-integration/heilingWork/vllm/vllm/_C.so

  /home/heiling/snap/snapd-desktop-integration/heilingWork/.venv/bin/python -c "import sys,prometheus_client; print(sys.executable);print(prometheus_client.__file__)"



  wget --header="Content-Type: application/json" --post-data '{"prompt": "Where is San Francisco? ","model" : "/mnt/jfs/models/Llama-2-7b-chat-hf", "max_tokens": 100, "temperature": 0}' 0.0.0.0:8000/v1/completions --timeout=90000 -O - -nv


  model_provider = "openrouter"
model = "gpt-5.5"
model_reasoning_effort = "low"
disable_response_storage = true

[model_providers.openrouter]
name = "openrouter"
base_url = "https://openrouter.chipltech.com/v1"
wire_api = "responses"
requires_openai_auth = true
[notice.model_migrations]
"gpt-5.6-sol" = "openai/gpt-5.6-sol"
"gpt-5.6-terra" = "openai/gpt-5.6-terra"
"gpt-5.5" = "openai/gpt-5.5"
"gpt-5.3-codex" = "openai/gpt-5.3-codex"




那我建议你**不要让 root 单独安装一套 Codex**，而是让 **root 复用 heiling 的 Node + Codex**。这是很多 Linux 开发者（尤其是内核、驱动、CUDA、TPU 开发）采用的方案。

你之前失败的原因不是不能这样做，而是：

> `sudo codex` 时，**root 调用了自己的旧版 Node（甚至可能是系统 Node）**，而不是 `heiling` 的 Node 20。

---

## 推荐方案：让 root 使用 heiling 的 Node

### 方法一：最简单（推荐）

先进入 root：

```bash
sudo -i
```

然后把 PATH 指向你的 Node：

```bash
export PATH=/home/heiling/local/node-v20.19.2-linux-x64/bin:$PATH
```

检查：

```bash
which node
node -v

which codex
codex --version
```

应该看到：

```text
/home/heiling/local/node-v20.19.2-linux-x64/bin/node
v20.19.2

/home/heiling/local/node-v20.19.2-linux-x64/bin/codex
codex-cli 0.142.4
```

如果这样成功了，说明问题解决了。

为了永久生效，可以把这一行加入 root 的 `~/.bashrc`：

```bash
export PATH=/home/heiling/local/node-v20.19.2-linux-x64/bin:$PATH
```

---

## 方法二：安装 Node 到 root（更独立）

如果你希望 root 完全独立，也可以：

```bash
sudo -i

curl -fsSL https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.3/install.sh | bash

source ~/.bashrc

nvm install --lts

npm install -g @openai/codex@latest
```

以后 root 和普通用户各维护一套。

**但我不推荐**，因为以后升级 Codex、改配置都要改两遍。

---

## 为什么你之前会报 `Unexpected reserved word`

几乎可以确定是这个流程：

```text
sudo codex
        │
        ▼
#!/usr/bin/env node
        │
        ▼
PATH 里找到的是旧版 node
        │
        ▼
运行 codex.js
        │
        ▼
不支持 top-level await
        │
        ▼
Unexpected reserved word
```

也就是说，**不是 Codex 坏了，而是 Node 版本不对。**

---

## 我建议再做一个检查（最关键）

在 root 下执行：

```bash
sudo -i

which node
node -v

which codex
head -1 $(which codex)
```

特别是：

```bash
which node
```

如果不是：

```text
/home/heiling/local/node-v20.19.2-linux-x64/bin/node
```

那就说明 root 还没用到正确的 Node。

---

## 针对你的场景

你提到：

> 我的很多东西都需要在 root 下操作。

那我建议采用下面这种长期稳定的架构：

* **只有一份 Codex（0.142.4）**，安装在 `heiling` 的 Node 环境里。
* **root 不安装 Codex**。
* **root 的 PATH 指向 `heiling` 的 Node/Codex**，这样 root 运行 `codex` 时实际上使用的是同一份程序。
* **配置文件可以让 root 使用自己的 `/root/.codex/config.toml`**（如果需要不同配置），或者通过环境变量指定使用同一份配置。

这样你既能在 root 下工作，又不用维护两套不同版本的 Codex。




oh my bash主题能设random谁能绷住



• 不能直接用 sudo codex 的原因：

  sudo 会切到 root 环境，通常会导致：

  - 读 /root/.codex，不是你的 /home/heiling/.codex
  - 清掉 NO_PROXY/no_proxy
  - 使用 root 的 HOME/PATH
  - 你的 openrouter.chipltech.com 是内网地址，缺少 NO_PROXY 时会
    被代理转发到外部节点，然后超时

  我已经给你做了两个入口：

  - /home/heiling/.local/bin/codex-sudo：每次用 sudo 启动，但会正
    确设置 CODEX_HOME、NO_PROXY、代理环境

  - /home/heiling/.local/bin/codex-root：优先走免密码 root
    helper；没安装免密码 helper 时回退到 codex-sudo

  - /home/heiling/.local/bin/install-codex-root：一次性安装免密码
    root helper 和 sudoers 白名单

  你现在在终端里运行一次：

  install-codex-root

  它会要求你输一次 sudo 密码，安装：

  - /usr/local/sbin/codex-root
  - /etc/sudoers.d/heiling-codex-root

  之后就可以直接：

  codex-root

  或测试：

  codex-root exec -C /home/heiling/snap/snapd-desktop-
  integration/heilingWork/pytorch-tpu -s danger-full-access
  --dangerously-bypass-approvals-and-sandbox '只回复 OK'

  这会以 root 跑 Codex，但仍然使用你的 /home/heiling/.codex 配置
  和 token，并保证 openrouter.chipltech.com 直连不走代理。

  注意：这等价于允许 Codex 免密码获得 root 权限，只适合你现在这种
  想让它自动处理系统权限的场景。旧的 root Codex 会话建议退出后用
  codex-root 重新开。


  用codex管理本机依赖 路径 网络 文件组织



2026.7.14 9:00

P1 的目标是把原 PyTorch DLC Backend 中已完成的算子能力迁移到插件式 torch_tpu Backend，并在 Real DLC
  Hardware 上证明核心模型链路可跑通。当前不是“完全完成”，但主干已经基本打通。
 
 
  总体完成度可以按两个口径看：
 
 
   口径                      估算进度    说明
  ━━━━━━━━━━━━━━━━━━━━━━━━  ━━━━━━━━━━  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   scoped P1 / smoke 验收    85%～90%    主要模型链路、基础算子、序列化、AMP、DLPack 等已跑通
  ────────────────────────  ──────────  ──────────────────────────────────────────────────────────
   历史全量 P1 严格验收      65%～70%    还差 custom op 全量验证、RNG sampling、少数 blocked 边界
 
 
  当前已完成的部分：
 
 
  - P0 / P1 readiness 基础运行时已可用。
  - P1-T01 codegen 已完成。
  - P1-T02 TPUKernelDesc / kernel launch 基础框架已完成。
  - P1-T03 基础算子已完成 scoped 验收。
      - 基础 arithmetic / unary / activation / reduce / softmax / logical 等真实硬件 gate 已通过。
       - P1-T04 神经网络核心算子已完成 scoped 验收。
      - BLAS、linear、conv2d、pool、norm、loss 等代表路径已通过。
 
 
  - P1-T05 高级/模型 forward 已完成 scoped 验收。
      - ResNet bottleneck、BERT encoder block、LLaMA decoder block forward 已通过。
 
 
  - P1-T06 一阶 backward 已完成 scoped smoke。
      - 三类模型 block + Conv2d backward 可触发并跑通。
 

  - P1-T07 BF16 AMP / autocast 已完成 scoped 验收。
  - P1-T09 序列化已完成 scoped 验收。
      - float32 / BF16 / int64 contiguous tensor 的 torch.save/load 已覆盖。

    - P1-T10 已知缺陷账本已建立并处理大部分问题。
  - ResNet50 synthetic smoke 已通过。
      - 已能跑 forward / loss / backward / 最小参数更新。
      - 但不代表真实长训练收敛，也不代表 optimizer 全部复杂路径完成。
 
 
  当前量化状态：
 
 
  - ATen forward registration：419 / 420
      - 只剩 tril_indices 未注册。
      - 这个 op 原 DLC 路径依赖 CPU fallback，当前策略不允许用 CPU fallback 假装完成。

   - Custom schema registration：85 / 85
      - 85 个 canonical custom schema 已注册对齐。
      - 但 verified 只有 1 个。
      - 其余大多数还只是“注册/ABI/迁移入口存在”，还没做充分真实硬件语义验证。

  
  当前主要未完成/风险项：
 
 
  1. RNG sampling
 
 
     RNG 可以理解为“随机数相关算子”，例如：
      - torch.randperm
      - torch.multinomial
      - 采样、随机排列、dropout/attention 中可能用到的随机状态
 
 
     当前问题是：这些随机采样算子迁移后，在真实硬件上有的会卡住，有的虽然返回但结果不正确。所以现在不
     能把它们标为完成。主线程已在做保护：默认不再直接发射这些有风险的 kernel，避免把设备跑挂；只有显
     式打开诊断开关才允许继续调试。
 
 
  2. hang


     hang 就是“程序卡住不返回”。不是报错退出，而是卡在某个硬件 kernel launch 或同步点，直到 timeout。
   这类问题比普通数值错误更危险，因为它会污染设备状态，通常需要 soft reset 后才能继续测试。
 
 
  3. Custom op 验证不足
 
 
     custom schema 虽然 85 / 85 已注册，但绝大多数还没有完整真实硬件验证。
     这部分是历史全量 P1 最大缺口。


  4. tril_indices

  当前 ATen 只剩这个未注册。原 DLC 不是纯硬件实现，而是依赖 CPU fallback，所以不能按当前迁移准则直
     接照搬。
 
 
  5. Protocol 5 weights-only
 
 
     这是 host PyTorch serialization 限制，不是插件硬件算子问题。当前记录为 blocked。
 
 
  当前结论：
 
 
  - 如果目标是“证明 P1 主链路能跑，三类模型 block 能 forward/backward，ResNet50 最小 smoke 能跑”：基
    本已经完成。


  - 如果目标是“历史全量 P1，所有 ATen/custom schema 都真实迁移并验证”：还没完成，当前大约 65%～70%。

   下一步建议：
 
 
  1. 先把 RNG sampling 的 fail-fast guard、证据账本、测试提交掉，避免后续测试继续挂设备。
  2. 然后继续 custom op 分批验证，把 85 个 custom schema 从“已注册”推进到“可证明 verified”。
  3. tril_indices 单独记录为原 DLC CPU fallback blocker，除非后续实现真实硬件 kernel。
  4. 最后再扩大 ResNet50 / BERT / LLaMA 的验收范围。




  

  简单汇总下配置流程

  tmux codex goal

  codex root

  远程手机操控？




model_provider = "openrouter"
model = "gpt-5.6-sol"
model_reasoning_effort = "ultra"
disable_response_storage = true

[model_providers.openrouter]
name = "openrouter"
base_url = "https://openrouter.chipltech.com/v1"
wire_api = "responses"
requires_openai_auth = true
[notice.model_migrations]
"gpt-5.6-sol" = "openai/gpt-5.6-sol"

[projects."/home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch-tpu"]
trust_level = "trusted"

[projects."/root"]
trust_level = "trusted"

[tui.model_availability_nux]
"gpt-5.5" = 1
"gpt-5.6-sol" = 3
    

  

• P1 已按“源码迁移完成、剩余测试后移”的口径正式收尾，Goal 已标记 complete。

  提交：

  - 3568bcbe test: stage deferred P1 closeout batches
  - 970b64ea docs: close scoped P1 implementation

  当前进度：

  - ATen：420/420 已注册；80 verified / 340 not_started
  - Autograd：62 verified / 187 not_started
  - Custom：85/85 schema/dispatcher；53 verified / 32 not_started
  - 三模型 forward/backward、BF16 AMP、serialization、DLPack、ResNet50 synthetic single epoch 已有
    验收证据

  - batch6/7/8 已保存为后移 gate，未运行真实硬件测试
  - BCE target gradient 依赖尚未迁移的 aten::logit，已明确后移；当前仅覆盖 BCE self derivative

  三份 inventory 均通过 current/deterministic 检查。进度记录见 docs/tpu/migration_plan/
  task_overview.current.md 和 docs/tpu/migration_plan/p1_implementation_closeout_audit.md。

  既存用户未跟踪文件均未提交。

  Goal 最终用量：39,378,425 tokens，累计约 38 小时 52 分钟。


  1. 建立“正式 full-core target”，先只包含 runtime、framework、ATen、Python bindings，不拉
     distributed/profiler/inductor。

  2. 统一 minimal/P1/full的 allocator、storage、stream/event实现，消除两套runtime。
  3. 把420个ATen注册和现有P1实现纳入正式generated build。
  4. 清理 Module.cpp最后一处 ATen/dlc依赖，并补齐核心 _C surface。
  5. 达到标准 PyTorch下 full-core编译、链接、import和最小smoke。
  6. 再分别开启：
      - distributed
      - compiler/Inductor/AOTI
      - profiler

  7. 最后做wheel和CI发布闭环。
  8. 算子批量硬件测试继续后移，不阻塞上述编译工作。





包含完整 graph、stream/event/memory、distributed、compiler、profiler 的全功能插件。



 192.168.3.248:10809
 


   - const-add → main-mm 已在 Real DLC Hardware 验证。
  - owning folded handles 与 borrowed update handles 已分开管理。
  - 缺少 completion-event 保护的 external refold、inactive、swap 会显式拒绝，避免设备仍在消费时释放
    storage。
 
 
  - P3 标准 PyTorch 2.5 wheel 安装/quickstart 指南已发布。
  - 全程禁止 CPU computation fallback。


  近期提交：


  - 7dc5b9bc：标准 PyTorch wheel quickstart 文档
  - 3c835866：folded AOTI proxy metadata
  - 6b0ea3d1：TPU folded constant 初始化
  - ffd9382c：completion-event 安全门禁


  当前整体进度：


  - P1：实现已收口；批量测试继续后移。账本为 ATen 292/480、Autograd 169/304、Custom 67/85。
  - P2a：基础 collective、P2P、grouped P2P、Future 主路径完成；timeout 故障注入和 representative DDP/
    FSDP/DTensor 后移。


  - P2b：extern lowering、AOTAutograd、stable AOTI、embedded/active constants、initial folding 完成。
  - P2c：trace、schedule、summary、runtime/driver activity 和 wheel 集成完成；高级 counter 等待 SDK
    ABI。


  - P2d：stream/event、异步 transport、deferred error、真实 not-ready、跨流依赖和 graph 主切片已达
    30/30。


  - P3：full-core wheel、隔离安装、manifest、quickstart 完成；多 Python、Docker、OpInfo 和批量认证未完
    成。
 
 a
  下一阶段首要任务是增加 stable completion-event ABI，再开放 external refold、inactive constant buffer
  和 swap。Goal 保持 ACTIVE，本轮不再继续实施。

    ! sudo chown -R heiling:heiling /home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch-tpu/torch_tpu/csrc/aten

    ! sudo chown -R heiling:heiling /home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch-tpu/docs/tpu/
    ! sudo chown -R heiling:heiling /home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch-tpu/build/

    ! sudo chown -R heiling:heiling /home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch-tpu/.git/objects/

    ! sudo chown heiling:heiling /home/heiling/snap/snapd-desktop-integration/heilingWork/pytorch-tpu/.git/COMMIT_EDITMSG

    最终交接：三项问题 + 解决方案

1. FSDP view(-1) ✅ 已修复

问题：FSDP cat([p.view(-1) for p in params]) → P1 view 拒绝 2D→1D
根因：view 检查 sizes.back() != self.size(-1)
修复：P1ViewOps.cpp — 2D→1D flatten 用 alias_with_sizes_and_strides 替代 materialize_flatten
       (materialize_flatten 的 DLC kernel custom_reshape_offset_f32_off0 不存在/挂死)
状态：单进程验证通过 ✅ | 多 rank HW gate: ⚠️ DLC需恢复

2. DTensor scatter_ ✅ 已修复

问题：DTensor distribute_tensor → scatter_ on AutogradPrivateUse1 → "not available"
根因：scatter_ 只注册 PrivateUse1，AutogradPrivateUse1 dispatch key 找不到
修复：TPUCCLBindings.cpp L21 已添加 scatter_ makeFallthrough()
状态：编译通过 ✅ | 多 rank HW gate: ⚠️ DLC需恢复

3. DTensor mul dtype ⚠️ 待确认

问题：DTensor 内部 ops 触发 "P1 mul.Tensor currently supports float32 only"
当前：mul 已有 float32/bf16/int32/float_bool 分支
待查：DTensor 具体哪个 dtype 触发（需 HW 恢复后 trace）
可能修复：添加 int64 mul 分支或限制 DTensor 使用 float32




  ## 需求：实现 synTraceDevice 真实设备 Trace 采集接口

  ### 背景

  当前 DLC SDK 已公开以下接口和 ABI：

  synProfilerStart(...)
  synProfilerStop(...)
  synProfilerGetTrace(...)

  并且 libsynapse_core.so 中存在对应符号。

  但在当前设备环境：

  Driver Version: v19.1.8
  Api Version: 19

  执行：

  synProfilerStart(synTraceDevice, 0)

  返回：

  synUnsupported(18)

  当前 PyTorch DLC 已经可以通过：

  syn::profiler::Guard
  syn::profiler::get_dlc_profiles()
  syn::profiler::flush()

  采集 Runtime/driver activity。这类数据能够记录任务提交和 Runtime/driver 时间线，但不能反映设备内部真实执
  行情况。

  现需要补齐 synTraceDevice 的真实设备 trace 能力。

  ### 当前普通 activity 与目标 device trace 的区别

  当前已有的 activity profiler 主要记录：

  - kernel 或 operator 的提交；
  - Runtime/driver 的开始和结束时间；
  - stream、thread、process；
  - driver completion 状态。

  目标 device trace 需要记录：

  - 命令在设备内部真正开始执行的时间；
  - 命令在设备内部真正结束执行的时间；
  - device engine 或执行单元；
  - device queue/stream 关联；
  - 异步任务实际执行区间；
  - 多个硬件任务的重叠关系；
  - 设备侧 timestamp 和 duration。

  ### 需求

  请在 DLC SDK、driver 和 firmware 中实现以下接口链路：

  synProfilerStart(synTraceDevice, device_id)
  synProfilerStop(synTraceDevice, device_id)
  synProfilerGetTrace(
      synTraceDevice,
      device_id,
      synTraceFormatTEF,
      buffer,
      &size,
      &num_entries)

  #### 1. 启动

  对支持的设备：

  synProfilerStart(synTraceDevice, device_id)

  应返回：

  synSuccess

  启动后，设备应开始记录真实 device-side execution trace。

  #### 2. 停止

  synProfilerStop(synTraceDevice, device_id)

  应：

  - 停止采集；
  - 刷新设备 trace buffer；
  - 等待必要的 device/driver 数据回收；
  - 返回明确的错误码。

  #### 3. 查询 trace

  第一次以 buffer == nullptr 调用时，应返回：

  - 所需 buffer size；
  - trace entry 数量；
  - synSuccess。

  第二次传入 buffer 后，应返回完整 trace 数据。

  当前 TEF 文档定义的格式应保持兼容：

  [synTraceEvent entries][strings][size_t num][size_t version]

  每个 synTraceEvent 至少需要包含：

  - name；
  - category；
  - phase/type；
  - device timestamp；
  - duration；
  - engine/device resource；
  - stream 或 queue identifier；
  - correlation id（如 SDK 已支持）。

  #### 4. 真实数据要求

  返回的数据必须来自设备/firmware trace，不得使用以下内容替代：

  - host 侧 Guard 时间；
  - Runtime wrapper 时间；
  - driver API 调用时间；
  - CPU timestamp；
  - 伪造的空 trace；
  - 固定值 metrics。

  至少应能通过一个 DLC Custom Kernel 验证：

  start trace
  → launch kernel
  → synchronize
  → stop trace
  → get trace

  并观察到：

  trace_bytes > 0
  trace_entries > 0
  存在对应 kernel/device event
  timestamp 和 duration 合法

  #### 5. 与现有 activity 的关联

  device trace event 应尽可能提供与现有 Runtime/driver activity 的关联字段：

  - stream id；
  - device id；
  - kernel name；
  - correlation id；
  - queue/engine id；
  - runtime record id（如可用）。

  这样 PyTorch profiler 可以同时展示：

  framework event
  Runtime/driver activity
  device-side execution event

  而不是把三者混为一个事件。

  #### 6. 会话和并发行为

  请明确并实现以下行为：

  - 同一设备重复 start 时返回明确错误；
  - 未 start 时 stop 返回明确错误；
  - stop 后可以重新 start；
  - 多设备之间的 session 相互隔离；
  - profiler 异常退出或进程退出时能安全释放资源；
  - trace buffer 溢出时返回明确状态；
  - activity profiler 与 device profiler 同时启用时，定义兼容规则；
  - 如果两者不能同时启用，应返回明确错误，而不是静默丢数据。

  #### 7. 能力查询

  建议增加或补充 capability 查询接口，例如：

  synProfilerQueryCapability(
      synTraceDevice,
      device_id,
      &supported)

  或者提供等价接口，用于区分：

  API 不存在
  API 存在但设备不支持
  driver/firmware 版本不匹配
  当前 session 状态不允许

  这样上层不需要通过执行 synProfilerStart 才能探测能力。

  ### AiC metrics 相关需求

  如果 DLC SDK 计划同时支持硬件 metrics，请补充独立的配置和读取 ABI。

  至少需要支持：

  - metric 类型选择；
  - AI Core pipeline utilization；
  - arithmetic utilization；
  - memory bandwidth/access；
  - L2 cache 相关统计；
  - metric session 生命周期；
  - metric 与 kernel/device event 的关联；
  - metric 数据读取和错误状态。

  建议不要只复用：

  synProfilerStart(synTraceDevice, device_id)

  来隐式提供 metrics，而是提供明确的配置结构或 capability API，例如：

  synProfilerConfigureMetrics(...)
  synProfilerGetMetrics(...)

  具体接口命名可以由 SDK 团队决定，但需要具备可编程配置和可验证读取能力。

  ### 验收标准

  以下测试应在目标 DLC 硬件上通过：

  EXPECT_EQ(
      synProfilerStart(synTraceDevice, device_id),
      synSuccess);

  launch_one_dlc_custom_kernel();

  EXPECT_EQ(
      synProfilerStop(synTraceDevice, device_id),
      synSuccess);

  EXPECT_EQ(
      synProfilerGetTrace(
          synTraceDevice,
          device_id,
          synTraceFormatTEF,
          nullptr,
          &size,
          &num_entries),
      synSuccess);

  EXPECT_GT(size, 0);
  EXPECT_GT(num_entries, 0);

  并且解析后的 trace 必须满足：

  - 至少包含一个真实 kernel/device event；
  - timestamp 非负且单调性合理；
  - duration 大于 0；
  - event 与对应 stream/device 可关联；
  - 多次 start/stop 结果可重复；
  - 不发生进程 hang；
  - 不影响现有 syn::profiler::Guard activity profiler。

  如果支持 metrics，还需验证：

  - 至少一种 metric 可以配置；
  - 返回值不是固定值或伪造值；
  - metric 与对应 kernel/session 关联；
  - 多次采集结果格式稳定；
  - 不支持的 metric 返回明确错误。

  ### 交付内容

  请提供：

  1. SDK header 声明；
  2. libsynapse_core.so 实现；
  3. driver/firmware 支持；
  4. 支持的设备和版本矩阵；
  5. trace buffer/TEF 格式文档；
  6. capability 查询说明；
  7. device trace 最小示例；
  8. 多设备和异常退出测试；
  9. AiC metrics 配置/读取说明；
  10. synUnsupported(18) 的适用范围说明。

  ### 非目标

  本需求不要求修改 PyTorch 计算语义，也不要求 CPU fallback。

  当前 PyTorch DLC 已能通过：

  syn::profiler::Guard
  syn::profiler::get_dlc_profiles()

  完成普通 Runtime/driver activity 记录。本 Issue 只补充：

  真实 device-side trace
  以及可选的硬件 AiC metrics

  ### 当前问题总结

  ABI 符号存在：
    synProfilerStart / Stop / GetTrace

  当前实际行为：
    synProfilerStart(synTraceDevice, 0)
    → synUnsupported(18)

  期望行为：
    在支持的目标设备上返回 synSuccess，
    并产生可读取、可解析、包含真实 device event 的 trace。

  ———

  这份 Issue 的核心诉求不是“再做一个普通 profiler”，而是：

  > 保留现有 syn::profiler::Guard 的 Runtime/driver activity 能力，同时补齐真正由设备内部产生的 device-side
  > trace 和可选硬件 metrics。






  需求：实现 DLC synTraceDevice 设备级 Trace

  ### 背景

  当前 DLC SDK 已提供：

  synProfilerStart
  synProfilerStop
  synProfilerGetTrace

  但在当前设备（Driver v19.1.8、API 19）上：

  synProfilerStart(synTraceDevice, 0)

  返回：

  synUnsupported(18)

  现有 syn::profiler::Guard/get_dlc_profiles 只能记录 Runtime/driver
  activity，无法反映设备内部真实执行时间线。

  ### 需求

  请在 DLC SDK、driver 和 firmware 中实现 synTraceDevice：

  synProfilerStart(synTraceDevice, device_id);
  synProfilerStop(synTraceDevice, device_id);
  synProfilerGetTrace(
      synTraceDevice,
      device_id,
      synTraceFormatTEF,
      buffer,
      &size,
      &num_entries);

  要求：

  - 支持设备上 Start/Stop/GetTrace 返回成功；
  - 能读取非空 trace buffer；
  - trace 至少包含真实 DLC kernel 的 device event；
  - event 包含有效 timestamp、duration、device/stream 信息；
  - 支持多次 start/stop，失败时返回明确错误码；
  - 不影响现有 Runtime/driver activity profiler；
  - 明确支持的设备、driver、firmware 版本。

  ### 可选扩展：硬件 metrics

  如 SDK 支持 AiC metrics，请同时提供：

  - metric 配置接口；
  - AI Core、内存带宽、L2 Cache 等指标读取接口；
  - metric 与 kernel/device event 的关联；
  - 不支持的 metric 返回明确错误。

  ### 验收标准

  在目标 DLC 硬件上执行：

  start device trace
  → launch one DLC kernel
  → synchronize
  → stop trace
  → get trace

  应满足：

  Start == synSuccess
  Stop == synSuccess
  GetTrace == synSuccess
  trace_bytes > 0
  trace_entries > 0
  包含对应 kernel 的真实 device event

  当前 PyTorch DLC 已通过 syn::profiler::Guard 支持 Runtime/driver
  activity；本 Issue 只补充真实 device-side trace 和硬件 metrics 能力，不涉
  及 CPU fallback 或计算语义修改。






Check Driver availability 目前是sudo环境下才能用 权限严格

- 当前分支：Tmp/heiling
  - HEAD：84de1065 feat: close P2 core and advance P3 validation
  - HEAD 与 origin/Tmp/heiling 一致
  - 工作树仅有未跟踪 .claude/，无代码修改
  - 当前无后台 validation，硬件锁空闲
  - device 0/1 queue 指针一致，tpu_hangs=0x0

  阶段状态：

  - P0：完成，仅持续回归
  - P1：scoped 完成；剩余行为认证归入 P3
  - P2a：核心完成，ProcessGroup、DDP/FSDP/DTensor、故障恢复和 Real DLC Hardware closeout 已通过
  - P2b：核心完成，Dynamo/Inductor/AOTI 软件与硬件 closeout 已复验
  - P2c：除 SDK capability blocker 外完成
  - P2d：除 event IPC SDK blocker 外完成
  - P3：当前主线，进行中

  最新行为账本：

   范围                   Verified    Not started    Blocked
  ━━━━━━━━━━━  ━━━━━━━━━━━━━━━━━━━━  ━━━━━━━━━━━━━  ━━━━━━━━━
   ATen                    369/480              7         23
  ───────────  ────────────────────  ─────────────  ─────────
   Autograd     278/304 applicable              7         19
  ───────────  ────────────────────  ─────────────  ─────────
   Custom Op                 70/85             10          5

  冻结剩余队列共 71 项：

  - ATen：30
  - Autograd：26
  - Custom：15
  - 其中 47 项已有明确 blocker
  - 24 项仍需 reviewed fixture
  - 当前 fixture_ready=0
  - 最新 dry-run：failed=0

  - docs/tpu/migration_plan/current.md:1
  - docs/tpu/evidence/p1-remaining-validation-plan.json
  - build/remaining-validation/p3-precommit-20260722-r1/summary.json
  - build/diagnostics/p3-closeout-p3-precommit-20260722-r1.json
     理。

  3. 完成 Python 3.9/3.11 和 arm64 真实发布矩阵。
  4. 生成基于当前 HEAD 的最终 P3 release evidence bundle。


 ## 通用解决方案
 
 
  建议把“搬运算子”升级成自动化契约迁移：
 
 
  1. 建立 dlc_* → tpu_* 显式 mapping manifest。
  2. 自动检查 schema 参数、默认值、alias、optional/list、overload。
  3. 自动检查 TORCH_LIBRARY(tpu) 和 PrivateUse1 registration。
  4. 从实际安装产物生成 DLC Custom Kernel catalog，检查 launch name。
  5. 为每个 kernel 维护 ABI manifest：
      - input/output 顺序；
      - scalar 分组及 full/lite；
      - dtype；
      - shape/layout；
      - logical/physical count；
      - stream与communicator要求。
 
 
  6. 为有多个实现的算子增加 capability resolver：
      - dtype；
      - world size；
      - topology；
      - RDMA/D2H2D；
      - SDK/driver/kernel artifact 版本。
 
 
  7. namespace closeout 与行为 promotion 分开：
      - namespace 映射完成不能自动标记 verified；
      - 必须有 CPU Reference 或 Hardware-Aware Reference；
      - 必须有 Real DLC Hardware 正 launch 与 completion 证据。


  PyTorch API
  → torch_tpu PrivateUse1 wrapper
  → KernelDesc 打包 tensor / padded layout / scalar / RNG state
  → 按名字发射 DLC Custom Kernel
  → 已部署 kernel catalog 中查找 ELF
  → DLCSynapse / DLC Runtime
  → 设备执行与完成



  ## 剩余 Kernel 问题分布

  目前 blocked 已经不再是“没开始验证”，而是都已有明确归因：

  - Kernel/Runtime completion 不返回：
    custom_random_from_to、custom_prepare_metadata、custom_median、arange/range、cdist、部分 vision attention、
    flash/MoE/AWQ/paged-MQA 等。

  - Kernel 正确性：
    huber_loss、embedding_renorm_、unique_dim、split_batch_by_proposal_len、sparse attention、SDPA combine
    backward、重复 index scatter。

  - 已安装 catalog 缺 kernel 名：
    broadcast、gather、send/recv、ring exchange、SWA/C4A，以及 graph dropout/randperm/multinomial。

  - SDK/Launch Protocol 缺口：
    max_pool3d_with_indices_backward 所需 TensorInfo* 编码、Event IPC。

  - 插件 storage 协议缺口：
    view_as_complex/view_as_real 需要 view-local dual-typed padded-storage descriptor。

  - 原 Backend 本身是 CPU fallback：
    complex.out、无界 random_、cauchy_、geometric_、log_normal_。当前插件明确不把这种路径迁移成“设备支持”。

  详细 owner、ABI 和更新 artifact 后的复验顺序见 /home/heiling/snap/snapd-desktop-integration/heilingWork/
  pytorch-tpu/docs/tpu/evidence/blocked-operator-handling.md:22。


   范围         N/A    原因
  ━━━━━━━━━━━  ━━━━━  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   ATen          83    全部是 legacy aten::dlc_* namespace；正式插件接口在 torch.ops.tpu.* Custom Op inventory
                       验证
  ───────────  ─────  ──────────────────────────────────────────────────────────────────────────────────────────
   Autograd     442    219 个 out variant、161 个无公式/非可微、52 个 backward primitive、7 个上游显式未实现、3
                       个 legacy namespace boundary
  ───────────  ─────  ──────────────────────────────────────────────────────────────────────────────────────────
   Custom Op      0    85 个 canonical schema 均须明确 verified 或 blocked
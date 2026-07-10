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
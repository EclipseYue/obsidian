# Codex配置

文件路径：`~/.config/codex/config.yaml`


~/.codex/config.toml

approval_mode = "full"

sandbox = "workspace"

network_access = true





tmux使用

tmux new -s codex

tmux attach -t codex

tmux kill-session -t codex


题外：vim与nano编辑器操作

vim

i插入
:w保存
:q退出

:wq保存后退出

nano

Ctrl+O保存
Ctrl+X退出


用codex前先使用 tmux new -s xxx 权限设置了不用yes github等待配置中
放一晚上 windows熄屏：win终端 ctrl + b d 然后此时linux后端还在运行 第二天tmux attach -t xxx

权限问题

直接这样
codex --dangerously-bypass-approvals-and-sandbox

或者临时

vim ~/.bashrc

export CODEX_DANGEROUSLY_BYPASS_APPROVALS_AND_SANDBOX=1

source ~/.bashrc



或者分开


vim ~/.bashrc

alias codex-safe='codex'

alias codex-full='codex --dangerously-bypass-approvals-and-sandbox'

source ~/.bashrc

codex-safe codex-full


codex CLI ctrl+O复制上一次对话内容
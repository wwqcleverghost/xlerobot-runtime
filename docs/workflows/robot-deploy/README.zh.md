# 机器人部署：实验室电脑 + Orin

[English](README.md)

截至 2026-12-01 真机评测是怎么跑的。2026-12-02 删除实验室电脑上 wwq 的文件之前记下。实验室电脑的部分是当天在机器上读到的；
Orin 当天连不上（网线链路断开），所以 Orin 部分来自代码和之前的会话，标为**未重新核对**。

## 机器

| 机器 | 用途 | 登录 |
|---|---|---|
| 实验室电脑 `b2-unit-366` | Ubuntu，RTX 3080 Ti，31 GB 内存；跑策略和评测录制 | `marmotlab`（和实验室其他人共用） |
| Orin NX | 装在机器人上；跑 `xlerobot_host`，驱动机械臂和相机 | `joyandai` |
| 机器人 | XLeRobot `xlr26009`，两条 SO101 机械臂，头部相机 `head(RGDB)` + 两个腕部相机 | |

评测用的机器人 id：`joyandai_xlerobot`（`--robot.id`）。

## 实验室电脑

- Python 环境：conda `lerobot-wwq`（Python 3.10.21，torch 2.8.0+cu128，CUDA 12.8），保留在实验室电脑上。
  重建（未核对）：Python 3.10，torch 2.8.0 cu128，然后在本仓库里 `pip install -e .`。
- 代码：本仓库（`main`）的 checkout。评测启动脚本是 [`start_hf_eval.sh`](start_hf_eval.sh)（原来放在被忽略的
  `outputs/eval/` 里）；`REPO` 和 `PY` 可以用环境变量覆盖。
- 标定（保留在实验室电脑上，不要删）：`~/.cache/huggingface/lerobot/calibration/`
  - `robots/xlerobot/xlr26009.json`（也抄进了 `examples/xlerobot/xlerobot_fk.py`）
  - `teleoperators/so101_leader/my_bi_so101_leader_{left,right}.json`（主臂；右臂 2026-10-20 恢复过）
- udev 规则在 `/etc/udev/rules.d/`：`99-serial-devices.rules`、`99-usb-cameras.rules`（来自厂家包
  `calib_param_xlerobot_xlr26009/` 的 `install_rules.sh`）。
- 标定文件夹、`~/.ssh/config`、厂家包和启动脚本的副本在带走的压缩包里（`lab-calibration-and-ssh.tgz`、
  `lab-outputs.tgz`），仓库是公开的，所以不放进仓库。

## 到 Orin 的网络

| 链路 | 实验室电脑这边 | Orin | ssh 别名 |
|---|---|---|---|
| 网线（评测用） | NetworkManager 连接 `orin-direct`，`enp5s0` 上 `192.168.5.1/24` | `192.168.5.11` | `OrinNX-wired` |
| Wi-Fi | | `192.168.47.113` | `OrinNX`（2026-11-13 超时） |

开着 Cisco VPN 时 IPv6 本地链路地址（`OrinNX-wired6`）不通（VPN 丢弃所有 IPv6），所以网线链路用 IPv4。

## Orin（2026-12-02 未重新核对）

在 Orin 上启动 host；它监听 5555（指令）和 5556（观测），持续 3600 秒
（`XLerobotHostConfig.connection_time_s`）：

```bash
python -m lerobot.robots.xlerobot.xlerobot_host
```

之前的会话把日志写在 `/tmp/xlerobot_host.log`。检查是否在运行：`ssh OrinNX-wired 'pgrep -af xlerobot_host'`。

## 跑一次评测

1. 在实验室电脑上转发两个端口，单独开一个终端标签页（占用这个标签页的 app 一崩，隧道就断，评测会报
   `Timeout waiting for LeKiwi Host`）：

   ```bash
   ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -L 5555:localhost:5555 -L 5556:localhost:5556 OrinNX-wired
   ```

2. 复位姿态从本地 HF 缓存里该模型的训练集读取（`HF_HUB_OFFLINE=1`），所以先下载那个训练集；用 `*-stagelabel`
   数据集训练的模型还需要两路腕部相机（会打印 `Stage input on`）。
3. 启动评测（交互式：在实验室电脑前放物体、按键、按 y/n）：

   ```bash
   ROBOT_IP=127.0.0.1 docs/workflows/robot-deploy/start_hf_eval.sh <model> --reset_dataset=wwqcleverghost/v6-handover-curated
   ```

   `NUM_EPISODES`、`RUN_NAME`、`RESUME_DIR`、`ENCODE_EVERY`、`STALL=...`（见 [v9](../v9/README.zh.md)）是环境变量。
4. 把这次运行上传为 `eval-<模型名>`（[命名](../naming/README.zh.md)），再打分（[eval-scoring](../eval-scoring/README.zh.md)）。

## 2026-12-01 的教训

- 至少留约 10 GB 空间：试次先存成 PNG 图片，每 `ENCODE_EVERY` 个试次才编码成视频。磁盘满时图片和 parquet 文件被截断，
  丢了两个试次。
- 评测在编码前被中断，试次会停在 PNG：用 `LeRobotDataset(repo_id, root=...)` 打开数据集（跳过它的视频检查），
  调用 `_batch_save_episode_video(first, last + 1)`。缺了 footer 的数据 parquet 可以用同样列的完好文件的 footer 重建：
  扫描坏文件的页头，写一个新 footer（2026-12-02 对一次运行这样做过）。

## 2026-12-02 从实验室电脑删除的内容

实验室电脑上 wwq 的东西，确认已经在 HF、GitHub 或带走的压缩包里（放在笔记本 `~/wwq-takeaway`，不放进这个公开仓库）之后都删除了。
保留在实验室电脑上的：conda 环境 `lerobot-wwq`、标定文件夹、udev 规则、`~/.ssh/authorized_keys` 里笔记本的 key。

| 删除的 | 备份 |
|---|---|
| `~/wwq/lerobot`（本仓库的 checkout） | GitHub `main` |
| `outputs/hf_models/` 里的模型副本 | HF 模型仓库（比对过 sha256） |
| `outputs/eval/` 和 `~/.cache/huggingface/lerobot/wwqcleverghost/` 里的评测录制 | HF `eval-*` 测试集（比对过文件大小）；11-20 / 12-01 的运行合并成 `eval-v6-flow_h16_s8_progself_rewind`、`eval-v9-flow_h16_s8_advback`、`eval-v6-flow_h16_s8_progdeltainc`，带 `dataset/episode_notes.csv` |
| HF 缓存和 `~/wwq/data/` 里的训练集 | HF 数据集仓库；和 HF 不一样的文件（`episode_end.csv`、`stages_offline.csv`、`v6-handover-curated-stagelabel` 和 `v8-handover2-stagelabel` 重标后的数据）在 `hf-cache-local-only.tgz` |
| `outputs/` 里的其他结果（v9 gate/offline、评测分数、阶段检查、数据集网页工具）、11-03 的 v7 评测、日志、旧脚本、厂家包 `calib_param_xlerobot_xlr26009/` | `lab-outputs.tgz` |
| 标定和 `~/.ssh/config`（原件保留） | `lab-calibration-and-ssh.tgz` |
| Claude 记录：`~/.claude-wwq`、`~/.claude/projects/-home-marmotlab-wwq-lerobot`、桌面 app 里 wwq 账号的会话列表 / scratch 工作区、`/tmp/claude-1000` 的任务输出 | `claude-wwq-full-20261202.tgz` |
| Codex 会话（2026-12-01 删除） | `codex-sessions-2026-08_to_12.tar` |
| 修不好的空 / 失败评测运行 | 无（用户不要了） |
| HF 缓存里的 `_trash_20261103`、`_trash_20261117`，公开的 RoboTwin 克隆 | 无 |
| Chrome 配置 `Profile 9`（wwq 的谷歌账号；Google、ChatGPT、微软/NUS、claude.ai、GitHub、HF 网页登录）；整个公用的 Edge 配置（从没登录过账号，里面有 wwq 的飞书、ChatGPT、GitHub 网页登录）；公用的 Chrome `Default`（kc 的，2026-10-22 后没人用）里这些网站的 cookie 和全部浏览记录；`~/.cache/claude-cli-nodejs/*wwq*` 里的 Claude 命令行日志；`~/.lerobot-worktree-copies/from-old-wwq-git` | 书签（不含浏览记录）+ 日志和旧 git 副本在 `wwq-extra-20261202.tgz` |
| HF token、GitHub 登录（`gh` 和 VS Code）、`~/wwq/.wandb_api_key`、Claude 登录（命令行凭据、桌面 app 的 cookie 和 token 缓存） | 无（凭据；wandb key 应作废） |

删除的配置，在别的机器上重建：

- 登录：`hf auth login`（细粒度 token）、`gh auth login`；wandb key 放在训练脚本读取的文件里，不要进 shell 历史。
- `~/wwq/.wandb-sync`：装了 `wandb` 的普通 Python venv，用来 `wandb sync` 离线运行：
  `python -m venv ~/wwq/.wandb-sync && ~/wwq/.wandb-sync/bin/pip install wandb`。
- `~/.bashrc` 里的别名：

  ```bash
  alias wwq='export CLAUDE_CONFIG_DIR=$HOME/.claude-wwq && conda activate lerobot-wwq && cd ~/wwq/lerobot'
  ```

- 桌面图标 "Claude (wwq)"：`~/.local/share/applications/claude-wwq.desktop`（`Exec=~/.local/bin/claude-wwq-gate`，
  图标 `~/.local/share/icons/claude-wwq.svg`）。gate 先问"你是wwq吗！？"，再用 `CLAUDE_CONFIG_DIR=~/.claude-wwq`
  启动桌面 app，启动前、退出后各同步一次两个 wwq 账号的会话列表：

  ```bash
  # claude-wwq-gate
  if zenity --question --title="Claude (wwq)" --text="你是wwq吗！？" --ok-label="是" --cancel-label="不是"; then
    ~/.local/bin/claude-wwq-sync-sessions
    env CLAUDE_CONFIG_DIR=$HOME/.claude-wwq claude-desktop "$@"
    ~/.local/bin/claude-wwq-sync-sessions
  else
    zenity --info --title="Claude (wwq)" --text="用右边的" --timeout=3
  fi
  # claude-wwq-sync-sessions：在 ~/.config/Claude/claude-code-sessions/<账号>/<org>/ 两个账号的文件夹之间
  # 双向 rsync -au（软链接不行），再删掉有 deleted_<id> 标记的 local_<id>.json，免得一边删掉的会话从另一边回来。
  ```

- `~/.claude-wwq/settings.json`：模型 `opus[1m]`，插件 `ecc@ecc`（github `affaan-m/ECC`）和 `ponytail@ponytail`
  （github `DietrichGebert/ponytail`），`ECC_DISABLED_HOOKS=post:bash:command-log-audit,post:bash:command-log-cost`，
  `autoMemoryDirectory` = 项目记忆文件夹。完整文件在 `claude-wwq-full-20261202.tgz` 里。

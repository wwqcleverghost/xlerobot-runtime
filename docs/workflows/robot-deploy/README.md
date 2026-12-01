# Robot deployment: lab PC + Orin

[中文](README.zh.md)

How the real-robot evals were run until 2026-12-01, written down on 2026-12-02 before the wwq files on the lab PC
were removed. Lab PC facts were read on the machine that day; the Orin was not reachable that day (cable link down),
so the Orin section comes from the code and from earlier sessions and is marked **not re-checked**.

## Machines

| Machine | What | Login |
|---|---|---|
| Lab PC `b2-unit-366` | Ubuntu, RTX 3080 Ti, 31 GB RAM; runs the policy and the eval recorder | `marmotlab` (shared with other lab members) |
| Orin NX | On the robot; runs `xlerobot_host`, which drives the arms and cameras | `joyandai` |
| Robot | XLeRobot `xlr26009`, two SO101 arms, head camera `head(RGDB)` + two wrist cameras | |

Robot id used by evals: `joyandai_xlerobot` (`--robot.id`).

## Lab PC

- Python env: conda `lerobot-wwq` (Python 3.10.21, torch 2.8.0+cu128, CUDA 12.8), kept on the lab PC.
  Rebuild (not re-checked): Python 3.10, torch 2.8.0 cu128, then `pip install -e .` in this repo.
- Code: a checkout of this repo (`main`). The eval launcher is [`start_hf_eval.sh`](start_hf_eval.sh) (it used to live in
  the ignored `outputs/eval/`); `REPO` and `PY` can be overridden by environment variables.
- Calibration (kept on the lab PC, never delete): `~/.cache/huggingface/lerobot/calibration/`
  - `robots/xlerobot/xlr26009.json` (also copied into `examples/xlerobot/xlerobot_fk.py`)
  - `teleoperators/so101_leader/my_bi_so101_leader_{left,right}.json` (leader arms; right one restored 2026-10-20)
- udev rules in `/etc/udev/rules.d/`: `99-serial-devices.rules`, `99-usb-cameras.rules` (from the vendor package
  `calib_param_xlerobot_xlr26009/`, `install_rules.sh`).
- A copy of the calibration folder, `~/.ssh/config`, the vendor package and the launcher is in the takeaway archives
  (`lab-calibration-and-ssh.tgz`, `lab-outputs.tgz`), kept off the repo because the repo is public.

## Network to the Orin

| Link | Lab PC side | Orin | ssh alias |
|---|---|---|---|
| Cable (used for evals) | NetworkManager connection `orin-direct`, `192.168.5.1/24` on `enp5s0` | `192.168.5.11` | `OrinNX-wired` |
| Wi-Fi | | `192.168.47.113` | `OrinNX` (timed out on 2026-11-13) |

IPv6 link-local (`OrinNX-wired6`) stops working while the Cisco VPN is connected (it drops all IPv6), so the cable link
uses IPv4.

## Orin (not re-checked on 2026-12-02)

Start the host on the Orin; it listens on 5555 (commands) and 5556 (observations) and stays up for 3600 s
(`XLerobotHostConfig.connection_time_s`):

```bash
python -m lerobot.robots.xlerobot.xlerobot_host
```

Earlier sessions ran it with its log in `/tmp/xlerobot_host.log`. Check that it runs: `ssh OrinNX-wired 'pgrep -af xlerobot_host'`.

## Running an eval

1. Forward the two ports from the lab PC, in its own terminal tab (if the app that owns the tab crashes, the tunnel
   dies and the eval fails with `Timeout waiting for LeKiwi Host`):

   ```bash
   ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -L 5555:localhost:5555 -L 5556:localhost:5556 OrinNX-wired
   ```

2. The reset pose is read from the model's training dataset in the local HF cache (`HF_HUB_OFFLINE=1`), so download
   that dataset first; models trained on `*-stagelabel` sets also need both wrist cameras (prints `Stage input on`).
3. Start the eval (interactive: place the object, keys, y/n at the lab PC):

   ```bash
   ROBOT_IP=127.0.0.1 docs/workflows/robot-deploy/start_hf_eval.sh <model> --reset_dataset=wwqcleverghost/v6-handover-curated
   ```

   `NUM_EPISODES`, `RUN_NAME`, `RESUME_DIR`, `ENCODE_EVERY`, `STALL=...` (see [v9](../v9/README.md)) are environment variables.
4. Upload the run as `eval-<model>` ([naming](../naming/README.md)) and score it ([eval-scoring](../eval-scoring/README.md)).

## Lessons from 2026-12-01

- Keep at least ~10 GB free: trials are written as PNG images first and encoded to video every `ENCODE_EVERY` trials.
  With a full disk the images and the parquet files were cut off, and two trials were lost.
- If an eval is killed before encoding, the trials stay as PNGs: open the dataset with
  `LeRobotDataset(repo_id, root=...)` (skip its video check) and call `_batch_save_episode_video(first, last + 1)`.
  A data parquet left without its footer can be rebuilt from the footer of a healthy file with the same columns:
  scan the page headers of the broken file and write a new footer (done for one run on 2026-12-02).

## Removed from the lab PC on 2026-12-02

The project's files on the lab PC were removed after they were on HF or GitHub; what exists only locally is in archives
on the laptop (`~/wwq-takeaway`). Kept on the lab PC: the conda env `lerobot-wwq`, the calibration folder, the udev rules.

| Removed | Backup |
|---|---|
| `~/wwq/lerobot` (this repo's checkout) | GitHub `main` |
| Model copies in `outputs/hf_models/` | HF model repos (sha256 compared) |
| Eval recordings in `outputs/eval/` and `~/.cache/huggingface/lerobot/wwqcleverghost/` | HF `eval-*` sets (file sizes compared); 11-20 / 12-01 runs merged into `eval-v6-flow_h16_s8_progself_rewind`, `eval-v9-flow_h16_s8_advback`, `eval-v6-flow_h16_s8_progdeltainc` with `dataset/episode_notes.csv` |
| Training sets in the HF cache and `~/wwq/data/` | HF dataset repos; files that differ from HF (`episode_end.csv`, `stages_offline.csv`, the relabelled data of `v6-handover-curated-stagelabel` and `v8-handover2-stagelabel`) in `hf-cache-local-only.tgz` |
| Other results in `outputs/` (v9 gate/offline, eval scores, stage checks, dataset viewer), the 11-03 v7 eval, vendor package `calib_param_xlerobot_xlr26009/` | `lab-outputs.tgz` |
| Empty or failed eval runs that could not be repaired | none |

`~/wwq/.wandb-sync` was a plain Python venv with `wandb` for `wandb sync` of offline runs:
`python -m venv ~/wwq/.wandb-sync && ~/wwq/.wandb-sync/bin/pip install wandb`.

# Jaka VLA 训练指南

在 Ubuntu 22.04 / 24.04 电脑上，用单张 NVIDIA GPU 微调 π0.5。本文使用 Bash 和仓库内的 PyTorch 训练脚本。已有训练好的权重、只想推理时，直接看[部署指南](deployment.md)。

| 手头有什么 | 从哪里开始 |
| --- | --- |
| 刚克隆的仓库 | 第 1 节安装环境，第 2 节准备基座 |
| 实机原始录制 | 第 3 节 A 转成 LeRobot v2.1 |
| 已转换的训练集 | 第 3 节 B 校验数据，再按第 4 节计算统计量 |
| 数据和统计量均已核对 | 第 5 节先跑短训练，再正式训练 |

## 1. 安装和检查训练环境

**单卡全量微调 π0.5 一般需要约 40 GB 显存**，实际峰值会随批量大小、训练精度和优化器变化。建议按第 5 节先试跑两步，观察峰值显存后再调整批量大小。

JAX 基座约占 12.4 GB 磁盘空间，转换后的 bf16 权重约占 7 GB。还需为依赖、训练数据和每次保存的完整模型预留空间。在仓库根目录执行以下命令，检查资源并安装环境。

```bash
nvidia-smi
free -h
df -h . "$HOME"
bash setup_env.sh
bash setup_env.sh --check
```

[setup_env.sh](../setup_env.sh) 初始化第三方子模块，使用 uv 创建 Python 3.11 环境，安装 openpi 和客户端依赖，应用 Transformers 补丁并生成 env.sh。已有环境可只运行 `--check`。每次新开训练终端，先在仓库根目录执行下面的初始化，后续命令沿用这些变量。

```bash
ROOT="$(pwd -P)"
PI="$ROOT/src/openpi4OpenHLM"
PY="$PI/.venv/bin/python"
export HF_LEROBOT_HOME="$ROOT/data"
export CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$HOME/.cache/openpi}"
BASE="$OPENPI_DATA_HOME/openpi-assets/checkpoints/pi05_base_pytorch"
CFG=jaka_tabletop_pick
DATA_ID=jaka_pick_merged  # 示例，请与训练配置中的 repo_id 保持一致
DATA="$HF_LEROBOT_HOME/$DATA_ID"
cd "$PI"
"$PY" -c 'import torch, lerobot, openpi; print(torch.__version__, torch.cuda.get_device_name(0))'
```

这里让 JAX 在 CPU 上完成辅助工作，PyTorch 仍使用 GPU。请检查[训练配置](../src/openpi4OpenHLM/src/openpi/training/config.py)中 `name="jaka_tabletop_pick"` 下的 **repo_id**。若使用其他数据集，请先修改配置中的 `repo_id`，再同步更新 `DATA_ID` 和 `DATA`。Shell 变量仅用于拼接路径，不能覆盖 Python 配置。

## 2. 准备 π0.5 基座

若已有 PyTorch 基座，将 `BASE` 设为包含 `model.safetensors` 的绝对目录，跳到本节最后检查。首次准备可用 openpi 的下载函数缓存 JAX 权重，再运行转换。安装脚本的 `--with-weights` 需要已有的 JAX 权重目录或已转换的 PyTorch 权重。

```bash
"$PY" -c 'from openpi.shared import download; print(download.maybe_download("gs://openpi-assets/checkpoints/pi05_base", gs={"token": "anon"}))'
bash "$ROOT/setup_env.sh" --with-weights
```

**内存有限时**，上面只执行下载。常规转换可能占用 28 GB 以上内存。可改用[低内存转换脚本](../tools/convert_pi05_lowmem.py)，先将脚本顶部的 `REPO` 改为 `$PI` 对应的绝对路径，并核对 `CKPT` 和 `OUT`。它默认使用 `~/.cache/openpi`，在 GPU 上构造 bf16 模型。转换后检查基座自带的 assets。

```bash
"$PY" "$ROOT/tools/convert_pi05_lowmem.py"
if [[ -d "${BASE%_pytorch}/assets" && ! -e "$BASE/assets" ]]; then
  cp -r "${BASE%_pytorch}/assets" "$BASE/assets"
fi
```

两种方式都应通过此检查。首次加载分词器还会下载 `paligemma_tokenizer.model`。

```bash
test -s "$BASE/model.safetensors" && ls -lh "$BASE/model.safetensors"
```

## 3. 准备训练数据

### A. 原始录制转 LeRobot

将实机录制的 `episode_*` 目录放在同一个输入目录下，修改下面的 `RAW`。数据转换统一使用 [convert_jaka_raw_to_lerobot.py](../tools/convert_jaka_raw_to_lerobot.py)。它会递归查找 episode、校验录制完整性和图像、重排关节并生成转换清单。输出目录必须尚不存在，即使预检也会检查这一点。

```bash
RAW="$ROOT/raw_jaka"
mkdir -p "$HF_LEROBOT_HOME"
convert_args=(--data-dir "$RAW" --output "$DATA" --repo-id "$DATA_ID"
  --velocity-mode forward --velocity-timebase nominal --state-velocity-mode recorded)
"$PY" "$ROOT/tools/convert_jaka_raw_to_lerobot.py" "${convert_args[@]}" --dry-run
```

确认所有 episode 的频率、尺寸、任务和帧数正确，再写入。保留原始数据，以便追查时间戳或重新生成标签。

```bash
"$PY" "$ROOT/tools/convert_jaka_raw_to_lerobot.py" "${convert_args[@]}"
```

- 同批录制需有一致的图像尺寸和频率。当前部署按 30 Hz 设置。转换器保留原图和行顺序，不插帧。
- 动作从第 i 帧到下一帧按固定 1/30 秒做前向差分，线速度表达在第 i 帧的 `base_link` 系，末帧速度置零。state 保留录制的因果观测。部署按相同约定先发布当前位姿，再积分。
- 默认保留每集任务文本。仅在全部示范确实对应同一指令时才用 `--task` 统一覆盖。旧数据缺少 anchor 标识时先核实来源。`--legacy-anchor base_link` 只能声明已有语义，无法把腰部位姿换算为基座位姿。

### B. 校验已有数据或转换结果

`HF_LEROBOT_HOME` 指向数据集的父目录。加载器按 `HF_LEROBOT_HOME/repo_id` 查找；转换器的 `--output` 直接指向数据集本身。检查实际目录、任务和转换清单。

```bash
"$PY" - "$DATA" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
info = json.loads((root / "meta/info.json").read_text())
print(info["codebase_version"], info["fps"], info["total_episodes"], info["total_frames"])
assert info["codebase_version"] == "v2.1" and info["fps"] == 30
for key, dim in (("state", 30), ("actions", 40)):
    assert info["features"][key]["shape"] == [dim], key
print(info["features"]["head_image_left"]["shape"])
print((root / "meta/tasks.jsonl").read_text())
assert len(list(root.glob("data/chunk-*/episode_*.parquet"))) == info["total_episodes"] > 0
manifest = json.loads((root / "conversion_manifest.json").read_text())
assert manifest["status"] == "complete"
assert (manifest["anchor_body_name"], manifest["joint_order"]) == ("base_link", "arms_first")
print(manifest["velocity_mode"], manifest["velocity_timebase"], manifest["state_velocity_mode"])
PY
```

按第 3 节 A 的参数转换后，速度输出应为 `forward nominal recorded`。缺失清单时回查原始记录和转换参数。仅靠向量长度无法确定关节顺序和 anchor。训练启用 `prompt_from_task=True`，保存好对应的任务文本供部署使用。

| 数据 | 含义 |
| --- | --- |
| state，30 维 | 实测关节角 27 维，加 roll、pitch、yaw 角速度 |
| actions，40 维 | 参考关节角 27 维，加 roll、pitch、yaw 角速度、局部线速度 3 维、世界位置 3 维和四元数 4 维 |
| 模型动作，33 维 | [JakaInputs](../src/openpi4OpenHLM/src/openpi/policies/jaka_policy.py) 取前 33 维。当前关节为绝对角度，最后 7 维位姿只留在数据中 |
| head_image_left | 单目 RGB，模型等比缩放并补边至 224×224。两路腕部图像用黑图填充并屏蔽 |

策略关节顺序为左臂 6、右臂 6、左腿 6、右腿 6、腰 1、颈 2。模型预处理后 state 补到 33 维，动作批次形状为 `(B, 50, 33)`。

## 4. 计算归一化统计量

换数据、增删 episode、调整关节顺序、速度定义或绝对动作与增量动作设置后，都要重算。当前配置为 `use_delta_joint_actions=False`，历史数据曾有增量统计量与绝对动作配置混用的问题。先备份同路径下需保留的旧统计文件。

```bash
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" "$PY" scripts/compute_norm_stats.py --config-name "$CFG"
STATS="$PI/assets/$CFG/$DATA_ID/norm_stats.json"
"$PY" - "$STATS" <<'PY'
import json, sys, numpy as np
stats = json.load(open(sys.argv[1]))["norm_stats"]
for key, dim in (("state", 30), ("actions", 33)):
    assert len(stats[key]["mean"]) == dim
    assert all(np.isfinite(v).all() for v in stats[key].values())
    print(key, dim)
PY
```

[统计脚本](../src/openpi4OpenHLM/scripts/compute_norm_stats.py)在动作截取后、state 补齐前计算统计量。`--max-frames` 可用于调试，会写到相同位置，正式训练前再跑完整统计。只做推理时保留 checkpoint 内原有统计量。

## 5. 训练、日志与续训

[训练脚本](../src/openpi4OpenHLM/scripts/train_pytorch.py)默认采用 bfloat16 训练精度和 AdamW。默认 `weight_surgery` 保留基座动作投影的前 32 维，扩展第 33 维。用绝对路径覆盖配置里的基座路径。先用独立实验试跑两步，确认能反向传播并保存。

```bash
mkdir -p logs
set -o pipefail
export PYTHONUNBUFFERED=1 WANDB_MODE=offline
common=(--pytorch-weight-path "$BASE" --batch-size 1 --num-workers 0
  --lr-schedule.decay-steps 30000 --lr-schedule.warmup-steps 1000)
SMOKE="jaka_smoke_$(date +%Y%m%d_%H%M%S)"
"$PY" scripts/train_pytorch.py "$CFG" --exp-name "$SMOKE" "${common[@]}" \
  --num-train-steps 2 --save-interval 2 --log-interval 1 2>&1 | tee "logs/$SMOKE.log"
```

确认 `checkpoints/$CFG/$SMOKE/2/` 已生成，再按显存调整上面的 `--batch-size`，重新执行 `common=(...)`。正式示例用 30,000 步，预热 1,000 步，学习率从峰值 1e-4 按余弦衰减至 1e-5，每 5,000 步保存。

```bash
EXP="jaka_real_$(date +%Y%m%d_%H%M%S)"
LOG="logs/$EXP.log"
echo "$EXP"
"$PY" scripts/train_pytorch.py "$CFG" --exp-name "$EXP" "${common[@]}" \
  --num-train-steps 30000 --save-interval 5000 2>&1 | tee "$LOG"
```

在另一终端进入 `src/openpi4OpenHLM`，用 `tail -f logs/实验名.log` 观察 loss、lr、grad_norm 和评测误差，配合 `nvidia-smi` 和 `free -h` 查看资源。中途关掉前台终端可能中断训练。离线 W&B 记录在 `wandb/`，需要文本历史时保留 tee 日志。

- **续训**时用原实验名和相同配置追加 `--resume`，总步数仍为目标终点。先检查数字目录和实验根目录下的 `wandb_id.txt`。若缺少该文件，可加 `--no-wandb-enabled` 禁用记录。默认不保存 `optimizer.pt`，恢复后 AdamW 动量会重置。
- **重训**用新实验名。`--overwrite` 会删除同名实验目录，不能用于续训。
- **交付部署**时复制完整步数目录，保留实际配置、任务文本、数据清单和初始位姿约定。不要只复制模型文件。

```bash
CKPT="$PI/checkpoints/$CFG/$EXP/30000"
ls -lh "$CKPT/model.safetensors" "$CKPT/metadata.pt" "$CKPT/assets/$DATA_ID/norm_stats.json"
```

## 6. 常见问题

| 症状 | 处理 |
| --- | --- |
| 找不到数据集 | 检查 `HF_LEROBOT_HOME`、配置的 repo_id 和实际目录，确认没有多套一层文件夹。使用仓库固定的 LeRobot 依赖，v2.1 是数据格式版本 |
| 缺统计量或 loss 异常 | 对照第 3、4 节检查关节顺序、单位、速度和动作语义，确认训练配置和统计量来自同一批数据 |
| CUDA 内存不足 | 减小 batch 到 1，关闭其他占显存的程序。仍不足说明当前配置可能超出硬件容量。可选的 `--use-8bit-adam` 需要兼容的 bitsandbytes，会改变优化器实现 |
| 系统内存不足 | 先把 `--num-workers` 设为 0，转换和训练分开运行。权重转换参考第 2 节 |
| 没有 pip 或依赖冲突 | 用 `uv pip install --python "$PY" 包名`。保留 pyproject 中的 `pyarrow<21` 约束。重装 Transformers 后重新运行安装脚本应用补丁 |

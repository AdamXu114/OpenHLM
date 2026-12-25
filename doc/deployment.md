# Jaka / Khan VLA 部署指南

本指南从训练好的 π0.5 checkpoint 开始。需要制作权重时看[训练指南](training.md)。仅验证模型可完成第 1 节，验证客户端和回放可继续到第 2 节。实机接入从第 3 节开始。

**首轮顺序**为策略服务和预热 → 离线检查 → 机器人控制器停在 IDLE → 相机和 RGB 桥接器 → 起始姿态和 SuperZmq → 客户端输入 `s`。先确认现场急停和接管方式可用，人员离开动作范围。停止客户端只会停止追加参考，tracker 可能仍在运行。

## 1. 选择权重、启动策略服务并预热

### 1.1 环境与权重

在运行服务和客户端的电脑上分别按[训练指南第 1 节](training.md)安装或检查环境。下文假设仓库为 `~/workspace/OpenHLM`。推理需要完整微调 checkpoint 和分词器，首次可能联网缓存 `paligemma_tokenizer.model`。无需下载 π0.5 基座或训练集。数据集回放例外。

| 来源 | 相对 src/openpi4OpenHLM 的步数目录 | 任务文本 |
| --- | --- | --- |
| 原 Khan 实机部署 v2 | `checkpoints/jaka_pick_realenv/jaka_pick_real_v2/30000` | 原部署使用 `pick up the box`，下文实机示例沿用该组合 |
| 本地合并数据实验 | `checkpoints/jaka_pick_realenv/jaka_pick_real_merged/30000` | 本地 `data/jaka_pick_merged/meta/tasks.jsonl` 记录 `pick up the box and place it on the table to the right`，使用前核对训练记录 |
| 按训练指南新建的实验 | `checkpoints/jaka_tabletop_pick/<实验名>/<步数>` | 取实际训练集 `meta/tasks.jsonl` 中对应的 task |

这些本地权重不随 Git 提供。需要从训练输出或已核准的部署包复制整个步数目录，保留 `model.safetensors`、`metadata.pt` 和 `assets/`。旧仿真模型 `jaka_tabletop_pick_v1` 使用 waist 标签，不能接入本指南的 `base_link` 控制器。动作维度相同并不能证明语义相同。

**统计量必须跟随权重。** [策略加载器](../src/openpi4OpenHLM/src/openpi/policies/policy_config.py)读取 `<步数>/assets/<asset_id>/norm_stats.json`。当前 [jaka_tabletop_pick 配置](../src/openpi4OpenHLM/src/openpi/training/config.py)没有单独指定 asset_id，默认取 repo_id。当前工作区为 `jaka_pick_merged`，旧版本常为 `jaka_pick`。

- 本地 v2 副本的两个目录含相同统计量，原始包可能只有 `assets/jaka_pick/`。若当前配置找不到统计文件，优先使用训练时匹配的配置。确认仅目录名不同且动作变换一致后，才可在部署副本内为同一份统计量增加对应路径。
- 合并实验有自己的统计量。不要从另一实验或仓库训练 assets 补文件，也不要为部署重算统计量。
- [客户端](../src/GR00T-WholeBodyControl4OpenHLM/openpi-eval/main.py)默认指令和服务探针均使用短句。若更换任务，同时修改客户端的 `--instruction`。以实际训练记录为准，同名数据目录也可能包含不同任务。

### 1.2 终端 A 启动服务

```bash
cd ~/workspace/OpenHLM/src/openpi4OpenHLM
export CUDA_VISIBLE_DEVICES=0
CKPT=checkpoints/jaka_pick_realenv/jaka_pick_real_v2/30000
ASSET_ID=jaka_pick_merged
test -s "$CKPT/model.safetensors" &&
test -s "$CKPT/assets/$ASSET_ID/norm_stats.json" &&
./.venv/bin/python scripts/serve_policy.py \
  --env JAKA --num-steps 10 --port 8000 \
  policy:checkpoint --policy.config=jaka_tabletop_pick --policy.dir="$CKPT"
```

`ASSET_ID` 仅用于检查，请与代码配置保持一致。如果命令直接返回，检查前两项文件。[serve_policy.py](../src/openpi4OpenHLM/scripts/serve_policy.py)要求为 JAKA 显式选择 checkpoint。`--num-steps` 控制采样次数，输出动作块长度仍是 50。服务监听所有网卡，请仅在受信任网络开放所需端口。

### 1.3 终端 B 发送测试请求

看到 `server listening on 0.0.0.0:8000` 后执行。下节测试沿用该终端的路径和变量。

```bash
ROOT="$HOME/workspace/OpenHLM"
PY="$ROOT/src/openpi4OpenHLM/.venv/bin/python"
export PYTHONPATH="$ROOT/src/GR00T-WholeBodyControl4OpenHLM"
cd "$PYTHONPATH/openpi-eval"
"$PY" jaka_policy_server_probe.py --host 127.0.0.1 --port 8000
```

探针使用黑图和零状态，不连接机器人。确认返回 `(50, 33)` 且数值有限。历史 RTX 3090 记录为显存约 7.1 GiB、首次推理约 129 秒、预热后约 140 毫秒一块。首次编译可能较慢，等预热完成再接实机。探针只能证明模型能响应。

## 2. 不接机器人验证

### 2.1 协议与客户端

```bash
"$PY" jaka_tabletop_env_test.py
"$PY" -m pytest -q jaka_deploy_client_test.py jaka_dataset_replay_test.py
```

协议测试以仓库中的 Python 解码器为对照，覆盖关节排列、四元数、二进制往返、位姿积分和本机收发。应看到 `All jaka wire-contract tests passed.`。修改协议后重新运行。

**模拟观测仍会发布动作**，以下两种测试都显式绑定回环地址和独立端口。每次看到提示后输入 `s` 回车，完成后输入 `n` 退出。

```bash
mock_args=(--env jaka_tabletop_pick --mock --jaka-motion-zmq-address 127.0.0.1
  --jaka-motion-zmq-port 38893 --max-steps 50 --no-opencv-visualize)
# 假策略，不需要终端 A
"$PY" main.py "${mock_args[@]}" --use-fake-policy
# 真实策略，需要终端 A
"$PY" main.py "${mock_args[@]}" --remote-host 127.0.0.1 --remote-port 8000
```

### 2.2 数据集回放和误差评测（可选）

显式指定已核实使用 `base_link` 的数据集。下例使用合并数据。评测时应选择与任务匹配的权重，检查录制初始位姿、任务文本和动作误差。

```bash
DATA="$ROOT/data/jaka_pick_merged"
cat "$DATA/meta/tasks.jsonl"
# 仅验证录制动作的转换，不绑定 PUB，无需策略服务
"$PY" jaka_dataset_action_publisher.py --dataset-root "$DATA" \
  --dry-run --episodes 0 --anchor-from-dataset
# 通过策略服务对比预测和录制动作，使用数据集指令
"$PY" jaka_policy_dataset_eval.py --dataset-root "$DATA" --episodes 0 --prompts train
# 数据集提供图像和 state，预测动作仅发布到回环端口
"$PY" jaka_openloop_dataset.py --dataset-root "$DATA" --dataset-episode 0 \
  --state-source dataset --max-steps 40 --jaka-motion-zmq-address 127.0.0.1 \
  --jaka-motion-zmq-port 28799
```

本地合并数据第 0 集回放的首帧高度约为 0.655 m，与下文 v2 示例的 0.604 m 不同。回放读数只描述该集录制起点。换模型或起始姿态后，按现场实际高度设置初值。

第一个脚本去掉 `--dry-run` 后会发布录制动作。最后一个脚本默认使用机器人 state，选择 dataset 后仍会发布预测动作。不要把测试端口接到实机控制器。

## 3. 实机接线和控制器

下文保留原 Khan 部署记录的参数组合（OpenHLM `0827d35`、机器人控制器 `fde4c70`、v2 权重和 180k EMA tracker）。控制器部署包、ONNX、ROS 2 Humble、Orbbec 工作区和 `cam_pub.py` 需现场另备。手柄映射、服务名和限位应以实际部署版本为准。

### 3.1 主机和端口

| 监听端 | 连接端 | 示例 |
| --- | --- | --- |
| GPU 服务器的 `serve_policy.py`，WebSocket 8000 | 客户端 `main.py` | 二者同机时用 `127.0.0.1:8000`，分机时用 GPU 服务器的地址 |
| 客户端 PC 的 `main.py`，ZMQ 28701 | 机器人 SuperZmq 订阅参考动作 | 机器人 YAML 指向 `tcp://10.5.5.120:28701` |
| 机器人 SuperZmq 的 StatePublisher，ZMQ 28711 | `main.py` 订阅实测 state | 机器人有线地址示例为 `10.5.5.100` |
| 相机主机的 `cam_pub.py`，ZMQ 28712 | `main.py` 订阅头部 RGB | 桥接器在机器人上运行时也用 `10.5.5.100` |

以下命令各自在标注的终端执行。将示例 IP 和工作区路径替换成现场配置。使用 VLA 抓取时，28701 由 `main.py` 发布，先退出使用同一个端口的 PICO motion 发布器。

### 3.2 启动机器人控制器，先留在 IDLE

进入包含 `KpiDeployReal`、`startup.sh`、`runtime_lib/` 和 `config/` 的实际部署目录。这里沿用版本化目录名。若文件缺失或校验失败，先停止并核对部署包。下面的校验值对应已验证的 180k EMA 模型。

```bash
cd ~/sdk_demo_vla_fde4c70
test -x ./KpiDeployReal
echo 'a9f28e9be75743d847f2c58ccde921d191fc8b8487de34fcaec1d83a930d24d7  config/policy_mimic/ckpt_0180000_bones_ema.onnx' | sha256sum -c -
nano config/KpiConfig.yaml
```

在现有 YAML 的相应位置核对以下字段，保留本机标定的增益、初始关节角和限位。`state_zmq_bind` 位于顶层，`zmq_connect` 位于已有的 SuperZmq 节内。

```yaml
state_zmq_bind: "tcp://*:28711"

jakaminimimic_superzmq:
  motion_backend: vla_pose_v1
  policy_path: "policy_mimic/ckpt_0180000_bones_ema.onnx"
  zmq_connect: "tcp://10.5.5.120:28701"
  vla_source_hz: 30
  vla_stale_timeout_s: 1.0
  dt_s: 0.02
  tolerance_s: 0.04
  future_steps: [0, 1, 2, 3, 4]
```

首轮手动接管时，在机器人尚未使能、可以切换服务的条件下执行以下命令。`jkkhan-ros2.service` 应为 `active`。从部署目录启动后，确认日志中有 `[SuperMimic real] 620 -> 27 actor loaded`，等 EtherCAT 和 IMU 就绪并进入 IDLE。

```bash
cd ~/sdk_demo_vla_fde4c70
sudo systemctl stop jkpi-kpideploy.service &&
sudo systemctl restart jkkhan-ros2.service &&
systemctl is-active --quiet jkkhan-ros2.service &&
./startup.sh
```

## 4. 启动 Gemini 2L 和 RGB 桥接器

相机终端 A 运行驱动。两个相机终端使用同一 ROS 域和同一 Orbbec 工作区。将 `ORBBEC_WS` 设为实际工作区；示例默认 `~/ros2_ws`。

```bash
source /opt/ros/humble/setup.bash
source "${ORBBEC_WS:-$HOME/ros2_ws}/install/setup.bash"
ros2 launch orbbec_camera gemini2L.launch.py \
  enable_color:=true color_width:=640 color_height:=400 color_fps:=30 color_format:=MJPG \
  enable_depth:=false enable_ir:=false enable_point_cloud:=false enable_frame_sync:=false
```

相机终端 B 运行桥接器。如果 `cam_pub.py` 是单独复制到机器人上的，将 `CAM_BRIDGE_DIR` 设为以前运行 `uv run cam_pub.py` 的目录。

```bash
source /opt/ros/humble/setup.bash
source "${ORBBEC_WS:-$HOME/ros2_ws}/install/setup.bash"
cd "${CAM_BRIDGE_DIR:-$HOME/workspace/jaka_real_teleop/real/scripts}"
uv run cam_pub.py --topic /camera/color/image_raw \
  --bind 'tcp://*:28712' --color-format rgb
```

确认桥接日志持续显示 `resolution=640x400x3`，帧率接近 30 Hz。MJPG 是相机到驱动的格式，28712 上是原始 RGB。桥接器如无输出，可在同一 ROS 环境执行 `ros2 topic hz /camera/color/image_raw` 检查驱动端。

## 5. 通过手柄进入 SuperZmq

1. 在 IDLE 确认手柄在线且拥有 JOY 控制权，单按 **BACK**。等全部 27 个关节使能、无故障，终端出现 `init joint state bind`。
2. 用现场已确认方向的十字键选择 `init_target`，等待实际到位。代码中 `axes_DY < -0.5` 选初始姿态，`axes_DY > 0.5` 选 `zero_target`。同时确认机器人相对桌面的位置和物体摆放。
3. 从松开状态按 **LB+B** 进入 SuperZmq，然后松开。控制器从此时开始发布 28711 上的实测 state，并主动用 tracker 跟踪参考。首个 VLA 窗口就绪前使用控制器的默认参考。若报告 `cannot bind the measured-state publisher`，先解决 28711 的端口占用，再从 IDLE 重试。

## 6. 在客户端 PC 开始抓取

```bash
cd ~/workspace/OpenHLM/src/GR00T-WholeBodyControl4OpenHLM/openpi-eval
export PYTHONPATH="$HOME/workspace/OpenHLM/src/GR00T-WholeBodyControl4OpenHLM"
ROBOT_IP=10.5.5.100
CAMERA_IP="$ROBOT_IP"
POLICY_HOST=127.0.0.1

~/workspace/OpenHLM/src/openpi4OpenHLM/.venv/bin/python main.py \
  --env jaka_tabletop_pick \
  --remote-host "$POLICY_HOST" --remote-port 8000 \
  --jaka-state-address "$ROBOT_IP" --jaka-state-port 28711 \
  --jaka-head-image-address "$CAMERA_IP" --jaka-head-image-port 28712 \
  --jaka-motion-zmq-address '*' --jaka-motion-zmq-port 28701 \
  --jaka-initial-anchor-pos 0 0 0.604 \
  --control-hz 30 --open-loop-horizon 25 \
  --instruction "pick up the box" --max-steps 100000 --no-opencv-visualize
```

部署前按实际位置设置 `CAMERA_IP` 和 `POLICY_HOST`。末个 anchor 坐标是起始姿态下的 `base_link` 离地高度，示例取实机数据集均值 0.604 m。它决定本轮轨迹的初始高度。控制器 YAML 的 `default_root_pos` 用于首个参考窗口就绪前的 tracker 姿态。

客户端先取得有效的 state 和头部 RGB，用这份观测做 10 次预热推理。看到 **`Press 's' to start the evaluation...` 后，在客户端终端输入 `s` 并回车**。此后客户端重新取观测、正式推理，第二个动作开始发出第一组双帧参考 `[0,1]`。每次预测 50 步，默认执行 25 步后同步请求下一块。按键前 tracker 已在闭环运行；客户端的预热不发 VLA 动作。

### 出现 `No fresh ...` 时

- `state`：确认机器人仍在 SuperZmq、该模式已绑定 28711、客户端连接的是机器人地址，并且 state 的发布时间持续推进。
- `head_image_left`：检查桥接日志里的分辨率和帧率，以及客户端连接的是否为运行 `cam_pub.py` 那台主机的 28712。
- 客户端独立缓存两路有效数据。同一控制步可以使用新 state 和刚刚收到的上一张 RGB。两路按客户端读取时刻计龄，默认各自最多可复用 0.30 s；需要等待时，首次调用的等待预算是 3 s，后续调用为 0.30 s。等待期间本轮调用还没有执行下一个动作。
- 机器人另有独立的参考流超时。收到首个有效参考包后，默认连续 1 s 无新参考帧就锁存参考。排除中断原因后，按第 7 节从新起点接入。

## 7. 完成一次抓取，复位并开始下一轮

1. 抓取完成且机器人处于适合切换的稳定姿态时，在 **客户端 PC 的 `main.py` 终端**按 **Ctrl+C**。看到 `Do one more eval?` 后输入 **`n` 回车**。正在进行的同步推理可能要等返回才处理 Ctrl+C。客户端停止追加参考后，tracker 仍在闭环运行。
2. 在**机器人手柄**上松开后再按 **LB+B** 返回 IDLE，并松开。退出会释放旧 buffer 和 state 发布器。在 SuperZmq 中，手柄 **A** 的含义是请求断使能并进入 FAULT；正常换轮使用 LB+B。
3. 在 IDLE **单按 BACK**，等重新绑定关节目标，再选 `init_target`，等姿态实际到位。恢复机器人相对桌面的位置，重新摆好物体。
4. 再按 **LB+B** 进入 SuperZmq、松开，重跑第 6 节的客户端命令。出现启动提示后输入 **`s` 回车**。GPU 服务、相机和机器人的 `KpiDeployReal` 可跨轮持续运行。

客户端选择 `y` 会沿用同一个发布实例及其帧号、积分位置和 yaw。机器人已经物理复位时，退出旧客户端、重新进入 SuperZmq 并启动新客户端，才能让新一轮的世界位姿和帧号从选定的起点开始。

## 8. 接口和故障排查

### 8.1 从观测到动作

- **28711** 接收无主题前缀的 JSON。[JakaTabletopEnv](../src/GR00T-WholeBodyControl4OpenHLM/openpi-eval/jaka_tabletop_env.py)要求 `joint_pos` 有 27 个有限值，`body_quat_w[0]` 为有效的 base_link 四元数（wxyz），`publish_t_ns` 或回退的 `smplx_t_ns` 为正且递增。客户端把腿优先顺序转成手臂优先，从姿态得到 roll、pitch，按相邻观测计算 yaw 角速度。
- **28712** 接收无主题前缀的单条消息，前 12 字节为 3 个 int32（宽、高、通道数），随后为 HWC uint8 RGB。该消息没有曝光时间戳，本地接收年龄无法代表曝光延迟。
- **8000** 使用 WebSocket 和 msgpack。请求含 `head_image_left`、30 维 `state` 和 `prompt`。返回每步包含 27 个参考关节角、roll、pitch、yaw 角速度和 3 维局部线速度。开环长度范围 1–50，25 步约对应 0.83 秒轨迹，同步推理会增加跨块发包间隔。
- **28701** 发布单条二进制消息，依次为 `pose`、补零至 1280 字节的 JSON 头和按头部字段顺序拼接的负载。协议 v1 头声明 `anchor_body=base_link`、`joint_order=jaka`、`stream_id`。默认相邻双帧滑窗依次为 [0,1]、[1,2]。客户端发布的字段见下表。

| 字段 | 每包形状和类型 | 约定 |
| --- | --- | --- |
| joint_pos / joint_vel | 各 (2, 27) float32 | 左腿、右腿、腰、左臂、右臂、颈 |
| frame_index | (2,) int64 | 同一发布实例持续递增，窗口重叠处复用同一帧 |
| body_pos_w | (2, 3) float32 | base_link 世界位置，米 |
| body_quat_w | (2, 4) float32 | base_link 世界朝向，wxyz |

每帧按动作中的绝对 roll、pitch 和当前累积 yaw 构造四元数，发布当前位姿，再把局部线速度旋转到世界系，按 1/30 秒更新位置和 yaw。初始高度由客户端给定，模型不输出绝对高度。旧腰部高度约 0.83 m，不能替代示例的 0.604 m。`--jaka-initial-anchor-rpy` 的第三个值提供初始 yaw（弧度）。

[接收端 C++ 参考代码](RealtimeMotionBufferVla.cpp)按源帧号合并窗口，为 50 Hz tracker 插值。重复包不刷新超时计时。流 ID 改变、重叠帧冲突、合并后仍缺帧或超时会锁存故障。此文件仅供核对接收逻辑，运行时需要完整控制器部署包。

### 8.2 按症状定位

| 现象 | 检查方法 |
| --- | --- |
| 服务启动失败 | 检查显式 checkpoint、统计文件名、分词器缓存和 GPU。用 `ss -ltnp` 看端口占用。修改服务端口时同步修改探针和客户端 |
| 客户端导入 gear_sonic 失败 | 使用 openpi 的 .venv 和第 1 节终端 B 的 PYTHONPATH |
| 无图形界面或 cv2.imshow 报错 | 保留 `--no-opencv-visualize`。本机需要窗口时检查 `cv2.getBuildInformation()` 的 GUI 字段，避免 headless 包覆盖图形版 |
| 有观测却没有动作 | 查看是否仍在预热或等待输入 s。确认机器人订阅的是客户端 PC 的地址，首包需要两个动作 |
| 解码失败、轨迹不连续或高度异常 | 核查 v1 单消息、关节顺序、anchor、初始高度和源频率。重新跑协议自测，按第 7 节重新接入 |
| 需要保存诊断数据 | 客户端可用 `--save-action-chunk`，录视频用 `--save-video --video-save-dir` 加可写目录。服务端可用 `--record`，注意磁盘空间和现场图像隐私 |

G1 / SONIC 使用独立的 MuJoCo、底层控制和硬件环境。仿真、真机流程见[上游推理指南](../src/openpi4OpenHLM/inference.md)和[仓库说明](../README.md)。本指南的 Jaka 关节顺序、端口和控制器配置仅适用于上述 Jaka 链路。

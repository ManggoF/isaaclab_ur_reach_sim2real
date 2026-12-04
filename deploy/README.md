# UR5e 部署说明

本文对应当前 `deploy/` 实机部署代码，环境为 Ubuntu 22.04、ROS 2 Humble、UR5e。
项目根目录示例为 `~/isaaclab_ur_reach_sim2real`，ROS 工作区为 `~/ros2_ws`，
Python 环境为 `~/ros_env`。更换电脑时需要替换路径、机器人 IP、相机序列号和标定。

**当前代码 `VISUAL_ONLY_MODE=True`，直接执行 `python3 run_task.py` 会使用视觉跟随并发布运动指令，
不经过强化学习固定点接近。仅检查、不发布运动时加 `--dry-run`。**

阅读入口：[启动流程](#3-完整启动流程) · [参数与记录](#4-常用参数与输出) ·
[常见问题](#5-常见问题与解决方法) · [离线测试](#6-离线回归检查)。

## 1. 文件和数据流

| 文件/组件 | 作用 |
| --- | --- |
| [`../ur_safe_launch.sh`](../ur_safe_launch.sh) | 启动 UR driver 和相机标定 TF；当前机器人 IP 写在脚本内 |
| [`../camera_perception_launch.sh`](../camera_perception_launch.sh) | 启动双相机识别与位姿融合；使用当前终端的 `python3` |
| [`dual_camera_face_pose.py`](dual_camera_face_pose.py) | 通过 RealSense SDK 直接打开两台相机，识别人脸并发布嘴部位姿 |
| [`face_pose_fusion.py`](face_pose_fusion.py) | 将两台相机的结果转换到 `base_link`，选择、过滤后发布 `/mouth_pose` |
| [`reset_arm.py`](reset_arm.py) | 独立归位工具，默认发布归位轨迹，可用 `--dry-run` 预览 |
| [`run_task.py`](run_task.py) | 纯视觉或 arm/safety 策略控制、任务状态机、撤回、自动归位和曲线记录 |
| [`tests/`](tests/) | 离线测试，正常执行任务时不会加载 |
| 外部工作区的 `my_robot/launch/dual_cam.launch.py` | 发布腕部、固定相机的标定 TF，不包含在本仓库中 |

当前相机链路如下：

```text
腕部相机 → /wrist_face_pose ─┐
                           ├→ face_pose_fusion.py → /mouth_pose（base_link）
固定相机 → /fixed_face_pose ─┘                          ↓ 纯视觉/视觉接管
关节反馈 + 速度缩放 + wrench + 机器人 TF → run_task.py → 轨迹控制器 → UR5e
```

当前工作区中的 `my_robot dual_cam.launch.py` **只发布 TF，不打开相机图像流**。
相机图像由 `dual_camera_face_pose.py` 读取，不依赖 ROS 图像话题。
因此，不需要再为这两台相机启动 `realsense2_camera`；同时打开同一设备可能导致占用冲突。

## 2. 每个新终端的环境准备

执行 Python 脚本或 ROS 检查命令之前，先加载相同环境：

```bash
source /opt/ros/humble/setup.bash
source ~/ros2_ws/install/setup.bash
source ~/ros_env/bin/activate
cd ~/isaaclab_ur_reach_sim2real
```

检查解释器和主要依赖：

```bash
command -v python3
python3 --version
python3 -c 'import rclpy, numpy, scipy, yaml, torch, cv2, matplotlib; print("task dependencies OK")'
python3 -c 'import mediapipe as mp, pyrealsense2; print("camera dependencies OK", hasattr(mp, "solutions"))'
ros2 pkg prefix ur_robot_driver
ros2 pkg prefix my_robot
```

当前 `ros_env` 使用 Python 3.10，第一条应指向 `/home/gxr/ros_env/bin/python3`。
ROS 2 Humble 的 Python 扩展需要匹配的解释器；不要误用 Conda 中其他版本的 Python。
第二个导入检查还应输出 `True`，因为识别脚本使用 `mp.solutions.face_mesh`。

如果有多个 ROS 工作区，只加载本次使用的工作区，避免同名包被其他安装覆盖。

## 3. 完整启动流程

下面按实际启动顺序操作。各终端均先完成第 2 节的环境准备。
除明确写出 `cd` 的示例外，命令均在项目根目录执行。

### 3.1 示教器与网络

1. 确认机器人型号为 UR5e，机器人上电、释放制动，停止状态已按现场流程解除。
2. 示教器中准备包含 **External Control** 节点的程序；URCap 中填写的是机器人能访问的**电脑 IP**。
3. 确认电脑能访问机器人。当前脚本使用 `192.168.56.101`，它也常用于 URSim；
   实机地址不同就修改 `ur_safe_launch.sh` 中的所有对应地址，或使用下文手动启动方式。

```bash
ping -c 3 192.168.56.101
nc -zv 192.168.56.101 29999
nc -zv 192.168.56.101 30004
```

`29999` 是 Dashboard 端口，`30004` 是 RTDE 端口。端口能连通仅代表网络服务可达，
还需要后续运行 External Control 并检查控制器。

### 3.2 终端 A：启动 UR driver 和相机 TF

在项目根目录执行：

```bash
bash ur_safe_launch.sh
```

该脚本加载 ROS 环境、等待机器人端口，然后启动：

```bash
ros2 launch ur_robot_driver ur_control.launch.py \
  ur_type:=ur5e robot_ip:=192.168.56.101 initialization_timeout:=15.0
```

以及外部工作区的：

```bash
ros2 launch my_robot dual_cam.launch.py
```

以上两条是脚本内部操作的说明，**已经运行脚本就不要再重复启动**。
脚本虽然打印 `Waiting UR driver stable...` / `SYSTEM STARTED`，但当前没有等待控制器就绪的检查；
不能据此直接开始任务。

也可以不用脚本，分别在两个终端手动启动。手动方式便于明确初始控制器：

```bash
# 终端 A1：机器人地址按实际修改
ros2 launch ur_robot_driver ur_control.launch.py \
  ur_type:=ur5e \
  robot_ip:=192.168.56.101 \
  initialization_timeout:=15.0 \
  initial_joint_controller:=scaled_joint_trajectory_controller \
  activate_joint_controller:=true
```

```bash
# 终端 A2：相机标定 TF
ros2 launch my_robot dual_cam.launch.py
```

驱动启动后，在示教器上运行 External Control 程序，并将速度滑条设为经过验证的非零值。
驱动重连或机器人停止后，可能需要重新按播放。

### 3.3 终端 B：确认控制器与机器人反馈

先看控制器状态：

```bash
ros2 control list_controllers -c /controller_manager
```

本任务依赖以下组件处于 `active`：

| 组件 | 用途 |
| --- | --- |
| `joint_state_broadcaster` | 发布关节状态，供机器人 TF 等使用 |
| `scaled_joint_trajectory_controller` | 发布任务使用的关节反馈，接收关节轨迹 |
| `speed_scaling_state_broadcaster` | 发布 UR 速度缩放 |
| `force_torque_sensor_broadcaster` | 发布六维力/力矩 |

若 `scaled_joint_trajectory_controller` 为 `inactive`，按第 5.1 节激活；
若其他运动控制器占用了相同关节，按第 5.2 节切换。**只有 `/joint_states` 并不足以让任务开始。**

检查消息确实到达，而不只是话题名存在：

```bash
ros2 topic echo /scaled_joint_trajectory_controller/controller_state --once
ros2 topic echo /speed_scaling_state_broadcaster/speed_scaling --once
ros2 topic echo /force_torque_sensor_broadcaster/wrench --once
ros2 run tf2_ros tf2_echo base_link wrist_3_link
```

`tf2_echo` 持续输出，用 `Ctrl+C` 结束检查。如果 `echo --once` 一直等待，按 `Ctrl+C` 后排查对应发布者。
不同 driver 版本可能发布 `/force_torque_sensor_broadcaster/ft_data`，见第 5.4 节的重映射方式。

### 3.4 终端 C：启动腕部相机识别和融合

```bash
bash camera_perception_launch.sh
```

默认打开腕部相机的 MediaPipe 窗口，并发布：

```text
/wrist_face_pose                    腕部相机坐标系下的嘴部位姿
/mouth_pose                         base_link 下的嘴部位姿
/wrist_head_pose                    base_link 下的上脸位姿，使用图像采集时刻的 TF
/wrist_face_pose_node/mouth_dist     嘴唇开合距离（辅助观察）
/wrist_face_pose_node/verified_mouth_opening  通过同帧上脸深度校验的唇间向量
```

其他需要双相机的流程可执行 `bash camera_perception_launch.sh --with-fixed-camera`。设备序列号在
`deploy/dual_camera_face_pose.py` 的 `main()` 中：

```python
wrist_serial = '335122270893'
fixed_serial = '043322071261'
```

更换相机后用 `rs-enumerate-devices` 查询序列号，再修改这两个值。
更换安装位置还需要更新手眼/固定相机标定，不能只改序列号。

在终端 B 检查视觉消息和 TF：

```bash
ros2 topic echo /wrist_face_pose --once
ros2 topic echo /fixed_face_pose --once
ros2 topic echo /mouth_pose --once
ros2 topic hz /mouth_pose
ros2 run tf2_ros tf2_echo base_link wrist_cam_optical_frame
ros2 run tf2_ros tf2_echo base_link fixed_cam_optical_frame
```

后面三条是持续检查，逐条执行，用 `Ctrl+C` 结束后执行下一条。
`/mouth_pose.header.frame_id` 应为 `base_link`，位置单位为米。

当前融合逻辑**优先使用固定相机**，固定相机无有效目标时使用腕部相机，并非两个位姿取平均。
两路目标超过 0.5 秒无更新时，融合节点会持续重发最后一个可信目标，日志中出现
`继续发布上一帧可信嘴巴`；没有保持时长上限。因此，`/mouth_pose` 仍有频率不能证明相机仍在识别，
还要检查两路原始位姿和识别窗口。输出保留原检测时间戳，保持旧目标时不刷新时间戳；
视觉跟随据此判断过期。`/mouth_opening` 只转发所选相机同帧的开口数据，保持旧目标时不再转发。

### 3.5 终端 D：归位到策略初始姿态

初次运行或需要恢复初始姿态时，先预览：

```bash
python3 deploy/reset_arm.py --dry-run
```

默认目标角度依次为：

```text
shoulder_pan_joint   -45°
shoulder_lift_joint  -80°
elbow_joint          110°
wrist_1_joint        -90°
wrist_2_joint          0°
wrist_3_joint         60°
```

确认当前位置到目标的关节运动路径畅通后，执行归位：

```bash
python3 deploy/reset_arm.py
```

该工具发送关节空间归位轨迹，不包含先退出嘴部的逻辑。
勺子仍在嘴部附近时应先撤离，再独立归位。等待归位完成后再启动任务，避免两个节点同时发布轨迹。

### 3.6 终端 D：先检查推理，再执行任务

当前默认开启纯视觉模式。在 `deploy/run_task.py` 中设置：

```python
VISUAL_ONLY_MODE = True
```

随后在项目根目录检查、执行：

```bash
python3 deploy/run_task.py --dry-run
# 检查完退出，再正式启动
python3 deploy/run_task.py
```

也可以在 `deploy/` 下执行 `python3 run_task.py`，无需 `--visual-follow-after-fixed` 或 `--vision-mouth`。
当前开关优先于这两个命令行选项。直接进入 `VISUAL_TRACK`，从当前位置跟随新鲜 `/mouth_pose`；
未收到有效目标时保持当前位置。持续张嘴并对准后，沿用第 3.8 节的锁定喂入、保持、撤回 10 cm 和归位流程。
运动由视觉 IK 控制。跟随时同一个 arm actor 使用实机观测做计时，输出只供计时推理的历史观测使用。
`gslow/glat/grec` 为零，仍计算并记录几何/力觉诊断。
关节限速、工作空间、机器人反馈、TF、超时和曲线记录保留；力/力矩保留诊断记录，视觉喂入和保持期间超限不触发提前撤回。
纯视觉目标移动范围默认以首次有效嘴位置为中心、半径 50 cm。
目标仍需在可达工作空间内；视觉 IK 跟随不包含避障路径规划。
当前喂入深度为嘴平面前 8 mm，勺心高度采用向下 20 mm 的视觉补偿。

快速版纯视觉模式默认以 0.10 m/s 的标称上限接近。距嘴前等待点 12 cm 时开始降速，
进入 6 cm 范围后以 0.06 m/s 的标称上限对齐，并锁定稳定的嘴部位置和方向。
重新撤回后，如果腕部相机的上脸位姿仍与锁定目标一致，且勺心在新等待点轴向外侧超过 6 cm，
可在回到近段前按距离恢复接近速度。
纯视觉锁定喂入的基础等待点位于嘴前 10 cm。进入锁定范围后，若腕部相机能稳定确认开口，
可以采用当时较远的轴向距离作为等待点，以当前深度完成侧向、高度和姿态对齐。
喂入起步时再用新鲜开口样本确认，然后沿锁定嘴轴一次下发到嘴平面前 8 mm 的直线轨迹。
任务日志的 `standoff` 显示本次采用的等待距离。
腕部相机以眼角和鼻尖的三维点追踪头部。若头部运动使目标移动至少 2 cm 或转向至少 10°，
在至少 0.20 s 的稳定观测确认后重新锁定，并重新验证开口和对齐。
前送前，在距等待点 6 cm 内，若上脸位姿已稳定并有同帧有效开口，也可提前更新阻碍对齐的小幅头动。
前送轨迹下发后，在勺心相对锁定嘴平面的轴向 `depth < -51 mm` 时，
仍根据腕部相机的稳定上脸观测确认头部移动。确认后用新的嘴前对齐指令替换前送轨迹，
从当前位姿对齐新等待点，并重新验证开口。若勺心已到达或越过新估计的嘴平面，则保持位置，
待重新具备嘴前对齐空间后再继续。
嘴部深度跳变或上脸观测不足以确认移动时，沿已下发轨迹继续前送。
当 `depth >= -51 mm` 时，锁定本次目标直到完成保持和撤回。机器人反馈与轨迹偏差检查持续生效。
喂入前使用同一帧的上脸位姿和有效开口。腕部相机从上下外唇的多个位置验证人脸表面，
再用共同深度换算内唇间距。唇部深度不足时，使用彩色图中至少两处可见、无前景遮挡的
开口断面和同帧上脸深度换算。两条消息按图像时间戳配对。近嘴时任务日志同时显示
`opening_raw`、实际参与判断的 `opening_used` 和等待原因。

当 `VISUAL_ONLY_MODE=True`、不带 `--visual-follow-after-fixed` 且
`VISUAL_ONLY_POSITION_PRIORITY=True` 时，第五关节 `wrist_2_joint` 可以在 ±2π 范围内调整，
不锁定在 0° 或 ±15°。跟随优先缩小勺心到嘴前等待位置的距离，姿态调整作为次级目标，
并用正运动学检查候选动作：距离误差大于 2 mm 时，预测会让勺心退远的动作不下发。
靠近过程中勺子可能暂时偏离水平，随后在保持位置的同时逐步恢复水平和朝向；
进入最终对齐时收紧位置微调死区，喂入必须通过下文的轴向、对中和持续稳定检查。
默认 2 mm 位置和 0.5° 姿态死区用于减少对微小视觉噪声的反复修正。
将 `VISUAL_ONLY_POSITION_PRIORITY=False` 可恢复原跟随控制器；
带 `--visual-follow-after-fixed` 的运行和策略模式沿用原跟随控制器；视觉喂入均使用最终对齐检查。

将 `VISUAL_ONLY_MODE=False` 保存并重新运行，可恢复下面两种策略流程：

- `python3 deploy/run_task.py`：强化学习策略到固定点。
- `python3 deploy/run_task.py --visual-follow-after-fixed`：策略到固定点后再视觉跟随。

以下说明适用于 `VISUAL_ONLY_MODE=False`：

本节的 `--vision-mouth` 是直接让策略使用视觉目标。
“策略先到固定点，再视觉跟随，张嘴后喂入”的新流程请使用第 3.8 节的 `--visual-follow-after-fixed`。

使用视觉目标进行不发布运动的检查：

```bash
python3 deploy/run_task.py --vision-mouth --dry-run --debug-obs --debug-wrench
```

检查模型已加载、关节/力数据和 TF 正常、嘴部坐标与嘴轴方向合理。
`--dry-run` 不发布策略、撤回或归位运动，但仍需要真实反馈才能推理；它会跳过运动发布前的
控制器订阅者/速度缩放就绪检查，所以正式执行前仍要完成第 3.3 节。
检查结束用 `Ctrl+C` 退出，再执行：

```bash
python3 deploy/run_task.py --vision-mouth
```

也可以进入 `deploy/` 后执行同样命令：

```bash
cd ~/isaaclab_ur_reach_sim2real/deploy
python3 run_task.py --vision-mouth
```

如果要复现固定目标实验，回到项目根目录，使用不带 `--vision-mouth` 的命令：

```bash
cd ~/isaaclab_ur_reach_sim2real
python3 deploy/run_task.py
```

固定目标由 `DEFAULT_FIXED_MOUTH_POS`、`DEFAULT_FIXED_MOUTH_AXIS` 等常量设置，
不随相机结果更新。当前目标位置约为 `[0.77805, 0.55456, 0.21979] m`。

视觉模式也有锁定行为：`LATCH_FIRST_VISION_MOUTH_POSE = True` 默认锁定首帧目标，
后续视觉消息只刷新时间戳，不改变本次 episode 的嘴位置/姿态。
需要持续跟随视觉时才将其改为 `False`，并先以 `--dry-run` 检查抖动和嘴轴方向。
锁定模式重新选目标需要退出并重新运行任务。

### 3.7 完成任务和退出

正常成功流程为：满足成功条件 → 保持 30 个控制步 → 沿进入嘴巴的反方向连续撤回 10 cm
→ 实际反馈确认到位、稳定 → 当前节点直接下发归位轨迹 → 归位完成后保存曲线。
默认 30 Hz 下保持阶段约为 1 秒。

`VISUAL_ONLY_MODE=False`、未启用 `--visual-follow-after-fixed` 且安全加强开启时，有效 `grec > 0` 会跳过成功保持，直接执行撤回 10 cm 再归位。
归位完成后不会自动开始下一次 episode；需要退出并重新运行任务。

通常先在任务终端按 `Ctrl+C` 保存并退出，再停止相机识别和底层启动终端。
完整轨迹已经下发后，退出 Python 不保证控制器立即停止；需要立即停止运动时使用示教器停止或急停。

### 3.8 策略到固定点后，视觉跟随并按张嘴喂入

`VISUAL_ONLY_MODE=False` 时，该模式通过命令行显式开启；`VISUAL_ONLY_MODE=True` 时直接从视觉阶段开始，跳过下述 `APPROACH`。
沿用前面的 UR driver、相机 TF 和相机识别启动顺序；更新代码后需要重新启动
`camera_perception_launch.sh`，使识别与融合节点发布新的带时间戳话题。
无需重新编译本仓库中的 Python 文件。

先在项目根目录检查新鲜数据：

```bash
ros2 topic echo /mouth_pose --once
ros2 topic echo /mouth_opening --once
```

正式执行命令：

```bash
python3 deploy/run_task.py --visual-follow-after-fixed
```

该模式从启动起（包括到固定点的 `APPROACH` 阶段）将有效及记录的 `grec` 固定为 `0`，
关闭原学习/规则安全层的撤回动作、撤回锁存及 `grec` 触发的安全加强撤回。
此行为优先于 `safety_strenthen` 和 `safety_grec_force_one` 配置，CSV、曲线和窗口的 `grec` 均为 `0`。
风险量仍正常计算和记录，`grec=0` 表示该通道已禁用；`gslow`、`glat` 的减速/居中作用保留。
成功喂入后的撤回 10 cm 再归位，以及机器人反馈、实际轨迹和超时保护保留；力/力矩超限仅记录，不触发视觉喂入和保持期间提前撤回。
默认 `VISUAL_FEED_LOCKED_MODE=True`：张嘴对准后锁定喂入目标，之后视觉遮挡、开口变化和视觉头部位移不打断喂入/保持。
仅当 `VISUAL_ONLY_MODE=False` 且不带该参数运行时，继续使用原安全撤回机制。

只检查、不发布运动的命令：

```bash
python3 deploy/run_task.py --visual-follow-after-fixed --dry-run --debug-obs --debug-wrench
```

`--dry-run` 不会让机械臂自行到固定点，因此它只能预览当前位置对应阶段的输出，
不会凭空模拟整段实机运动。离线完整流程由第 6 节测试覆盖。
该模式不能与 `--vision-mouth` 同时使用。

流程与默认值：

1. **APPROACH**：原 arm 策略先到用户设置的固定点。勺心距固定点不超过 15 mm，
   或满足原成功几何条件，连续 5 个控制步后交给视觉控制，不执行原成功保持/归位。
   这个固定点应是进入视觉跟随的过渡位置，需要位于真实嘴部之外。
2. **VISUAL_TRACK**：arm actor 停止推理；直接订阅融合节点的 `/mouth_pose`，
   使用当前 ROS 轨迹控制器跟随嘴部。保留当前腕部相机选择；
   `face_pose_fusion.py` 的 `CAMERA_MODE='wrist'`，可在代码中改为 `'fixed'` 或 `'auto'`（固定优先）。
   默认保持勺柄水平、勺面朝上：仅使用嘴轴在水平面的投影决定左右朝向，
   不跟随脸部俯仰。跟随时仍允许整体升降到嘴部高度。
   `补偿后嘴中心 = 视觉嘴中心 + 三维末端目标补偿`（前、本人左、上，见下方配置）；
   勺心等待目标为 `补偿后嘴中心 − 水平进入方向 × 0.06 m`。
   标称跟随速度 0.03 m/s，接收视觉数据后低通处理；运动指令至多约 10 Hz 更新，
   避免 30 Hz 连续重发导致控制器的轨迹时钟反复重启。仍保留关节限速和工作空间检查。
3. **最终对齐 → VISUAL_FEED**：最终对齐仍属于 `VISUAL_TRACK`，日志显示 `喂入前最终对齐`。
   同一台相机的位姿和开口数据匹配、新鲜，开口达到 8 mm 后开始确认。
   同时检查勺心距等待目标不超过 8 mm、高度误差不超过 3 mm、水平姿态误差不超过 1°、
   实际勺轴与平滑后的控制嘴轴以及最新 `/mouth_pose` 嘴轴均相差不超过 1°、
   横向对中偏差不超过 2 mm，且机器人稳定。水平模式的嘴轴指水平投影，高度另行检查。
   开口和对齐分别连续确认 0.20 秒，各至少有 3 帧不同时间戳的视觉数据后，
   才锁定嘴位置、水平进入方向、实际勺子姿态、此刻勺心高度和配置的喂入深度。
   下发前再次检查实际位姿和稳定性；若此时未对齐，返回跟随和最终对齐，不开始喂入。
   默认开启锁定模式。已下发的轨迹沿锁定目标执行，纯视觉模式会在冻结深度前用上脸观测判断是否需要切换到重新对齐，见第 3.6 节。
   从实际对齐位置沿锁定嘴轴一次下发完整连续直线轨迹，保持实际对齐姿态，
   不在前送时同时旋转手腕或横移追赶嘴中心。小于 2 mm 的剩余横向偏差保留在整条直线上。
   勺心目标深度为视觉嘴平面前 8 mm（当前 `VISUAL_INSERT_DEPTH_M=-0.008`），喂入全程保持向下补偿后的锁定高度；从嘴前 60 mm 出发时，
   总行程约 52 mm。标称平均速度默认 0.025 m/s，只有整段起点和终点速度为零，
   途中不重发短轨迹。近嘴减速预先写入轨迹时间：学习 safety 使用路径上几何风险对应的
   最大减速增益，规则 safety 使用近嘴减速上界；实际时长还受关节限速和 UR 速度缩放影响。
   执行中继续记录 safety 风险和增益，并监测喂入中止条件。
   不在喂入途中追赶移动的头部；实际勺心距目标不超过 1 mm 且稳定后才进入保持。
4. **SUCCESS_HOLD → SUCCESS_WITHDRAW → RESET**：达到喂入目标并稳定后，保持 30 个控制步，
   沿锁定水平进入方向的反方向一次下发连续撤回 10 cm 轨迹，保持高度和姿态，
   再按原逻辑归位、保存曲线。归位使用原关节目标，不受水平姿态约束。

闭嘴等待期间，实时位姿超过 0.4 秒无更新、单次跳变超过 5 cm/30°、目标越界，
或嘴位置超出视觉接管点附近 25 cm 时，保持当前位置，等待有效数据或超时退出。
喂入/保持期间，实际高度或路径/姿态偏离、喂入/episode 超时等仍会中止；
这些保护不依赖 `safety_strenthen` 开关。相机遮挡不会影响已经锁定的轨迹，包括锁定后、规划完成但尚未下发的阶段。
力、力矩及轴向力仍计算风险并记录；超过阈值不会单独中止视觉喂入或保持，也不会因此提前撤回。
设置 `VISUAL_FEED_LOCKED_MODE=False` 可恢复旧视觉中止条件：闭嘴至 8 mm 以下、视觉/开口失效、
嘴位置偏移超过 2 cm 或嘴轴变化超过 10° 时撤回。
锁定模式下，相机被遮挡后无法依靠视觉检测真实闭嘴或头部移动；力觉仅记录，机器人反馈和轨迹保护仍然生效。
如果机器人反馈或控制器失效，先停止继续喂入，不能在没有反馈时盲目撤回。
喂入超时按 `max(15 秒, 2 × 轨迹标称时长 / UR速度比例 + 保持时长 + 3 秒)` 计算，
UR 话题的 `54` 会按 `0.54` 计算；整个流程仍受 episode 超时/步数限制。
喂入时日志 `depth=实际值/目标值 mm` 以补偿后嘴平面为基准，负值表示仍在该平面外；
`target_offset` 为三维手动补偿（前、本人左、上，日志单位 mm），
`advance=实际值/计划值 mm` 为从本次开始喂入的实际勺心位置起算的前送量，
中止日志也记录 `实际前送=实际值/计划值`，用于区分提前中止与走完全程后终点仍偏浅。
`vision_depth` 为相对于喂入开始时未补偿视觉嘴平面的深度，
`height` 为实际勺心高度。水平模式中实际高度偏离锁定高度超过 3 mm 会中止。
`remaining` 为距最终目标的距离，`duration` 已包含近嘴减速，`expected` 为按当前 UR
速度缩放估计的实时时长。机器人反馈中断后不会自动续发原喂入轨迹。
标称速度仍受控制器响应、原 safety 调节和 UR 速度缩放影响。

原安全层仍计算风险和增益。学习 safety 的六点嘴部近似包含嘴中心点；
仅在 `VISUAL_FEED`、匹配的新鲜张嘴数据有效、径向误差不超过 8 mm、嘴平面前后 3 cm、
轴向对齐误差不超过 5°时，不将通过这个中心点视为“嘴部特征点接触”。
力觉、轴向顶碰、脸部和偏离中心通道的风险计算保留，但本模式下不再产生 `grec` 撤回动作。
喂入的机器人反馈、实际轨迹和超时等中止条件仍生效，力/力矩超限只用于诊断记录。完整正常流程已使用学习 safety 和模拟反馈验证。

视觉跟随直接使用原融合路径，不再另建腕部相机实时跟随流：

| 话题 | 内容 |
| --- | --- |
| `/<wrist或fixed>_face_pose_node/mouth_opening` | `Vector3Stamped`，同帧上下嘴唇的三维分离向量，单位米；向量模长 × 1000 为开口 mm |
| `/mouth_pose` | `PoseStamped`，按检测时刻 TF 转换到 `base_link` 并过滤，保留原检测时间戳；保持旧目标时也不刷新时间戳 |
| `/mouth_opening` | 所选相机的同帧开口向量，保留其相机 frame 和原检测时间戳；向量模长用于张嘴判断 |

融合节点仍会在两路目标都失效时发布最后一个位置，但跟随节点不会将重复发布当作新检测。
没有新检测超过 `--follow-timeout`（默认 0.4 秒）时，等待阶段保持当前位置，
已进入锁定喂入/保持阶段时继续使用锁定目标；关闭锁定模式时按旧逻辑撤回。
重复的开口数据也不会累计开始前的张嘴持续时间。
同帧开口暂未到达时可以跟随有效嘴位姿，暂不允许喂入。
相机切换后的跳变仍受任务节点限制。
腕部相机随机械臂移动，旧图像配上最新 TF 会引入虚假的嘴部运动，可能提前触发 20 mm
头动保护。融合节点现在按原检测时间查询 TF，非阻塞缓存最多 30 帧；新帧 TF 未就绪时，
仍可处理较早但新鲜且 TF 已就绪的帧，避免一直追赶最新帧却不发布。
超过 0.4 秒的检测丢弃，不用最新 TF 替代，也不刷新旧帧时间戳。
这能修正时间不同步导致的误差，不能消除外参误差、深度噪声或真实头动；20 mm/10°保护保留。

不再需要原 `/mouth_tracking_pose`、`/mouth_tracking_opening` 或 `tracking_camera` 参数。
任务日志会显示 `融合目标=/mouth_pose，开口=/mouth_opening` 和 `已接收融合嘴部目标`。
如果 `/mouth_pose` 有频率但任务仍提示过期，检查融合日志是否正在“保持上一帧可信嘴巴”，
以及原始相机位姿是否继续更新。不要同时运行两份融合节点。

常用调参示例（在项目根目录）：

```bash
python3 deploy/run_task.py --visual-follow-after-fixed \
  --follow-standoff 0.06 \
  --mouth-open-mm 8 --mouth-close-mm 6 --mouth-open-hold 0.3 \
  --follow-speed 0.03 --follow-feed-speed 0.025
```

喂入深度直接在 `deploy/run_task.py` 的 `ArmPolicyDeployNode` 配置区修改，
单位均为米，保存后重新运行即可：

```python
VISUAL_INSERT_DEPTH_M = -0.008  # 视觉嘴平面前 8 mm
VISUAL_INSERT_DEPTH_MIN_M = -0.020
VISUAL_INSERT_DEPTH_MAX_M = 0.080
VISUAL_FEED_LOCKED_MODE = True  # 张嘴对准后锁定目标，遮挡不打断喂入及保持
VISUAL_TARGET_OFFSET_M = (0.000, 0.000, -0.020)  # 向下补偿 20 mm
```

| 配置 | 含义 |
| --- | --- |
| `VISUAL_INSERT_DEPTH_M` | 相对视觉嘴平面的有符号终点，当前 -8 mm，范围 -20～80 mm；正值向嘴内、0 在平面上、负值在平面前。只改变喂入终点 |
| `VISUAL_INSERT_DEPTH_MIN_M` | 终点下限 -20 mm，允许缩短前送；默认等待点仍在视觉嘴平面前 60 mm |
| `VISUAL_INSERT_DEPTH_MAX_M` | 喂入深度配置上限 80 mm，配合至少 100 mm 撤回，归位前先退出嘴平面 |
| `VISUAL_FEED_LOCKED_MODE` | 默认 `True`；喂入与保持使用锁定目标，后续视觉遮挡/读数不触发中止。`False` 恢复原视觉中止逻辑 |
| `VISUAL_TARGET_OFFSET_M` | 三维目标补偿，按前向、本人左侧、向上排列，单位为米。当前沿竖直方向下调 20 mm |

只调整 `VISUAL_INSERT_DEPTH_M`：数值越小，喂入越浅；数值越大，喂入越深，不改变跟随等待位置、锁定高度或姿态。
例如 `+0.005` 到 `-0.005` 少前送 10 mm；`-0.005` 到 `-0.010` 再少前送 5 mm。
`0.0` 表示以视觉嘴平面为终点，允许停在平面前也能按实际到位反馈完成保持、撤回和归位。
这是相对于视觉平面的计划深度，不是已经测量确认的真实口内深度；负值也不代表已经确认停在真实嘴巴外，不准确的嘴位置、工具几何和外参仍需排查。
`0.10` 表示越过视觉嘴平面 10 cm，从前方 6 cm 等待位置起总行程约 16 cm，且撤回 10 cm 后仍可能未退出该平面，
因此仍拒绝这个深度配置。总前送约 10 cm 对应这里的 `0.040`。

以下仅说明保留的旧目标补偿功能，不用于当前深度调节：

每个补偿分量允许 `-0.20～0.20` m，仍受工作空间、接管点附近 25 cm 范围、IK、
关节限速和完整轨迹检查约束。允许范围不是建议补偿值；实际按测量误差设置，建议每次调 5 mm。
这是末端**目标位置**的平移补偿，同时作用于等待位置、喂入目标和安全几何；
不修改 `/mouth_pose` 或腕部至勺心的安装几何 `SPOON_OFFSET`，也不改变勺子的水平姿态。
补偿坐标会随水平喂入朝向旋转：进入方向为 `f`，本人左方向为 `f × 世界向上`。
因此它不是 `base_link` 固定 XYZ 或腕部局部 XYZ。

水平模式下，等待目标为 `补偿后嘴中心 − 进入方向 × 0.06`，
最终目标 XY 为 `补偿后嘴中心 + 进入方向 × VISUAL_INSERT_DEPTH_M` 的 XY，
Z 为开始喂入时锁定的勺心高度。当前补偿为零、深度配置 -5 mm，
从前方 60 mm 等待点起总行程约 55 mm。撤回仍为 100 mm，深度与退出判断以同一嘴部几何为准。
两个旧命令行选项 `--follow-mouth-offset`、`--follow-insert-depth` 已移除，不要继续传入。

`VISUAL_TRACK` 包含接近和嘴前对齐；日志出现 `已一次下发完整连续喂入轨迹` 表示开始喂入。
纯视觉模式在冻结深度前确认头动时会记录 `切换前送轨迹，重新对齐`。
到实际目标并稳定后进入保持，再沿锁定方向撤回归位。日志同时给出 `locked_feed=True` 和实际前送量。
关闭锁定模式时，`视觉喂入中止` 仍区分闭嘴、开口失效、头部位移/转角等原因。
如果中途被其他保护中止，应先根据日志原因排查，不能把未走完的距离直接当作标定误差。
若已到位仍与实物不符，应检查嘴部三维位置、外参和 `SPOON_OFFSET`。

默认 `--follow-horizontal` 已开启；需要恢复原先跟随三维嘴轴的姿态和路径时，使用
`--no-follow-horizontal`。此时仍可修改上述代码配置，但不再锁定喂入高度。

识别沿用旧代码的三维嘴唇距离算法，开口阈值需根据窗口显示和实际测量调整，
不能把 10 mm 阈值当成已经验证的勺子通行尺寸。

## 4. 常用参数与输出

### 4.1 命令行参数

| 参数 | 当前默认值/作用 |
| --- | --- |
| `--vision-mouth` | `VISUAL_ONLY_MODE=False` 时让策略使用视觉目标；纯视觉开关开启时无需传入 |
| `--visual-follow-after-fixed` | `VISUAL_ONLY_MODE=False` 时策略到固定点后切换嘴跟随；纯视觉开关开启时直接跟随，跳过固定点 |
| `--dry-run` | 只推理/预览，不发布运动 |
| `--debug-obs` | 打印低频观测、动作、安全状态诊断 |
| `--debug-wrench` | 打印力觉诊断，并额外保存 wrench CSV |
| `--model-path` | 默认 `sample/actor_agent_arm_torchscript.pt` |
| `--policy-backend` | 默认 `auto`，可选 `torchscript`、`numpy` |
| `--mouth-topic` | 默认 `/mouth_pose`，消息类型 `geometry_msgs/msg/PoseStamped` |
| `--follow-pose-topic` / `--follow-opening-topic` | 固定点后跟随使用的融合话题，默认 `/mouth_pose` / `/mouth_opening` |
| `--follow-horizontal` / `--no-follow-horizontal` | 默认开启水平姿态：勺柄水平、勺面朝上，跟随可升降，喂入和撤回锁定高度 |
| `--follow-standoff` | 基础对齐距离，纯视觉锁定喂入默认 `0.10` m 且可提前选取可见位置，其他模式默认 `0.06` m |
| `--follow-speed` / `--follow-align-speed` | 纯视觉远段和近段的勺心速度上限，默认分别为 `0.10` 和 `0.06` m/s |
| `--follow-angular-speed` | 视觉跟随时的勺子调姿速度上限，默认 `0.20` rad/s |
| `--follow-lock-distance` / `--follow-relock-distance` | 距等待点的提前锁定范围及重新锁定的目标移动阈值，默认分别为 `0.06` 和 `0.02` m |
| `--follow-feed-speed` | 连续喂入标称平均速度，默认 `0.025` m/s；近嘴减速、关节限速和 UR 速度缩放会延长时长 |
| `--mouth-open-mm` / `--mouth-close-mm` | 张口确认与清除阈值，默认分别为 `8` 和 `6` mm |
| `--mouth-open-hold` | 张口确认时间，默认 `0.20` 秒，可与最终对齐确认并行 |
| `--control-hz` | 默认 `30` Hz |
| `--max-joint-step` | 单次 IK 解算的关节角增量上限，默认 `4°`，命令行单位为 rad |
| `--withdraw-distance` | 成功撤回距离，默认 `0.10` m，不能小于 `0.08` m；不改变安全加强的固定 10 cm |
| `--wrench-bias-samples` | 默认静态采集 `30` 个样本做 tare；`0` 表示关闭 tare |
| `--wrench-sign` | 默认 `-1`，统一实机与仿真力方向 |
| `--target-timeout` / `--joint-state-timeout` / `--wrench-timeout` / `--speed-scaling-timeout` | 默认均为 `0.5` 秒 |
| `--episode-length-s` | 默认 `240` 秒 |

更多选项见 `python3 deploy/run_task.py --help`。
应用参数要写在 `--ros-args` **之前**；话题重映射等 ROS 参数写在它之后。

### 4.2 `ArmPolicyDeployNode` 配置区

以下是 `deploy/run_task.py` 中的类属性，修改保存后重新运行生效，不是命令行参数：

```python
VISUAL_ONLY_MODE = True          # True 全程纯视觉；False 恢复原策略/策略后视觉流程
VISUAL_ONLY_POSITION_PRIORITY = True  # 仅纯视觉且不带 --visual-follow-after-fixed：位置优先，腕部自由调整
VISUAL_ONLY_POSITION_DEADBAND_M = 0.002  # 位置死区，必须在 (0, 0.003] m 内
VISUAL_ONLY_ANGLE_DEADBAND_DEG = 0.5    # 姿态死区，必须在 (0, 1] 度内
VISUAL_FEED_AXIS_TOL_DEG = 1.0        # 实际勺轴对控制嘴轴、最新视觉嘴轴的最大误差
VISUAL_FEED_LATERAL_TOL_M = 0.002     # 喂入前横向对中容差；水平模式高度单独检查
VISUAL_FEED_ALIGN_HOLD_S = 0.20       # 最终对齐保持时间，还须至少3帧新视觉数据
VISUAL_INSERT_DEPTH_M = -0.008
VISUAL_INSERT_DEPTH_MIN_M = -0.020
VISUAL_INSERT_DEPTH_MAX_M = 0.080
VISUAL_FEED_LOCKED_MODE = True
VISUAL_TARGET_OFFSET_M = (0.000, 0.000, -0.020)  # 向下补偿 20 mm
safety_strenthen = True       # 安全加强：有效 grec 触发后，撤回 10 cm 再归位
safety_grec_force_one = False # False：记录原有效安全增益；True：接管期间记录 grec=1
SUCCESS_WITHDRAW_SPEED_M_S = 0.05  # 标称平均撤回速度，0.10/0.05 = 2 秒
RESET_AFTER_SUCCESS = True
LATCH_FIRST_VISION_MOUTH_POSE = True
SAFETY_GAIN_VISUALIZATION = True
SAVE_SAFETY_GAIN_IMAGES = True
SAVE_FULL_SAFETY_GAIN_CURVE = True
```

开关拼写保留为 `safety_strenthen`，布尔值使用 Python 的 `True` / `False`。
纯视觉开关或 `--visual-follow-after-fixed` 开启时强制 `grec=0`，以下安全加强配置行为只适用于这两者均未开启的运行。
关闭安全加强会恢复原安全策略的逐步干预，不会关闭原安全策略。
`safety_grec_force_one=False` 保留危险门控、撤回锁存和最小增益逻辑，记录的是原有效增益，
不是未经处理的 actor 原始动作；撤回/归位期间仍可更新诊断增益，但不会让 arm actor 重新接管。
安全加强自己的归位不受 `RESET_AFTER_SUCCESS=False` 影响。

### 4.3 自动记录

路径均相对于项目根目录，与从哪个目录启动脚本无关：

| 输出位置 | 保存内容与时机 |
| --- | --- |
| `logs/joint_angle_records/joint_angles_<时间>_<模式>.csv` | 默认自动记录六关节实际反馈，包括撤回和归位；运行中定期刷新到磁盘 |
| 同名 `.png` | 六条曲线画在同一张图中，纵轴为 `-2π` 到 `2π` rad；任务结束、归位完成或 `Ctrl+C` 时生成 |
| `logs/control_timing/control_timing_<时间>.csv` / `.png` | 保存 arm 和已启用的学习 safety 策略的单次推理耗时图，CSV 也保留相邻推理的启动间隔。任务结束、自动归位完成或超时及 `Ctrl+C` 时保存 |
| `logs/mouth_spoon_pose/mouth_spoon_pose_<时间>.csv` / `.png` | 与仿真 `pose_curve.py` 同样的 Y–X、Y–Z 轨迹、勺口中心距离和水平朝向图。CSV 沿用仿真字段 |
| `logs/safety_gain_visualization/safety_gain_curve_<时间>_<原因>.csv` / `.png` | 默认自动保存完整 `gslow`、`glat`、`grec` 和风险数据；episode 停止、自动归位结束/超时或 `Ctrl+C` 时导出 |
| `logs/safety_gain_visualization/latest_safety_gains.png` | 定期覆盖的实时面板截图，不是完整运行曲线 |
| `logs/wrench_records/real_wrench_<时间>_<模式>.csv` | 需要 `--debug-wrench` 才生成的额外诊断记录 |

以上推理耗时和位姿文件名为纯视觉实机运行时的格式。策略控制和 dry-run 输出另带模式后缀。
关节 CSV 保留原始实测角度，不做 `±2π` 裁剪或取模。位姿、关节角和推理时间记录共用时间起点，
覆盖到任务结束或自动归位结束。位姿图统一使用 UR5 的 `base_link`。嘴部位姿来自新鲜的视觉观测，
勺心由实测末端 TF 及实机勺心偏移计算。视觉嘴部姿态先转换成与仿真一致的局部 +Z 朝内约定。
水平朝向以基座 +X 为零，取勺子局部 +Z 和嘴部局部 −Z 的 XY 投影。
视觉或 TF 超时处保留空缺。位姿 CSV 的 `time_s` 为实机实际采样时间，`env_id` 在实机留空。
曲线按时间连接每次 `act()` 调用从开始到返回的实测耗时，单位为毫秒。横轴用秒表示该次推理的开始时刻。
纯视觉运行也会测量 arm 策略，使用相同的 `--model-path`、`--policy-backend` 和 `--device`。
在前送、保持、撤回和归位期间，继续用机器人反馈和已保存的嘴部目标运行 arm 策略计时，
推理结果只用于统计。CSV 的 `state` 字段记录采样所属阶段。
两种模式均可使用 `--dry-run` 测量。
完整 safety 曲线先保存在内存中；一直未进入推理、没有 safety 样本时不会导出。
强制杀进程可能来不及绘图或导出，因此日常用 `Ctrl+C` 正常退出。

## 5. 常见问题与解决方法

### 5.1 一直提示“等待关节状态”，如何激活控制器？

典型日志：

```text
等待关节状态 /scaled_joint_trajectory_controller/controller_state，尚未开始策略推理。
```

这是关节反馈未到达，不是模型没有加载。能收到 wrench 也不代表轨迹控制器已就绪。
先退出正在等待的任务，再检查控制器，避免激活后任务突然开始发布运动：

```bash
ros2 control list_controllers -c /controller_manager
```

根据实际状态选择操作，以下命令不是要求全部依次执行：

**已加载、状态为 `inactive`：**

```bash
ros2 control set_controller_state scaled_joint_trajectory_controller active -c /controller_manager
```

**状态为 `unconfigured`：先配置，再激活。**

```bash
ros2 control set_controller_state scaled_joint_trajectory_controller inactive -c /controller_manager
ros2 control set_controller_state scaled_joint_trajectory_controller active -c /controller_manager
```

**列表中根本没有这个控制器：**

```bash
ros2 run controller_manager spawner scaled_joint_trajectory_controller -c /controller_manager
```

这要求 UR driver 已经为该控制器加载类型、关节等参数；若 spawner 报参数缺失，
检查 UR driver 的控制器 YAML 和启动参数。若发生资源冲突，按下一节切换占用者。

完成后确认 `active`，并再次执行：

```bash
ros2 topic echo /scaled_joint_trajectory_controller/controller_state --once
```

若已 `active` 仍无反馈，检查 External Control 是否播放、driver 终端有无断连，
以及实际话题名称是否带命名空间或属于另一控制器：

```bash
ros2 topic list -t
ros2 topic info /scaled_joint_trajectory_controller/controller_state -v
ros2 topic echo /joint_states --once
```

当前代码固定使用六个无前缀的 UR 关节名。出现 `controller_state 缺少关节` 时检查消息里的
`joint_names` 和 driver 的 `tf_prefix`/关节前缀配置。
若消息字段报 `feedback`/`actual` 的 `AttributeError`，用
`ros2 interface show control_msgs/msg/JointTrajectoryControllerState` 核对接口版本；
当前代码读取 `feedback.positions` 和 `feedback.velocities`，需要匹配的控制器消息实现。

### 5.2 激活失败：其他控制器占用了关节

常见提示包括 `Error activating controller`、`Error switching controllers`、
`resource ... already claimed`。先用 `list_controllers` 确认哪个运动控制器为 `active`。
例如实际占用者是 `joint_trajectory_controller`，可在同一次切换中停用它并激活本任务控制器：

```bash
ros2 control switch_controllers -c /controller_manager \
  --deactivate joint_trajectory_controller \
  --activate scaled_joint_trajectory_controller \
  --strict
```

如果占用者是 `forward_position_controller`、`forward_velocity_controller` 等，
把 `--deactivate` 后的名称替换为实际占用者。切换前停止任务及其他发送运动的程序。
不要停用 `joint_state_broadcaster`、速度缩放或力传感器 broadcaster 来解决运动接口冲突。

### 5.3 没有订阅者、速度缩放过低，或者机器人不动

| 日志/现象 | 检查和处理 |
| --- | --- |
| `等待 .../joint_trajectory 出现订阅者` | 用 `ros2 topic info /scaled_joint_trajectory_controller/joint_trajectory -v` 检查订阅者，再检查控制器状态和命名空间 |
| `等待 .../speed_scaling` | 检查 `speed_scaling_state_broadcaster` 是否 `active`，并检查实际话题 |
| `speed_scaling=0.000 过低` | 确认示教器 External Control 正在播放、速度滑条非零，机器人没有停止/保护停止 |
| `speed_scaling 超时` | 检查 driver 是否仍连通、RTDE 是否稳定及 ROS 环境是否一致 |
| 发出了命令但一直不动 | 依次确认控制器 `active`、External Control 播放、速度缩放非零、没有其他发布者覆盖命令 |

```bash
ros2 topic echo /speed_scaling_state_broadcaster/speed_scaling --once
ros2 topic info /scaled_joint_trajectory_controller/joint_trajectory -v
```

标准速度缩放通常为 `0～1`，`0.55` 约代表 55%；日志有时会显示原始百分数形式。
不要通过降低 `--min-speed-scaling` 绕过机器人停止状态。

### 5.4 一直等待 wrench，或 `wrench超时`

58 维 arm 观测始终包含六维力/力矩，`--debug-wrench` 不是启用力传感器的开关。
先检查 `force_torque_sensor_broadcaster` 状态及实际话题：

```bash
ros2 topic list -t
ros2 topic echo /force_torque_sensor_broadcaster/wrench --once
```

若该 broadcaster 已配置但为 `inactive`，激活它：

```bash
ros2 control set_controller_state force_torque_sensor_broadcaster active -c /controller_manager
```

部分 UR driver 配置使用 `topic_name: ft_data`。如果实际有数据的是
`/force_torque_sensor_broadcaster/ft_data`，启动任务时重映射：

```bash
python3 deploy/run_task.py --vision-mouth --ros-args \
  -r /force_torque_sensor_broadcaster/wrench:=/force_torque_sensor_broadcaster/ft_data
```

固定目标实验去掉 `--vision-mouth` 即可；干运行把 `--dry-run` 加在 `--ros-args` 前面。
当前 `run_task.py` 没有 `--wrench-topic` 参数，不能套用标定工具的同名选项。

`wrench静态tare采集中 .../30` 在启动时短暂出现是正常的。
启动期间保持机械臂静止、工具无外部接触，等待 `wrench静态tare完成`。
若持续不完成，先解决消息中断；不要用关闭 tare 代替排查传感器。
更换载荷或姿态变化后存在明显静态残差时，检查示教器 payload/TCP 设置，必要时参考
[`TOOL_COM_CALIBRATION.md`](../TOOL_COM_CALIBRATION.md)。

当前任务的力对齐按 `tool0_controller` 与 `wrist_3_link` 同向的部署假设处理，
`--wrench-source-frame` 只提供空消息头的回退名称，不会自动转换外置传感器的坐标系或力矩原点。

### 5.5 `controller_manager` 不可达、找不到 ROS 包、一直等待端口

| 现象 | 处理 |
| --- | --- |
| `waiting dashboard...` / `waiting rtde...` | 核对脚本中的机器人 IP、网卡/路由、机器人是否开机；用第 3.1 节的端口命令检查 |
| `Could not contact service .../list_controllers` | 先看 driver 是否启动成功，再检查 ROS 环境及 controller manager 名称 |
| `Package 'my_robot' not found` | `my_robot` 来自外部 `~/ros2_ws`，确认已经构建并加载对应 `install/setup.bash` |
| `Package 'ur_robot_driver' not found` | 确认已加载 `/opt/ros/humble/setup.bash`；未安装时安装 `ros-humble-ur-robot-driver` |
| 不同终端看见的话题不同 | 核对 `ROS_DOMAIN_ID`、`RMW_IMPLEMENTATION`、`ROS_LOCALHOST_ONLY` 和所加载的工作区 |

只检查服务和环境的命令：

```bash
ros2 node list
ros2 service list
printenv ROS_DOMAIN_ID RMW_IMPLEMENTATION ROS_LOCALHOST_ONLY
ros2 pkg prefix ur_robot_driver
ros2 pkg prefix my_robot
```

如果 controller manager 使用其他命名空间，将命令中的 `-c /controller_manager`
改为实际名称，同时调整任务话题重映射。
网络连通但 External Control 无法连接时，检查 URCap 中的电脑 IP、双向路由和端口访问；
多网卡电脑还需确认 driver 选取的回连地址，可查看该版本启动参数中的 `reverse_ip`。

若只修改了外部 `my_robot` 源码而启动行为没变，重新构建并加载安装空间，然后重启对应 launch：

```bash
cd ~/ros2_ws
colcon build --packages-select my_robot --symlink-install
source install/setup.bash
cd ~/isaaclab_ur_reach_sim2real
```

### 5.6 相机无法启动、没有图像或没有嘴部消息

| 日志/现象 | 可能原因与处理 |
| --- | --- |
| `No device connected` / 找不到指定设备 | 检查 USB 连接、供电和设备序列号；用 `rs-enumerate-devices` 核对两台设备 |
| `Device or resource busy` / pipeline 启动失败 | 关闭占用相机的 RealSense Viewer、其他识别脚本或相机 ROS 节点，只保留一套采集程序 |
| `Couldn't resolve requests` | 检查该设备是否支持脚本请求的深度和彩色 `640×480@30` 组合，以及 USB 带宽 |
| `Frame didn't arrive` / `等待帧时出错` | 检查 USB 线、端口和设备连接稳定性；识别脚本帧等待超时为 1 秒 |
| 有画面但无 `/wrist_face_pose` 或 `/fixed_face_pose` 数据 | 检查人脸是否可见、嘴部关键点/深度是否有效；脚本需要检测成功且嘴中心深度大于 0 才发布 |
| `module 'mediapipe' has no attribute 'solutions'` | 当前代码依赖旧式 FaceMesh API，使用提供 `mp.solutions.face_mesh` 的兼容环境；不要只升级包而不核对接口 |
| `qt.qpa.xcb` / `could not connect to display` | 相机脚本会创建 OpenCV 窗口，需要可用桌面会话；当前没有相机无窗口命令行开关 |

查询设备不需要再启动一份采集程序：

```bash
rs-enumerate-devices
```

当前识别启动脚本会创建两台相机；只插一台可能在另一台初始化时失败。
不应把同一序列号同时填给两个节点。

### 5.7 原始相机位姿有数据，`/mouth_pose` 没有数据或坐标不对

典型日志为 `等待从 ... 到 base_link 的变换` 或 `TF 变换失败`。
检查相机标定 TF 和机器人链路：

```bash
ros2 run tf2_ros tf2_echo base_link fixed_cam_optical_frame
ros2 run tf2_ros tf2_echo base_link wrist_cam_optical_frame
ros2 run tf2_ros tf2_echo base_link wrist_3_link
```

逐条执行并用 `Ctrl+C` 结束。腕部相机通过 `tool0` 连接机器人 TF，
机器人 TF 未就绪时也会影响腕部目标转换。
当前标定来自外部 `~/ros2_ws/src/my_robot/launch/dual_cam.launch.py`，不要用任意单位变换补齐链路。
相机移动、安装改变或标定 frame 写错时，应重新校准，再检查 `/mouth_pose` 的米制坐标是否符合实物位置。

若 `/mouth_pose` 持续有数据但已经看不到人脸，检查融合日志是否在保持历史目标；
当前保持逻辑会刷新消息时间戳，所以任务的目标超时检查无法识别这种历史目标。

### 5.8 已经启动识别，任务仍然使用旧嘴部位置

先看任务启动日志：

- `使用固定嘴巴目标`：没有传 `--vision-mouth`，重新按视觉模式启动。
- `已锁定第一帧视觉嘴巴目标`：本次目标已经锁定，移动人脸不会更新目标；重新运行选取首帧，
  或按第 3.6 节修改 `LATCH_FIRST_VISION_MOUTH_POSE`。
- `等待视觉嘴部目标`：检查 `/mouth_pose` 是否有消息、frame 是否能转换到 `base_link`。
- `视觉目标超时`：检查融合节点是否还在发布、ROS 环境和通信是否一致。

识别窗口显示嘴部开合距离，不表示当前任务直接使用这个话题判断张嘴；
当前 `run_task.py` 订阅的是嘴部 `PoseStamped`，嘴部几何特征由部署代码构造。

### 5.9 Python 依赖错误、模型无法加载

| 错误 | 处理 |
| --- | --- |
| `No module named rclpy` / `_rclpy_pybind11` 无法导入 | 确认已加载 ROS 环境，且使用 `~/ros_env/bin/python3` 的 Python 3.10，而非其他版本的 Conda Python |
| `No module named torch/cv2/mediapipe/pyrealsense2/matplotlib` | 在实际运行脚本的 Python 环境中补齐对应依赖；用 `python3 -m pip` 核对安装目标 |
| `无法加载 arm policy` / `TorchScript policy 不存在` | 检查模型文件路径和 `policy request` / `policy loaded` 日志；相对路径以当前工作目录解析 |
| 报 HARL 导入失败，但本来想用 TorchScript | 检查 TorchScript 文件是否缺失或先加载失败；`auto` 会尝试回退，查看 traceback 中最早的原因 |
| 输入维度/矩阵尺寸不匹配 | arm 模型需要 `58` 维观测、`6` 维动作；safety 模型需要 `27` 维观测、`3` 维动作，使用匹配训练版本的导出模型 |

默认模型应位于：

```text
sample/actor_agent_arm_torchscript.pt
sample/actor_agent_safety_torchscript.pt
```

arm 模型可通过 `--model-path` 指定；safety 模型路径由 `SAFETY_POLICY_MODEL_PATH` 配置。
例如在项目根目录指定 arm TorchScript 文件进行干运行：

```bash
python3 deploy/run_task.py --vision-mouth --dry-run \
  --model-path sample/actor_agent_arm_torchscript.pt --policy-backend torchscript
```

### 5.10 为什么触发安全撤回，如何定位？

启用 `--visual-follow-after-fixed` 后，原安全层 `grec` 恒为 `0`，不会触发下述撤回机制。
该模式若出现提前撤回，请查看日志中的喂入中止原因，例如实际轨迹偏离或超时；力/力矩超限不再触发视觉喂入和保持期间提前撤回。
默认锁定喂入不受后续视觉信号中断影响；`VISUAL_FEED_LOCKED_MODE=False` 时仍会因闭嘴、视觉失效或头部移动中止。

当前学习 safety 的撤回危险来源包括：脸部近似区域侵入、入嘴前勺心过近嘴部特征点、
力/力矩风险和沿勺方向的异常轴向力。`lip_risk` 单独出现主要触发减速/居中，
不会单独把学习安全层切入撤回。actor 原始撤回通道为正也不代表必然触发，仍有危险门控。

使用 `--debug-obs --debug-wrench` 复查触发前的几何/力觉数据，以及 safety CSV 中的
`danger_score`、`lip_risk`、`link_risk`、`force_risk`、`poke_risk`、`grec` 等字段。
先确认嘴目标、相机标定、嘴轴方向和 `SPOON_OFFSET` 符合当前安装；再检查启动时是否静止 tare、
工具是否真的接触、payload/力方向是否匹配。脸部风险目前由嘴部特征点近似，并非完整脸部点云碰撞检测。

`safety_strenthen=True` 时，一旦有效 `grec > 0`，就锁定撤回 10 cm 再归位，风险减小也不会恢复接近。
因此 `grec` 在撤回过程中降低，但机器人继续撤回，是当前预期行为。
需要恢复原逐步干预方式时设置 `safety_strenthen=False`；
修改 `safety_grec_force_one` 只改变加强接管期间的增益显示/记录方式，不改变撤回路径。

### 5.11 撤回太慢、分段，或撤回后归位有等待

当前实现一次发布完整撤回轨迹，内部采样点不是逐段等待执行。
检查是否出现 `已一次下发完整撤回轨迹`，以及其中的 `duration`：

```text
标称平均时间 = 撤回距离 / SUCCESS_WITHDRAW_SPEED_M_S
当前 0.10 m / 0.05 m/s = 2 s
实际时间约为 轨迹 duration / UR 速度缩放 + 到位稳定确认
```

轨迹 `duration` 还会根据整条路径的关节限速增加，并非强制 2 秒完成。
例如规划时长为 2 秒、速度缩放为 55%，实际约为 3.64 秒，再加到位确认。
先检查速度缩放、日志里的轨迹时长，以及是否有另一个任务节点反复覆盖轨迹。
`--min-trajectory-duration` 不是设置完整撤回总时长的参数。

撤回末尾需要实际位置误差不超过 2 mm、姿态误差不超过 2°、勺心退出嘴平面、关节速度稳定，
连续满足 5 个控制步后才开始归位，30 Hz 下约 0.17 秒。
归位完成另有 0.5 秒稳定确认；成功后撤回前还有 30 步保持。
当前已将绘图放到归位结束后，不会在撤回与归位之间先绘图或启动新的 Python 进程。

### 5.12 撤回失败、超时，或任务停止后没有自动归位

| 日志/现象 | 含义与处理 |
| --- | --- |
| `撤回轨迹规划失败` / `直线路径 IK 未收敛` | 检查当前姿态、方向、可达性和机器人/工具标定；撤回规划失败时取消自动归位 |
| `撤回偏离直线路径或姿态` | 实测侧向误差超过 1 cm 或姿态偏差超过 5°；检查 TF、安装与反馈，不要直接扩大阈值掩盖偏差 |
| `撤回超时，取消自动归位` | 默认撤回超时 30 秒，检查实际运动、速度缩放、轨迹订阅者和反馈新鲜度 |
| `策略目标越界` / `勺子中心过低` / `嘴和勺距离过大` | 当前目标或动作触发工作空间/episode 保护，核对目标坐标、工具偏移和当前位置 |
| `自动归位超时` | 查看最终关节误差、速度缩放、是否失去反馈或被停止；曲线仍会尝试保存 |
| `[episode FAILURE]` / `[episode TIMEOUT]` 后不继续 | 当前 episode 已停止，需要处理原因、退出并重新启动；失败不会自动执行成功归位流程 |

撤回中反馈超时会阻止继续确认到位或启动归位，已发送的完整轨迹仍可能由控制器执行。
异常后先确认机械臂的实际位置，不能用独立 `reset_arm.py` 跳过嘴部撤离。

### 5.13 没有生成 CSV/曲线图，或窗口无法显示

- 关节 CSV 只有表头：尚未收到完整、有效的六关节反馈，先按第 5.1 节检查。
- 没有完整 safety 曲线：检查 `SAVE_FULL_SAFETY_GAIN_CURVE=True`，是否已经有推理样本，
  是否已到归位结束、episode 停止或正常退出的保存时机。
- 只有 `latest_safety_gains.png`：这是实时截图，完整记录需等上述导出时机。
- CSV 有数据但 PNG 失败：检查日志中的 matplotlib/OpenCV 错误、目录权限和磁盘空间。
- 没有图形桌面：可设置 `SAFETY_GAIN_VISUALIZATION=False` 关闭任务的实时窗口，
  保留两个保存开关，完整 CSV/离线绘图不要求开启窗口。相机识别窗口仍需单独处理。
- 没有 wrench CSV：需要启动参数 `--debug-wrench`。

## 6. 离线回归检查

需要修改撤回/安全加强代码时，可在项目根目录运行：

```bash
python3 -m unittest discover -s deploy/tests -t . -v
```

这些测试使用本地模拟反馈和发布器，不创建 ROS 节点或连接机器人；
仍需可导入 ROS 消息和部署代码的 Python 环境。正常执行任务无需运行这些测试。

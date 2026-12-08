# ABB IRB120 与三指手的控制链

本页对应 2026-09-21 固定版。手腕的位置和朝向控制六轴机械臂的掌面中心，操作者张手或握拳控制三个机械手指共同释放或抓紧。倒水、堆叠、三物体抓取、空场景共用这一套控制参数。[操作入口及四场景](../abb/README.md) · [完整配置](../abb/src/handarm_moveit_demo/config/shared_teleop.yaml)

```mermaid
flowchart LR
    A["RealSense 彩色、深度"] --> B["左手检测框 → HaMeR 三维手形"]
    A --> P["掌皮深度 + 相机内参 → 位置"]
    B --> R["16 点腕口配准 → 朝向"]
    B --> F["21 点指链 → 五指弯曲度"]
    P --> C["C 零位与操作者身份"]
    R --> C
    C --> W["相对目标 → 受约束的六轴速度 → 250 Hz 位置参考"]
    C --> H["张手基准"]
    F --> H
    H --> K["四长指平均弯曲 → 三电机共抓或共放"]
    W --> G["Gazebo 机械臂和三指手"]
    K --> G
    G -->|实测关节与机械臂姿态| W
    G -->|实测手指角度| K
```

## 相机与 C 标定

1. RealSense 采集对齐的彩色和深度图。MediaPipe 选取左手并提供手部框，HaMeR 对裁剪区推理，得到 MANO 手模型及 OpenPose 顺序的 21 个三维关节点。腕部平移来自掌皮区域的实测深度，结合内参还原成米。手指弯曲直接取模型骨段的相对夹角。[相机入口](../abb/perception_hamer/scripts/run_d455_hamer_crop.py) · [弯曲特征](../abb/perception_hamer/src/finger_observation.py)
2. 朝向来自腕口的 16 个模型顶点。把中性腕环与当前腕环作带权配准，重复调整偏离顶点的权重，再以观测质量和角度变化调整旋转更新幅度。这样可以减小局部形变对腕姿的干扰。位置与角度在后续映射中分别处理。[腕口配准](../abb/perception_hamer/src/mano_wrist_reference.py) · [旋转更新](../abb/perception_hamer/src/causal_wrist_so3_filter.py)
3. 在相机窗口按 C，经过 2 秒倒计时后，系统用连续 4 个符合要求的样本建立控制参考，并绑定手部身份。机械臂保存零位，三指手另取自然张手时的弯曲基准。输入过期、换手或参考失效会进入对应保持或重标定路径。相机检测率、手指更新率和机械臂参考发布率分别由各段决定。[C 标定](../abb/perception_hamer/src/teleop_control_gate.py) · [完整启动链](../abb/src/handarm_moveit_demo/launch/live_human_ground_gazebo_egm_teleop.launch)

## 腕部怎样驱动六个关节

相机光学系的 +x 向画面右、+y 向下、+z 远离相机。对当前掌皮观测减去 C 零位，在基座系叠加下面的平移。单位为米。

```text
基座位移 = [−1.6 × 相机 Δy, −2.0 × 相机 Δx, +1.2 × 相机 Δz]
```

例如手在画面内上移 10 mm，未限幅的目标在基座 +X 前进 16 mm。控制点在法兰前方 0.1658 m 的三指掌面中心。腕旋转先取相对 C 的旋转，在固定腕环到控制轴的基变换下，将整个轴角的幅值乘 1.3。偏航目标限 ±88°，实际保护边界 ±90°。小拇指侧靠近镜头对应右偏，大拇指侧靠近对应左偏。[整体腕姿与工具偏移](../abb/src/handarm_moveit_demo/config/shared_teleop.yaml) · [位姿映射实现](../abb/src/handarm_moveit_demo/src/handarm_moveit_demo/shared_teleop_core.py)

机械臂以目标掌姿与反馈掌姿的误差求关节速度。实际入口启用 `whole_wrist_pose` 与受约束的二次规划（QP，即在当前关节位置、速度和防碰约束内选尽量接近期望运动的解）。经整机碰撞检查的速度进入位置参考适配器，后者以 **250 Hz** 向 Gazebo 机械臂控制器输出关节位置参考。若请求的位置或姿态触及约束，实际末端可以落后于手部目标。目标位姿、获准的关节运动和最后测得的姿态应分开查看。[约束开关与服务](../abb/src/handarm_moveit_demo/launch/live_human_ground_gazebo_egm_teleop.launch) · [位置参考适配器](../abb/src/handarm_moveit_demo/scripts/egm_position_reference_adapter.py) · [整机防自碰](../abb/src/handarm_moveit_demo/src/full_robot_self_collision_guard.cpp)

## 人手握拳怎样变为三指力矩

| 步骤 | 固定版所做的计算与判定 |
|---|---|
| 五指观测 | 每根人指从腕到指尖有四段。把三个关节的 `π − 两相邻骨段内角` 相加，除以 π 并限在 [0,1]，得到张开到弯曲的标量。观测置信度为检测框置信度、可见比例和裁剪质量之积。 |
| 张手基准 | 五指按拇、食、中、无名、小指排列，控制实际只使用后四指。要求置信度 ≥ 0.55，连续 4 帧长指弯曲均 ≤ 0.40，窗口内每根使用指的极差 ≤ 0.08。各指取中位数作零位。 |
| 剔除单帧跳变 | 与上次接受值的最大差超过 `min(6Δt+0.05, 0.25)` 时暂缓更新。新值在 0.08 内持续一致，累计 3 个候选后才接受；中途偏离便重新计数。Δt 的单位是秒。 |
| 自适应低通 | 对五维弯曲量先用 1 Hz 低通估计变化率，每维再用 `2.0 + 0.15 × 绝对变化率` Hz 的截止频率过滤弯曲量。每次增益为 `Δt / (Δt + 1/(2πf))`。 |
| 映射到三指 | 对后四根人指取 `滤波值 − 张手基准` 的平均数 m。三个机械指使用相同的 `u = clip((m−0.15)/(0.32−0.15), 0, 1)`。拇指权重为零。 |
| 抓紧 | 三个 u 的平均值 ≥ 0.90 时锁定握紧，向三个根电机各送 1.8 N·m。掌部展角坐标维持张手参考；轻微张合时维持当前抓握状态。默认力矩模式下，未达到握紧门槛的半握保持张开。 |
| 松开 | 已握紧时，连续两次最大 u ≤ 0.10 就释放。以各指**实测**角度为起点，以公共进度向张开角移动，即使接触物体后三指的起点不同也能同步松开。 |

四个主动坐标为 `f1j1, f1j2, f2j1, f3j2`，第一项调节掌展，后三项驱动闭合。物理插件把其余关节与相应主动关节耦合。位置命令持续 0.06 s，对应速度上限分别为 0.40、0.75、0.75、0.75 rad/s。手部反馈时效 0.25 s，输入超时 0.45 s。默认配置适合三指包络抓握；Franka 平台另有独立指对辨识和指腹接触控制。[特征实现](../abb/perception_hamer/src/finger_observation.py) · [滤波、锁定及释放](../abb/src/handarm_moveit_demo/src/handarm_moveit_demo/finger_retargeting.py) · [ROS 手指节点](../abb/src/handarm_moveit_demo/scripts/three_finger_retargeting_node.py) · [Gazebo 三指耦合插件](../abb/src/handarm_sim_demo/src/stable_hand_spring_plugin.cpp)

## 怎样对照画面与反馈

| 要确认的事情 | 应看的数据 |
|---|---|
| 人手数据、C 身份是否有效 | `/shared_teleop/hamer_pose` 的源时间、有效性、C 代号、腕姿和五指弯曲度 |
| 机械臂是否已收到目标 | `/shared_teleop/pose_target`。继续对照 `/egm_position_reference/command_state` 及 `/joint_states` 的六个机械臂关节 |
| 程序是否决定握紧或释放 | `/shared_teleop/finger_diagnostics` 的状态及 `grip_latched`；对照 `/controller_gazebo_hand/command` 的期望力矩与实测指角 |
| 场景里是否抓住或倾倒 | 观察物体随手运动、接触和水量日志。瓶口到杯口的几何只用于倒水显示和记录，机械臂遥操作不读取桌子或物体坐标 |

先运行 `./run.sh abb --replay` 能看到公开输入驱动的空场景腕移动与三指抓放。实时相机配合四种场景，可从[总入口](../README.md)选择。[本次测量结果](validation.md)

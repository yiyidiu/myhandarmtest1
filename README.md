# 双平台手部遥操作 · ABB 三指与 Franka 四指

一台深度相机观察操作者的左手。移动、转动手腕可以控制机械臂末端，弯曲手指可以控制机械手。ABB IRB120 用三根手指共同抓握，Franka FR3 配 Allegro 四指左手，可分别用拇指与食指、中指、无名指捏合。下载一次即可运行两套系统。每次在工程根目录选择其中一套。

| 平台 | 控制效果和场景 | 技术路线 |
|---|---|---|
| **ABB IRB120 + 三指手** | 六轴整腕跟随、三指同步力矩抓握和张开。保留 2026-09-21 的倒水、堆叠、三物体抓取与空场景 | [从相机到三指力矩的完整说明](docs/abb-control.md) · [9 月 21 日原版操作手册](abb/README.md) |
| **Franka FR3 + Allegro V4 左手** | 七轴整腕跟随、16 关节独立重定向、双侧偏航中的指对判别、握拳时拇指贴靠与保持。带空场景及抓放演示 | [手指滤波、腕部映射、动作判定与反馈图解](docs/franka-control.md) · [Franka 操作手册](franka/README.md) |
| **本次发布的复测** | 公开输入可在下载后回放，另用已保存的真人输入核对仿真关节和指腹碰撞 | [测量口径与实际结果](docs/validation.md) |

## 下载

```bash
git clone https://github.com/yiyidiu/myhandarmtest1.git
cd myhandarmtest1
```

也可下载 [双平台固定版 Release](https://github.com/yiyidiu/myhandarmtest1/releases/tag/teleop-abb-fr3-20261208) 内的 **myhandarmtest1-dual-20261208.tar.gz** 并解压，从含有 `run.sh`、`abb/` 和 `franka/` 的目录执行下面的命令。

## 先看控制效果

目标系统为 Ubuntu 20.04 x86_64、ROS Noetic、Gazebo 11。以下回放直接使用随源码提供的数值输入，无需相机、GPU 推理或 MANO 文件。第一次会准备系统依赖并编译。两套 ROS 工作区独立构建。

| 要看什么 | 命令 |
|---|---|
| ABB 移动手腕、三指张开 → 握紧 → 重新张开 | `./run.sh abb --replay` |
| Franka 依次捏食指、中指、无名指，再握拳、张开 | `./run.sh franka --pinch-demo` |
| Franka 跟随归档的手腕动作 | `./run.sh franka --replay` |
| Franka 通过接触和关节阻抗抓起、悬停、放回线轴 | `./run.sh franka --impedance-grasp --replay` |

以上回放均可在命令末尾加 `--headless` 以关闭图形窗口。Franka 回放结束后可按一次 **Ctrl+C** 退出。

## 使用相机，同时录制视频

实时运行需要 USB 3 连接的兼容 RealSense RGB-D 相机、X11 桌面、支持 CUDA 11.8 的 NVIDIA 驱动，以及使用者获授权的 `MANO_RIGHT.pkl`。将命令中的路径换成自己的文件。环境、模型权重按固定清单恢复，已有环境的复用方法见两个平台的操作手册。 [授权模型来源](https://mano.is.tue.mpg.de/license.html) · [固定依赖清单](abb/reproduction/20260921/runtime_reference.json)

**在新电脑上首次准备**，两个命令分别准备对应平台。准备完成即退出。

```bash
FR3_MANO_FILE="/实际路径/MANO_RIGHT.pkl" ./run.sh franka --prepare
./run.sh abb --prepare --mano "/实际路径/MANO_RIGHT.pkl"
```

**日常运行**，以下任选一条。两条命令都会打开相机预览、Gazebo 并启动录制。

```bash
./run.sh franka
```

```bash
./run.sh abb
```

把自然张开的左手和手腕完整放入相机画面，点击预览窗，提示可标定后按 **C** 并稳住，等待控制启用。结束时在相机窗口按 **Q**，等终端打印保存结果。

| 平台 | 默认场景和其他入口 | 录制位置与内容 |
|---|---|---|
| Franka | 默认空场景。`--fingers-only` 固定机械臂，`--impedance-grasp` 启用线轴阻抗抓放场景 | `~/handarm/results/fr3-teleop-recordings/`。含 `screen.mp4`、`robot.bag` 和定期观测样本。`./run.sh franka --record-rgbd` 增加逐帧彩色和深度。录制器沿用原版 302 GiB 停录线，启动时另计预计写入量 |
| ABB | 默认倒水。`./run.sh abb stacking` 堆叠，`./run.sh abb grasp` 三物体抓取，`./run.sh abb empty` 空场景 | `abb/.runtime/hand_imu_observation_*/`。含 `screen.mp4`、`rgbd.db3`、`control_chain.bag` 和场景快照。默认关闭 IMU |

## 如何复现某一版本

双平台标签为 `teleop-abb-fr3-20261208`。`abb/` 的完整文件树与 [9 月 21 日 ABB 标签](https://github.com/yiyidiu/myhandarmtest1/tree/teleop-whole-wrist-scenes-20260921) 一致。`franka/` 对应 [12 月 8 日 Franka 独立标签](https://github.com/yiyidiu/myhandarmtest1/tree/fr3-allegro-teleop-v2026.12.08)，包含实时启动参数、数值捏合参考、控制代码、模型和仿真插件。之前各版的固定标签可继续独立下载。

本仓库默认驱动 Gazebo 仿真机械臂。机型专用的 URDF、控制器、关节限制和录制入口随各自工作区提供。公开回放含数值输入，现场原始录屏、彩深图和用户授权模型由操作者本地保存。

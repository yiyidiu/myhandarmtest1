# Franka FR3 ＋ Allegro 四指左手遥操作

**2026 年 12 月 15 日固定版**　[下载工程及校验文件](https://github.com/yiyidiu/myhandarmtest1/releases/tag/fr3-allegro-teleop-v2026.12.15) · [指骨映射与接触处理](docs/palm-surface-retargeting.md) · [版本记录](VERSION.md)

本版保留 12 月 13 日实时录制使用的 [8ec44fb](https://github.com/yiyidiu/myhandarmtest1/commit/8ec44fb1fb16894eaf2fbcb4f1b28e14ba6ed099) 的运行代码、模型和参数。张手按 C 标定后，FR3 跟随腕部运动，Allegro 根据相对手掌的三段指骨方向求解关节角。捏合时还考虑两指表面的间隙和朝向，接触后继续弯指时会跟随中段、末段相对近段的弯曲。握拳时区分拇指内扣与外扣。

可直接下载发布包并解压，也可以用 Git 取得这个固定版本。

```bash
git clone --depth 1 --branch fr3-allegro-teleop-v2026.12.15 https://github.com/yiyidiu/myhandarmtest1.git fr3-allegro-teleop-20261215
cd fr3-allegro-teleop-20261215
```

下文命令均在工程根目录执行。原电脑的 `fr3-continuous` 是指向开发目录的快捷命令。要运行本次下载的版本，请使用当前目录下的 `./run.sh`。实时模式默认录制，只做实时遥操作可使用 `./run.sh --no-recording`。

## 在新电脑上运行

适用环境为 **Ubuntu 20.04 x86_64**。实时模式使用 D455、USB 3、X11 桌面及支持 CUDA 11.8 的 NVIDIA 驱动，本版在 RTX 2060 上验证。首次使用需要联网和安装 Ubuntu 软件包的权限，建议为工程、依赖、编译与缓存预留至少 45 GB，实验录制另计。后续普通启动使用本地已准备好的环境。

本版源自 [12 月 8 日 Franka 固定版](https://github.com/yiyidiu/myhandarmtest1/tree/fr3-allegro-teleop-v2026.12.08)。

**先看仿真。** 无需相机、显卡推理环境或 MANO。以下命令自动安装所需系统软件、编译模型与插件，再用归档腕部和手指数据驱动完整控制链。

```bash
./run.sh --replay
```

**用自己的 D455 遥操作。** 将本人获授权的 `MANO_RIGHT.pkl` 放到 `run.sh` 同一目录。启动器会下载并校验本版本的两套视觉环境、HaMeR 权重和模型配置。也可以将自己电脑上的 `fr3-owner.tar` 直接复制到 `run.sh` 旁边。启动器会自动读取里面的授权模型和预先下载的视觉依赖，省去大型模型与环境的网络下载。授权文件也可以通过 `FR3_MANO_FILE` 指定。 [MANO 许可与申请](https://mano.is.tue.mpg.de/license.html) · [HaMeR 项目](https://github.com/geopavlakos/hamer)

```bash
./run.sh --record
```

相机预览中显示 **C = SET ZERO** 后，把自然张开的左手和腕部完整放入画面，点击相机窗口，按一次 **C**，保持到 **GAZEBO CONTROL: ENABLED**。按 **Q** 或在终端按一次 **Ctrl+C** 结束，等到打印录制结果。每次录制独立保存到 `~/handarm/results/fr3-teleop-recordings/`，包含 `screen.mp4`、`robot.bag`、控制与时钟记录。`--record` 不再额外写入全部相机原始帧；需要逐帧视觉诊断时使用 `--record-rgbd`，额外保存 `rgbd.db3` 和感知记录。用 `session.json` 的 `recording_complete` 和 `missing` 核对本次所选内容是否录全。可用磁盘空间低于 302 GiB 时停止并保存，留出退出写入余量，保留至少 300 GiB。

| 需要的操作 | 在工程目录执行 |
|---|---|
| 预先装好实时环境，完成后退出 | `./run.sh --prepare` |
| 仅准备仿真及回放环境 | `./run.sh --prepare --replay` |
| 在后台运行归档回放 | `./run.sh --replay --headless` |
| 切换到腕环深度补偿观测，实时录制 | `./run.sh --qb0 --record` |
| 使用掌面中心作为机械端控制点 | `FR3_CONTROL_POINT=palm ./run.sh --record` |
| 固定机械臂，仅遥操作四指 | `./run.sh --fingers-only --record` |
| 观看单线轴阻抗抓起、悬停和放回的合成输入演示 | `./run.sh --impedance-grasp --replay` |
| 实时遥操作抓取同一物体 | `./run.sh --impedance-grasp --record` |

实时录制默认使用 640×480。标定后每秒保存一组彩色、深度和相机参数到本次会话的 `observation_frames/`。实时手部数据包保存 HaMeR 的三组模型表面距离，以及同帧彩色和深度测得的指形、开口范围和指根可见性。开口单位为米。录制清单 `session.json` 中的 `hand_observation_modes` 记录控制器实际使用的模式，新版实时控制为 `continuous_rgbd`。只有旧网格观测的回放仍可使用 `continuous_surface`。只含 21 点的旧输入回放采用关键点距离近似，日志标识为 `continuous_landmarks`。需要完整逐帧 RGB-D 时可用 `--record-rgbd`。

## 本版运行的代码

| 环节 | 位置与含义 |
|---|---|
| 整机 | [FR3 与 Allegro 左手 URDF](reproduction/fr3/fr3_allegro_sim/urdf/fr3_allegro_left.urdf)、[模型网格和许可证](reproduction/fr3/fr3_allegro_sim/meshes)、[两个轨迹控制器](reproduction/fr3/fr3_allegro_sim/config/controllers.yaml)、[Gazebo 关节插件](reproduction/fr3/fr3_allegro_sim/src/bounded_revolute_hw_sim.cpp) |
| 人手感知与标定 | [D455 与 HaMeR 入口](perception_hamer/scripts/run_d455_hamer_crop.py)、[张手 C 标定](perception_hamer/src/teleop_control_gate.py)、[实际启动参数](src/allegro_finger_teleop/scripts/fingers_camera.sh) |
| 腕部到七轴 | 默认使用 9 月 21 日的整体腕姿映射和掌面实测深度，控制点在 Allegro 安装口。可用 `--qb0` 选择相对中性模板的姿态与腕环中心深度补偿。[腕部控制链](src/allegro_finger_teleop/launch/baseline_arm.launch) · [FR3 参数](src/allegro_finger_teleop/config/fr3_whole_wrist.yaml) |
| 手指到四指 | 以 C 帧为参考，在同一问题中拟合手形、表面开口与方向，反馈来自实测机械关节。[手部几何](src/allegro_finger_teleop/scripts/surface_model.py) · [彩色与深度测量](perception_hamer/src/rgbd_fingers.py) · [连续映射](src/allegro_finger_teleop/scripts/continuous_hand.py) · [指端表面距离](perception_hamer/src/mano_surface_gaps.py) · [Allegro V4 限位](src/allegro_finger_teleop/scripts/allegro_v4_limits.py) |
| 抓取 | 物体受重力、摩擦及接触约束。双侧指腹接触后施加关节弹簧预载。内置样例是食指与拇指抓放一只线轴。[阻抗参数](src/allegro_finger_teleop/config/grasp_impedance.yaml) · [控制代码](src/allegro_finger_teleop/scripts/object_impedance.py) · [抓放验收](src/allegro_finger_teleop/tests/check_gazebo_impedance_pick.py) |

[FRoGGeR 整机模型来源](https://github.com/alberthli/frogger/blob/f91157f96a235fc3b070d7f7ec9f52c3140c2cba/models/fr3_algr/fr3_algr_lh.sdf) · [Franka 官方模型版本](https://github.com/frankarobotics/franka_description/tree/7aeeddc449edf8d62b594f9e36a81da53e7796f9) · [Wonik V4 手官方模型](https://github.com/simlabrobotics/allegro_hand_ros_v4/tree/b19b18ea130c4fbe343f2c178eec6cb55186a4ac) · [9 月 21 日原始腕部基线](https://github.com/yiyidiu/myhandarmtest1/tree/teleop-whole-wrist-scenes-20260921)

# 安装与恢复

[回到运行入口](README.md) · [2026-12-23 发布页](https://github.com/yiyidiu/myhandarmtest1/releases/tag/unified-arm-hand-teleop-v2026.12.23)

使用 Ubuntu 20.04 x86_64、ROS Noetic、Gazebo Classic 11。以下命令均从工程根目录执行。只需要仿真演示或观测回放时，完成第一节即可。已有可用开发环境时直接复用，避免重复创建环境。请在本机运行，一次仅开一个实例。

## 仿真环境

在已配置好 Ubuntu 和 ROS Noetic 软件源的机器上，按需安装这些依赖。构建脚本调用系统 Python 3 与 CMake，默认使用单个编译任务。

```bash
sudo apt-get update
sudo apt-get install -y git build-essential cmake pkg-config libfcl-dev liburdfdom-dev \
  libbullet-dev libgazebo11-dev gazebo11 qtbase5-dev libeigen3-dev \
  python3-lxml python3-opencv python3-numpy python3-scipy python3-yaml python3-rospkg \
  python3-catkin-pkg ros-noetic-catkin ros-noetic-rosbash ros-noetic-gazebo-ros-control \
  ros-noetic-gazebo-ros-pkgs ros-noetic-gazebo-plugins ros-noetic-moveit \
  ros-noetic-ros-controllers ros-noetic-controller-manager ros-noetic-robot-state-publisher \
  ros-noetic-dynamic-reconfigure ros-noetic-xacro ros-noetic-urdfdom-py ros-noetic-rosbag \
  ros-noetic-cv-bridge ros-noetic-tf2-geometry-msgs
pkg-config --modversion bullet-float64 fcl urdfdom
./run.sh allegro --prepare --replay --headless
./run.sh shadow --prepare --replay --headless
```

两条准备命令会编译并检查模型。预期 Allegro 显示臂腕 7 轴、手指 16 个独立驱动量，Shadow 显示臂腕 8 轴、手指 18 个独立驱动量。要看运动，运行 `./demo.sh allegro` 或 `./demo.sh shadow`。无桌面时追加 `--headless`。仿真保持在回放结束状态，按 Ctrl+C 退出。演示使用 [生成器](examples/make_demo.py) 在 `.runtime/` 生成数据，读取程序是 [replay_camera.py](src/arm_hand_teleop/scripts/replay_camera.py)。

请勿从其他机器复制 `.build` 或 `.runtime`。编译缓存包含绝对路径。启动时会设置本地 ROS 和 Gazebo 地址，使用 11631、11645 和 5231 端口。

## 实时视觉

准备 RealSense D455、桌面环境、可用的 NVIDIA GPU 及与本项目 PyTorch CUDA 11.8 环境兼容的驱动。相机须能由当前用户访问，并且未被其他程序占用。系统 Python 用于 ROS，两个独立的 Python 3.10 环境用于视觉。

```bash
sudo apt-get install -y libusb-1.0-0 libgl1 libegl1 python3-gi gir1.2-gtk-3.0 \
  gir1.2-wnck-3.0 fonts-noto-cjk x11-utils x11-xserver-utils
conda env create -f perception_hamer/environment/hamer_rtx2060.yml
conda run -n hamer_rtx2060 python -m pip install pyrealsense2==2.58.3.10794
conda create -y -n mediapipe_env python=3.10 pip
conda run -n mediapipe_env python -m pip install -r requirements-mediapipe.txt
```

默认解释器路径是 `~/anaconda3/envs/hamer_rtx2060/bin/python` 和 `~/anaconda3/envs/mediapipe_env/bin/python`。如使用其他安装位置，在启动终端执行以下两行。无需在 ROS 终端激活视觉环境。

```bash
export TELEOP_HAMER_PYTHON="$(conda run -n hamer_rtx2060 python -c 'import sys; print(sys.executable)')"
export TELEOP_MEDIAPIPE_PYTHON="$(conda run -n mediapipe_env python -c 'import sys; print(sys.executable)')"
```

[实时入口](src/arm_hand_teleop/scripts/fingers_camera.sh) 优先导入本仓库的 [HaMeR 源码](third_party/hamer_runtime/hamer/)。历史环境快照 `pip_freeze_hamer.txt` 包含构建机上的路径，安装请使用上面的 YAML 与 requirements。

### 模型文件

请从 [HaMeR 项目](https://github.com/geopavlakos/hamer) 和 [MANO 原作者](https://mano.is.tue.mpg.de/) 按各自许可取得下列文件。已获授权并有本地模型目录时，可以让本工程的 `perception_hamer/_DATA` 指向已有目录。不要将这些文件放入 Git。

```text
perception_hamer/_DATA/
├── hamer_ckpts/
│   ├── checkpoints/hamer.ckpt
│   └── model_config.yaml
└── data/
    ├── mano/MANO_RIGHT.pkl
    └── mano_mean_params.npz
```

即使控制左手，当前 [HaMeR 加载程序](perception_hamer/src/hamer_crop_inference.py) 仍需要 `MANO_RIGHT.pkl`。可先核对文件和启动依赖，再按 [实时操作步骤](README.md#通过-hamer-实时操作) 运行。

```bash
for file in hamer_ckpts/checkpoints/hamer.ckpt hamer_ckpts/model_config.yaml \
            data/mano/MANO_RIGHT.pkl data/mano_mean_params.npz; do
  test -s "perception_hamer/_DATA/$file" || echo "缺少 $file"
done
./run.sh allegro --prepare
./run.sh shadow --prepare
```

准备命令不会打开相机或执行推理。实时模式在预览窗口按 C 建立零位后才开始跟随。若要录制整个桌面，另需 X11、GStreamer 和充足的磁盘空间。仅体验动作请使用 `--no-recording`。

```bash
sudo apt-get install -y gir1.2-gstreamer-1.0 gir1.2-gst-plugins-base-1.0 \
  gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good \
  gstreamer1.0-plugins-ugly gstreamer1.0-libav gstreamer1.0-x
```

## 固定版本与复现范围

源码来自统一工程的本地提交 `e71b5f4006ca46c86a9b1727fea8522e84d2258c`，原始 Git 树为 `257b1ac762b4fc72cce70f2072dac49494f6da1d`。发布快照替换了只在本机有效的首页路径，新增本说明、`demo.sh` 和 `examples/make_demo.py`。发布提交与本地研发提交的标识不同。运行代码、URDF、网格、控制参数与原提交一致。

发布包不含历史 Git 对象、用户录制、预编译二进制环境或授权资源。验证下载的发布附件时，将 `SHA256SUMS` 与 `unified-arm-hand-teleop-20261223.tar.gz` 放在同一目录，运行 `sha256sum -c SHA256SUMS`。校验文件对应手工打包的同名附件。GitHub 自动生成的 Source code 归档使用其他文件名和压缩格式。

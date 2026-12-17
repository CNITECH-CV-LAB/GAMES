<h1 align="center">GAMES</h1>
<p align="center"><strong>基于层次化场景图与智能体，从多视角 RGB 图像重建可编辑场景</strong></p>

<p align="center"><a href="README.md">English</a> | <strong>简体中文</strong></p>

<p align="center">
  <a href="https://cnitech-cv-lab.github.io/GAMES/"><img src="https://img.shields.io/badge/Project%20Website-GAMES-2563eb?style=flat&amp;logo=googlechrome&amp;logoColor=white" alt="GAMES 项目主页"></a>
  <a href="https://arxiv.org/abs/2612.23639"><img src="https://img.shields.io/badge/arXiv-2612.23639-b31b1b?style=flat&amp;logo=arxiv&amp;logoColor=white" alt="GAMES 论文（arXiv）"></a>
</p>

![多视角室内照片、重建的 Blender 场景、可动家具和带纹理的网格](docs/assets/games-overview.jpg)

**GAMES** 从多视角 RGB 图像中重建可编辑的三维场景。层次化场景图组织各个物体的观测证据，并利用空间依赖关系指导场景装配与精修。重建场景在几何形状、布局和外观上均与实际观测高度一致。

## 📰 项目动态

- **2026-12-17** — GAMES 代码已正式开源！
- **2026-12-15** — [GAMES 论文](https://arxiv.org/abs/2612.23639)已提交至 arXiv。

<a name="installation"></a>

## 🛠️ 安装

使用 x86-64 Linux 主机，配备至少 24 GB 显存的 NVIDIA Ampere、Ada 或 Hopper 显卡，并安装兼容 CUDA 12.6 的显卡驱动。模型权重需要 26.4 GiB，安装环境和场景输出另需磁盘空间。

克隆仓库后，选择 Docker 或原生安装。两种安装脚本都会初始化仓库指定版本的子模块。

```bash
git clone https://github.com/CNITECH-CV-LAB/GAMES.git
cd GAMES
```

### Docker

在宿主机安装 NVIDIA 显卡驱动、Docker Engine 和 NVIDIA Container Toolkit，并为 Docker 配置 Container Toolkit。确认宿主机可以运行 `nvidia-smi` 后，使用能访问 Docker 守护进程的账户执行以下命令。构建时会使用 NVIDIA CUDA 开发镜像编译扩展，最终镜像包含推理所需的运行库。[Ubuntu 上安装 Docker Engine](https://docs.docker.com/engine/install/ubuntu/) · [为 Docker 配置 NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html#configuring-docker)

```bash
./docker/setup.sh
./docker/run.sh check
```

也可以分阶段构建。每个目标都能单独执行，Docker 会构建它依赖的阶段，并在后续构建中复用缓存。

```bash
./docker/run.sh build --target runtime-base
./docker/run.sh build --target tools
./docker/run.sh build --target build
./docker/run.sh build --target games-worker
./docker/run.sh build --target spatial-worker
./docker/run.sh build --target trellis-worker
./docker/run.sh build --target packaged
./docker/run.sh build --target release
./docker/run.sh check
```

完整重建会在容器内启动 Codex 沙箱。如果沙箱自检失败，请查看对应的宿主机配置说明。构建时需要代理，可以给安装脚本传入 `--proxy http://HOST:PORT`。[Docker 宿主机配置、预构建镜像与代理](docs/docker.md)

### 原生安装

在 Ubuntu 22.04 宿主机上准备好 CUDA Toolkit 12.4。如果安装位置不同于 `/usr/local/cuda-12.4`，请设置 `CUDA_HOME`。可先用 `--check` 检查缺少的系统工具或头文件，再从仓库根目录运行安装脚本。

```bash
./native/setup.sh --check
./native/setup.sh
```

脚本会在 `.envs/games` 创建运行环境。安装完成后，从同一份仓库启动 GAMES。

<a name="quick-start"></a>

## 🚀 快速开始

### 准备场景与 Pi3X 数据

准备一个带标定的 [ScanNet++](https://kaldir.vc.in.tum.de/scannetpp/) DSLR 场景，保留官方训练集与测试集划分、去畸变照片及对应标定。Docker 和原生安装读取相同的目录结构。

```text
SCENE_ID/
  dslr/train_test_lists.json
  dslr/nerfstudio/transforms_undistorted.json
  dslr/resized_undistorted_images/
  pi3/result.ply
  pi3/cameras.npz
  pi3/manifest.json
```

原始 ScanNet++ 文件放在 `dslr/`。把同一场景配套的三个几何输入文件放在与 `dslr/` 同级的 `pi3/` 中。GAMES 会把配准后的点云投影到 DSLR 相机视角，生成深度图。

| `pi3/` 下的文件 | 需要准备的内容 |
| --- | --- |
| `result.ply` | Pi3X 导出的彩色点云，每个顶点包含 XYZ 坐标和 RGB 颜色。 |
| `cameras.npz` | 按相同顺序保存 `image_names`（N 个图像文件名）和 `input_c2w`（N × 4 × 4 的 OpenCV 相机到数据集世界坐标的标定位姿）。至少一个文件名要与 DSLR 标定记录匹配。如果点云仍在 Pi3X 原始坐标系中，还要保存 `prediction_to_dataset`，即从模型坐标到数据集米制坐标的 4 × 4 相似变换矩阵。 |
| `manifest.json` | `scene` 填场景文件夹名，`input_images` 填 `../dslr/resized_undistorted_images`。记录 PLY 和 NPZ 的文件名与 SHA-256、PLY 顶点数，以及相机约定 `OpenCV camera-to-world`。原始点云的坐标系填 `Pi3X model world`，已配准到数据集的点云填 `dataset world`。 |

如果已有配套的三个文件，可一次复制到场景下。把下例的两个路径替换为你的实际目录。

```bash
scene=/absolute/path/to/SCENE_ID
pi3_export=/absolute/path/to/prepared/pi3
mkdir -p "$scene/pi3"
cp -i -- "$pi3_export"/{result.ply,cameras.npz,manifest.json} "$scene/pi3/"
```

如果目前只有 PLY，还需准备相机 NPZ 和清单。对于原始点云，先用同名图像的 Pi3X 预测位姿和 DSLR 标定位姿估计相似变换。`input_c2w` 填数据集的标定位姿。两个文件准备好后，在 `SCENE_ID/pi3/` 中执行 `sha256sum result.ply cameras.npz`，把得到的哈希值填入清单。启动重建时传入**场景根目录**。[NPZ 字段与完整的 manifest.json 示例](docs/scene_inputs.md)

<a name="configure-codex"></a>

### 配置 Codex

Docker 和原生安装均包含 Codex CLI。GAMES 使用 Codex 进行视觉审查、参考图生成、程序化建模和场景精修。

首次运行时，按照终端提示，通过设备验证码**使用 ChatGPT 账户登录**。后续运行会复用登录状态。

账户需具备相应模型和图像生成权限。GAMES 会将选中的观测图像和场景证据发送给 OpenAI。[Codex 身份验证指南](https://developers.openai.com/codex/auth/)

### 运行重建

```bash
scene=/absolute/path/to/SCENE_ID
```

| 安装方式 | 完整重建命令 |
| --- | --- |
| Docker | `./docker/run.sh "$scene"` |
| 原生安装 | `./native/run.sh "$scene"` |

重建运行期间，另开终端[启动查看器](#intermediate-results)，然后在本机浏览器打开 <http://127.0.0.1:8765/> 查看中间结果。

完整流程依次执行场景解析（Boxer、SAM 3、SpatialLM）、物体初始化（TRELLIS.2、Orient Anything V2、DINOv3），以及五个细化步骤。`games.json` 中的 `appearance_refinement.max_rounds` 设置**材质与光照优化的总轮数上限，默认 5 轮，包含首轮校准**。如果审核确认无需继续调整，优化会提前结束。

两种启动方式支持相同的阶段参数。下面分别演示续跑中断的场景解析，以及对已完成接触校正的房间单独执行材质与光照优化。

```bash
./native/run.sh "$scene" --stage scene_parsing --resume
./docker/run.sh "$scene" --stage scene_refinement --refine appearance
```

续跑时使用原来的输入、配置和输出根目录，选定上次中断的阶段或细化步骤后加上 `--resume`。`--viewnum K` 最多选取 K 个训练视角，默认 180；`--output-root DIR` 指定输出目录。[场景解析](docs/scene_parsing.md) · [物体初始化](docs/scene_initialization.md) · [场景细化和检查点](docs/scene_refinement.md)

<a name="results"></a>

## 🖼️ 查看结果

最终场景位于 `outputs/<scene-id>/scene_refinement/`。

| 文件或目录 | 可查看或编辑的内容 |
| --- | --- |
| `room.blend` | 在 Blender 中打开组装后的房间 |
| `room/Room.py` | 组装房间的脚本 |
| `room/Objects/` | 各个物体的独立资产 |

<a name="intermediate-results"></a>

### 查看中间结果

重建运行时，可以另开一个终端，在仓库根目录启动查看器。把查看器指向本次重建使用的输出根目录，默认是 `outputs`。在本机浏览器打开 <http://127.0.0.1:8765/>，从下拉菜单选择场景。场景的输出目录写入 `manifest.json` 后，它就会出现在列表中；后续刷新页面即可查看新生成的结果。

| 阶段 | 可以查看什么 | 相对于 `outputs/<scene-id>/` 的路径 |
| --- | --- | --- |
| 场景解析 | 在网页对照 RGB 原图、投影深度图、实例掩膜和物体参考图。布局文件记录墙、门、窗，场景图记录物体层级。 | `scene_parsing/relations/layout.txt`、`scene_parsing/graph.json`、`scene_parsing/evidence/index.json` |
| 物体初始化 | 在资产清单中查看各物体的生成状态，用预览图查看房间组装效果，或在 Blender 打开初始场景。 | `scene_initialization/assets.json`、`scene_initialization/room_preview.png`、`scene_initialization/room.blend` |
| 场景细化 | 在网页对比修改前后的视图并查看审核记录。预览索引按步骤组织，也可用 Blender 打开已保存步骤的场景。将 `<step>` 替换为 `background`、`objects`、`completion`、`contacts` 或 `appearance`。 | `scene_refinement/previews/index.md`、`scene_refinement/checkpoints/<step>/room.blend` |

**原生安装的查看器**

```bash
.envs/games/bin/games-view-scene outputs
```

**Docker 查看器**

使用 `./docker/setup.sh` 构建的镜像，将输出目录和输入场景按宿主机上的绝对路径挂载到容器中，以便查看器读取原始照片。要在同一页面查看多个场景，请分别挂载它们的输入目录。

```bash
scene=$(realpath "$scene")
output_dir=$(realpath "${GAMES_OUTPUTS:-outputs}")
image=${GAMES_IMAGE:-games:local-$(git rev-parse --short=12 HEAD)}
docker run --rm --network host --user "$(id -u):$(id -g)" \
  -v "$output_dir:$output_dir:ro" -v "$scene:$scene:ro" \
  "$image" games-view-scene "$output_dir"
```

<a name="citation"></a>

## 📖 引用

如果这项工作对您有所帮助，请引用我们的论文：

```bibtex
@misc{lv2026games,
  author = {Lv, Li and
            Wang, Shijie and
            Wu, Bofeng and
            Chen, Yu and
            Zhao, Haoxuan and
            Ge, Jianfei and
            Xiao, Jiangjian},
  title  = {{GAMES}: Hierarchical Graph-Guided Agentic Modeling for
            Editable Scenes from Multi-View {RGB} Images},
  year   = {2026}
}
```

<a name="acknowledgments"></a>

## 🙏 致谢

感谢 [LiteReality-Agent](https://github.com/LiteReality/LiteReality-Agent/) 的出色工作和开源贡献。GAMES 还使用了 [Boxer](https://github.com/facebookresearch/boxer)、[SAM 3](https://github.com/facebookresearch/sam3)、[SpatialLM](https://github.com/manycore-research/SpatialLM)、[TRELLIS.2](https://github.com/microsoft/TRELLIS.2)、[DINOv3](https://github.com/facebookresearch/dinov3) 和 [Orient Anything V2](https://github.com/SpatialVision/Orient-Anything-V2)。

<a name="license"></a>

## 📄 许可证

GAMES 自研代码依据 [Apache License 2.0](LICENSE) 发布。第三方代码、模型权重和数据集适用各自的许可条款，详见 [NOTICE](NOTICE)。

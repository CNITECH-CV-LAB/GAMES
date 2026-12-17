<h1 align="center">GAMES</h1>
<p align="center"><strong>Hierarchical Graph-Guided Agentic Modeling for Editable Scenes from Multi-View RGB Images</strong></p>

<p align="center"><strong>English</strong> | <a href="README.zh-CN.md">简体中文</a></p>

<p align="center">
  <a href="https://cnitech-cv-lab.github.io/GAMES/"><img src="https://img.shields.io/badge/Project%20Website-GAMES-2563eb?style=flat&amp;logo=googlechrome&amp;logoColor=white" alt="GAMES project website"></a>
  <a href="https://arxiv.org/abs/2612.23639"><img src="https://img.shields.io/badge/arXiv-2612.23639-b31b1b?style=flat&amp;logo=arxiv&amp;logoColor=white" alt="GAMES paper on arXiv"></a>
</p>

![Multi-view room photographs alongside the reconstructed Blender scene, articulated furniture and textured meshes](docs/assets/games-overview.jpg)

**GAMES** reconstructs editable 3D scenes from multi-view RGB images. A hierarchical scene graph organizes object-level evidence and uses spatial dependencies to guide assembly and refinement. The resulting scenes closely match the observed geometry, layout, and appearance.

## 📰 News

- **2026-12-17** — We have released the GAMES source code!
- **2026-12-15** — The [GAMES paper](https://arxiv.org/abs/2612.23639) was submitted to arXiv.

<a name="installation"></a>

## 🛠️ Installation

Use x86-64 Linux with an NVIDIA Ampere, Ada or Hopper GPU (at least 24 GB of VRAM) and a CUDA 12.6-compatible driver. Reserve 26.4 GiB for model weights plus space for the installation and scene outputs.

Use Git to clone the repository, then choose one installation below. Both installers initialize the pinned submodules.

```bash
git clone https://github.com/CNITECH-CV-LAB/GAMES.git
cd GAMES
```

### Docker

Set up the NVIDIA driver, Docker Engine and NVIDIA Container Toolkit on the host. The Docker build uses an NVIDIA CUDA development image to compile extensions. The final image contains the inference runtime. Check that `nvidia-smi` works on the host, then run these commands as a user with access to the Docker daemon. [Docker Engine for Ubuntu](https://docs.docker.com/engine/install/ubuntu/) · [NVIDIA Container Toolkit setup for Docker](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html#configuring-docker)

```bash
./docker/setup.sh
./docker/run.sh check
```

You can also build in stages. Run any target on its own to build its prerequisites, then build the release image using the cached layers.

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

Full reconstruction uses a nested Codex sandbox. If its check fails, consult the host-specific runtime instructions. To use a build proxy, pass `--proxy http://HOST:PORT` to the setup script. [Docker host setup, prebuilt images and proxy settings](docs/docker.md)

### Native installation

On Ubuntu 22.04, prepare CUDA Toolkit 12.4 on the host. Set `CUDA_HOME` if you installed it outside `/usr/local/cuda-12.4`. Use `--check` to identify any missing host tools or headers, then run the installer from the checkout root.

```bash
./native/setup.sh --check
./native/setup.sh
```

The installer creates the local environment in `.envs/games`. Use the same checkout to run GAMES.

<a name="quick-start"></a>

## 🚀 Quick Start

### Prepare the scene

Use a calibrated [ScanNet++](https://kaldir.vc.in.tum.de/scannetpp/) DSLR scene with the official train/test split, undistorted photographs, and a colored point cloud registered to the cameras. Both installation methods read the same input tree.

```text
SCENE_ID/
  dslr/train_test_lists.json
  dslr/nerfstudio/transforms_undistorted.json
  dslr/resized_undistorted_images/
  pi3/result.ply
  pi3/cameras.npz
  pi3/manifest.json
```

Keep the original ScanNet++ files under `dslr/`. Place the three matching geometry files under `SCENE_ID/pi3/`, alongside `dslr/`. GAMES projects the registered cloud into the DSLR views to generate depth maps.

| File in `pi3/` | What to put there |
| --- | --- |
| `result.ply` | The colored point cloud exported from Pi3X, with XYZ coordinates and RGB per vertex. |
| `cameras.npz` | Save `image_names` (N filenames) and `input_c2w` (N × 4 × 4 calibrated OpenCV camera-to-world matrices in dataset coordinates) in the same order. At least one filename must match the DSLR calibration. For a raw Pi3X cloud, also save `prediction_to_dataset`, the 4 × 4 similarity transform from model coordinates to dataset coordinates in metres. |
| `manifest.json` | Set `scene` to the scene folder name and `input_images` to `../dslr/resized_undistorted_images`. Record both filenames and their SHA-256 hashes, the PLY vertex count, the camera convention `OpenCV camera-to-world` and the cloud frame. Use `Pi3X model world` for raw predictions or `dataset world` if the PLY is already aligned. |

If your export already contains these three files, copy them as a set. For example:

```bash
scene=/absolute/path/to/SCENE_ID
pi3_export=/absolute/path/to/prepared/pi3
mkdir -p "$scene/pi3"
cp -i -- "$pi3_export"/{result.ply,cameras.npz,manifest.json} "$scene/pi3/"
```

If you only have a PLY, prepare the camera archive and manifest first. For a raw cloud, estimate the similarity transform using corresponding Pi3X and calibrated DSLR camera poses. Use the calibrated dataset poses for `input_c2w`. From `SCENE_ID/pi3/`, run `sha256sum result.ply cameras.npz` on the final files when filling in the manifest. Pass the **scene root** to the launcher. [NPZ fields and complete manifest example](docs/scene_inputs.md)

<a name="configure-codex"></a>

### Configure Codex

Both Docker and native installations include the Codex CLI. GAMES uses Codex for visual review, reference image generation, procedural modeling and scene refinement.

On the first run, follow the terminal prompts to **sign in with ChatGPT** using device code authentication. Subsequent runs reuse your login.

Your account must have access to the required models and image generation. Selected observations and scene evidence are sent to OpenAI. [Codex authentication](https://developers.openai.com/codex/auth/)

### Run a reconstruction

```bash
scene=/absolute/path/to/SCENE_ID
```

| Installation | Full reconstruction |
| --- | --- |
| Docker | `./docker/run.sh "$scene"` |
| Native | `./native/run.sh "$scene"` |

While reconstruction runs, [start the viewer](#intermediate-results) in a second terminal and open <http://127.0.0.1:8765/> on the same machine.

Each launcher runs scene parsing (Boxer, SAM 3 and SpatialLM), asset initialization (TRELLIS.2, Orient Anything V2 and DINOv3), then all five refinement steps. Set `appearance_refinement.max_rounds` in `games.json` to adjust the **material and lighting budget (default 5 rounds total, including calibration)**. Refinement can finish earlier if the review finds no further work.

Both launchers accept the same stage options. For example, resume interrupted parsing, or run appearance refinement on a room that has completed contact correction:

```bash
./native/run.sh "$scene" --stage scene_parsing --resume
./docker/run.sh "$scene" --stage scene_refinement --refine appearance
```

Use the original inputs, configuration and output root when resuming. Select the interrupted stage or individual refinement step with `--resume`. Use `--viewnum K` to select up to K training views (default 180), and `--output-root DIR` to choose an output directory. [Parsing](docs/scene_parsing.md) · [Initialization](docs/scene_initialization.md) · [Refinement and checkpoints](docs/scene_refinement.md)

<a name="results"></a>

## 🖼️ Results

The final scene is in `outputs/<scene-id>/scene_refinement/`.

| Artifact | What you can edit |
| --- | --- |
| `room.blend` | The assembled room in Blender |
| `room/Room.py` | The script that assembles the room |
| `room/Objects/` | Individual object assets |

<a name="intermediate-results"></a>

### View intermediate results

While reconstruction runs, open a second terminal and start the viewer from the checkout root. Point it to the same output root used for reconstruction (default `outputs`). Open <http://127.0.0.1:8765/> on the same machine, choose a scene, and refresh the page as new results are written. A scene appears once its output directory contains `manifest.json`.

| Stage | What to inspect | Files under `outputs/<scene-id>/` |
| --- | --- | --- |
| Scene parsing | Compare RGB images, projected depth, instance masks and object references in the viewer. Inspect wall and opening estimates or the object hierarchy on disk. | `scene_parsing/relations/layout.txt`, `scene_parsing/graph.json`, `scene_parsing/evidence/index.json` |
| Scene initialization | Check per-object generation status, preview the assembled room, or open the initial scene in Blender. | `scene_initialization/assets.json`, `scene_initialization/room_preview.png`, `scene_initialization/room.blend` |
| Scene refinement | Compare before/after views and review notes. Follow the preview index for each step, or open a saved step in Blender. Replace `<step>` with `background`, `objects`, `completion`, `contacts` or `appearance`. | `scene_refinement/previews/index.md`, `scene_refinement/checkpoints/<step>/room.blend` |

**Native viewer**

```bash
.envs/games/bin/games-view-scene outputs
```

**Docker viewer**

Use the image built by `./docker/setup.sh`. Mount the outputs and input scene at their original absolute paths so the viewer can load the photographs. To inspect multiple scenes, mount each input scene you want to view.

```bash
scene=$(realpath "$scene")
output_dir=$(realpath "${GAMES_OUTPUTS:-outputs}")
image=${GAMES_IMAGE:-games:local-$(git rev-parse --short=12 HEAD)}
docker run --rm --network host --user "$(id -u):$(id -g)" \
  -v "$output_dir:$output_dir:ro" -v "$scene:$scene:ro" \
  "$image" games-view-scene "$output_dir"
```


<a name="citation"></a>

## 📖 Citation

If you find this work useful, please cite:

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

## 🙏 Acknowledgments

We thank [LiteReality-Agent](https://github.com/LiteReality/LiteReality-Agent/) for their wonderful work and open-source repositories. GAMES also builds on [Boxer](https://github.com/facebookresearch/boxer), [SAM 3](https://github.com/facebookresearch/sam3), [SpatialLM](https://github.com/manycore-research/SpatialLM), [TRELLIS.2](https://github.com/microsoft/TRELLIS.2), [DINOv3](https://github.com/facebookresearch/dinov3) and [Orient Anything V2](https://github.com/SpatialVision/Orient-Anything-V2).

<a name="license"></a>

## 📄 License

Our code is released under the [Apache License 2.0](LICENSE). Third-party code, model weights and datasets are subject to their respective licenses as detailed in [NOTICE](NOTICE).

# Scene initialization

Start with a completed [scene parsing](scene_parsing.md) run. Initialization builds the selected assets, aligns their orientations and assembles an editable Blender scene.

## Install model workers

The [native installer](../README.md#native-installation) includes TRELLIS.2, DINOv3 and Orient Anything V2 in `.envs/games`. Use `./native/run.sh /path/to/SCENE_ID --stage scene_initialization` to run this stage. The Conda instructions below are for a manual installation.

From the checkout root, with the main GAMES environment active, run the following in a Conda-enabled shell. Blender must be on `PATH`.

```bash
python -m pip install '.[initialization]'
(cd module/TRELLIS.2 && . ./setup.sh --new-env --basic --flash-attn --nvdiffrast --nvdiffrec --cumesh --o-voxel --flexgemm)
conda run -n trellis2 python -m pip install 'transformers==4.57.6'
conda create -y -n orianyv2 python=3.11
conda run -n orianyv2 python -m pip install -r module/Orient-Anything-V2/requirements.txt
```

Download the weights and set the following entries in `games.json`. Each worker needs CUDA-enabled PyTorch. To find its Python path, run `conda run -n trellis2 python -c 'import sys; print(sys.executable)'` and repeat for `orianyv2`.

| Entry | Python environment | Checkpoint |
| --- | --- | --- |
| `trellis2` | `trellis2` | [TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) directory with `pipeline.json` and `ckpts/`. Add `ss_dec_conv3d_16l8_fp16.json` and `ss_dec_conv3d_16l8_fp16.safetensors` from [TRELLIS-image-large](https://huggingface.co/microsoft/TRELLIS-image-large) to `ckpts/`. |
| `dinov3` | `trellis2` | [DINOv3 ViT-L/16](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) directory with model weights, model config and preprocessor config. |
| `orient_anything_v2` | `orianyv2` | [`rotmod_realrotaug_best.pt`](https://huggingface.co/Viglong/OriAnyV2_ckpt/tree/main/demo_ckpts) |

## Run and inspect

```bash
python src/run.py run /path/to/SCENE_ID --stage scene_initialization
```

Open `outputs/<scene-id>/scene_initialization/room.blend`. The assembly recipe is `room/Room.py`, and the individual assets are under `room/Objects/`. If a model fails, check its entry in `assets.json` and repeat the command with `--resume` to retry it and reuse completed assets. [Continue to scene refinement](scene_refinement.md)

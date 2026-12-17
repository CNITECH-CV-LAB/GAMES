# Scene parsing

Start with a prepared scene, the Boxer and SAM 3 weights, and a signed-in Codex CLI. [Scene inputs](scene_inputs.md) · [Detector weights](instance_segmentation.md#model-runtimes) · [Codex setup](../README.md#configure-codex)

## Set up SpatialLM once

The [native installer](../README.md#native-installation) includes SpatialLM in `.envs/games`. Use `./native/run.sh /path/to/SCENE_ID --stage scene_parsing` to run this stage. The Conda instructions below are for a manual installation.

From the checkout root, build the room-structure worker in a Conda shell. [Upstream installation](https://github.com/manycore-research/SpatialLM/tree/8913c44d84a450c53e9340b13317f8cf7144a738#installation)

```bash
conda create -y -n spatiallm python=3.11
conda activate spatiallm
conda install -y -c nvidia/label/cuda-12.4.0 cuda-toolkit conda-forge::sparsehash
(
  set -e
  cd module/SpatialLM
  python -m pip install poetry
  poetry config virtualenvs.create false --local
  poetry install
  poe install-sonata
)
python -c 'import sys; print(sys.executable)'
conda deactivate
source .envs/games/bin/activate
```

In `games.json`, set `spatiallm.python` to the printed Python path and `spatiallm.weights` to the directory containing the downloaded model. [SpatialLM 1.1 checkpoint](https://huggingface.co/manycore-research/SpatialLM1.1-Qwen-0.5B/tree/b3ae9ad7a8689bc130a242c7f922a8cc290c1b59)

## Run and inspect

```bash
python src/run.py run /path/to/SCENE_ID --stage scene_parsing --viewnum 180
```

`--viewnum K` selects up to K training views. To continue an interrupted run, repeat the command with `--resume`.

Under `outputs/<scene-id>/scene_parsing/`, open `graph.json` for the object hierarchy and `evidence/index.json` for the review decisions. Objects marked `ready` have reference images in `evidence/references/` and proceed to initialization. Browse the depth maps, masks, references and layout together in the [results viewer](../README.md#results).

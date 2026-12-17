# Instance segmentation

Scene parsing runs Boxer and SAM 3 automatically. Set up their weights once in the main GAMES environment. [Base installation](../README.md#installation)

## Model runtimes

- **Boxer.** Put the following files in `model_cpt/boxer/`, or set `boxer.checkpoints` in `games.json` to their directory. [Boxer weights](https://huggingface.co/facebook/boxer)

  `boxernet_hw960in2x6d768-c88128f8.ckpt`, `dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth`, `owlv2-base-patch16-ensemble.pt`

- **SAM 3.** Obtain model access and save `sam3.pt` in `model_cpt/sam3/`. If you use another location, set `sam3.checkpoint` in `games.json`. The base installation uses the pinned source in `module/sam3/`. [SAM 3 weights](https://huggingface.co/facebook/sam3/tree/3c879f39826c281e95690f02c7821c4de09afae7)

## Run segmentation on its own

From the checkout root, run this command on a [prepared scene](scene_inputs.md).

```bash
games-segment-instances /path/to/SCENE_ID --viewnum 180
```

Open `outputs/<scene-id>/scene_parsing/evidence/instances/`. Use `segmentation.jpg` to inspect image masks and `scene.ply` to inspect the fused instances in 3D. The object IDs, labels and boxes are listed in `manifest.json`.

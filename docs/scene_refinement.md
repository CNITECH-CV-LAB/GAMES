# Scene refinement

Start with an assembled [initial scene](scene_initialization.md). From the checkout root, run all five refinement steps:

```bash
scene=/path/to/SCENE_ID
python src/run.py run "$scene" --stage scene_refinement --refine all
```

For an individual step, use its name below with `--refine`.

| Step | What changes |
| --- | --- |
| `background` | Fits the room shell and openings to the observations. |
| `objects` | Refines individual assets in parent-to-child order. |
| `completion` | Adds missing objects supported by the observations. |
| `contacts` | Adjusts placement to reduce gaps and intersections. |
| `appearance` | Fits materials and lighting against the photographs. |

Open **`outputs/<scene-id>/scene_refinement/room.blend`** for the latest adopted room. Its editable recipe is `room/Room.py`. Inspect the before/after views and review notes in the [results viewer](../README.md#results) or open `scene_refinement/previews/index.md` in the scene’s output directory.

## Checkpoints and restarting

To continue after an interruption, select the interrupted step with `--refine` and add `--resume`. Keep the same inputs, output root and settings, then run the remaining steps in order. For example:

```bash
python src/run.py run "$scene" --stage scene_refinement --refine appearance --resume
```

An interrupted appearance pass restarts from contact correction. To try a different appearance run while keeping the original result, start from an adopted contacts checkpoint in a new output root:

```bash
python src/run.py run "$scene" --stage scene_refinement --refine appearance \
  --from-checkpoint "outputs/$(basename "$scene")/scene_refinement/checkpoints/contacts" \
  --output-root /path/to/new-outputs
```

## Refinement settings

Adjust these limits in [games.json](../games.json) before starting a run.

| Setting | Controls |
| --- | --- |
| `background_refinement.max_edit_rounds` | Maximum background edits. |
| `object_refinement.procedural_max_edit_rounds` | Editing passes per procedural asset. |
| `object_refinement.mesh_max_trials` | Maximum deformation trials per mesh asset. |
| `object_refinement.workers` | Number of independent objects refined concurrently. |
| `object_completion.extra_views` | Additional training views used to look for missing objects. |
| `appearance_refinement.max_rounds` | Material and lighting round limit (1–5, default 5), including calibration. |

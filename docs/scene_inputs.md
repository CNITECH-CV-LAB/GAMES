# Prepare a ScanNet++ scene

Use the undistorted DSLR images and their matching calibration. Keep the official train/test split. [ScanNet++ DSLR tools](https://github.com/scannetpp/scannetpp/tree/ca34aaf17cddfa0bf13446b581b5aa9c54e34540/dslr)

```text
SCENE_ID/
  dslr/
    train_test_lists.json
    nerfstudio/transforms_undistorted.json
    resized_undistorted_images/
  pi3/
    result.ply
    cameras.npz
    manifest.json
```

1. Store your **colored** point cloud in `pi3/result.ply`. The upstream reconstruction can use its own set of views.
2. Save the arrays below in `pi3/cameras.npz`. At least one camera name must match a calibrated DSLR frame.
3. Create `pi3/manifest.json` using the example below. Replace the scene ID, vertex count and hashes with your values. Run `sha256sum pi3/result.ply pi3/cameras.npz` from the scene directory to get the hashes.

| NPZ array | Contents |
| --- | --- |
| `image_names` | N image filenames in pose order |
| `input_c2w` | N × 4 × 4 OpenCV camera-to-world poses in dataset coordinates |
| `prediction_to_dataset` | 4 × 4 model-to-dataset similarity transform, required for a raw Pi3X cloud |

```json
{
  "scene": "67d702f2e8",
  "input_images": "../dslr/resized_undistorted_images",
  "point_cloud": {
    "path": "result.ply",
    "vertices": 44061823,
    "coordinate_frame": "Pi3X model world",
    "sha256": "<PLY SHA-256>"
  },
  "cameras": {
    "path": "cameras.npz",
    "convention": "OpenCV camera-to-world",
    "sha256": "<NPZ SHA-256>"
  }
}
```

For a cloud already aligned to the dataset, set `coordinate_frame` to `"dataset world"` and use that PLY’s count and hash. GAMES projects the cloud into the selected training cameras and generates depth at RGB resolution. [Run scene parsing](scene_parsing.md)

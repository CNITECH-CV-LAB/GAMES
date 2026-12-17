"""Serve the orientation predictor or dense feature encoder inside its configured GPU environment."""

import argparse
import json
import sys
from collections import OrderedDict
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from PIL import Image


def compare_dense_patches(
    reference, rendered, render_valid, reference_valid, radius=2, trim_fraction=0.8
):
    """Match normalized features in a radius-two neighborhood using rendered alpha and camera crop bounds."""
    if reference.shape != rendered.shape or reference.ndim != 3:
        raise ValueError("Expected feature maps with identical (H,W,D) shape")
    height, width, _ = reference.shape
    scores = []
    for y, x in np.argwhere(render_valid):
        y0, y1 = max(0, y - radius), min(height, y + radius + 1)
        x0, x1 = max(0, x - radius), min(width, x + radius + 1)
        valid = reference_valid[y0:y1, x0:x1]
        if not valid.any():
            continue
        dots = reference[y0:y1, x0:x1] @ rendered[y, x]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        penalty = 0.05 * np.hypot(yy - y, xx - x) / max(radius, 1)
        scores.append(float(np.max((dots - penalty)[valid])))
    if len(scores) < 8:
        return {
            "available": False,
            "reason": "insufficient_render_foreground_patches",
            "matched_patches": len(scores),
        }
    count = max(8, int(len(scores) * trim_fraction))
    best = np.sort(scores)[-count:]
    return {
        "available": True,
        "distance": float(1 - np.mean(best)),
        "matched_patches": len(scores),
        "retained_patches": count,
        "source": "local_dinov3_patch_cosine_with_render_alpha_and_bbox_validity",
        "radius_patches": radius,
        "trim_fraction": trim_fraction,
    }


def serve_features(model_path, size):
    """Load local DINOv3 once and score a stream of fixed-view render/observation pairs."""
    import torch
    from transformers import AutoModel

    if size % 16:
        raise ValueError("DINO input size must be divisible by 16")
    torch.set_num_threads(4)
    model = AutoModel.from_pretrained(model_path, local_files_only=True).eval().to("cuda")
    preprocessing = json.loads((Path(model_path) / "preprocessor_config.json").read_text())
    mean = torch.tensor(preprocessing["image_mean"], device="cuda")[:, None, None]
    std = torch.tensor(preprocessing["image_std"], device="cuda")[:, None, None]
    cache = OrderedDict()

    def extract(path):
        if path not in cache:
            with Image.open(path) as image:
                pixels = np.asarray(
                    image.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
                ).copy()
            tensor = torch.from_numpy(pixels).permute(2, 0, 1).to("cuda", dtype=torch.float32) / 255
            with torch.inference_mode():
                output = model(pixel_values=((tensor - mean) / std)[None]).last_hidden_state
                patches = output[0, 1 + model.config.num_register_tokens :]
                patches = torch.nn.functional.normalize(patches.float(), dim=-1)
            count = size // model.config.patch_size
            cache[path] = patches.reshape(count, count, -1).cpu().numpy()
            if len(cache) > 128:
                cache.popitem(last=False)
        cache.move_to_end(path)
        return cache[path]

    for line in sys.stdin:
        try:
            request = json.loads(line)
            ref, render, alpha = request["images"]
            first, second = extract(ref), extract(render)
            height, width = first.shape[:2]
            with Image.open(alpha) as mask:
                render_valid = np.asarray(mask.resize((width, height), Image.Resampling.BOX)) > 220
            with Image.open(ref) as reference_image:
                original_size = reference_image.size
            yy, xx = np.mgrid[:height, :width]
            xx, yy = (xx + 0.5) * original_size[0] / width, (yy + 0.5) * original_size[1] / height
            left, top, right, bottom = request["reference_bounds"]
            ref_valid = (xx >= left) & (xx < right) & (yy >= top) & (yy < bottom)
            result = compare_dense_patches(
                first, second, render_valid, ref_valid, request["radius"], request["trim_fraction"]
            )
            print(json.dumps(result), flush=True)
        except Exception as error:
            print(json.dumps({"error": str(error)}), flush=True)


def orientation_modules(source):
    """Resolve Orient Anything's utils package inside its dedicated worker process."""
    source = Path(source).resolve()
    sys.path.insert(0, str(source))
    import utils

    utils.__path__ = [str(source / "utils"), *utils.__path__]
    from utils.app_utils import inf_single_batch, preprocess_images
    from vision_tower import VGGT_OriAny_Ref

    return VGGT_OriAny_Ref, inf_single_batch, preprocess_images


def serve_rotations(source, checkpoint):
    """Predict rendered-to-observed relative angles with the official two-image model."""
    import torch

    VGGT_OriAny_Ref, inf_single_batch, preprocess_images = orientation_modules(source)
    if not torch.cuda.is_available():
        raise RuntimeError("Orient Anything V2 requires a CUDA device")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    model = VGGT_OriAny_Ref(out_dim=900, dtype=dtype, nopretrain=True)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval().cuda()
    for line in sys.stdin:
        try:
            paths = json.loads(line)["images"]
            if len(paths) != 2:
                raise ValueError("Expected the rendered crop followed by the observed crop")
            crops = []
            for path in paths:
                with Image.open(path) as image:
                    crops.append(preprocess_images([image.convert("RGB")], mode="pad"))
            with torch.inference_mode(), redirect_stdout(sys.stderr):
                result = inf_single_batch(model, torch.cat(crops).cuda()[None])

            def angles(prefix):
                return [
                    float(result[f"{prefix}_{axis}_pred"].reshape(-1)[0])
                    for axis in ("az", "el", "ro")
                ]

            record = {
                "angles_degrees": angles("rel"),
                "render_orientation_degrees": angles("ref"),
                "symmetry_order": int(result["ref_alpha_pred"].reshape(-1)[0]),
            }
        except Exception as error:
            record = {"error": f"{type(error).__name__}: {error}"}
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="model", required=True)
    oa = commands.add_parser("rotation")
    oa.add_argument("source", type=Path)
    oa.add_argument("checkpoint", type=Path)
    dino = commands.add_parser("feature")
    dino.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    if args.model == "rotation":
        serve_rotations(args.source, args.checkpoint)
    else:
        serve_features(args.checkpoint, 512)

"""Generate resumable SAM3 instance masks from Boxer/OWL bounding boxes."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sam3-root", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--rgbd-dir", required=True, type=Path)
    parser.add_argument("--detections", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "masks").mkdir(exist_ok=True)
    sys.path.insert(0, str(args.sam3_root))
    # Older local SAM3 imports setuptools' resource helper at module import time.
    try:
        import pkg_resources  # noqa: F401
    except ImportError:
        import types

        shim = types.ModuleType("pkg_resources")
        shim.resource_filename = lambda package, resource: str(
            args.sam3_root / package / resource
        )
        sys.modules["pkg_resources"] = shim

    import torch
    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    torch.set_num_threads(4)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("SAM3 requires the existing CUDA-capable sam3 environment")
    frames = json.loads((args.rgbd_dir / "frames.json").read_text())
    if args.max_frames:
        frames = frames[: args.max_frames]
    detections = {}
    with args.detections.open() as file:
        for row in csv.DictReader(file):
            detections.setdefault(int(row["time_ns"]), []).append(row)
    print("Loading local SAM3 checkpoint...", flush=True)
    model = build_sam3_image_model(
        checkpoint_path=str(args.checkpoint),
        load_from_HF=False,
        bpe_path=str(args.sam3_root / "sam3/assets/bpe_simple_vocab_16e6.txt.gz"),
        device=args.device,
        enable_inst_interactivity=True,
        compile=False,
    )
    processor = Sam3Processor(model, device=args.device)
    started = time.monotonic()
    processed = 0
    status = {"state": "running", "completed_frames": 0, "total_frames": len(frames)}
    for frame in frames:
        index = int(frame["frame_index"])
        destination = args.output / "masks" / f"frame_{index:05d}.npz"
        if destination.exists():
            # Validate before resuming; an interrupted write must not be skipped.
            with np.load(destination) as cache:
                assert int(cache["frame_index"]) == index
            processed += 1
            continue
        image_path = (
            args.rgbd_dir / "image" / frame["capture_image"]
            if frame.get("capture_image")
            else args.rgbd_dir / frame["image"]
        )
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        rows = detections.get(index * 100_000_000, [])
        boxes = np.array(
            [
                [
                    float(row["x1"]) * width / int(row["img_width"]),
                    float(row["y1"]) * height / int(row["img_height"]),
                    float(row["x2"]) * width / int(row["img_width"]),
                    float(row["y2"]) * height / int(row["img_height"]),
                ]
                for row in rows
            ],
            dtype=np.float32,
        ).reshape(-1, 4)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width - 1)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height - 1)
        masks, qualities = [], []
        with torch.inference_mode(), torch.autocast(args.device, dtype=torch.bfloat16):
            state = processor.set_image(image)
            for offset in range(0, len(boxes), args.batch_size):
                result, quality, _ = model.predict_inst(
                    state,
                    box=boxes[offset : offset + args.batch_size],
                    multimask_output=False,
                )
                result = np.asarray(result)
                if result.ndim == 4:
                    result = result[:, 0]
                if result.ndim == 2:
                    result = result[None]
                masks.extend(result.astype(bool))
                qualities.extend(np.asarray(quality).reshape(-1).tolist())
            del state
        masks = np.stack(masks) if masks else np.zeros((0, height, width), dtype=bool)
        assert masks.shape == (len(rows), height, width), masks.shape
        # Crop to a small expansion of the prompt to reject masks spilling into
        # unrelated image regions; the mask still supplies the actual boundary.
        for i, (x0, y0, x1, y1) in enumerate(boxes):
            pad_x, pad_y = max(4, (x1 - x0) * 0.05), max(4, (y1 - y0) * 0.05)
            crop = np.zeros((height, width), dtype=bool)
            crop[
                max(0, int(y0 - pad_y)) : min(height, int(y1 + pad_y) + 1),
                max(0, int(x0 - pad_x)) : min(width, int(x1 + pad_x) + 1),
            ] = True
            masks[i] &= crop
        temporary = destination.with_suffix(".tmp.npz")
        np.savez_compressed(
            temporary,
            frame_index=index,
            height=height,
            width=width,
            masks_packed=np.packbits(masks.reshape(len(rows), height * width), axis=1),
            boxes=boxes,
            scores=np.asarray(qualities, dtype=np.float32),
            labels=np.asarray([row["name"] for row in rows]),
            detection_scores=np.asarray(
                [float(row["prob"]) for row in rows], dtype=np.float32
            ),
        )
        temporary.replace(destination)
        processed += 1
        status = {
            "state": "running",
            "completed_frames": processed,
            "total_frames": len(frames),
            "last_source_frame": index,
            "elapsed_seconds": round(time.monotonic() - started, 1),
        }
        (args.output / "sam3_status.json").write_text(
            json.dumps(status, indent=2) + "\n"
        )
        print(
            f"{processed}/{len(frames)} frame={index} masks={len(rows)} "
            f"median_quality={np.median(qualities):.3f}",
            flush=True,
        )
    status.update(
        state="complete",
        completed_frames=processed,
        total_frames=len(frames),
        elapsed_seconds=round(time.monotonic() - started, 1),
        checkpoint=str(args.checkpoint),
        sam3_root=str(args.sam3_root),
    )
    (args.output / "sam3_status.json").write_text(json.dumps(status, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Generate textured object meshes in the configured TRELLIS.2 CUDA environment."""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def prepare_pipeline_config(checkpoint: Path, dinov3: Path, directory: Path) -> None:
    """Resolve every model to local JSON/weights pairs without modifying a model snapshot."""
    document = json.loads((checkpoint / "pipeline.json").read_text())
    settings = document["args"]
    if settings["image_cond_model"]["name"] != "DinoV3FeatureExtractor":
        raise ValueError("Expected a DINOv3-conditioned TRELLIS.2 checkpoint")
    for required in ("config.json", "model.safetensors"):
        if not (dinov3 / required).is_file():
            raise FileNotFoundError(dinov3 / required)
    settings["image_cond_model"]["args"]["model_name"] = str(dinov3.resolve())
    for role, name in settings["models"].items():
        # The sparse decoder is shipped separately by Microsoft. Keep its pair in ckpts/.
        stem = checkpoint / "ckpts" / Path(name).name
        for suffix in (".json", ".safetensors"):
            if not stem.with_suffix(suffix).is_file():
                raise FileNotFoundError(
                    f"Missing trellis2.checkpoint component {role}: {stem}{suffix}"
                )
        settings["models"][role] = "ckpts/" + stem.name
    (directory / "ckpts").symlink_to((checkpoint / "ckpts").resolve(), target_is_directory=True)
    (directory / "pipeline.json").write_text(json.dumps(document))


class ReferenceMask:
    """Use the alpha channel of isolated references, or recover it from the black background."""

    def __init__(self, **kwargs):
        pass

    def to(self, *args, **kwargs):
        return self

    cpu = cuda = to

    def __call__(self, image):
        import numpy as np
        from PIL import Image

        pixels = np.array(image.convert("RGBA"))
        if pixels[:, :, 3].min() >= 250:
            pixels[:, :, 3] = np.any(pixels[:, :, :3] > 12, axis=2).astype(np.uint8) * 255
        return Image.fromarray(pixels)


def generate_assets(request: dict) -> None:
    """Load the pinned model once, then publish each verified GLB independently."""
    source = Path(request["source"])
    if not (source / "trellis2/__init__.py").is_file():
        raise FileNotFoundError(f"Missing trellis2.source: {source}")
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("ATTN_BACKEND", "sdpa")
    os.environ.setdefault("SPARSE_ATTN_BACKEND", "xformers")
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(source.resolve()))
    import o_voxel
    import torch
    from PIL import Image
    from trellis2.pipelines import Trellis2ImageTo3DPipeline, rembg

    rembg.BiRefNet = ReferenceMask
    torch.backends.cudnn.enabled = False
    with TemporaryDirectory(prefix="games-trellis-") as tmp:
        directory = Path(tmp)
        prepare_pipeline_config(
            Path(request["checkpoint"]), Path(request["dinov3_checkpoint"]), directory
        )
        pipeline = Trellis2ImageTo3DPipeline.from_pretrained(str(directory))
    encoder = pipeline.image_cond_model.model
    if not hasattr(encoder, "layer"):
        # The historical extractor uses the nested blocks on newer Transformers releases.
        # Avoid registering a second copy of the child module in the state dictionary.
        object.__setattr__(encoder, "layer", encoder.model.layer)
    pipeline.cuda()
    errors = []

    def report(action, oid, detail=""):
        print("GAMES_ASSET " + json.dumps([action, oid, detail]), flush=True)

    for job in request["objects"]:
        report("start", job["id"])
        output = Path(job["model"])
        output.parent.mkdir(parents=True, exist_ok=True)
        try:
            with Image.open(job["reference"]) as source_image:
                image = source_image.convert("RGBA")
            torch.manual_seed(42)
            mesh = pipeline.run(image, seed=42, pipeline_type="1024_cascade")[0]
            mesh.simplify(16777216)
            asset = o_voxel.postprocess.to_glb(
                vertices=mesh.vertices,
                faces=mesh.faces,
                attr_volume=mesh.attrs,
                coords=mesh.coords,
                attr_layout=mesh.layout,
                voxel_size=mesh.voxel_size,
                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                decimation_target=50000,
                texture_size=4096,
                remesh=True,
                remesh_band=1,
                remesh_project=0,
                verbose=False,
            )
            with TemporaryDirectory(dir=output.parent) as staging:
                glb = Path(staging) / "model.glb"
                asset.export(str(glb), extension_webp=False)
                with glb.open("rb") as stream:
                    header = stream.read(12)
                if (
                    header[:8] != b"glTF\x02\x00\x00\x00"
                    or int.from_bytes(header[8:], "little") != glb.stat().st_size
                ):
                    raise ValueError("Invalid GLB export")
                glb.replace(output)
            report("ready", job["id"])
        except Exception as error:
            detail = f"{type(error).__name__}: {error}"
            report("error", job["id"], detail)
            errors.append(f"{job['id']}: {detail}")
    if errors:
        raise RuntimeError("TRELLIS asset generation failed: " + ", ".join(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    generate_assets(json.loads(parser.parse_args().request.read_text()))

"""Exercise the GPU runtimes and the nested agent sandbox before downloading weights."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args, cwd=ROOT, env=None):
    subprocess.run(args, cwd=cwd, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single-env", action="store_true", help="Check the native Python environment")
    single = parser.parse_args().single_env
    spatial = trellis = orientation = Path(sys.executable)
    spatial_env = None
    orientation_check = "from vision_tower import VGGT_OriAny_Ref; from utils.app_utils import inf_single_batch"
    if single:
        from utils.load_model_config import spatiallm_environment

        spatial_env = spatiallm_environment(spatial)
        assert spatial_env, "SpatialLM compatibility packages are missing. Run native/setup.sh."
        orientation_check = (
            "from scene_initialization.infer_orientation_evidence import orientation_modules; "
            "orientation_modules('.')"
        )
        run(sys.executable, "-c", """
import torch, transformers
from transformers import DINOv3ViTModel
assert torch.__version__ == '2.7.0+cu126' and transformers.__version__ == '4.57.6'
""")
        run(spatial, "-c", """
import tokenizers, transformers
assert transformers.__version__ == '4.46.1' and tokenizers.__version__ == '0.20.3'
""", env=spatial_env)
    else:
        spatial = ROOT / ".envs/spatiallm/bin/python"
        trellis = ROOT / ".envs/trellis2/bin/python"
        orientation = ROOT / ".envs/orientation/bin/python"
    run(sys.executable, "-c", """
import torch
from sam3.model_builder import build_sam3_image_model
assert torch.cuda.is_available(), "Main PyTorch environment cannot access CUDA"
print(torch.cuda.get_device_name(), torch.ones(1, device="cuda").item(), flush=True)
""")
    run(spatial, "-c", """
import flash_attn, torch, torch_scatter
from spatiallm.model.sonata_encoder import Sonata
assert torch.ones(1, device="cuda").item() == 1
""", cwd=ROOT / "module/SpatialLM", env=spatial_env)
    run(trellis, "-c", """
import os
os.environ.update(ATTN_BACKEND="sdpa", SPARSE_ATTN_BACKEND="xformers")
import torch, xformers.ops, o_voxel, cumesh
from trellis2.pipelines import Trellis2ImageTo3DPipeline
assert torch.ones(1, device="cuda").item() == 1
""", cwd=ROOT / "module/TRELLIS.2")
    run(orientation, "-c", orientation_check, cwd=ROOT / "module/Orient-Anything-V2")
    run("blender", "--background", "--factory-startup", "--python-exit-code", "1",
        "--python-expr", """
import bpy, json
from pathlib import Path
device = json.loads(Path("games.json").read_text())["appearance_refinement"]["render_device"]
if device != "CPU":
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = device
    prefs.get_devices()
    assert any(d.type == device for d in prefs.devices), f"Cycles device {device} unavailable"
print("Blender", bpy.app.version_string, device)
""")
    try:
        run("codex", "sandbox", "--", "/bin/true")
    except subprocess.CalledProcessError:
        sys.exit("Codex could not start its Linux sandbox. See the host requirements for your installation in README.md.")
    print("GPU, worker imports, Blender and Codex sandbox checks passed.")


if __name__ == "__main__":
    main()

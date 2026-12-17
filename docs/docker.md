# Run GAMES in Docker

Start with the [Docker host requirements](../README.md#installation) and a [prepared ScanNet++ scene](scene_inputs.md). The launcher uses Docker Engine directly. Run from a local checkout as your normal Linux user.

```bash
git clone https://github.com/CNITECH-CV-LAB/GAMES.git
cd GAMES
```

| Command | Result |
| --- | --- |
| `./docker/setup.sh` | Check GPU access in Docker and build the environment from source. Run this before preparing scene data or logging in. |
| `./docker/run.sh build` | Build the environment from the checkout and its pinned submodules. Print the local image ID and size. |
| `./docker/run.sh check` | Check CUDA in each worker, load the native extensions, start Blender and exercise the Codex sandbox. |
| `./docker/run.sh check-sandbox` | Test whether Codex can start its sandbox in the selected GPU runtime. Requires no weights, account login or scene data. |
| `./docker/run.sh weights` | Download or verify only the inference weights. |
| `./docker/run.sh /path/to/SCENE_ID` | Prepare the environment and weights and run all three stages. Write the final room to `outputs/<scene-id>/scene_refinement/room.blend`. |

### Build a stage through a proxy

```bash
./docker/run.sh build --target trellis-worker --proxy http://192.168.1.10:7890
./docker/run.sh build --proxy http://192.168.1.10:7890
```

The first command builds the TRELLIS.2 and orientation environment. The second builds the release image using cached layers. Run `./docker/run.sh build --help` to list targets. To reuse an existing proxy setting, pass `GAMES_BUILD_PROXY="$HTTPS_PROXY"` in the environment. This also applies to the automatic build on first use. Set `GAMES_BUILD_NO_PROXY` to override the standard `NO_PROXY` exclusions.

Replace the example IP and port with your proxy address. Both host Git and the Docker build containers must be able to reach it. The launcher supplies Docker's predefined HTTP(S) proxy arguments during the build. Pulling the NVIDIA base images uses the Docker daemon's own proxy configuration. [Docker build proxies](https://docs.docker.com/build/building/variables/#proxy-arguments) · [Docker daemon proxy](https://docs.docker.com/engine/daemon/proxy/)

### First run

1. The scene launcher tests the Codex sandbox at startup. To run only this check, use `./docker/run.sh check-sandbox`. On the supported Ubuntu host described below, the launcher can configure the project profile. On managed hosts, use the runtime or profiles supplied by the administrator via `GAMES_DOCKER_RUNTIME`, `GAMES_SECCOMP_PROFILE` and `GAMES_APPARMOR_PROFILE`. [Codex Linux sandbox](https://developers.openai.com/codex/concepts/sandboxing)
2. Request access to [SAM 3](https://huggingface.co/facebook/sam3) and [DINOv3](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) on Hugging Face and export a read token as `HF_TOKEN` for the initial download. Only the weight downloader receives that token. If the target host cannot reach Hugging Face, run `./docker/run.sh weights` on a connected machine and copy its `model_cpt/` directory to the target. The launcher verifies those files locally. [Third-party notices](../NOTICE)
3. Run `./docker/run.sh /path/to/SCENE_ID` in a terminal. The first run prompts for ChatGPT device login. Later runs reuse the container's dedicated login directory. Reconstruction needs network access to Codex and an account with access to the configured models and image generation.

#### Enable the Codex sandbox on a local Ubuntu Docker 26.1.3 host

Codex uses a nested Linux sandbox when it runs tools inside Docker. GAMES first tests the default Docker policy. On x86-64 Ubuntu 20.04 with local Docker Engine 26.1.3, if the default policy blocks the required namespaces, the launcher tries the bundled profiles. If the project AppArmor profile needs loading, the launcher prompts for `sudo` once, installs it in `/etc/apparmor.d/games-codex` for subsequent boots and verifies that the sandbox starts. Reconstruction runs as your ordinary user. [Ubuntu AppArmor guide](https://ubuntu.com/server/docs/how-to/security/apparmor/)

For an unattended run, complete this interactive setup first with `./docker/run.sh check-sandbox`. To use a runtime proxy, set `GAMES_RUN_PROXY` to an HTTP(S) proxy address reachable from the container. A loopback address inside the container refers to the container itself.

The seccomp file extends the upstream 26.1.3 default with the namespace and mount calls used by bubblewrap. The AppArmor profile restricts its mount targets to the operations used to construct a private root. Re-evaluate these profiles when changing Docker or Codex versions. [Moby seccomp baseline](https://github.com/moby/moby/blob/v26.1.3/profiles/seccomp/default.json) · [Moby AppArmor baseline](https://github.com/moby/moby/blob/v26.1.3/profiles/apparmor/template.go)

The build compiles the CUDA extensions ahead of time and can take considerably longer than loading a prebuilt image. The final image retains a C++ compiler for depth projection and runtime kernels. It omits the CUDA development toolkit, package download caches and model weights. TRELLIS.2 and orientation share a PyTorch environment. The main runtime and SpatialLM use their own PyTorch versions.

### Try the smaller PyTorch 2.7 image

```bash
GAMES_VARIANT=torch27 ./docker/run.sh /path/to/SCENE_ID
```

This selects a separate image that shares one copy of PyTorch 2.7.0 with CUDA 12.6 across SAM 3, SpatialLM, TRELLIS.2 and orientation. Each worker keeps its own compatible Python packages. The launcher loads `dist/games-torch27-<revision>.tar.gz` when supplied or builds the image automatically. Weights and host requirements are the same as for the default image. To build it separately through a proxy, use `./docker/run.sh build --target torch27 --proxy http://192.168.1.10:7890`.

Use the default image when reproducing earlier results. The experimental archive is 5.37 GiB (12.0 GiB installed), compared with 10.59 GiB (21.6 GiB installed) for the default. Both use the same external weight cache. The following comparisons used the same weights and inputs on an RTX 4090.

| Component | Observed difference from the default image |
| --- | --- |
| SAM 3 and DINOv3 | The box-prompted mask, confidence score and DINOv3 patch-matching result matched exactly on the test images. |
| SpatialLM | All eight walls and both doors matched for one scene. One window center differed by 10 cm between the two three-window layouts. Repeating the default image with the same seed also produced a two-window layout. |
| Orient Anything V2 | The relative azimuth changed from 14° to 23° on the same image pair. |
| TRELLIS.2 | Both environments exported textured GLBs with seed 42. Across three fixed Blender views, silhouette IoU was 0.9986–1.0000 on a cube and 0.9533–0.9788 on the upstream `T.png` example. Two default runs on `T.png` scored 0.9917–0.9932. Mean absolute RGB difference on their overlapping foreground pixels was 6.7–6.8 out of 255, compared with 25.8–28.2 across versions. |

The native installer uses the same PyTorch build in one virtual environment. In an offline RTX 4090 test with the compiled packages in that environment, SpatialLM's layout, the SAM 3 mask and score, the DINOv3 match and the orientation prediction all matched the PyTorch 2.7 image on the test inputs. TRELLIS.2 exported a textured cube with 49,379 triangles. Its silhouette IoU against the default Docker cube was 0.9980–1.0000 over the same three Blender views.

### Storage and repeat runs

| Host setting | Default | Contents |
| --- | --- | --- |
| `GAMES_WEIGHTS` | `model_cpt/` in the checkout | 34 pinned inference files, 26.4 GiB in total. The downloader verifies local file digests on every run and resumes interrupted transfers. |
| `GAMES_OUTPUTS` | `outputs/` in the checkout | Scene artifacts and checkpoints owned by the invoking user. |
| `GAMES_STATE` | `${XDG_DATA_HOME:-$HOME/.local/share}/games-docker` | Private Codex login, session state and runtime caches. |

Allow additional disk space for the image, intermediate build layers and scene outputs. Scene inputs and weights are mounted read-only during reconstruction. Scene and output directories retain their absolute host paths inside the container so saved manifests and restart commands resolve consistently. Use the same paths for later runs. For example, resume an interrupted appearance step with its original settings.

```bash
./docker/run.sh /path/to/SCENE_ID --stage scene_refinement --refine appearance --resume
```

### Share a prebuilt environment

The launcher tags a local image with the checkout's Git commit. After editing code or the Dockerfile without making a commit, run `./docker/run.sh build` to refresh that tag. To distribute the environment internally, save the image from the checkout used for the build.

```bash
./docker/run.sh build
revision=$(git rev-parse --short=12 HEAD)
mkdir -p dist
docker save "games:local-$revision" | gzip > "dist/games-$revision.tar.gz"
```

On another machine, place the archive in `dist/` in the matching checkout. The normal run command loads it automatically when the image is missing.

```bash
./docker/run.sh /path/to/SCENE_ID
```

If your team publishes to a registry, set `GAMES_IMAGE` to its immutable `registry/repository@sha256:…` reference. The launcher pulls it automatically. For comparable runs, share the same archive or registry digest and record the commit, `games.json` and scene manifest. Each worker records its installed packages in `/opt/games/.envs/<worker>/installed.txt`. Rebuilding later can resolve different transitive dependencies. Hosted model updates and stochastic inference can also change the reconstruction.

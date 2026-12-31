# G1 Dex1 StoreCups with π0.5

This directory adapts Unitree's StoreCups demonstrations for upper-body imitation learning. Run the commands from the repository root with Python 3.12. Keep downloads under `artifacts/` and runs under `outputs/`.

## Compare existing checkpoints in simulation

To override automatic selection of the most recently completed training run, set one or more checkpoint names and paths in the [replay configuration](../../configs/experiments/g1_storecups_replay.yaml). Supply each complete per-step Orbax directory, including `params/` and `assets/g1_dex1_storecups/norm_stats.json`. On a new machine, follow the OpenPI and simulator setup below. Run from the repository root:

```bash
uv run python -m scripts.g1_storecups.replay --config configs/experiments/g1_storecups_replay.yaml
```

The first entry is the baseline. All selected policies run on the same seeded layouts. Keeping just one entry produces a single-policy report. The command prints the Markdown and HTML report paths under `outputs/g1_storecups-replay/`. [中文操作步骤](WORKFLOW.zh-CN.md#用已有-checkpoint-做闭环对比)

## Train and evaluate from demonstrations

Run the complete YAML-configured training and evaluation pipeline from the repository root:

```bash
uv run python -m scripts.g1_storecups.workflow --config configs/experiments/g1_storecups_pi05.yaml
```

The command prints the generated Markdown and HTML report paths. [中文流程与配置](WORKFLOW.zh-CN.md#一条命令生成报告)

The example YAML sets `training.gpus: all` so the trainer uses all GPUs visible to the process from the first update through the final update. Omit `training.gpus` for one GPU, or set it to a positive integer to request that many visible GPUs. The global batch size must be divisible by the training GPU count. After training, the workflow evaluates the final checkpoint on held-out demonstrations. With `bench.enabled: true` (default), it also compares pi05_base, the initialized step-0 snapshot and the final checkpoint in IsaacLab-Arena. Set it to false for training and offline evaluation only.

## Inputs

- [StoreCups](https://huggingface.co/datasets/unitreerobotics/G1_Dex1_StoreCups/tree/164f5260bf1a3c8885fc21304d6162beb98822f8), a LeRobot v3 dataset, Apache-2.0.
- The original [Physical Intelligence π0.5 base](https://github.com/Physical-Intelligence/openpi#base-models) at `gs://openpi-assets/checkpoints/pi05_base`. Use the complete Orbax directory.
- [OpenPI](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479) at commit `215abfb217dbac7d5f1273282331b9b1866c0479`.

The workflow fetches missing inputs using the YAML sources. Install the `hf` CLI if it must download the dataset. Keep the raw MP4s at their indexed paths after preparing the data. Install the RTX-enabled Arena image before running the workflow. [Simulator setup](../../examples/g1_storecups_arena/README.md#准备)

## Set up OpenPI

Install the pinned upstream checkout using its lockfile. MuJoCo 2.3.7 is an ALOHA simulator dependency. Skip it for this Python 3.12 offline training environment.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Physical-Intelligence/openpi.git artifacts/openpi-src
GIT_LFS_SKIP_SMUDGE=1 git -C artifacts/openpi-src checkout --detach 215abfb217dbac7d5f1273282331b9b1866c0479
GIT_LFS_SKIP_SMUDGE=1 uv sync --project artifacts/openpi-src --python 3.12 \
  --frozen --no-dev --no-install-package mujoco
uv pip install --python artifacts/openpi-src/.venv/bin/python tensorboard==2.20.0
```

Install the tokenizer under the cache of the selected OpenPI checkout. The CUDA 12.9 assembler supplied by the lockfile supports the RTX PRO 5000 Blackwell. The tokenizer is shared by training and inference.

```bash
export OPENPI_DATA_HOME="$PWD/artifacts/openpi-src/.cache"
export PATH="$PWD/artifacts/openpi-src/.venv/lib/python3.12/site-packages/nvidia/cuda_nvcc/bin:$PATH"
mkdir -p "$OPENPI_DATA_HOME/big_vision"
tokenizer="$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model"
curl --fail --location --retry 3 https://storage.googleapis.com/big_vision/paligemma_tokenizer.model \
  --output "$tokenizer.partial" &&
  printf '%s  %s\n' 8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6 "$tokenizer.partial" | sha256sum -c - &&
  mv "$tokenizer.partial" "$tokenizer"
```

Check GPU visibility, compiled BF16 computation and local tokenizer loading. On the verified host this used Python 3.12.3, JAX 0.5.3 and Flax 0.10.2.

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false artifacts/openpi-src/.venv/bin/python - <<'PY'
import jax
import jax.numpy as jnp
from openpi.models.tokenizer import PaligemmaTokenizer

devices = jax.devices()
assert devices and all(device.platform == "gpu" for device in devices), devices
x = jnp.ones((128, 128), dtype=jnp.bfloat16)
product = jax.jit(lambda a: a @ a.T)(x).block_until_ready()
assert float(product[0, 0]) == 128
tokens, mask = PaligemmaTokenizer(200).tokenize("Place the cups in the rack.")
assert len(tokens) == 200 and mask.any()
print(devices, jax.__version__)
PY
```

## Optional local runtime for the tested Blackwell host

On the tested host the loaded NVIDIA kernel module is 580.178.04. Extract its matching NVML library and the CUDA 12.9 build of NCCL into the project. The commands use NVIDIA's Ubuntu 24.04 x86-64 packages.

```bash
libs="$PWD/artifacts/g1-driver-libs"
mkdir -p "$libs"
repo=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64
curl -fL "$repo/libnvidia-compute-580_580.178.04-1ubuntu1_amd64.deb" -o "$libs/nvml.deb"
curl -fL "$repo/libnccl2_2.32.7-1+cuda12.9_amd64.deb" -o "$libs/nccl.deb"
echo "a35704837e1ff2ce1263f572ed59b51e2d58558dfe8cf3ac23bbf6e39f361f92  $libs/nvml.deb" | sha256sum -c - &&
  dpkg-deb --fsys-tarfile "$libs/nvml.deb" | tar xf - -C "$libs" --strip-components=4 ./usr/lib/x86_64-linux-gnu/libnvidia-ml.so.580.178.04
ln -sf libnvidia-ml.so.580.178.04 "$libs/libnvidia-ml.so.1"
echo "6374822e721678d8eae200c6a202c2d3cf78b9631ebe8b157dee96f6a6eaf5e4  $libs/nccl.deb" | sha256sum -c - &&
  dpkg-deb -x "$libs/nccl.deb" "$libs/nccl129"
```

The workflow detects this local communication runtime on the matching host. Other machines may use a system CUDA/NCCL installation. [Experiment configuration](../../configs/experiments/g1_storecups_pi05.yaml)

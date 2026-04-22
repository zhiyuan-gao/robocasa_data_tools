# RoboCasa Old Data Tools

This repo packages the scripts we used around old RoboCasa `v0.2` datasets:

- render `human_raw` into true `256x256` `human_im` files
- shard rendering jobs across GPUs
- extract RGB keyframes from `human_im`
- export 3-camera MP4 previews

The rendering path in this repo is intentionally **not** the official multiprocessing
`dataset_states_to_obs.py` launcher. In our tests that official path sometimes hung in the
worker / writer queue stage. The script here uses a **single-process sequential writer**
for better stability.

## Repo Layout

- `configs/task_names_24.txt`: 24-task old RoboCasa task list
- `configs/task_contact_signal_map.json`: recommended keyframe signal choice per task
- `configs/usable_demo_manifest_24tasks_20260419.json`: per-task usable demo list
- `configs/human_im_keyframe_mask_spec.json`: mask export spec for keyframe extraction
- `scripts/render_human_raw_subset_to_im_sequential.py`: stable renderer from `human_raw` to `human_im`
- `scripts/print_render_launch_commands.py`: prints shard launch commands
- `scripts/extract_human_im_keyframes.py`: extract RGB keyframes and masks from `human_im`
- `scripts/export_human_im_mp4.py`: export stitched 3-camera MP4 previews

## Requirements

This repo assumes you already have an old RoboCasa environment that can import:

- `robocasa`
- `robosuite`

You also need the usual Python packages used by RoboCasa plus:

- `h5py`
- `numpy`
- `imageio`
- `Pillow`

## Environment Setup

On a new machine, the important part is not this repo itself. The important part is that
old RoboCasa `v0.2` and its kitchen assets are installed and importable.

You should be able to run:

```bash
python -c "import robocasa, robosuite; print(robocasa.__file__); print(robosuite.__file__)"
```

If you want offscreen GPU rendering, set:

```bash
export MUJOCO_GL=egl
```

and optionally pin GPUs with:

```bash
export CUDA_VISIBLE_DEVICES=0
```

## Render 256x256 Data

Example single shard:

```bash
python scripts/render_human_raw_subset_to_im_sequential.py \
  --dataset-root /path/to/robocasa/datasets/v0.1/single_stage \
  --output-root /path/to/output/robocasa_human_im256 \
  --logfile /path/to/output_logs/shard_00.log \
  --num-shards 4 \
  --shard-index 0
```

To print 4 shard launch commands:

```bash
python scripts/print_render_launch_commands.py \
  --dataset-root /path/to/robocasa/datasets/v0.1/single_stage \
  --output-root /path/to/output/robocasa_human_im256 \
  --log-root /path/to/output/robocasa_human_im256_logs \
  --gpu-map 0,0,1,1 \
  --nohup
```

## Extract Keyframes

```bash
python scripts/extract_human_im_keyframes.py \
  --dataset-root /path/to/output/robocasa_human_im256 \
  --output-dir /path/to/keyframes_out
```

## Export MP4 Previews

```bash
python scripts/export_human_im_mp4.py \
  --dataset-root /path/to/output/robocasa_human_im256 \
  --output-dir /path/to/mp4_out
```

## Portability Notes

You can upload this repo to a new GitHub repository and run it on another machine, but
only if the other machine also has:

1. old RoboCasa `v0.2`
2. matching kitchen assets
3. MuJoCo / EGL rendering set up correctly
4. access to the raw datasets you point `--dataset-root` at

The scripts in this repo avoid hardcoded machine-specific dataset paths. The main machine
specific part is now just the command-line arguments you pass in.

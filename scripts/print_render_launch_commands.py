#!/usr/bin/env python3
import argparse
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_DIR = REPO_ROOT / "configs"
DEFAULT_SCRIPT = REPO_ROOT / "scripts" / "render_human_raw_subset_to_im_sequential.py"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Print shard launch commands for rendering RoboCasa human_raw subsets."
    )
    parser.add_argument("--script", default=str(DEFAULT_SCRIPT))
    parser.add_argument(
        "--manifest",
        default=str(DEFAULT_CONFIG_DIR / "usable_demo_manifest_24tasks_20260419.json"),
    )
    parser.add_argument(
        "--tasks-file",
        default=str(DEFAULT_CONFIG_DIR / "task_names_24.txt"),
    )
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--log-root", required=True)
    parser.add_argument("--filter-key", default="usable50_20260419")
    parser.add_argument("--per-task", type=int, default=50)
    parser.add_argument("--num-shards", type=int, default=4)
    parser.add_argument("--camera-height", type=int, default=256)
    parser.add_argument("--camera-width", type=int, default=256)
    parser.add_argument(
        "--gpu-map",
        default="0,0,1,1",
        help="Comma-separated physical GPU ids, one per shard.",
    )
    parser.add_argument(
        "--python",
        default="python",
        help="Python executable to print in the launch commands.",
    )
    parser.add_argument(
        "--nohup",
        action="store_true",
        help="Print nohup-wrapped background commands.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    gpu_map = [x.strip() for x in args.gpu_map.split(",") if x.strip()]
    if len(gpu_map) != args.num_shards:
        raise SystemExit("--gpu-map must provide exactly one GPU id per shard")

    output_root = Path(args.output_root).resolve()
    log_root = Path(args.log_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)

    for shard_index in range(args.num_shards):
        gpu = gpu_map[shard_index]
        logfile = log_root / f"shard_{shard_index:02d}.log"
        cmd = (
            f"CUDA_VISIBLE_DEVICES={gpu} MUJOCO_GL=egl "
            f"{args.python} {Path(args.script).resolve()} "
            f"--manifest {Path(args.manifest).resolve()} "
            f"--tasks-file {Path(args.tasks_file).resolve()} "
            f"--dataset-root {Path(args.dataset_root).resolve()} "
            f"--output-root {output_root} "
            f"--logfile {logfile} "
            f"--per-task {args.per_task} "
            f"--filter-key {args.filter_key} "
            f"--num-shards {args.num_shards} "
            f"--shard-index {shard_index} "
            f"--camera-height {args.camera_height} "
            f"--camera-width {args.camera_width}"
        )
        if args.nohup:
            wrapper = log_root / f"nohup_shard_{shard_index:02d}.out"
            cmd = f"nohup bash -lc '{cmd}' >{wrapper} 2>&1 &"
        print(cmd)


if __name__ == "__main__":
    main()

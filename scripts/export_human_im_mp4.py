import argparse
import csv
import os
from typing import Dict, List

import h5py
import imageio.v2 as imageio
import numpy as np

from extract_human_im_keyframes import CAM_KEYS, dataset_path_for_task, read_tasks, select_demo_key

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG_DIR = os.path.join(REPO_ROOT, "configs")


def build_frame(obs_grp, idx: int) -> np.ndarray:
    return np.concatenate([obs_grp[key][idx] for key in CAM_KEYS], axis=1)


def export_task_mp4(task: str, args) -> Dict[str, str]:
    dataset_path = dataset_path_for_task(args.dataset_root, task, args.dataset_glob)
    output_path = os.path.join(args.output_dir, f"{task}__{args.demo_key}__3cams.mp4")

    with h5py.File(dataset_path, "r") as f:
        demo_key = select_demo_key(f, args.demo_key)
        demo = f["data"][demo_key]
        obs = demo["obs"]
        num_frames = int(obs[CAM_KEYS[0]].shape[0])
        height = int(obs[CAM_KEYS[0]].shape[1])
        width = int(sum(int(obs[key].shape[2]) for key in CAM_KEYS))

        with imageio.get_writer(output_path, fps=args.fps) as writer:
            for idx in range(num_frames):
                writer.append_data(build_frame(obs, idx))

    row = {
        "task": task,
        "demo_key": demo_key,
        "num_frames": str(num_frames),
        "height": str(height),
        "width": str(width),
        "fps": str(args.fps),
        "dataset_path": dataset_path,
        "output_path": output_path,
    }
    print(row)
    return row


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export stitched 3-camera MP4 previews from RoboCasa human_im datasets."
    )
    parser.add_argument(
        "--dataset-root",
        required=True,
        help="Root directory containing human_im datasets.",
    )
    parser.add_argument(
        "--tasks-file",
        default=os.path.join(DEFAULT_CONFIG_DIR, "task_names_24.txt"),
        help="Optional text file with one task name per line.",
    )
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=None,
        help="Optional explicit task names.",
    )
    parser.add_argument(
        "--dataset-glob",
        default="demo_gentex_im*.hdf5",
        help="Filename glob used to locate human_im files under each task directory.",
    )
    parser.add_argument(
        "--demo-key",
        default="demo_1",
        help="Demo key to export. Falls back to the first demo if missing.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=20,
        help="Video frame rate.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to write MP4 files and summary.csv into.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    tasks = read_tasks(args)
    rows: List[Dict[str, str]] = []
    for task in tasks:
        rows.append(export_task_mp4(task, args))

    summary_path = os.path.join(args.output_dir, "summary.csv")
    with open(summary_path, "w", newline="") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=[
                "task",
                "demo_key",
                "num_frames",
                "height",
                "width",
                "fps",
                "dataset_path",
                "output_path",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote summary to {summary_path}")


if __name__ == "__main__":
    main()

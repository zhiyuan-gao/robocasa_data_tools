#!/usr/bin/env python3
import argparse
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List

import h5py
import numpy as np

import robocasa.utils.robomimic.robomimic_dataset_utils as DatasetUtils
import robocasa.utils.robomimic.robomimic_env_utils as EnvUtils
from robocasa.scripts.dataset_states_to_obs import extract_trajectory


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_DIR = REPO_ROOT / "configs"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Render a sharded subset of RoboCasa human_raw demos into human_im files "
            "without using the official multiprocessing writer."
        )
    )
    parser.add_argument(
        "--manifest",
        default=str(DEFAULT_CONFIG_DIR / "usable_demo_manifest_24tasks_20260419.json"),
        help="Path to usable demo manifest JSON.",
    )
    parser.add_argument(
        "--tasks-file",
        default=str(DEFAULT_CONFIG_DIR / "task_names_24.txt"),
        help="Path to task list txt. Order is preserved for sharding.",
    )
    parser.add_argument(
        "--dataset-root",
        required=True,
        help="Root directory that contains task subdirectories with demo.hdf5 human_raw files.",
    )
    parser.add_argument(
        "--output-root",
        required=True,
        help="Root directory for rendered outputs. Task/date subdirectories are preserved underneath it.",
    )
    parser.add_argument(
        "--logfile",
        required=True,
        help="Shard-specific log file.",
    )
    parser.add_argument(
        "--per-task",
        type=int,
        default=50,
        help="How many usable demos to keep per task.",
    )
    parser.add_argument(
        "--filter-key",
        default="usable50_20260419",
        help="Mask key name to write into the rendered output hdf5 files.",
    )
    parser.add_argument("--num-shards", type=int, required=True, help="Total shard count.")
    parser.add_argument(
        "--shard-index", type=int, required=True, help="0-based shard index to execute."
    )
    parser.add_argument(
        "--camera-height", type=int, default=256, help="Rendered image height."
    )
    parser.add_argument(
        "--camera-width", type=int, default=256, help="Rendered image width."
    )
    parser.add_argument(
        "--camera-names",
        nargs="+",
        default=[
            "robot0_agentview_left",
            "robot0_agentview_right",
            "robot0_eye_in_hand",
        ],
        help="Camera names to render.",
    )
    parser.add_argument(
        "--done-mode",
        type=int,
        default=0,
        help="Forwarded to extract_trajectory. Matches official default.",
    )
    parser.add_argument(
        "--no-compress",
        action="store_true",
        help="Disable gzip compression for image observations.",
    )
    parser.add_argument(
        "--copy-rewards",
        action="store_true",
        help="Copy rewards from source file instead of re-inferring them.",
    )
    parser.add_argument(
        "--copy-dones",
        action="store_true",
        help="Copy dones from source file instead of re-inferring them.",
    )
    parser.add_argument(
        "--generative-textures",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to enable generative_textures during rendering.",
    )
    parser.add_argument(
        "--randomize-cameras",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to enable randomize_cameras during rendering.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite an existing rendered output file if it already exists.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip a task if its final rendered output already exists.",
    )
    return parser.parse_args()


def log(logfile: Path, message: str):
    line = f"[{time.strftime('%F %T')}] {message}"
    print(line, flush=True)
    logfile.parent.mkdir(parents=True, exist_ok=True)
    with logfile.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def write_summary(out_root: Path, shard_index: int, rows: List[Dict[str, str]]):
    summary_path = out_root / f"shard_{shard_index:02d}_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "task",
                "status",
                "selected_demos",
                "filter_key",
                "raw_dataset",
                "output_path",
                "elapsed_seconds",
                "samples_written",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    return summary_path


def load_manifest(path: Path) -> Dict[str, Dict]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def read_tasks(path: Path) -> List[str]:
    with path.open(encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def build_task_subset(all_tasks: List[str], num_shards: int, shard_index: int) -> List[str]:
    if not (0 <= shard_index < num_shards):
        raise ValueError("shard-index must be in [0, num-shards)")
    return all_tasks[shard_index::num_shards]


def dataset_path_for_task(dataset_root: Path, task: str) -> Path:
    matches = sorted(dataset_root.glob(f"*/{task}/*/demo.hdf5"))
    if not matches:
        raise FileNotFoundError(f"No human_raw demo.hdf5 found for task {task}")
    if len(matches) > 1:
        raise RuntimeError(f"Expected one human_raw dataset for {task}, found {len(matches)}")
    return matches[0]


def selected_demos_for_task(manifest: Dict[str, Dict], task: str, per_task: int) -> List[str]:
    if task not in manifest:
        raise KeyError(f"Task {task} missing from manifest")
    demos = list(manifest[task].get("usable_demos", []))
    if len(demos) < per_task:
        raise ValueError(f"Task {task} only has {len(demos)} usable demos, need {per_task}")
    return demos[:per_task]


def build_output_name(args) -> str:
    image_suffix = str(args.camera_width)
    if args.randomize_cameras:
        image_suffix += "_randcams"
    base = f"demo_gentex_im{image_suffix}" if args.generative_textures else f"demo_im{image_suffix}"
    return f"{base}_{args.filter_key}.hdf5"


def ensure_env_meta(dataset_path: Path, args) -> Dict:
    env_meta = DatasetUtils.get_env_metadata_from_dataset(str(dataset_path))
    if args.generative_textures:
        env_meta["env_kwargs"]["generative_textures"] = "100p"
    if args.randomize_cameras:
        env_meta["env_kwargs"]["randomize_cameras"] = True
    return env_meta


def create_processing_env(dataset_path: Path, args):
    env_meta = ensure_env_meta(dataset_path, args)
    return EnvUtils.create_env_for_data_processing(
        env_meta=env_meta,
        camera_names=args.camera_names,
        camera_height=args.camera_height,
        camera_width=args.camera_width,
        reward_shaping=False,
    )


def write_demo_group(dst_data_grp, out_demo_key: str, src_demo, traj: Dict, args):
    ep_data_grp = dst_data_grp.create_group(out_demo_key)
    ep_data_grp.create_dataset("actions", data=np.array(traj["actions"]))
    ep_data_grp.create_dataset("states", data=np.array(traj["states"]))
    ep_data_grp.create_dataset("rewards", data=np.array(traj["rewards"]))
    ep_data_grp.create_dataset("dones", data=np.array(traj["dones"]))

    for obs_key, obs_value in traj["obs"].items():
        if args.no_compress:
            ep_data_grp.create_dataset(f"obs/{obs_key}", data=np.array(obs_value))
        else:
            ep_data_grp.create_dataset(
                f"obs/{obs_key}",
                data=np.array(obs_value),
                compression="gzip",
            )

    if "datagen_info" in traj:
        for k, value in traj["datagen_info"].items():
            ep_data_grp.create_dataset(f"datagen_info/{k}", data=np.array(value))

    if "action_dict" in src_demo:
        for key in src_demo["action_dict"]:
            ep_data_grp.create_dataset(
                f"action_dict/{key}",
                data=np.array(src_demo[f"action_dict/{key}"][()]),
            )

    ep_data_grp.attrs["model_file"] = traj["initial_state_dict"]["model"]
    ep_data_grp.attrs["ep_meta"] = traj["initial_state_dict"]["ep_meta"]
    ep_data_grp.attrs["num_samples"] = traj["actions"].shape[0]
    ep_data_grp.attrs["source_demo_key"] = src_demo.name.split("/")[-1]
    return int(traj["actions"].shape[0])


def create_output_masks(f_out: h5py.File, filter_key: str, num_demos: int):
    mask_grp = f_out.require_group("mask")
    selected = np.array([f"demo_{i}" for i in range(num_demos)], dtype="S")
    if filter_key in mask_grp:
        del mask_grp[filter_key]
    mask_grp.create_dataset(filter_key, data=selected)


def finalize_output(output_path: Path, filter_key: str):
    DatasetUtils.extract_action_dict(dataset=str(output_path))
    with h5py.File(output_path, "r") as f:
        demo_count = len(f["data"])
    for num_demos in [
        10,
        20,
        30,
        40,
        50,
        60,
        70,
        75,
        80,
        90,
        100,
        125,
        150,
        200,
        250,
        300,
        400,
        500,
        600,
        700,
        800,
        900,
        1000,
        1500,
        2000,
        2500,
        3000,
        4000,
        5000,
        10000,
    ]:
        if num_demos <= demo_count:
            DatasetUtils.filter_dataset_size(
                str(output_path),
                num_demos=num_demos,
                input_filter_key=filter_key,
            )


def render_task(task: str, args, manifest: Dict[str, Dict], logfile: Path, summary_rows: List[Dict[str, str]]):
    dataset_root = Path(args.dataset_root).resolve()
    output_root = Path(args.output_root).resolve()
    raw_path = dataset_path_for_task(dataset_root, task)
    selected_demos = selected_demos_for_task(manifest, task, args.per_task)
    output_name = build_output_name(args)
    final_output = output_root / raw_path.parent.relative_to(dataset_root) / output_name
    temp_output = final_output.with_suffix(".tmp.hdf5")
    final_output.parent.mkdir(parents=True, exist_ok=True)

    if final_output.exists():
        if args.skip_existing:
            log(logfile, f"SKIP {task} because output already exists: {final_output}")
            summary_rows.append(
                {
                    "task": task,
                    "status": "skipped_existing",
                    "selected_demos": str(len(selected_demos)),
                    "filter_key": args.filter_key,
                    "raw_dataset": str(raw_path),
                    "output_path": str(final_output),
                    "elapsed_seconds": "",
                    "samples_written": "",
                }
            )
            return
        if not args.overwrite:
            raise FileExistsError(
                f"Output already exists for {task}: {final_output}. Use --overwrite or --skip-existing."
            )
        final_output.unlink()

    if temp_output.exists():
        temp_output.unlink()

    start = time.time()
    env = create_processing_env(raw_path, args)
    total_samples = 0

    log(
        logfile,
        (
            f"START {task} demos={len(selected_demos)} raw={raw_path} "
            f"out={final_output} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')}"
        ),
    )

    try:
        with h5py.File(raw_path, "r") as f_in, h5py.File(temp_output, "w") as f_out:
            data_grp = f_out.create_group("data")
            for out_idx, src_demo_key in enumerate(selected_demos):
                src_demo = f_in["data"][src_demo_key]
                states = src_demo["states"][()]
                actions = src_demo["actions"][()]
                initial_state = dict(states=states[0])
                initial_state["model"] = src_demo.attrs["model_file"]
                initial_state["ep_meta"] = src_demo.attrs.get("ep_meta", None)

                traj = extract_trajectory(
                    env=env,
                    initial_state=initial_state,
                    states=states,
                    actions=actions,
                    done_mode=args.done_mode,
                    add_datagen_info=False,
                )
                if args.copy_rewards and "rewards" in src_demo:
                    traj["rewards"] = src_demo["rewards"][()]
                if args.copy_dones and "dones" in src_demo:
                    traj["dones"] = src_demo["dones"][()]

                out_demo_key = f"demo_{out_idx}"
                num_samples = write_demo_group(data_grp, out_demo_key, src_demo, traj, args)
                total_samples += num_samples
                log(
                    logfile,
                    (
                        f"DEMO {task} {src_demo_key} -> {out_demo_key} "
                        f"samples={num_samples} done={out_idx + 1}/{len(selected_demos)}"
                    ),
                )

            data_grp.attrs["total"] = total_samples
            data_grp.attrs["env_args"] = json.dumps(env.serialize(), indent=4)
            create_output_masks(f_out, args.filter_key, len(selected_demos))

        finalize_output(temp_output, args.filter_key)
        shutil.move(str(temp_output), str(final_output))
        elapsed = time.time() - start
        log(logfile, f"DONE {task} elapsed={elapsed:.2f}s samples={total_samples} output={final_output}")
        summary_rows.append(
            {
                "task": task,
                "status": "done",
                "selected_demos": str(len(selected_demos)),
                "filter_key": args.filter_key,
                "raw_dataset": str(raw_path),
                "output_path": str(final_output),
                "elapsed_seconds": f"{elapsed:.2f}",
                "samples_written": str(total_samples),
            }
        )
    finally:
        try:
            del env
        except Exception:
            pass
        if temp_output.exists():
            temp_output.unlink()


def main():
    args = parse_args()
    manifest = load_manifest(Path(args.manifest).resolve())
    all_tasks = read_tasks(Path(args.tasks_file).resolve())
    shard_tasks = build_task_subset(all_tasks, args.num_shards, args.shard_index)
    logfile = Path(args.logfile).resolve()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    log(logfile, f"Prepared {len(shard_tasks)} tasks for shard {args.shard_index + 1}/{args.num_shards}")
    log(logfile, f"Tasks: {', '.join(shard_tasks)}")
    log(logfile, f"Output root: {output_root}")

    rows: List[Dict[str, str]] = []
    for task in shard_tasks:
        render_task(task, args, manifest, logfile, rows)

    summary_path = write_summary(output_root, args.shard_index, rows)
    log(logfile, f"Wrote summary to {summary_path}")


if __name__ == "__main__":
    main()

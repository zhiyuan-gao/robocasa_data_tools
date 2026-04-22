import argparse
import csv
import glob
import json
import os
import shutil
from typing import Dict, List, Optional, Sequence, Set, Tuple

import h5py
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw
from robosuite.environments.base import make as make_robosuite_env
from robosuite.utils.camera_utils import (
    get_camera_segmentation,
    get_camera_transform_matrix,
    project_points_from_world_to_camera,
)

from robocasa.scripts.playback_dataset import get_env_metadata_from_dataset, reset_to
from robocasa.utils.object_utils import get_pos_after_rel_offset


PNP_GRASP_TASKS = {
    "CoffeeSetupMug",
    "CoffeeServeMug",
    "PnPCounterToCab",
    "PnPCabToCounter",
    "PnPCounterToSink",
    "PnPSinkToCounter",
    "PnPCounterToMicrowave",
    "PnPMicrowaveToCounter",
    "PnPCounterToStove",
    "PnPStoveToCounter",
}

CONTACT_TASKS = {
    "CoffeePressButton",
    "OpenSingleDoor",
    "OpenDoubleDoor",
    "CloseSingleDoor",
    "CloseDoubleDoor",
    "OpenDrawer",
    "CloseDrawer",
    "TurnOnMicrowave",
    "TurnOffMicrowave",
    "TurnOnSinkFaucet",
    "TurnOffSinkFaucet",
    "TurnSinkSpout",
    "TurnOnStove",
    "TurnOffStove",
}

CAM_KEYS = [
    "robot0_agentview_left_image",
    "robot0_agentview_right_image",
    "robot0_eye_in_hand_image",
]

MASK_SPEC_FILENAME = "human_im_keyframe_mask_spec.json"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG_DIR = os.path.join(REPO_ROOT, "configs")
ROBOT_ARM_EXCLUDED_VISIBLE_GEOMS = {
    "robot0_g3_vis",
}


def demo_sort_key(name: str) -> int:
    return int(name.split("_")[1])


def extract_runs(signal: np.ndarray) -> List[Tuple[int, int, bool]]:
    signal = np.asarray(signal, dtype=bool)
    if signal.size == 0:
        return []
    runs = []
    start = 0
    cur = bool(signal[0])
    for i in range(1, signal.size + 1):
        if i == signal.size or bool(signal[i]) != cur:
            runs.append((start, i - 1, cur))
            if i < signal.size:
                start = i
                cur = bool(signal[i])
    return runs


def merge_short_runs(signal: np.ndarray, min_len: int) -> np.ndarray:
    out = np.asarray(signal, dtype=bool).copy()
    while True:
        runs = extract_runs(out)
        changed = False
        new = out.copy()
        for idx, (start, end, value) in enumerate(runs):
            del value
            run_len = end - start + 1
            if run_len >= min_len:
                continue
            if idx == 0 or idx == len(runs) - 1:
                continue
            prev_val = runs[idx - 1][2]
            next_val = runs[idx + 1][2]
            if prev_val == next_val:
                new[start : end + 1] = prev_val
                changed = True
        out = new
        if not changed:
            return out


def keep_true_runs_at_least(signal: np.ndarray, min_len: int) -> np.ndarray:
    """
    Only keep contact runs that last for at least min_len frames.

    Short True spikes are treated as jitter and removed entirely.
    """
    out = np.asarray(signal, dtype=bool).copy()
    if min_len <= 1:
        return out
    for start, end, value in extract_runs(out):
        run_len = end - start + 1
        if value is True and run_len < min_len:
            out[start : end + 1] = False
    return out


def fill_false_runs_shorter_than(signal: np.ndarray, min_len: int) -> np.ndarray:
    """
    Fill short internal False gaps that are bracketed by True runs.

    With k_false = 2, a 1-frame False gap is treated as jitter and merged away,
    while a 2-frame False gap is kept as a real break in contact.
    """
    out = np.asarray(signal, dtype=bool).copy()
    if min_len <= 1:
        return out
    while True:
        runs = extract_runs(out)
        changed = False
        new = out.copy()
        for idx, (start, end, value) in enumerate(runs):
            run_len = end - start + 1
            if value is True:
                continue
            if run_len >= min_len:
                continue
            if idx == 0 or idx == len(runs) - 1:
                continue
            prev_val = runs[idx - 1][2]
            next_val = runs[idx + 1][2]
            if prev_val is True and next_val is True:
                new[start : end + 1] = True
                changed = True
        out = new
        if not changed:
            return out


def filter_contact_signal(
    signal: np.ndarray,
    true_k: Optional[int],
    false_k: Optional[int],
) -> np.ndarray:
    out = np.asarray(signal, dtype=bool).copy()
    if false_k is not None:
        out = fill_false_runs_shorter_than(out, false_k)
    if true_k is not None:
        out = keep_true_runs_at_least(out, true_k)
    return out


def transitions(signal: np.ndarray) -> List[Tuple[int, int, bool, bool]]:
    signal = np.asarray(signal, dtype=bool)
    rows = []
    for i in range(1, signal.size):
        prev_v = bool(signal[i - 1])
        cur_v = bool(signal[i])
        if prev_v != cur_v:
            rows.append((i - 1, i, prev_v, cur_v))
    return rows


def read_tasks(args) -> List[str]:
    tasks = []
    if args.tasks_file:
        with open(args.tasks_file) as fp:
            tasks.extend([line.strip() for line in fp if line.strip()])
    if args.tasks:
        tasks.extend(args.tasks)
    seen = set()
    ordered = []
    for task in tasks:
        if task not in seen:
            seen.add(task)
            ordered.append(task)
    if not ordered:
        raise ValueError("No tasks specified. Use --tasks or --tasks-file.")
    return ordered


def dataset_path_for_task(dataset_root: str, task: str, dataset_glob: str = "demo_gentex_im*.hdf5") -> str:
    matches = sorted(
        glob.glob(
            os.path.join(dataset_root, "*", task, "*", dataset_glob)
        )
    )
    if not matches:
        raise FileNotFoundError(f"No human_im dataset found for task {task}")
    return matches[0]


def load_usable_demos_manifest(path: Optional[str]) -> Optional[Dict[str, List[str]]]:
    if path is None:
        return None
    with open(path) as fp:
        data = json.load(fp)
    manifest = {}
    for task, entry in data.items():
        manifest[task] = list(entry.get("usable_demos", []))
    return manifest


def load_mask_spec(path: str) -> Dict[str, object]:
    with open(path) as fp:
        return json.load(fp)


def camera_name_from_key(key: str) -> str:
    if not key.endswith("_image"):
        raise ValueError(f"Unexpected camera observation key: {key}")
    return key[: -len("_image")]


def make_env(dataset_path: str, render_gpu_device_id: int):
    meta = get_env_metadata_from_dataset(dataset_path)
    kwargs = meta["env_kwargs"]
    kwargs["env_name"] = meta["env_name"]
    kwargs["has_renderer"] = False
    kwargs["renderer"] = "mujoco"
    kwargs["has_offscreen_renderer"] = True
    kwargs["use_camera_obs"] = False
    kwargs["render_gpu_device_id"] = render_gpu_device_id
    return make_robosuite_env(**kwargs)


def select_demo_key(
    f: h5py.File,
    task: str,
    preferred: str,
    usable_demos_manifest: Optional[Dict[str, List[str]]],
) -> str:
    demos = sorted(list(f["data"].keys()), key=demo_sort_key)
    allowed_demos = demos
    if usable_demos_manifest is not None and task in usable_demos_manifest:
        allowed_set = set(usable_demos_manifest[task])
        allowed_demos = [demo for demo in demos if demo in allowed_set]
        if not allowed_demos:
            allowed_demos = demos

    if preferred in allowed_demos:
        return preferred

    lengths = {demo: int(len(f["data"][demo]["states"])) for demo in allowed_demos}
    median_len = float(np.median(list(lengths.values())))
    return min(
        allowed_demos,
        key=lambda demo: (abs(lengths[demo] - median_len), demo_sort_key(demo)),
    )


def build_frame(obs_grp, idx: int) -> np.ndarray:
    return np.concatenate([obs_grp[k][idx] for k in CAM_KEYS], axis=1)


def write_png(obs_grp, idx: int, path: str):
    imageio.imwrite(path, build_frame(obs_grp, idx))


def write_mask_png(mask: np.ndarray, path: str):
    imageio.imwrite(path, mask.astype(np.uint8))


def moving_front_panel_geoms(env, prefix: str) -> List[str]:
    """
    Return collision geoms that belong to a movable door / drawer front.

    This keeps the interaction target broad enough to include pushing on the
    panel, trims, or handle, while excluding the static cabinet body and visual
    meshes.
    """
    return [
        name
        for name in env.sim.model.geom_names
        if name
        and name.startswith(prefix)
        and "_door_" in name
        and not name.endswith("_visual")
    ]


def moving_front_panel_visible_geoms(env, prefix: str) -> List[str]:
    """
    Return all rendered geom candidates for a movable door / drawer front.

    Unlike the contact helper above, this keeps visual geoms because mask
    export should reflect only what is actually visible in the rendered frame.
    """
    return [
        name
        for name in env.sim.model.geom_names
        if name and name.startswith(prefix) and "_door_" in name
    ]


def fixture_contact_geoms(fixture) -> List[str]:
    return [name for name in fixture.contact_geoms if name]


def fixture_contact_geoms_on_body_suffix(env, fixture, body_suffix: str) -> List[str]:
    targets = []
    for name in fixture.contact_geoms:
        if not name:
            continue
        geom_id = env.sim.model.geom_name2id(name)
        body_id = env.sim.model.geom_bodyid[geom_id]
        body_name = env.sim.model.body_id2name(body_id)
        if body_name and body_name.endswith(body_suffix):
            targets.append(name)
    return targets


def task_target(env, task: str):
    if task in PNP_GRASP_TASKS:
        return env.objects["obj"], ["obj_contact_geoms"]

    if task == "CoffeePressButton":
        target = f"{env.coffee_machine.name}_start_button"
        return target, [target]

    if task == "TurnOnMicrowave":
        target = f"{env.microwave.name}_start_button"
        return target, [target]

    if task == "TurnOffMicrowave":
        targets = fixture_contact_geoms(env.microwave)
        return targets, targets

    if task in {"OpenSingleDoor", "CloseSingleDoor"}:
        targets = moving_front_panel_geoms(env, env.door_fxtr.naming_prefix)
        return targets, targets

    if task in {"OpenDoubleDoor", "CloseDoubleDoor"}:
        targets = moving_front_panel_geoms(env, env.door_fxtr.naming_prefix)
        return targets, targets

    if task in {"OpenDrawer", "CloseDrawer"}:
        targets = moving_front_panel_geoms(env, env.drawer.naming_prefix)
        return targets, targets

    if task in {"TurnOnSinkFaucet", "TurnOffSinkFaucet"}:
        targets = [
            name
            for name in env.sim.model.geom_names
            if name and name.startswith(env.sink.naming_prefix) and "handle" in name
        ]
        return targets, targets

    if task == "TurnSinkSpout":
        targets = fixture_contact_geoms_on_body_suffix(env, env.sink, "_spout")
        return targets, targets

    if task in {"TurnOnStove", "TurnOffStove"}:
        targets = fixture_contact_geoms(env.stove)
        return targets, targets

    raise NotImplementedError(f"Unsupported task target mapping for {task}")


def signal_mode_for_task(task: str) -> str:
    if task in PNP_GRASP_TASKS or task in CONTACT_TASKS:
        return "check_contact"
    raise NotImplementedError(f"No signal mode mapping for task {task}")


def compute_signal(env, gripper, target, mode: str) -> bool:
    if mode == "check_grasp":
        return bool(env._check_grasp(gripper, target))
    if mode == "check_contact":
        return bool(env.check_contact(gripper, target))
    raise ValueError(f"Unsupported signal mode {mode}")


def should_filter_contact_runs(task: str) -> bool:
    """
    Apply minimum contact-duration filtering to all supported task signals.
    """
    if task in PNP_GRASP_TASKS or task in CONTACT_TASKS:
        return True
    raise NotImplementedError(f"No filter mapping for task {task}")


def geom_names_to_ids(env, geom_names: Sequence[str]) -> Set[int]:
    ids = set()
    for name in geom_names:
        if not name:
            continue
        ids.add(int(env.sim.model.geom_name2id(name)))
    return ids


def visible_model_geom_names(model) -> List[str]:
    visual = [name for name in getattr(model, "visual_geoms", []) if name]
    if visual:
        return visual
    return [name for name in list(model.visual_geoms) + list(model.contact_geoms) if name]


def object_instance_geom_ids(env, object_name: str) -> Set[int]:
    obj = env.objects[object_name]
    return geom_names_to_ids(env, visible_model_geom_names(obj))


def model_geom_ids(env, model) -> Set[int]:
    return geom_names_to_ids(env, visible_model_geom_names(model))


def counter_top_geom_names(env, counter) -> List[str]:
    return [
        name
        for name in env.sim.model.geom_names
        if name and name.startswith(counter.name) and "_top" in name
    ]


def fixture_visible_geom_names(env, fixture, contains: Sequence[str]) -> List[str]:
    names = []
    for name in env.sim.model.geom_names:
        if not name or not name.startswith(fixture.naming_prefix):
            continue
        geom_id = env.sim.model.geom_name2id(name)
        body_name = env.sim.model.body_id2name(env.sim.model.geom_bodyid[geom_id])
        haystacks = [name, body_name or ""]
        if all(any(token in haystack for haystack in haystacks) for token in contains):
            names.append(name)
    return names


def rectangle_corners_from_region(fixture, region: Dict[str, object]) -> np.ndarray:
    offset = np.asarray(region["offset"], dtype=float)
    size = np.asarray(region["size"], dtype=float)
    half_x = float(size[0]) / 2.0
    half_y = float(size[1]) / 2.0
    local_points = np.asarray(
        [
            [offset[0] - half_x, offset[1] - half_y, offset[2]],
            [offset[0] + half_x, offset[1] - half_y, offset[2]],
            [offset[0] + half_x, offset[1] + half_y, offset[2]],
            [offset[0] - half_x, offset[1] + half_y, offset[2]],
        ],
        dtype=float,
    )
    return np.asarray([get_pos_after_rel_offset(fixture, point) for point in local_points], dtype=float)


def monotonic_chain_convex_hull(points_xy: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    points = sorted(set(points_xy))
    if len(points) <= 1:
        return list(points)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for point in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)

    upper = []
    for point in reversed(points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)

    return lower[:-1] + upper[:-1]


def draw_polygon_mask(image_height: int, image_width: int, points_rc: np.ndarray) -> np.ndarray:
    mask_img = Image.new("L", (image_width, image_height), 0)
    draw = ImageDraw.Draw(mask_img)
    points_xy = [(int(col), int(row)) for row, col in points_rc]
    if len(points_xy) == 1:
        draw.point(points_xy[0], fill=255)
    elif len(points_xy) == 2:
        draw.line(points_xy, fill=255, width=1)
    else:
        draw.polygon(points_xy, fill=255)
    return np.asarray(mask_img, dtype=np.uint8)


def project_polygon_mask(
    world_points: np.ndarray,
    world_to_camera: np.ndarray,
    image_height: int,
    image_width: int,
) -> np.ndarray:
    pixels_rc = project_points_from_world_to_camera(
        world_points,
        world_to_camera_transform=world_to_camera,
        camera_height=image_height,
        camera_width=image_width,
    )
    return draw_polygon_mask(image_height, image_width, pixels_rc)


def project_hull_mask(
    world_points: np.ndarray,
    world_to_camera: np.ndarray,
    image_height: int,
    image_width: int,
) -> np.ndarray:
    pixels_rc = project_points_from_world_to_camera(
        world_points,
        world_to_camera_transform=world_to_camera,
        camera_height=image_height,
        camera_width=image_width,
    )
    hull_xy = monotonic_chain_convex_hull(
        [(int(col), int(row)) for row, col in pixels_rc]
    )
    if not hull_xy:
        return np.zeros((image_height, image_width), dtype=np.uint8)
    hull_rc = np.asarray([(row, col) for col, row in hull_xy], dtype=int)
    return draw_polygon_mask(image_height, image_width, hull_rc)


def mask_from_geom_ids(segmentation: np.ndarray, geom_ids: Set[int]) -> np.ndarray:
    if not geom_ids:
        return np.zeros(segmentation.shape[:2], dtype=np.uint8)
    mask = np.isin(segmentation[..., 1], list(geom_ids))
    return (mask.astype(np.uint8) * 255)


def resolve_mask_builder(env, label_name: str, label_spec: Dict[str, object]) -> Dict[str, object]:
    mode = label_spec["mode"]

    if mode == "object_instance":
        geom_ids = object_instance_geom_ids(env, label_spec["object_name"])
        return {
            "render_mode": "geom_ids",
            "geom_ids": geom_ids,
            "path": label_spec["path"],
            "definition": label_spec["definition"],
        }

    if mode == "button_geom":
        fixture = getattr(env, label_spec["fixture_attr"])
        geom_names = [
            name
            for name in env.sim.model.geom_names
            if name and name.startswith(fixture.name) and label_spec["geom_suffix"] in name
        ]
        return {
            "render_mode": "geom_ids",
            "geom_ids": geom_names_to_ids(env, geom_names),
            "path": label_spec["path"],
            "definition": label_spec["definition"],
        }

    if mode == "fixture_geom_contains":
        fixture = getattr(env, label_spec["fixture_attr"])
        contains = list(label_spec["contains"])
        geom_names = fixture_visible_geom_names(env, fixture, contains)
        return {
            "render_mode": "geom_ids",
            "geom_ids": geom_names_to_ids(env, geom_names),
            "path": label_spec["path"],
            "definition": label_spec["definition"],
        }

    if mode == "selected_stove_knob":
        fixture = getattr(env, label_spec["fixture_attr"])
        selected = getattr(env, label_spec["selected_attr"])
        geom_names = fixture_visible_geom_names(env, fixture, [f"knob_{selected}"])
        return {
            "render_mode": "geom_ids",
            "geom_ids": geom_names_to_ids(env, geom_names),
            "path": label_spec["path"],
            "definition": label_spec["definition"],
        }

    if mode == "moving_front_panel_geoms":
        fixture = getattr(env, label_spec["fixture_attr"])
        geom_names = moving_front_panel_visible_geoms(env, fixture.naming_prefix)
        return {
            "render_mode": "geom_ids",
            "geom_ids": geom_names_to_ids(env, geom_names),
            "path": label_spec["path"],
            "definition": label_spec["definition"],
        }

    if mode == "fixture_interior_volume":
        fixture = getattr(env, label_spec["fixture_attr"])
        world_points = np.asarray(
            fixture.get_int_sites(all_points=True, relative=False),
            dtype=float,
        )
        return {
            "render_mode": "project_hull",
            "world_points": world_points,
            "path": label_spec["path"],
            "definition": label_spec["definition"],
        }

    if mode == "counter_support_surface":
        fixture = getattr(env, label_spec["fixture_attr"])
        geom_names = counter_top_geom_names(env, fixture)
        return {
            "render_mode": "geom_ids",
            "geom_ids": geom_names_to_ids(env, geom_names),
            "path": label_spec["path"],
            "definition": label_spec["definition"],
        }

    if mode == "coffee_receptacle_region":
        fixture = getattr(env, label_spec["fixture_attr"])
        region = fixture.get_reset_regions()[label_spec["region_key"]]
        world_points = rectangle_corners_from_region(fixture, region)
        return {
            "render_mode": "project_polygon",
            "world_points": world_points,
            "path": label_spec["path"],
            "definition": label_spec["definition"],
        }

    raise NotImplementedError(f"Unsupported mask builder mode {mode} for {label_name}")


def build_mask_builders(env, task: str, mask_spec: Dict[str, object]) -> Dict[str, Dict[str, object]]:
    builders = {}

    robot_geom_ids = model_geom_ids(env, env.robots[0].robot_model)
    gripper_geom_ids = model_geom_ids(env, env.robots[0].gripper["right"])
    robot_excluded_geom_ids = geom_names_to_ids(
        env,
        [name for name in ROBOT_ARM_EXCLUDED_VISIBLE_GEOMS if name in env.sim.model.geom_names],
    )
    robot_geom_ids = set(robot_geom_ids) - robot_excluded_geom_ids

    builders["robot_arm_without_gripper"] = {
        "render_mode": "geom_ids",
        "geom_ids": robot_geom_ids,
        "path": "OBJ",
        "definition": "robot arm instance excluding gripper",
    }
    builders["gripper"] = {
        "render_mode": "geom_ids",
        "geom_ids": gripper_geom_ids,
        "path": "OBJ",
        "definition": "gripper instance",
    }
    builders["robot_arm_with_gripper"] = {
        "render_mode": "geom_ids",
        "geom_ids": set(robot_geom_ids) | set(gripper_geom_ids),
        "path": "OBJ",
        "definition": "robot arm instance union gripper instance",
    }

    task_spec = mask_spec["tasks"].get(task)
    if task_spec is None:
        raise KeyError(f"No mask spec found for task {task}")

    for label_name, label_spec in task_spec.items():
        builders[label_name] = resolve_mask_builder(env, label_name, label_spec)

    return builders


def render_mask_frame(
    env,
    builders: Dict[str, Dict[str, object]],
    camera_names: Sequence[str],
    image_height: int,
    image_width: int,
) -> Dict[str, np.ndarray]:
    masks_by_label = {label_name: [] for label_name in builders}

    for camera_name in camera_names:
        segmentation = get_camera_segmentation(
            env.sim,
            camera_name=camera_name,
            camera_height=image_height,
            camera_width=image_width,
        )
        world_to_camera = get_camera_transform_matrix(
            env.sim,
            camera_name=camera_name,
            camera_height=image_height,
            camera_width=image_width,
        )

        for label_name, builder in builders.items():
            if builder["render_mode"] == "geom_ids":
                mask = mask_from_geom_ids(segmentation, builder["geom_ids"])
            elif builder["render_mode"] == "project_polygon":
                mask = project_polygon_mask(
                    builder["world_points"],
                    world_to_camera=world_to_camera,
                    image_height=image_height,
                    image_width=image_width,
                )
            elif builder["render_mode"] == "project_hull":
                mask = project_hull_mask(
                    builder["world_points"],
                    world_to_camera=world_to_camera,
                    image_height=image_height,
                    image_width=image_width,
                )
            else:
                raise ValueError(f"Unsupported render mode {builder['render_mode']}")
            masks_by_label[label_name].append(mask)

    return {
        label_name: np.concatenate(mask_views, axis=1)
        for label_name, mask_views in masks_by_label.items()
    }


def save_masks_for_frame(
    env,
    out_dir: str,
    frame_idx: int,
    frame_label: str,
    builders: Dict[str, Dict[str, object]],
    camera_names: Sequence[str],
    image_height: int,
    image_width: int,
):
    stitched_masks = render_mask_frame(
        env=env,
        builders=builders,
        camera_names=camera_names,
        image_height=image_height,
        image_width=image_width,
    )

    for label_name, mask in stitched_masks.items():
        label_dir = os.path.join(out_dir, "masks", label_name)
        os.makedirs(label_dir, exist_ok=True)
        out_name = f"frame_{frame_idx:04d}__{frame_label}__3cams.png"
        write_mask_png(mask, os.path.join(label_dir, out_name))


def process_task(task: str, dataset_path: str, args) -> Dict[str, str]:
    env = make_env(dataset_path, render_gpu_device_id=args.render_gpu_device_id)
    with h5py.File(dataset_path, "r") as f:
        demo_key = select_demo_key(
            f,
            task=task,
            preferred=args.demo_key,
            usable_demos_manifest=args.usable_demos_manifest,
        )
        demo = f["data"][demo_key]
        states = demo["states"]
        obs = demo["obs"]
        init_state = {
            "model": demo.attrs["model_file"],
            "ep_meta": demo.attrs["ep_meta"],
            "states": states[0],
        }
        reset_to(env, init_state)
        env.sim.forward()
        env.model.generate_id_mappings(env.sim)
        gripper = env.robots[0].gripper["right"]
        target, target_desc = task_target(env, task)
        signal_mode = signal_mode_for_task(task)

        raw_signal = []
        for idx in range(states.shape[0]):
            if idx > 0:
                reset_to(env, {"states": states[idx]})
            raw_signal.append(compute_signal(env, gripper, target, signal_mode))
        raw_signal = np.asarray(raw_signal, dtype=bool)

        raw_transition_rows = []
        for prev_i, cur_i, prev_v, cur_v in transitions(raw_signal):
            label = "after_false_to_true" if (not prev_v and cur_v) else "after_true_to_false"
            raw_transition_rows.append(
                {
                    "prev_frame_idx": prev_i,
                    "frame_idx": cur_i,
                    "prev_value": bool(prev_v),
                    "value": bool(cur_v),
                    "label": label,
                }
            )

        filtered_signal = raw_signal
        if should_filter_contact_runs(task):
            filtered_signal = filter_contact_signal(
                raw_signal,
                true_k=args.k_true,
                false_k=args.k_false,
            )

        chosen_frames = {0: "first_frame", states.shape[0] - 1: "last_frame"}
        transition_rows = []
        for prev_i, cur_i, prev_v, cur_v in transitions(filtered_signal):
            label = "after_false_to_true" if (not prev_v and cur_v) else "after_true_to_false"
            chosen_frames[cur_i] = label
            transition_rows.append(
                {
                    "prev_frame_idx": prev_i,
                    "frame_idx": cur_i,
                    "prev_value": bool(prev_v),
                    "value": bool(cur_v),
                    "label": label,
                }
            )

        out_dir = os.path.join(args.output_dir, task, demo_key)
        if os.path.exists(out_dir):
            shutil.rmtree(out_dir)
        os.makedirs(out_dir, exist_ok=True)

        image_height = int(obs[CAM_KEYS[0]].shape[1])
        image_width = int(obs[CAM_KEYS[0]].shape[2])
        camera_names = [camera_name_from_key(key) for key in CAM_KEYS]

        builders = {}
        if not args.disable_mask_export:
            reset_to(env, init_state)
            env.sim.forward()
            env.model.generate_id_mappings(env.sim)
            builders = build_mask_builders(env, task, args.mask_spec)

        for frame_idx in sorted(chosen_frames):
            frame_label = chosen_frames[frame_idx]
            out_name = f"frame_{frame_idx:04d}__{frame_label}__3cams.png"
            write_png(obs, frame_idx, os.path.join(out_dir, out_name))

            if builders:
                reset_to(env, {"states": states[frame_idx]})
                env.sim.forward()
                save_masks_for_frame(
                    env=env,
                    out_dir=out_dir,
                    frame_idx=frame_idx,
                    frame_label=frame_label,
                    builders=builders,
                    camera_names=camera_names,
                    image_height=image_height,
                    image_width=image_width,
                )

        with open(os.path.join(out_dir, "transition_frames.csv"), "w", newline="") as fp:
            writer = csv.DictWriter(
                fp,
                fieldnames=["prev_frame_idx", "frame_idx", "prev_value", "value", "label"],
            )
            writer.writeheader()
            writer.writerows(transition_rows)

        mask_metadata = {}
        for label_name, builder in builders.items():
            entry = {
                "render_mode": builder["render_mode"],
                "path": builder["path"],
                "definition": builder["definition"],
            }
            if builder["render_mode"] == "geom_ids":
                entry["num_geom_ids"] = len(builder["geom_ids"])
                entry["geom_ids"] = sorted(int(idx) for idx in builder["geom_ids"])
            else:
                entry["num_world_points"] = int(len(builder["world_points"]))
                entry["world_points"] = np.asarray(builder["world_points"], dtype=float).tolist()
            mask_metadata[label_name] = entry

        metadata = {
            "task": task,
            "dataset_path": dataset_path,
            "demo_key": demo_key,
            "signal_mode": signal_mode,
            "k_true": args.k_true,
            "k_false": args.k_false,
            "target_desc": target_desc,
            "num_frames": int(states.shape[0]),
            "raw_true_frames": int(raw_signal.sum()),
            "filtered_true_frames": int(filtered_signal.sum()),
            "raw_transition_frames": [int(row["frame_idx"]) for row in raw_transition_rows],
            "transition_frames": [int(row["frame_idx"]) for row in transition_rows],
            "saved_frames": [int(x) for x in sorted(chosen_frames)],
            "camera_keys": CAM_KEYS,
            "camera_names": camera_names,
            "mask_spec_path": os.path.abspath(args.mask_spec_path),
            "mask_labels": sorted(builders.keys()),
            "mask_metadata": mask_metadata,
            "raw_runs": [
                {"start": int(s), "end": int(e), "value": bool(v), "length": int(e - s + 1)}
                for s, e, v in extract_runs(raw_signal)
            ],
            "filtered_runs": [
                {"start": int(s), "end": int(e), "value": bool(v), "length": int(e - s + 1)}
                for s, e, v in extract_runs(filtered_signal)
            ],
        }
        with open(os.path.join(out_dir, "metadata.json"), "w") as fp:
            json.dump(metadata, fp, indent=2)

        return {
            "task": task,
            "demo_key": demo_key,
            "signal_mode": signal_mode,
            "k_true": "" if args.k_true is None else str(args.k_true),
            "k_false": "" if args.k_false is None else str(args.k_false),
            "num_frames": str(int(states.shape[0])),
            "raw_true_frames": str(int(raw_signal.sum())),
            "filtered_true_frames": str(int(filtered_signal.sum())),
            "transition_frames": ";".join(str(x) for x in metadata["transition_frames"]),
            "saved_frames": ";".join(str(x) for x in metadata["saved_frames"]),
            "mask_labels": ";".join(sorted(builders.keys())),
            "output_dir": out_dir,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        required=True,
        help="Root directory containing human_im datasets",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to write extracted keyframes into",
    )
    parser.add_argument(
        "--dataset-glob",
        default="demo_gentex_im*.hdf5",
        help="Filename glob used to locate human_im files under each task directory.",
    )
    parser.add_argument(
        "--tasks-file",
        default=os.path.join(DEFAULT_CONFIG_DIR, "task_names_24.txt"),
        help="Optional text file listing one task name per line",
    )
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=None,
        help="Optional task names",
    )
    parser.add_argument(
        "--k-true",
        type=int,
        default=0,
        help="Minimum sustained-contact length. True runs shorter than k_true frames are treated as no-contact. Default: 0 (disabled).",
    )
    parser.add_argument(
        "--k-false",
        type=int,
        default=10,
        help="False-gap jitter threshold. Internal False runs shorter than k_false frames are merged back into contact. Default: 10.",
    )
    parser.add_argument(
        "--demo-key",
        default="demo_1",
        help="Preferred demo key. If this demo is unavailable or excluded by the usable-demo manifest, the script falls back to the closest-to-median allowed demo.",
    )
    parser.add_argument(
        "--usable-demos-manifest",
        default=None,
        help="Optional JSON manifest with per-task usable_demos lists. If provided, excluded demos are skipped during demo selection.",
    )
    parser.add_argument(
        "--mask-spec-path",
        default=os.path.join(DEFAULT_CONFIG_DIR, MASK_SPEC_FILENAME),
        help="JSON spec describing which masks to export for each task.",
    )
    parser.add_argument(
        "--disable-mask-export",
        action="store_true",
        help="Skip rendering and saving masks. RGB keyframes and metadata are still written.",
    )
    parser.add_argument(
        "--render-gpu-device-id",
        type=int,
        default=0,
        help="GPU device id visible to MuJoCo for offscreen rendering. Use together with CUDA_VISIBLE_DEVICES when selecting a physical GPU.",
    )
    args = parser.parse_args()
    args.usable_demos_manifest = load_usable_demos_manifest(args.usable_demos_manifest)
    args.mask_spec = load_mask_spec(args.mask_spec_path)

    tasks = read_tasks(args)
    os.makedirs(args.output_dir, exist_ok=True)
    shutil.copy2(
        args.mask_spec_path,
        os.path.join(args.output_dir, os.path.basename(args.mask_spec_path)),
    )

    rows = []
    for task in tasks:
        dataset_path = dataset_path_for_task(args.dataset_root, task, args.dataset_glob)
        rows.append(process_task(task, dataset_path, args))
        print(json.dumps(rows[-1], ensure_ascii=False))

    summary_path = os.path.join(args.output_dir, "summary.csv")
    with open(summary_path, "w", newline="") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=[
                "task",
                "demo_key",
                "signal_mode",
                "k_true",
                "k_false",
                "num_frames",
                "raw_true_frames",
                "filtered_true_frames",
                "transition_frames",
                "saved_frames",
                "mask_labels",
                "output_dir",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote summary to {summary_path}")


if __name__ == "__main__":
    main()

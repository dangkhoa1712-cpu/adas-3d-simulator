"""Synthetic Dataset Generator CLI using Test3D Panda3D geometry + Domain Randomization.

Usage:
    python -m dataset_generator.generate --config configs/generator_pilot.yaml
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST3D_ROOT = PROJECT_ROOT.parent / "Test_adas_3D"
if str(TEST3D_ROOT) not in sys.path:
    sys.path.insert(0, str(TEST3D_ROOT))

from adas3d.world import RoadSpec  # noqa: E402
from dataset_generator.content3d import EXTENDED_KINDS  # noqa: E402
from dataset_generator.renderer import DualPassRenderer, SimObstacleSpec  # noqa: E402


def _weighted_choice(rng: random.Random, weight_map: dict[str, float]) -> str:
    keys = list(weight_map.keys())
    weights = [float(weight_map[k]) for k in keys]
    return rng.choices(keys, weights=weights, k=1)[0]


def apply_sensor_effects(rgb: np.ndarray, cfg_fx: dict, rng: random.Random, np_rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """Apply realistic OV5647 camera effects ONLY on the RGB image (never alters GT masks/boxes)."""
    out = rgb.astype(np.float32)
    applied = {}

    # 1. Exposure / Gamma & slight white-balance shift
    gamma = rng.uniform(*cfg_fx.get("exposure_gamma", [0.85, 1.20]))
    wb = np.array([rng.uniform(0.95, 1.05), 1.0, rng.uniform(0.95, 1.05)], dtype=np.float32)
    out = np.clip((out / 255.0) ** gamma, 0.0, 1.0) * 255.0 * wb[None, None, :]
    applied["gamma"] = round(gamma, 3)

    # 2. Motion / vibration directional blur
    if rng.random() < float(cfg_fx.get("motion_blur_prob", 0.25)):
        ksize = rng.choice([3, 5])
        angle = rng.uniform(0, math.pi)
        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        c = ksize // 2
        for t in np.linspace(-c, c, ksize * 2 + 1):
            x = int(round(c + t * math.cos(angle)))
            y = int(round(c + t * math.sin(angle)))
            if 0 <= x < ksize and 0 <= y < ksize:
                kernel[y, x] += 1.0
        kernel /= max(1e-6, kernel.sum())
        out = cv2.filter2D(out, -1, kernel)
        applied["motion_blur_ksize"] = ksize

    # 3. OV5647 Screen-to-Camera / Optics simulation (vignetting & LCD black-level lift observed in real Pi logs)
    if rng.random() < float(cfg_fx.get("vignette_prob", 0.45)):
        h, w = out.shape[:2]
        yy, xx = np.ogrid[:h, :w]
        ny = (yy - h * 0.48) / (h * 0.5)
        nx = (xx - w * 0.50) / (w * 0.5)
        r2 = nx * nx + ny * ny
        strength = rng.uniform(0.12, 0.34)
        vig = np.clip(1.0 - strength * r2, 0.45, 1.0).astype(np.float32)
        out = out * vig[:, :, None]
        # Slight LCD backlight black-level lift
        lift = rng.uniform(0.0, 14.0)
        out = out * ((255.0 - lift) / 255.0) + lift
        applied["vignette"] = round(strength, 3)

    # 4. CMOS sensor noise
    if rng.random() < float(cfg_fx.get("gaussian_noise_prob", 0.35)):
        sigma = rng.uniform(*cfg_fx.get("noise_sigma", [2.0, 7.5]))
        noise = np_rng.normal(0.0, sigma, size=out.shape).astype(np.float32)
        out = out + noise
        applied["noise_sigma"] = round(sigma, 2)

    return np.clip(out, 0, 255).astype(np.uint8), applied


def build_random_scenario(scn_idx: int, cfg: dict, rng: random.Random):
    dr = cfg["domain_randomization"]
    lanes = int(rng.choice(dr["lanes_choices"]))
    lane_w = round(rng.uniform(*dr["lane_width_m"]), 3)
    shoulder = round(rng.uniform(*dr["shoulder_m"]), 3)

    curve = None
    scn_tag = f"L{lanes}_straight"
    if rng.random() < float(dr["curve_prob"]):
        c_start = round(rng.uniform(4.0, 18.0), 1)
        c_len = round(rng.uniform(*dr["curve_length_m"]), 1)
        c_amp = round(rng.uniform(*dr["curve_amp_m"]), 2)
        if abs(c_amp) < 2.5:
            c_amp = 3.5 if c_amp >= 0 else -3.5
        curve = (c_start, c_len, c_amp)
        scn_tag = f"L{lanes}_curve_{'R' if c_amp > 0 else 'L'}"

    mk_dr = dr["marking"]
    missing_gap = None
    if rng.random() < float(mk_dr["missing_gap_prob"]):
        g_start = round(rng.uniform(18.0, 55.0), 1)
        missing_gap = (g_start, round(g_start + rng.uniform(10.0, 22.0), 1))

    road = RoadSpec(
        lanes=lanes,
        lane_width=lane_w,
        length=280.0,
        shoulder=shoulder,
        marking_gap=missing_gap,
        curve=curve,
    )

    div_styles = [
        "solid" if rng.random() < float(mk_dr["solid_divider_prob"]) else "dashed"
        for _ in range(max(1, lanes - 1))
    ]
    edge_style = "dashed" if rng.random() < float(mk_dr["dashed_edge_prob"]) else "solid"
    marks_cfg = {
        "edge_width_m": round(rng.uniform(*mk_dr["edge_width_m"]), 3),
        "lane_width_m": round(rng.uniform(*mk_dr["lane_width_m"]), 3),
        "brightness": round(rng.uniform(*mk_dr["brightness"]), 3),
        "dash_m": round(rng.uniform(*mk_dr["dash_m"]), 2),
        "gap_m": round(rng.uniform(*mk_dr["gap_m"]), 2),
        "divider_styles": div_styles,
        "lane_style": div_styles[0],
        "edge_style": edge_style,
    }

    env = dr["environment"]
    lighting_cfg = {
        "sun_hpr": [
            round(rng.uniform(*env["sun_heading_deg"]), 1),
            round(rng.uniform(*env["sun_pitch_deg"]), 1),
            0.0,
        ],
        "sun_intensity": round(rng.uniform(*env["sun_intensity"]), 3),
        "ambient": round(rng.uniform(*env["ambient_intensity"]), 3),
        "fog_density": round(rng.uniform(*env["fog_density"]), 5),
    }
    asphalt_base = round(rng.uniform(*env["asphalt_base"]), 3)
    cast_shadows = rng.random() < float(env["cast_shadow_prob"])

    return f"scn{scn_idx:04d}_{scn_tag}", road, marks_cfg, lighting_cfg, asphalt_base, cast_shadows


def sample_obstacles_for_frame(
    ego_y: float,
    ego_lane: int,
    road: RoadSpec,
    dr_traffic: dict,
    rng: random.Random,
) -> list[SimObstacleSpec]:
    if rng.random() < float(dr_traffic["empty_road_prob"]):
        return []
    n_obs = rng.randint(1, int(dr_traffic["max_objects"]))
    d_min, d_max = dr_traffic["distance_range_m"]
    placed: list[SimObstacleSpec] = []
    attempts = 0
    inst_id = 1

    # Optional structured work-zone cluster (2 cones + 1 barrier in one lane + optional adjacent vehicle)
    if rng.random() < float(dr_traffic.get("workzone_cluster_prob", 0.0)):
        wz_lane = rng.randint(0, road.lanes - 1)
        base_ahead = rng.uniform(max(6.5, d_min), min(24.0, d_max))
        wz_items = [
            ("cone", base_ahead, rng.uniform(-0.65, -0.20)),
            ("cone", base_ahead + rng.uniform(3.0, 4.5), rng.uniform(0.20, 0.65)),
            ("barrier", base_ahead + rng.uniform(6.5, 9.0), rng.uniform(-0.25, 0.25)),
        ]
        for wk, wa, wlat in wz_items:
            placed.append(
                SimObstacleSpec(
                    instance_id=inst_id,
                    kind=wk,
                    lane=wz_lane,
                    ahead_m=round(wa, 2),
                    lateral_m=round(wlat, 3),
                    heading_deg=round(rng.uniform(-12.0, 12.0), 2),
                    is_moving=False,
                    speed_ms=0.0,
                    y=round(ego_y + wa, 2),
                )
            )
            inst_id += 1

    while len(placed) < n_obs and attempts < n_obs * 10:
        attempts += 1
        kind = _weighted_choice(rng, dr_traffic["class_weights"])
        lane = rng.randint(0, road.lanes - 1)
        ahead = rng.uniform(d_min, d_max)
        obs_y = ego_y + ahead
        lat_jitter = rng.uniform(-0.35, 0.35) if kind in ("car", "truck") else rng.uniform(-1.1, 1.1)
        obs_lat = road.lane_lateral(lane) + lat_jitter

        info = EXTENDED_KINDS[kind]
        # Avoid overlapping another obstacle
        conflict = False
        for p in placed:
            p_lat = road.lane_lateral(p.lane) + p.lateral_m
            min_dy = (info["length"] + EXTENDED_KINDS[p.kind]["length"]) * 0.5 + 2.2
            min_dx = (info["width"] + EXTENDED_KINDS[p.kind]["width"]) * 0.5 + 0.5
            if abs(obs_y - p.y) < min_dy and abs(obs_lat - p_lat) < min_dx:
                conflict = True
                break
        if conflict:
            continue

        is_moving = kind in ("car", "truck") and (rng.random() < 0.55)
        spd = round(rng.uniform(2.0, 7.5), 2) if is_moving else 0.0
        h_deg = rng.uniform(-4.0, 4.0) if kind in ("car", "truck") else rng.uniform(-25.0, 25.0)

        spec = SimObstacleSpec(
            instance_id=inst_id,
            kind=kind,
            lane=lane,
            ahead_m=round(ahead, 2),
            lateral_m=round(lat_jitter, 3),
            heading_deg=round(h_deg, 2),
            is_moving=is_moving,
            speed_ms=spd,
            y=round(obs_y, 2),
        )
        placed.append(spec)
        inst_id += 1

    return placed


def generate_dataset(cfg_path: Path):
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    out_root = PROJECT_ROOT / cfg["output_dir"]
    for sub in ("images", "masks_road", "masks_lane", "labels_det", "meta", "splits"):
        (out_root / sub).mkdir(parents=True, exist_ok=True)

    base_seed = int(cfg["seed"])
    rng = random.Random(base_seed)
    np_rng = np.random.default_rng(base_seed)

    cam_base = cfg["camera"]
    W, H = int(cam_base["width"]), int(cam_base["height"])
    renderer = DualPassRenderer(width=W, height=H)

    num_scn = int(cfg["generation"]["num_scenarios"])
    frames_per_scn = int(cfg["generation"]["frames_per_scenario"])
    step_lo, step_hi = cfg["generation"]["step_distance_m"]
    dr = cfg["domain_randomization"]

    scenario_samples: dict[str, list[str]] = {}
    class_counts = {k: 0 for k in EXTENDED_KINDS}
    road_pixel_counts = {0: 0, 1: 0, 2: 0}
    lane_pixel_counts = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}

    t0 = time.perf_counter()
    total_frames = num_scn * frames_per_scn
    pbar = tqdm(total=total_frames, desc="Generating Synthetic ADAS Dataset", unit="frame")

    try:
        for scn_i in range(num_scn):
            scn_seed = base_seed + scn_i * 101
            scn_rng = random.Random(scn_seed)
            scn_id, road, marks_cfg, lighting_cfg, asphalt_base, cast_shadows = build_random_scenario(
                scn_i, cfg, scn_rng
            )
            scenario_samples[scn_id] = []
            ego_y = 2.0

            # Build road & asphalt texture ONCE per scenario (5-8x speedup!)
            renderer.setup_scenario(
                road_spec=road,
                marks_cfg=marks_cfg,
                obstacles=[],
                lighting_cfg=lighting_cfg,
                asphalt_base=asphalt_base,
                cast_shadows=cast_shadows,
                seed=scn_seed,
            )

            for f_i in range(frames_per_scn):
                ego_lane = scn_rng.randint(0, road.lanes - 1)
                pose_mode = _weighted_choice(scn_rng, dr["ego_pose"]["mode_weights"])
                if pose_mode == "centered":
                    lat_off = scn_rng.uniform(-0.24, 0.24)
                    yaw_err_deg = scn_rng.uniform(-2.2, 2.2)
                elif pose_mode == "offset":
                    max_off = min(1.20, road.lane_width * 0.38)
                    lat_off = scn_rng.choice([-1, 1]) * scn_rng.uniform(0.32, max_off)
                    yaw_err_deg = scn_rng.uniform(-4.5, 4.5)
                else:  # diagonal / lane entry
                    lat_off = scn_rng.uniform(-0.95, 0.95)
                    yaw_err_deg = scn_rng.choice([-1, 1]) * scn_rng.uniform(4.5, 11.5)

                ego_lat = road.lane_lateral(ego_lane) + lat_off
                ego_x = road.center_x(ego_y) + ego_lat / road.cos_theta(ego_y)
                ego_psi = road.heading(ego_y) + math.radians(yaw_err_deg)

                obstacles = sample_obstacles_for_frame(ego_y, ego_lane, road, dr["traffic"], scn_rng)
                renderer.update_obstacles(road_spec=road, obstacles=obstacles, seed=scn_seed + f_i)

                jit = cam_base["jitter"]
                cam_frame_cfg = {
                    "pos": [
                        round(cam_base["base_pos"][0] + scn_rng.uniform(*jit["x_m"]), 4),
                        cam_base["base_pos"][1],
                        round(cam_base["base_pos"][2] + scn_rng.uniform(*jit["z_m"]), 4),
                    ],
                    "hfov_deg": round(cam_base["base_hfov_deg"] + scn_rng.uniform(*jit["hfov_deg"]), 2),
                    "pitch_deg": round(cam_base["base_pitch_deg"] + scn_rng.uniform(*jit["pitch_deg"]), 2),
                    "yaw_deg": round(cam_base["base_yaw_deg"] + scn_rng.uniform(*jit["yaw_deg"]), 2),
                    "roll_deg": round(cam_base["base_roll_deg"] + scn_rng.uniform(*jit["roll_deg"]), 2),
                }

                captured = renderer.capture(ego_x, ego_y, ego_psi, cam_frame_cfg)
                rgb_aug, fx_applied = apply_sensor_effects(
                    captured["rgb"], dr["sensor_effects"], scn_rng, np_rng
                )

                sample_id = f"{scn_id}_f{f_i:03d}"
                scenario_samples[scn_id].append(sample_id)

                # Save clean RGB (BGR for cv2.imwrite)
                bgr = cv2.cvtColor(rgb_aug, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(out_root / "images" / f"{sample_id}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])

                # Save 8-bit single-channel lossless PNG masks
                road_m = captured["road_mask"]
                lane_m = captured["lane_mask"]
                cv2.imwrite(str(out_root / "masks_road" / f"{sample_id}.png"), road_m)
                cv2.imwrite(str(out_root / "masks_lane" / f"{sample_id}.png"), lane_m)

                # Save YOLO normalized detection labels
                yolo_lines = []
                for obj in captured["objects"]:
                    cx, cy, nw, nh = obj["bbox_yolo"]
                    yolo_lines.append(f"{obj['class_id']} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                    class_counts[obj["class_name"]] += 1
                (out_root / "labels_det" / f"{sample_id}.txt").write_text(
                    "\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8"
                )

                # Accumulate pixel statistics
                for k in road_pixel_counts:
                    road_pixel_counts[k] += int(np.count_nonzero(road_m == k))
                for k in lane_pixel_counts:
                    lane_pixel_counts[k] += int(np.count_nonzero(lane_m == k))

                # Save rich metadata
                meta = {
                    "sample_id": sample_id,
                    "source": "test3d_synth",
                    "dataset_version": str(cfg["version"]),
                    "scenario_id": scn_id,
                    "session_id": f"{cfg['dataset_name']}_v{cfg['version']}_{scn_id}",
                    "frame_index": f_i,
                    "timestamp_s": round(f_i * 0.5, 2),
                    "seed": scn_seed + f_i,
                    "image": {"width": W, "height": H, "channels": 3},
                    "task_valid": {"road_seg": True, "lane_seg": True, "detection": True},
                    "sim_only_metadata": {
                        "is_simulated_ground_truth": True,
                        "pose_mode": pose_mode,
                        "camera": cam_frame_cfg,
                        "ego": {
                            "x": round(ego_x, 3),
                            "y": round(ego_y, 3),
                            "psi_deg": round(math.degrees(ego_psi), 3),
                            "lane": ego_lane,
                            "lateral_offset_m": round(lat_off, 3),
                            "yaw_error_deg": round(yaw_err_deg, 3),
                        },
                        "road": {
                            "lanes": road.lanes,
                            "lane_width_m": road.lane_width,
                            "shoulder_m": road.shoulder,
                            "curve": list(road.curve) if road.curve else None,
                            "marking_gap": list(road.marking_gap) if road.marking_gap else None,
                            "marks": marks_cfg,
                        },
                        "lighting": lighting_cfg,
                        "sensor_effects": fx_applied,
                    },
                    "objects": captured["objects"],
                }
                (out_root / "meta" / f"{sample_id}.json").write_text(
                    json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
                )

                ego_y += scn_rng.uniform(step_lo, step_hi)
                pbar.update(1)
    finally:
        pbar.close()
        renderer.destroy()

    # Scenario-level split (strictly prevents consecutive frame leakage across train/val/test)
    scn_ids = list(scenario_samples.keys())
    rng.shuffle(scn_ids)
    ratios = cfg["generation"]["split_ratios"]
    n_train = max(1, int(round(len(scn_ids) * float(ratios["train"]))))
    n_val = max(1, int(round(len(scn_ids) * float(ratios["val"]))))
    train_scns = scn_ids[:n_train]
    val_scns = scn_ids[n_train : n_train + n_val]
    test_scns = scn_ids[n_train + n_val :]

    splits = {
        "train": [s for sid in train_scns for s in scenario_samples[sid]],
        "val": [s for sid in val_scns for s in scenario_samples[sid]],
        "test": [s for sid in test_scns for s in scenario_samples[sid]],
    }
    for sp_name, items in splits.items():
        (out_root / "splits" / f"{sp_name}.txt").write_text("\n".join(items) + "\n", encoding="utf-8")

    elapsed = time.perf_counter() - t0
    info_summary = {
        "dataset_name": cfg["dataset_name"],
        "version": str(cfg["version"]),
        "total_samples": total_frames,
        "num_scenarios": num_scn,
        "frames_per_scenario": frames_per_scn,
        "image_size": [W, H],
        "generation_time_s": round(elapsed, 2),
        "fps_generation": round(total_frames / max(1e-3, elapsed), 2),
        "splits": {k: len(v) for k, v in splits.items()},
        "split_scenarios": {"train": len(train_scns), "val": len(val_scns), "test": len(test_scns)},
        "object_counts": class_counts,
        "road_pixel_distribution": road_pixel_counts,
        "lane_pixel_distribution": lane_pixel_counts,
    }
    (out_root / "dataset_info.json").write_text(json.dumps(info_summary, indent=2), encoding="utf-8")
    print(f"\nDone! Generated {total_frames} samples in {elapsed:.1f}s ({info_summary['fps_generation']} FPS) -> {out_root}")


def main():
    ap = argparse.ArgumentParser(description="Generate synthetic ADAS dataset via Test3D Panda3D engine.")
    ap.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "generator_pilot.yaml")
    args = ap.parse_args()
    generate_dataset(args.config)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import copy
import argparse
import csv
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

# Matplotlibがホームディレクトリにキャッシュを書けない環境でも止まりにくくする。
os.environ.setdefault("MPLCONFIGDIR", os.path.join("/private", "tmp", "matplotlib-cache"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", os.path.join("/private", "tmp", "xdg-cache"))
os.makedirs(os.environ["XDG_CACHE_HOME"], exist_ok=True)

import matplotlib.pyplot as plt
import numpy as np

# ---------------------------
# User settings
# ---------------------------
# 例:
#   python BB_IDmatch6.py
#   python BB_IDmatch6.py --input json_data/20_YRB_annotations_bboxes_fixed.json
#   python BB_IDmatch6.py --input json_data/20_YRB_annotations_bboxes_fixed.json --tracks 20 --start-frame 0 --end-frame 1800
INPUT_JSON = "json_data/20_YBR_annotations_bboxes_fixed.json"
OUT_DIR = "tracked_output/20_tracks"

# Noneの場合は入力JSON名から自動生成します。
OUTPUT_JSON_NAME: Optional[str] = None
OUTPUT_TRAJ_NAME: Optional[str] = "YBR_Y.png"
OUTPUT_TRAJ_CSV_NAME: Optional[str] = None

# 軌跡を描画するフレーム区間
# END_FRAMEを含めて描画します
START_FRAME = 299
END_FRAME = 600

# 20匹データを処理する場合は20にします。
N_TRACKS = 20

DT = 1.0

Q_POS = 1.0
Q_VEL = 1.0
R_MEAS = 9.0

USE_SCIPY_IF_AVAILABLE = True
ALLOW_MISSING_DETECTIONS = True

# ★重要:
# N_TRACKSより検出数が多い場合、割り当てられなかったannotationを出力JSONから除外します。
# 20匹解析ではこれをFalseのままにしてください。
KEEP_UNASSIGNED_ANNOTATIONS = False

# 描画設定
FIGSIZE = (8, 8)
DPI = 300
SHOW_START_END = True
INVERT_Y_AXIS = True
DRAW_TANK_BORDER = True

# 各個体ごとの軌跡画像を保存するフォルダ名
INDIVIDUAL_DIR_NAME = "individual_trajectories_YBR_B"


# ---------------------------
# Utilities
# ---------------------------
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def normalize_path(path: str) -> str:
    """Windows形式の区切り文字で書かれた相対パスも現在のOSで扱えるようにする。"""
    if os.path.exists(path):
        return path
    alt_path = path.replace("\\", os.sep)
    if alt_path != path and os.path.exists(alt_path):
        return alt_path
    return alt_path


def auto_output_name(input_json: str, suffix: str) -> str:
    stem = os.path.splitext(os.path.basename(input_json))[0]
    return f"{stem}_{suffix}"


def get_output_json_name(input_json: str) -> str:
    if OUTPUT_JSON_NAME is not None:
        return OUTPUT_JSON_NAME
    return auto_output_name(input_json, "tracked.json")


def get_output_traj_name(input_json: str, start_frame: int, end_frame: int) -> str:
    if OUTPUT_TRAJ_NAME is not None:
        return OUTPUT_TRAJ_NAME
    return auto_output_name(input_json, f"trajectory_frames_{start_frame}_{end_frame}.png")


def get_output_traj_csv_name(input_json: str, start_frame: int, end_frame: int) -> str:
    if OUTPUT_TRAJ_CSV_NAME is not None:
        return OUTPUT_TRAJ_CSV_NAME
    return auto_output_name(input_json, f"trajectory_points_frames_{start_frame}_{end_frame}.csv")


def bbox_center_xywh(bbox_xywh: List[float]) -> Tuple[float, float]:
    x, y, w, h = bbox_xywh
    return x + w / 2.0, y + h / 2.0


def try_hungarian(cost: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if USE_SCIPY_IF_AVAILABLE:
        try:
            from scipy.optimize import linear_sum_assignment
            r, c = linear_sum_assignment(cost)
            return r.astype(int), c.astype(int)
        except Exception:
            pass

    # Greedy fallback: rectangular costにも対応
    n_rows, n_cols = cost.shape
    rows, cols = [], []
    used_rows, used_cols = set(), set()

    pairs = [(float(cost[r, c]), r, c) for r in range(n_rows) for c in range(n_cols)]
    pairs.sort(key=lambda x: x[0])

    for _, r, c in pairs:
        if r in used_rows or c in used_cols:
            continue
        rows.append(r)
        cols.append(c)
        used_rows.add(r)
        used_cols.add(c)
        if len(rows) == min(n_rows, n_cols):
            break

    return np.array(rows, dtype=int), np.array(cols, dtype=int)


# ---------------------------
# Kalman filter
# state: [x, y, vx, vy]
# meas : [x, y]
# ---------------------------
@dataclass
class KF:
    x: np.ndarray
    P: np.ndarray

    def predict(self) -> Tuple[float, float]:
        F = np.array([
            [1, 0, DT, 0],
            [0, 1, 0, DT],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], dtype=float)

        Q = np.diag([Q_POS, Q_POS, Q_VEL, Q_VEL]).astype(float)

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return float(self.x[0]), float(self.x[1])

    def update(self, z_xy: Tuple[float, float]) -> None:
        z = np.array([z_xy[0], z_xy[1]], dtype=float)

        H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=float)

        R = np.diag([R_MEAS, R_MEAS]).astype(float)

        y = z - (H @ self.x)
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y
        I = np.eye(4, dtype=float)
        self.P = (I - K @ H) @ self.P


def build_ann_by_img(annotations: List[dict]) -> Dict[int, List[dict]]:
    ann_by_img: Dict[int, List[dict]] = {}
    for a in annotations:
        ann_by_img.setdefault(int(a["image_id"]), []).append(a)
    return ann_by_img


def select_initial_detections(dets: List[dict]) -> List[Tuple[int, dict]]:
    """
    初期化に使う検出をN_TRACKS個選ぶ。

    検出数が20匹より多いフレームでは、信頼度scoreが高いものを優先してから、
    track IDの初期順が毎回同じになるようにx座標順へ並べる。
    """
    indexed = list(enumerate(dets))
    if len(indexed) > N_TRACKS:
        indexed = sorted(
            indexed,
            key=lambda t: float(t[1].get("score", 1.0)),
            reverse=True,
        )[:N_TRACKS]

    return sorted(indexed, key=lambda t: bbox_center_xywh(t[1]["bbox"])[0])


def assign_track_ids(coco: dict) -> dict:
    """
    COCO-like JSONのannotations[*]["id"]をtrack_idへ上書きする。

    N_TRACKS=20など、元JSON内の検出数より少ない個体数で解析する場合、
    20個体へ割り当てられなかったannotationは出力JSONから除外する。
    """
    coco = copy.deepcopy(coco)

    images = sorted(coco["images"], key=lambda d: int(d["id"]))
    annotations = coco["annotations"]
    ann_by_img = build_ann_by_img(annotations)

    # 検出数がN_TRACKS以上ある最初のフレームを初期化に使う
    first_img = None
    for im in images:
        if len(ann_by_img.get(int(im["id"]), [])) >= N_TRACKS:
            first_img = im
            break

    if first_img is None:
        max_dets = max((len(v) for v in ann_by_img.values()), default=0)
        raise ValueError(
            f"N_TRACKS={N_TRACKS} tracks cannot be initialized. "
            f"Maximum detections in a frame is {max_dets}."
        )

    dets0_all = ann_by_img[int(first_img["id"])]
    dets0_pairs = select_initial_detections(dets0_all)

    kfs: List[KF] = []
    det0_to_tid = {}

    for tid, (det_idx, ann) in enumerate(dets0_pairs):
        cx, cy = bbox_center_xywh(ann["bbox"])
        det0_to_tid[det_idx] = tid
        x0 = np.array([cx, cy, 0.0, 0.0], dtype=float)
        P0 = np.diag([100.0, 100.0, 400.0, 400.0]).astype(float)
        kfs.append(KF(x=x0, P=P0))

    ann_object_to_trackid: Dict[int, int] = {}

    # 初期フレーム: 採用したN_TRACKS個だけ割り当てる
    for det_idx, ann in dets0_pairs:
        tid = det0_to_tid[det_idx]
        ann_object_to_trackid[id(ann)] = int(tid)
        kfs[tid].update(bbox_center_xywh(ann["bbox"]))

    # 以降のフレーム
    start_pos = images.index(first_img) + 1

    for img in images[start_pos:]:
        img_id = int(img["id"])
        dets = ann_by_img.get(img_id, [])

        # 予測は毎フレーム進める
        preds = np.zeros((N_TRACKS, 2), dtype=float)
        for tid in range(N_TRACKS):
            px, py = kfs[tid].predict()
            preds[tid, 0] = px
            preds[tid, 1] = py

        if len(dets) == 0:
            if ALLOW_MISSING_DETECTIONS:
                continue
            raise ValueError(f"image_id={img_id} has no detections.")

        if (not ALLOW_MISSING_DETECTIONS) and len(dets) != N_TRACKS:
            raise ValueError(
                f"image_id={img_id} has {len(dets)} anns, expected {N_TRACKS}."
            )

        det_centers = np.array([bbox_center_xywh(d["bbox"]) for d in dets], dtype=float)
        diff = preds[:, None, :] - det_centers[None, :, :]
        cost = np.sum(diff * diff, axis=2)  # shape: (N_TRACKS, n_detections)

        # N_TRACKSより検出数が多い場合でも、N_TRACKS個だけが割り当てられる
        r_ind, c_ind = try_hungarian(cost)

        for tid, det_j in zip(r_ind.tolist(), c_ind.tolist()):
            ann = dets[det_j]
            kfs[tid].update(tuple(det_centers[det_j]))
            ann_object_to_trackid[id(ann)] = int(tid)

    # annotations[*]["id"]をtrack_idへ上書き
    # N_TRACKSより多い検出や外れ検出は未割当になるため、原則として除外する
    new_annotations = []
    n_unassigned = 0

    for ann in coco["annotations"]:
        tid = ann_object_to_trackid.get(id(ann))

        if tid is None:
            n_unassigned += 1
            if KEEP_UNASSIGNED_ANNOTATIONS:
                # 非推奨: 未割当を残す場合はid=-1にする
                ann.setdefault("original_annotation_id", ann.get("id"))
                ann["id"] = -1
                ann["track_id"] = -1
                new_annotations.append(ann)
            # 通常は除外
            continue

        ann.setdefault("original_annotation_id", ann.get("id"))
        ann["id"] = int(tid)
        ann["track_id"] = int(tid)
        new_annotations.append(ann)

    coco["annotations"] = new_annotations

    print(f"[INFO] Assigned annotations: {len(new_annotations)}")
    print(f"[INFO] Unassigned annotations removed: {n_unassigned}")

    return coco


def extract_tracks_for_interval(
    coco_tracked: dict,
    start_frame: int,
    end_frame: int,
) -> Dict[int, List[Tuple[int, float, float]]]:
    """
    指定フレーム区間内のbbox中心座標をtrack_idごとに取り出す。
    ann["id"] が track_id として上書き済みであることを前提にする。
    """
    tracks: Dict[int, List[Tuple[int, float, float]]] = {tid: [] for tid in range(N_TRACKS)}

    for ann in coco_tracked["annotations"]:
        frame = int(ann["image_id"])
        if start_frame <= frame <= end_frame:
            tid = int(ann["id"])
            if tid < 0:
                continue
            cx, cy = bbox_center_xywh(ann["bbox"])
            tracks.setdefault(tid, []).append((frame, cx, cy))

    for tid in tracks:
        tracks[tid].sort(key=lambda x: x[0])

    return tracks


def write_trajectory_csv(
    coco_tracked: dict,
    start_frame: int,
    end_frame: int,
    out_path: str,
) -> None:
    """指定フレーム区間の軌跡点をCSV保存する。"""
    tracks = extract_tracks_for_interval(coco_tracked, start_frame, end_frame)

    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["frame", "track_id", "x", "y"])
        writer.writeheader()

        for tid in range(N_TRACKS):
            for frame, x, y in tracks.get(tid, []):
                writer.writerow(
                    {
                        "frame": int(frame),
                        "track_id": int(tid),
                        "x": float(x),
                        "y": float(y),
                    }
                )


def setup_axes(ax, width: int, height: int, title: str) -> None:
    ax.set_title(title)
    ax.set_xlabel("x [px]")
    ax.set_ylabel("y [px]")
    ax.set_aspect("equal", adjustable="box")

    if DRAW_TANK_BORDER:
        ax.set_xlim(0, width)
        if INVERT_Y_AXIS:
            ax.set_ylim(height, 0)
        else:
            ax.set_ylim(0, height)
    elif INVERT_Y_AXIS:
        ax.invert_yaxis()

    ax.grid(True, linewidth=0.3, alpha=0.5)


def plot_trajectories(
    coco_tracked: dict,
    start_frame: int,
    end_frame: int,
    out_path: str,
) -> None:
    """指定フレーム区間だけの全個体重ね合わせ軌跡画像を保存する。"""
    images = coco_tracked["images"]
    width = int(images[0].get("width", 2504))
    height = int(images[0].get("height", 2500))

    tracks = extract_tracks_for_interval(coco_tracked, start_frame, end_frame)

    fig, ax = plt.subplots(figsize=FIGSIZE)
    cmap = plt.get_cmap("tab20", max(N_TRACKS, 1))

    for tid in range(N_TRACKS):
        pts = tracks.get(tid, [])
        if len(pts) == 0:
            continue

        xs = np.array([p[1] for p in pts], dtype=float)
        ys = np.array([p[2] for p in pts], dtype=float)
        color = cmap(tid % cmap.N)

        ax.plot(xs, ys, linewidth=1.2, color=color, label=f"ID {tid}")

        if SHOW_START_END:
            ax.scatter(xs[0], ys[0], s=18, marker="o", color=color)
            ax.scatter(xs[-1], ys[-1], s=26, marker="x", color=color)

    setup_axes(ax, width, height, f"Trajectories: frames {start_frame}–{end_frame}")
    if N_TRACKS <= 20:
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def plot_individual_trajectories(
    coco_tracked: dict,
    start_frame: int,
    end_frame: int,
    out_dir: str,
) -> None:
    """指定フレーム区間だけの各個体別軌跡画像を保存する。"""
    ensure_dir(out_dir)

    images = coco_tracked["images"]
    width = int(images[0].get("width", 2504))
    height = int(images[0].get("height", 2500))

    tracks = extract_tracks_for_interval(coco_tracked, start_frame, end_frame)
    cmap = plt.get_cmap("tab20", max(N_TRACKS, 1))

    for tid in range(N_TRACKS):
        pts = tracks.get(tid, [])
        if len(pts) == 0:
            print(f"[WARN] ID {tid}: no points in frames {start_frame}-{end_frame}")
            continue

        xs = np.array([p[1] for p in pts], dtype=float)
        ys = np.array([p[2] for p in pts], dtype=float)
        color = cmap(tid % cmap.N)

        fig, ax = plt.subplots(figsize=FIGSIZE)

        ax.plot(xs, ys, linewidth=1.5, color=color)

        if SHOW_START_END:
            ax.scatter(xs[0], ys[0], s=24, marker="o", color=color)
            ax.scatter(xs[-1], ys[-1], s=36, marker="x", color=color)

        setup_axes(ax, width, height, f"ID {tid}: frames {start_frame}–{end_frame}")
        out_path = os.path.join(
            out_dir,
            f"trajectory_id{tid:02d}_frames_{start_frame}_{end_frame}.png"
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=DPI)
        plt.close(fig)

        print(f"[OK] Saved individual trajectory: {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="COCO-like JSONから20匹分のtrack IDを割り当て、軌跡画像と軌跡CSVを保存します。"
    )
    parser.add_argument("--input", default=INPUT_JSON, help="入力JSONパス")
    parser.add_argument("--out-dir", default=OUT_DIR, help="出力フォルダ")
    parser.add_argument("--tracks", type=int, default=N_TRACKS, help="追跡する個体数")
    parser.add_argument("--start-frame", type=int, default=START_FRAME, help="軌跡出力の開始フレーム")
    parser.add_argument("--end-frame", type=int, default=END_FRAME, help="軌跡出力の終了フレーム")
    return parser.parse_args()


def main() -> None:
    global INPUT_JSON, OUT_DIR, N_TRACKS, START_FRAME, END_FRAME

    args = parse_args()
    INPUT_JSON = normalize_path(args.input)
    OUT_DIR = normalize_path(args.out_dir)
    N_TRACKS = int(args.tracks)
    START_FRAME = int(args.start_frame)
    END_FRAME = int(args.end_frame)

    if N_TRACKS <= 0:
        raise ValueError(f"--tracks must be positive: {N_TRACKS}")
    if START_FRAME > END_FRAME:
        raise ValueError(
            f"--start-frame must be <= --end-frame: {START_FRAME} > {END_FRAME}"
        )
    if not os.path.exists(INPUT_JSON):
        raise FileNotFoundError(
            f"INPUT_JSON が見つかりません: {INPUT_JSON}\n"
            "例: python BB_IDmatch6.py --input json_data/20_YBR_annotations_bboxes_fixed.json"
        )

    ensure_dir(OUT_DIR)

    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        coco = json.load(f)

    coco_tracked = assign_track_ids(coco)

    json_out_path = os.path.join(OUT_DIR, get_output_json_name(INPUT_JSON))
    with open(json_out_path, "w", encoding="utf-8") as f:
        json.dump(coco_tracked, f, ensure_ascii=False, indent=2)

    traj_out_path = os.path.join(
        OUT_DIR,
        get_output_traj_name(INPUT_JSON, START_FRAME, END_FRAME),
    )
    plot_trajectories(
        coco_tracked=coco_tracked,
        start_frame=START_FRAME,
        end_frame=END_FRAME,
        out_path=traj_out_path,
    )

    traj_csv_out_path = os.path.join(
        OUT_DIR,
        get_output_traj_csv_name(INPUT_JSON, START_FRAME, END_FRAME),
    )
    write_trajectory_csv(
        coco_tracked=coco_tracked,
        start_frame=START_FRAME,
        end_frame=END_FRAME,
        out_path=traj_csv_out_path,
    )

    individual_out_dir = os.path.join(OUT_DIR, INDIVIDUAL_DIR_NAME)
    plot_individual_trajectories(
        coco_tracked=coco_tracked,
        start_frame=START_FRAME,
        end_frame=END_FRAME,
        out_dir=individual_out_dir,
    )

    print(f"[OK] Saved tracked JSON: {json_out_path}")
    print(f"[OK] Saved all-individual trajectory image: {traj_out_path}")
    print(f"[OK] Saved trajectory CSV: {traj_csv_out_path}")
    print(f"[OK] Saved individual trajectory images in: {individual_out_dir}")


if __name__ == "__main__":
    main()

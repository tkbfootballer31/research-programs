#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
COCO形式JSONから、フレームごとの NND / IID を算出してCSV出力し、時系列グラフも保存します。

- NND (Nearest Neighbor Distance): 各個体について最も近い別個体までの距離を求め、その平均
- IID (Inter-Individual Distance): 全ペア距離の平均

想定入力: COCO detection/annotation 形式
  - coco["images"]: [{"id": int, "file_name": str, ...}, ...]
  - coco["annotations"]: [{"image_id": int, "bbox": [x,y,w,h], ...}, ...]

使い方:
  1) このファイル先頭の「設定」（JSON_PATH など）を書き換える
  2) python output_bg_clean.py
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe


def _rgb255_to_mpl(rgb: Tuple[int, int, int]) -> Tuple[float, float, float]:
    """RGB(0-255) -> matplotlib用のRGB(0-1)に変換"""
    r, g, b = rgb
    return (r / 255.0, g / 255.0, b / 255.0)


def _luma(rgb01: Tuple[float, float, float]) -> float:
    """相対輝度（sRGB近似）: 0(黒)〜1(白)"""
    r, g, b = rgb01
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _mean_line_color_for_block(rgb255: Tuple[int, int, int]) -> Tuple[float, float, float]:
    """ブロック背景色に対して、平均線（点線）の色を決める。"""
    bg = _rgb255_to_mpl(rgb255)
    mode = str(MEAN_LINE_COLOR_MODE).lower()
    if mode == "match":
        return bg
    if mode == "fixed":
        return _rgb255_to_mpl(tuple(MEAN_LINE_COLOR_FIXED_RGB))
    # auto
    return (0.0, 0.0, 0.0) if _luma(bg) >= float(MEAN_LINE_LUMA_THRESHOLD) else (1.0, 1.0, 1.0)
    """RGB(0-255) -> matplotlib用のRGB(0-1)に変換"""
    r, g, b = rgb
    return (r / 255.0, g / 255.0, b / 255.0)


# === 設定（必要に応じて書き換えてください） ==================================
# 入力JSON（COCO形式）
JSON_PATH = r"/Users/nishimurataiki/napari-BB/json_data/20_YBR_annotations_bboxes_completed.json"

# 出力（None の場合は、入力ファイル名から自動生成）
OUT_CSV_PATH: Optional[str] = None
OUT_PNG_PATH: Optional[str] = None

# 画像の file_name からフレーム番号を推定する（例: frame_000123.bmp -> 123）
# file_name 内の数字列から「末尾のもの」を採用
FRAME_NUMBER_REGEX = r"\d+"

# NaN を含む場合の平均の取り方: True なら NaN を無視して平均
NANSAFE_MEAN = True

# グラフを画面表示するか（保存は常に行います）
SHOW_PLOT = True

# グラフ表示範囲（x軸）
PLOT_FRAME_MIN = 0
PLOT_FRAME_MAX = 900


# y軸の表示範囲（比較しやすく固定）
NND_YMIN = 50
NND_YMAX = 200
IID_YMIN = 180
IID_YMAX = 1000
# === グラフ背景（照射色）設定 ================================================
# 300フレームごとに背景色を切り替えます（例: 0-299, 300-599, 600-899 ...）
BG_BLOCK_SIZE = 300

# 背景色を RGB(0-255) のタプルで指定します。
# ブロック数より色が少ない場合は、先頭から繰り返して使用します。
# 例: 赤→青→黄
BG_COLORS_RGB = [
    (255, 255, 0),   # 0-299
    (0, 0, 255),   # 300-599
    (255, 0, 0), # 600-899
]

# 背景色の濃さ（0.0=透明, 1.0=不透明）。線が見やすいように 0.1-0.25 程度がおすすめ。
BG_ALPHA = 0.15


# --- 平均線（点線）の色設定 ---
# "auto": 背景色が明るい（白っぽい）ときは黒、暗いときは白で描く（背景と被りにくい）
# "match": 背景色と同じ色で描く（従来）
# "fixed": 常に固定色（MEAN_LINE_COLOR_FIXED_RGB）で描く
MEAN_LINE_COLOR_MODE = "auto"  # "auto" | "match" | "fixed"

# MEAN_LINE_COLOR_MODE="fixed" のときに使う RGB(0-255)
MEAN_LINE_COLOR_FIXED_RGB = (0, 0, 0)

# "auto" の判定に使う明るさ閾値（0-1）。これより明るい背景なら黒、暗ければ白。
MEAN_LINE_LUMA_THRESHOLD = 0.8

# 平均線の太さ（見やすさ調整）
MEAN_LINE_WIDTH = 2.0
# ブロック（色）ごとの平均値を、背景と同じ色で注記する
ANNOTATE_BLOCK_MEAN = False
MEAN_TEXT_Y = 0.97  # 0.0-1.0（軸内の高さ。1.0に近いほど上）
# =============================================================================


@dataclass(frozen=True)
class FrameInfo:
    frame: int
    image_id: int
    file_name: str


def _nanmean(x: np.ndarray) -> float:
    return float(np.nanmean(x)) if NANSAFE_MEAN else float(np.mean(x))


def _parse_frame_number(file_name: str, fallback: int) -> int:
    if not file_name:
        return fallback
    ms = re.findall(FRAME_NUMBER_REGEX, file_name)
    if not ms:
        return fallback
    return int(ms[-1])


def _compute_nnd_iid(points_xy: List[Tuple[float, float]]) -> Tuple[float, float]:
    """points_xy: [(x,y), ...] の重心座標リスト -> (NND, IID)"""
    n = len(points_xy)
    if n < 2:
        return (math.nan, math.nan)

    P = np.asarray(points_xy, dtype=float)  # (n,2)
    dist = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(axis=-1))  # (n,n)
    np.fill_diagonal(dist, np.inf)

    # NND: 各点の最近傍距離の平均
    nnd = float(np.mean(np.min(dist, axis=1)))

    # IID: 上三角（対角除く）の平均
    iu = np.triu_indices(n, k=1)
    iid = float(np.mean(dist[iu]))
    return (nnd, iid)


def _auto_out_paths(json_path: str) -> Tuple[str, str]:
    base, _ = os.path.splitext(json_path)
    return (base + "_nnd_iid_timeseries.csv", base + "_nnd_iid_timeseries.png")


def _shade_blocks(ax, frames: np.ndarray) -> None:
    """表示範囲内のブロック背景を塗る（axvspan）。"""
    if frames.size == 0:
        return

    f_min = int(np.min(frames))
    f_max = int(np.max(frames))
    block_ids = np.unique(frames // int(BG_BLOCK_SIZE))

    for bid in block_ids:
        start = int(bid) * int(BG_BLOCK_SIZE)
        end = start + int(BG_BLOCK_SIZE) - 1
        s = max(start, f_min)
        e = min(end, f_max)
        if s > e:
            continue
        rgb = BG_COLORS_RGB[int(bid) % len(BG_COLORS_RGB)]
        ax.axvspan(
            s - 0.5,
            e + 0.5,
            facecolor=_rgb255_to_mpl(rgb),
            alpha=float(BG_ALPHA),
            zorder=0,
        )



def _draw_block_mean_lines(ax, frames: np.ndarray, y_series: np.ndarray, label: str) -> None:
    """
    300フレームごとの平均値を、そのブロック範囲だけ水平線として描画する（数値ラベルは出さない）。
    線色は背景色（照射色）と同じにする。
    """
    if frames.size == 0:
        return

    block_ids = np.unique(frames // int(BG_BLOCK_SIZE))

    for bid in block_ids:
        start = int(bid) * int(BG_BLOCK_SIZE)
        end = start + int(BG_BLOCK_SIZE) - 1

        mask = (frames >= start) & (frames <= end)
        vals = y_series[mask]
        if vals.size == 0:
            continue

        mval = _nanmean(vals)
        rgb = BG_COLORS_RGB[int(bid) % len(BG_COLORS_RGB)]
        color = _mean_line_color_for_block(rgb)
        # ブロックの範囲にだけ平均線を引く（セグメント）
        ax.hlines(
            y=mval,
            xmin=start,
            xmax=end,
            colors=[color],
            linestyles="--",
            linewidth=float(MEAN_LINE_WIDTH),
            zorder=1.8,
            label=f"{label} mean (block)" if False else None,  # 凡例には出さない
        )
def _annotate_block_means(ax, frames: np.ndarray, y_series: np.ndarray, label: str) -> None:
    """ブロックごとの平均値を、背景色と同じ色で注記する（テキストのみ）。"""
    if not ANNOTATE_BLOCK_MEAN or frames.size == 0:
        return

    # frame -> block_id
    block_ids = np.unique(frames // int(BG_BLOCK_SIZE))
    # x はデータ座標、y は軸内座標（0-1）に固定
    xaxis_transform = ax.get_xaxis_transform()

    for bid in block_ids:
        start = int(bid) * int(BG_BLOCK_SIZE)
        end = start + int(BG_BLOCK_SIZE) - 1

        # このブロックに属する点だけ抜く
        mask = (frames >= start) & (frames <= end)
        vals = y_series[mask]
        if vals.size == 0:
            continue
        m = _nanmean(vals)

        # 表示範囲内でのブロック中心に置く
        s = max(start, int(frames.min()))
        e = min(end, int(frames.max()))
        x = (s + e) / 2.0

        rgb = BG_COLORS_RGB[int(bid) % len(BG_COLORS_RGB)]
        color = _mean_line_color_for_block(rgb)
        # 読みやすくするための縁取り
        text = f"{label} mean={m:.2f}"
        ax.text(
            x,
            float(MEAN_TEXT_Y),
            text,
            transform=xaxis_transform,
            ha="center",
            va="top",
            fontsize=9,
            color=color,
            zorder=3,
            path_effects=[pe.withStroke(linewidth=3, foreground="black", alpha=0.6)],
        )


def main() -> None:
    if not JSON_PATH or not os.path.exists(JSON_PATH):
        raise FileNotFoundError(
            f"JSON_PATH が見つかりません: {JSON_PATH}\n"
            "先頭の設定で JSON_PATH を正しいパスに書き換えてください。"
        )

    with open(JSON_PATH, "r", encoding="utf-8") as f:
        coco = json.load(f)

    # image_id -> centroid list
    pts_by_image_id: Dict[int, List[Tuple[float, float]]] = {}
    for ann in coco.get("annotations", []):
        if "bbox" not in ann:
            continue
        image_id = int(ann["image_id"])
        x, y, w, h = ann["bbox"]
        pts_by_image_id.setdefault(image_id, []).append((x + w / 2.0, y + h / 2.0))

    # frames
    images = sorted(coco.get("images", []), key=lambda d: int(d["id"]))
    rows: List[Dict[str, object]] = []

    for img in images:
        image_id = int(img["id"])
        file_name = str(img.get("file_name", ""))
        frame = _parse_frame_number(file_name, fallback=image_id)

        points = pts_by_image_id.get(image_id, [])
        n = len(points)
        nnd, iid = _compute_nnd_iid(points)

        rows.append(
            {
                "frame": frame,
                "image_id": image_id,
                "file_name": file_name,
                "n": n,
                "nnd": nnd,
                "iid": iid,
            }
        )

    df = pd.DataFrame(rows).sort_values(["frame", "image_id"]).reset_index(drop=True)

    # 300フレームごとのブロックID（背景色と同じ区切り）
    df["block_id"] = (df["frame"].astype(int) // int(BG_BLOCK_SIZE)).astype(int)
    # 全体平均の横線は描かない（要望により削除）
    # 出力パス
    out_csv, out_png = _auto_out_paths(JSON_PATH)
    if OUT_CSV_PATH is not None:
        out_csv = OUT_CSV_PATH
    if OUT_PNG_PATH is not None:
        out_png = OUT_PNG_PATH

    # CSV保存
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[OK] CSV saved: {out_csv}")

    # --- グラフ用データ（0-900表示に絞る） ---
    dfp = df[(df["frame"] >= int(PLOT_FRAME_MIN)) & (df["frame"] <= int(PLOT_FRAME_MAX))].copy()
    frames = dfp["frame"].astype(int).to_numpy()
    nnd_series = dfp["nnd"].to_numpy(dtype=float)
    iid_series = dfp["iid"].to_numpy(dtype=float)

    # --- プロット（見やすさ重視：NNDとIIDを上下2段に分ける） ---
    fig, (ax_nnd, ax_iid) = plt.subplots(2, 1, sharex=True, figsize=(11, 6))

    # 背景色（照射色）
    _shade_blocks(ax_nnd, frames)
    _shade_blocks(ax_iid, frames)

    # NND
    ax_nnd.plot(dfp["frame"], dfp["nnd"], label="NND", zorder=2)
    _draw_block_mean_lines(ax_nnd, frames, nnd_series, "NND")
    ax_nnd.set_ylabel("NND (pixels)")
    ax_nnd.set_ylim(float(NND_YMIN), float(NND_YMAX))
    ax_nnd.grid(True, alpha=0.25)

    # IID
    ax_iid.plot(dfp["frame"], dfp["iid"], label="IID", zorder=2)
    _draw_block_mean_lines(ax_iid, frames, iid_series, "IID")
    ax_iid.set_ylabel("IID (pixels)")
    ax_iid.set_ylim(float(IID_YMIN), float(IID_YMAX))
    ax_iid.set_xlabel("Frame")
    ax_iid.grid(True, alpha=0.25)

    # x範囲を 0-900 に固定（データが0-899でもOK）
    ax_iid.set_xlim(int(PLOT_FRAME_MIN), int(PLOT_FRAME_MAX))
    # 目盛り（見やすく）
    ax_iid.set_xticks(np.arange(int(PLOT_FRAME_MIN), int(PLOT_FRAME_MAX) + 1, 100))

    # ブロック（色）ごとの平均値注記（テキストのみ・背景と同色）
    _annotate_block_means(ax_iid, frames, iid_series, "IID")

    # 凡例は図の上にまとめて表示（線と被りにくい）
    handles1, labels1 = ax_nnd.get_legend_handles_labels()
    handles2, labels2 = ax_iid.get_legend_handles_labels()
    fig.legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="center left",
        frameon=True,
        bbox_to_anchor=(1.01, 0.5),
    )

    fig.suptitle("NND / IID time series (background = illumination color)", y=0.98)
    fig.tight_layout(rect=(0, 0, 0.82, 0.93))  # 上部に凡例スペースを確保

    fig.savefig(out_png, dpi=200)
    print(f"[OK] PNG saved: {out_png}")

    if SHOW_PLOT:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()

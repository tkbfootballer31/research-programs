# plot_nnd_iid_timeseries_config_cm.py
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# 設定（ここだけ編集すればOK）
# ============================================================

CONFIG = {
    # --- Excel ---
    "excel_path": r"/Users/nishimurataiki/Documents/R/result/20_BRY_annotations_bboxes_completed_nnd_iid_timeseries.xlsx",  # ★ここを変更
    "sheet": 0,  # 0始まりのsheet index 例: 0 / 1 / 2 ...  もしくは "Sheet1" のような名前でもOK

    # 列名（Excelの列名に合わせる）
    "col_frame": "frame",   # 例: "Frame"
    "col_nnd": "nnd",       # 例: "NND"
    "col_iid": "iid",       # 例: "IID"

    # --- 出力 ---
    "output_path": "nnd_iid_timeseries_cm.png",
    "figsize": (16, 5),
    "dpi": 150,

    # --- 軸範囲（Noneなら自動）---
    "xlim": (None, None),   # 例: (0, 900)
    "ylim": (None, None),   # 例: (0, 80) など（cmに変換後のレンジに合わせる）

    # --- 単位変換（★今回追加）---
    # ExcelのNND/IIDはピクセル。12 px = 1 cm なので cm = px / 12
    "px_per_cm": 12.0,
    "convert_to_cm": True,  # ★cmに変換するなら True（デフォルトTrue）

    # --- 軸の単位（上端表示用）---
    "x_unit": "frames",
    "y_unit": "cm",  # ★cmにする

    # --- 文字サイズ（★ここで調整可能）---
    "tick_fontsize": 20,    # ★軸の数字（目盛）サイズ
    "label_fontsize": 16,   # x/yラベルサイズ
    "title_fontsize": 18,   # タイトルサイズ
    "unit_fontsize": 14,    # 上端に出す単位テキストのサイズ

    # --- 背景（色ブロック）---
    "block_len": 300,  # 300フレームごとに背景色を切り替える
    "bg_colors": ["lightskyblue","mistyrose", "khaki"],  # ★順番をここで変更
    "bg_alpha": 0.35,

    # --- 線スタイル ---
    "iid_color": "black",
    "nnd_color": "darkgreen",
    "line_width": 2.0,

    # --- 平均線（色ブロックごと）---
    "show_means": False,      # ★必要なら True
    "mean_line_style": "--",
    "mean_line_width": 1.5,
    "mean_alpha": 0.9,

    # --- 見た目 ---
    "title": "IID / NND Time Series (cm)",
    "xlabel": "Frame",
    "ylabel": "Value",
    "grid_alpha": 0.25,

    # 凡例（外側：被り防止）
    "legend_loc": "upper left",
    "legend_bbox_to_anchor": (1.01, 1.0),

    # 単位表示の位置（上端）
    "x_unit_pos": (0.995, 1.02),  # (x, y) axes fraction
    "y_unit_pos": (0.0, 1.02),    # (x, y) axes fraction
}


# ============================================================
# 実装（基本触らなくてOK）
# ============================================================

def _validate_config(cfg: dict):
    excel_path = Path(cfg["excel_path"])
    if not excel_path.exists():
        raise FileNotFoundError(f"Excel file not found: {excel_path}")

    if not isinstance(cfg["bg_colors"], (list, tuple)) or len(cfg["bg_colors"]) == 0:
        raise ValueError("bg_colors must be a non-empty list like ['lightskyblue','khaki','mistyrose'].")

    xlim = cfg.get("xlim", (None, None))
    ylim = cfg.get("ylim", (None, None))
    if xlim is None or len(xlim) != 2:
        raise ValueError("xlim must be a tuple like (xmin, xmax) or (None, None).")
    if ylim is None or len(ylim) != 2:
        raise ValueError("ylim must be a tuple like (ymin, ymax) or (None, None).")

    if cfg.get("convert_to_cm", False):
        px_per_cm = float(cfg.get("px_per_cm", 0))
        if px_per_cm <= 0:
            raise ValueError("px_per_cm must be > 0 (e.g., 12.0).")


def _read_excel(cfg: dict) -> pd.DataFrame:
    try:
        df = pd.read_excel(cfg["excel_path"], sheet_name=cfg["sheet"])
    except ImportError as e:
        msg = str(e)
        if "openpyxl" in msg:
            raise ImportError(
                "openpyxl が未インストールのため .xlsx を読めません。\n"
                "以下のどちらかを実行してください：\n"
                "  conda activate napari && conda install -c conda-forge openpyxl\n"
                "  conda activate napari && pip install openpyxl\n"
            ) from e
        raise

    required = [cfg["col_frame"], cfg["col_nnd"], cfg["col_iid"]]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Required columns not found: {missing}\nAvailable columns: {list(df.columns)}"
        )

    df = df.copy()
    df[cfg["col_frame"]] = pd.to_numeric(df[cfg["col_frame"]], errors="coerce")
    df[cfg["col_nnd"]] = pd.to_numeric(df[cfg["col_nnd"]], errors="coerce")
    df[cfg["col_iid"]] = pd.to_numeric(df[cfg["col_iid"]], errors="coerce")

    df = df.dropna(subset=[cfg["col_frame"], cfg["col_nnd"], cfg["col_iid"]])
    df = df.sort_values(cfg["col_frame"])
    return df


def _convert_units_if_needed(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """NND/IIDを px -> cm に変換する。"""
    if not cfg.get("convert_to_cm", False):
        return df

    px_per_cm = float(cfg["px_per_cm"])
    out = df.copy()
    out[cfg["col_nnd"]] = out[cfg["col_nnd"]] / px_per_cm
    out[cfg["col_iid"]] = out[cfg["col_iid"]] / px_per_cm
    return out


def _apply_background(ax, frames: np.ndarray, cfg: dict):
    xmin_cfg, xmax_cfg = cfg["xlim"]
    x_min = float(np.nanmin(frames)) if xmin_cfg is None else float(xmin_cfg)
    x_max = float(np.nanmax(frames)) if xmax_cfg is None else float(xmax_cfg)

    block_len = int(cfg["block_len"])
    bg_colors = list(cfg["bg_colors"])

    first_block = int(np.floor(x_min / block_len))
    last_block = int(np.floor(x_max / block_len))

    for b in range(first_block, last_block + 1):
        start = b * block_len
        end = (b + 1) * block_len
        color = bg_colors[b % len(bg_colors)]
        ax.axvspan(start, end, alpha=cfg["bg_alpha"], color=color, zorder=0)


def _draw_means(ax, df: pd.DataFrame, cfg: dict):
    if not cfg["show_means"]:
        return

    block_len = int(cfg["block_len"])
    frame_col = cfg["col_frame"]

    xmin_cfg, xmax_cfg = cfg["xlim"]
    x_min = float(df[frame_col].min()) if xmin_cfg is None else float(xmin_cfg)
    x_max = float(df[frame_col].max()) if xmax_cfg is None else float(xmax_cfg)

    first_block = int(np.floor(x_min / block_len))
    last_block = int(np.floor(x_max / block_len))

    df2 = df.assign(_block=(df[frame_col] // block_len).astype(int))

    for b in range(first_block, last_block + 1):
        start = b * block_len
        end = (b + 1) * block_len
        sub = df2[df2["_block"] == b]
        if sub.empty:
            continue

        iid_mean = float(sub[cfg["col_iid"]].mean())
        nnd_mean = float(sub[cfg["col_nnd"]].mean())

        ax.hlines(
            iid_mean, start, end,
            colors=cfg["iid_color"],
            linestyles=cfg["mean_line_style"],
            linewidth=cfg["mean_line_width"],
            alpha=cfg["mean_alpha"],
            zorder=1
        )
        ax.hlines(
            nnd_mean, start, end,
            colors=cfg["nnd_color"],
            linestyles=cfg["mean_line_style"],
            linewidth=cfg["mean_line_width"],
            alpha=cfg["mean_alpha"],
            zorder=1
        )


def _apply_fonts(ax, cfg: dict):
    ax.tick_params(axis="both", which="major", labelsize=cfg["tick_fontsize"])


def _add_units_on_top(ax, cfg: dict):
    x_unit = cfg.get("x_unit", "")
    y_unit = cfg.get("y_unit", "")

    x_text = cfg["xlabel"] + (f" ({x_unit})" if x_unit else "")
    y_text = cfg["ylabel"] + (f" ({y_unit})" if y_unit else "")

    ax.text(
        cfg["x_unit_pos"][0], cfg["x_unit_pos"][1],
        x_text,
        transform=ax.transAxes,
        ha="right", va="bottom",
        fontsize=cfg["unit_fontsize"]
    )
    ax.text(
        cfg["y_unit_pos"][0], cfg["y_unit_pos"][1],
        y_text,
        transform=ax.transAxes,
        ha="left", va="bottom",
        fontsize=cfg["unit_fontsize"]
    )


def plot_from_excel(cfg: dict):
    _validate_config(cfg)
    df = _read_excel(cfg)

    # ★単位変換（px -> cm）
    df = _convert_units_if_needed(df, cfg)

    frame_col = cfg["col_frame"]
    frames = df[frame_col].to_numpy()
    nnd = df[cfg["col_nnd"]].to_numpy()
    iid = df[cfg["col_iid"]].to_numpy()

    fig, ax = plt.subplots(figsize=cfg["figsize"], dpi=cfg["dpi"])

    _apply_background(ax, frames, cfg)

    ax.plot(frames, iid, label="IID", color=cfg["iid_color"], linewidth=cfg["line_width"], zorder=2)
    ax.plot(frames, nnd, label="NND", color=cfg["nnd_color"], linewidth=cfg["line_width"], zorder=2)

    _draw_means(ax, df, cfg)

    ax.set_title(cfg["title"], fontsize=cfg["title_fontsize"])
    ax.set_xlabel(cfg["xlabel"], fontsize=cfg["label_fontsize"])
    ax.set_ylabel(cfg["ylabel"], fontsize=cfg["label_fontsize"])

    xmin, xmax = cfg["xlim"]
    ymin, ymax = cfg["ylim"]
    if xmin is not None or xmax is not None:
        ax.set_xlim(left=xmin, right=xmax)
    if ymin is not None or ymax is not None:
        ax.set_ylim(bottom=ymin, top=ymax)

    ax.grid(True, alpha=cfg["grid_alpha"])
    _apply_fonts(ax, cfg)
    _add_units_on_top(ax, cfg)

    ax.legend(
        loc=cfg["legend_loc"],
        bbox_to_anchor=cfg["legend_bbox_to_anchor"],
        borderaxespad=0.0,
        fontsize=cfg["tick_fontsize"]
    )

    plt.tight_layout()
    out_path = Path(cfg["output_path"])
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Saved: {out_path.resolve()}")


if __name__ == "__main__":
    plot_from_excel(CONFIG)

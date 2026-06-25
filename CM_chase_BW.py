import pygame
import sys
import time

# =============================
# CM_chase_cycle.py（交互反転：黒背景/白円 ↔ 白背景/黒円）
#   - 外部から step(x, y, circle_radius, fps=32) を毎フレーム呼ぶ想定
#   - notify_capture_started()/notify_capture_stopped() で自動切替の開始/停止
#   - 'r' で最初の状態（黒背景/白円）にリセット
#   - デモ実行時は 's' で開始、'e' で停止
# =============================

pygame.init()
width, height = 650, 650
screen = pygame.display.set_mode((width, height))
pygame.display.set_caption("CM_chase (alt bg/fg toggle)")
clock = pygame.time.Clock()

# スケーリングと半径まわり
base_unit  = min(width, height)
min_radius = max(1, base_unit // 100)

# ==== 半径の上限（ピクセル） ====
# None なら制限なし。例: 200 にすると最大半径200pxにクランプ
MAX_RADIUS = None

# ---- 交互切替の定義（(円色, 背景色) の並び）----
WHITE = (0, 0, 0)
BLACK = (255, 255, 255)
PAIR_LIST = [
    (WHITE, BLACK),  # 最初: 円=白, 背景=黒
    (BLACK, WHITE),  # 次:   円=黒, 背景=白
]
PAIR_IDX = 0  # 現在のペア番号

# 現在の描画色
circle_color, bg_color = PAIR_LIST[PAIR_IDX]

# 切替周期（秒）
TOGGLE_INTERVAL_SEC = 60
_next_change = float('inf')  # 起動直後は自動切替しない
_cycle_enabled = False       # notify_capture_started() で True になる


def _apply_pair(idx: int):
    """PAIR_LIST[idx] を現在色に反映"""
    global circle_color, bg_color
    circle_color, bg_color = PAIR_LIST[idx]


def _toggle_pair():
    """次のペアに交互切替"""
    global PAIR_IDX
    PAIR_IDX = (PAIR_IDX + 1) % len(PAIR_LIST)
    _apply_pair(PAIR_IDX)


# ------------------------------
# 公開API：cap 側から呼ぶ
# ------------------------------
def step(x: int, y: int, circle_radius: int, fps: int = 32):
    """外部から重心座標と円半径を渡すための関数。毎フレーム呼んでよい。"""
    global _next_change, _cycle_enabled

    # --- 入力正規化 ---
    x = int(max(0, min(width  - 1, x)))
    y = int(max(0, min(height - 1, y)))
    r = int(max(min_radius, circle_radius))
    if MAX_RADIUS is not None:
        r = min(r, MAX_RADIUS)

    # --- イベント処理（ウィンドウ操作 & リセット） ---
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            sys.exit()
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_r:
                reset_toggle()

    # --- 指定秒ごとの自動交互切替 ---
    now = time.perf_counter()
    if _cycle_enabled and now >= _next_change:
        _toggle_pair()
        _next_change += TOGGLE_INTERVAL_SEC

    # --- 描画 ---
    screen.fill(bg_color)
    pygame.draw.circle(screen, circle_color, (x, y), r)
    pygame.display.flip()

    # FPS 目安
    clock.tick(max(1, int(fps)))


# ------------------------------
# 追加API：撮影開始/終了通知
# ------------------------------
def notify_capture_started(reset_to_first_pair: bool = True):
    """撮影開始時に呼ぶ。以後、指定秒ごとに黒/白を交互に反転する。"""
    global _cycle_enabled, _next_change, PAIR_IDX
    _cycle_enabled = True
    if reset_to_first_pair:
        PAIR_IDX = 0
        _apply_pair(PAIR_IDX)
    _next_change = time.perf_counter() + TOGGLE_INTERVAL_SEC


def notify_capture_stopped():
    """撮影終了時に呼ぶ。自動反転を停止（色は最後のまま）。"""
    global _cycle_enabled
    _cycle_enabled = False


def is_color_cycle_enabled() -> bool:
    """自動反転が有効かどうかを返す。"""
    return _cycle_enabled


def reset_toggle():
    """交互切替を最初（黒背景/白円）に戻し、次の切替を周期後に設定。"""
    global PAIR_IDX, _next_change
    PAIR_IDX = 0
    _apply_pair(PAIR_IDX)
    _next_change = time.perf_counter() + TOGGLE_INTERVAL_SEC


def set_toggle_seconds(seconds: float):
    """交互切替の周期（秒）を変更。"""
    global TOGGLE_INTERVAL_SEC, _next_change
    TOGGLE_INTERVAL_SEC = max(0.1, float(seconds))
    _next_change = time.perf_counter() + TOGGLE_INTERVAL_SEC


def set_max_radius(px):
    """
    円の半径上限を設定する。px に None を渡すと制限を無効化。
    例) set_max_radius(200), set_max_radius(None)
    """
    global MAX_RADIUS
    MAX_RADIUS = None if px is None else int(max(1, px))


# ----------------------------

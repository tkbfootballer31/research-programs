import pygame
import sys
import time

# =============================
# CM_chase.py （撮影開始に同期して30秒ごと色変化）
#   - 外部から step(x, y, circle_radius, fps=32) を毎フレーム呼ぶ想定
#   - 【新規】notify_capture_started()/notify_capture_stopped() を追加
#       → 撮影開始から30秒ごとに円の色を自動巡回（停止で自動切替も停止）
#   - 手動切替（1〜4キー）後は、サイクル有効時に次の30秒で再び自動切替
# =============================

# ------------------------------
# 初期設定
# ------------------------------
pygame.init()
width, height = 650, 650
screen = pygame.display.set_mode((width, height))
pygame.display.set_caption("CM_chase (capture-synced 30s Color Cycle)")
clock = pygame.time.Clock()

# スケーリングと色の初期値（既存互換）
base_unit   = min(width, height)
min_radius  = max(1, base_unit // 100)

# ==== 半径の上限（ピクセル） ====
# None なら制限なし。例: 200 にすると最大半径200pxにクランプされます。
MAX_RADIUS = None


# 既存の初期色と背景色（必要に応じて変更）
circle_color = (0, 200, 255)  # 初期色（RGB）
bg_color     = (255, 255 , 255)

# ==== 色サイクル設定（RGB） ====
COLOR_CYCLE_SEC = 60.0
COLOR_LIST = [
    (255, 255,   0),  # 黄
    (255,   0,   0),  # 赤
    (  0,   0, 255),  # 青
    (0  ,   0,   0),  # 黒
    (255, 255, 255),  # 白
    (0,   255, 255),  # シアン
]
_color_idx     = 0
_next_change   = float('inf')  # 起動直後は自動切替しない
_cycle_enabled = False         # 撮影開始で True になる


# ------------------------------
# 公開API：cap 側から呼ぶ
#   既存互換シグネチャ: step(x, y, circle_radius, fps=32)
# ------------------------------

def step(x: int, y: int, circle_radius: int, fps: int = 32):
    """外部から重心座標と円半径を渡すための関数。毎フレーム呼んでよい。"""
    global circle_color, bg_color, _color_idx, _next_change, _cycle_enabled

    # --- 入力正規化 ---
    x = int(max(0, min(width  - 1, x)))
    y = int(max(0, min(height - 1, y)))
    r = int(max(min_radius, circle_radius))

    if MAX_RADIUS is not None:
     r = min(r, MAX_RADIUS)


    # --- イベント処理（ウィンドウ操作 & 手動色切替） ---
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            sys.exit()
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_1:
                circle_color = (255, 0, 0);   bg_color = (255, 255, 255)
                if _cycle_enabled:
                    _next_change = time.perf_counter() + COLOR_CYCLE_SEC
            elif event.key == pygame.K_2:
                circle_color = (255, 255, 0);   bg_color = (255, 255, 255)
                if _cycle_enabled:
                    _next_change = time.perf_counter() + COLOR_CYCLE_SEC
            elif event.key == pygame.K_3:
                circle_color = (0, 0, 255);   bg_color = (255, 255, 255)
                if _cycle_enabled:
                    _next_change = time.perf_counter() + COLOR_CYCLE_SEC
            elif event.key == pygame.K_4:
                circle_color = (255, 255, 255); bg_color = (0, 0, 0)
                if _cycle_enabled:
                    _next_change = time.perf_counter() + COLOR_CYCLE_SEC
            elif event.key == pygame.K_r:
                reset_color_cycle()

    # --- 撮影開始に同期した30秒ごとの自動色サイクル ---
    now = time.perf_counter()
    if _cycle_enabled and now >= _next_change:
        _color_idx = (_color_idx + 1) % len(COLOR_LIST)
        circle_color = COLOR_LIST[_color_idx]
        _next_change += COLOR_CYCLE_SEC

    # --- 描画 ---
    screen.fill(bg_color)
    pygame.draw.circle(screen, circle_color, (x, y), r)
    pygame.display.flip()

    # FPS 目安
    clock.tick(max(1, int(fps)))


# ------------------------------
# 追加API：撮影開始/終了通知（ここでサイクルを開始・停止）
# ------------------------------

def notify_capture_started(reset_to_first_color: bool = True):
    """撮影開始時に呼ぶ。以後30秒ごとに色を巡回する。"""
    global _cycle_enabled, _next_change, _color_idx, circle_color
    _cycle_enabled = True
    if reset_to_first_color:
        _color_idx = 0
        circle_color = COLOR_LIST[_color_idx]
    _next_change = time.perf_counter() + COLOR_CYCLE_SEC


def notify_capture_stopped():
    """撮影終了時に呼ぶ。自動色巡回を停止する（色は最後のまま）。"""
    global _cycle_enabled
    _cycle_enabled = False


def is_color_cycle_enabled() -> bool:
    """自動色巡回が有効かどうかを返す。"""
    return _cycle_enabled


# ------------------------------
# 任意：cap 側と手動同期したい時に使える関数
# ------------------------------

def reset_color_cycle():
    """色サイクルを最初の色に戻し、次の切替を30秒後に設定（有効/無効は変更しない）。"""
    global _color_idx, _next_change, circle_color
    _color_idx = 0
    circle_color = COLOR_LIST[_color_idx]
    _next_change = time.perf_counter() + COLOR_CYCLE_SEC


def set_color_cycle_seconds(seconds: float):
    """自動色切替の周期（秒）を変更。"""
    global COLOR_CYCLE_SEC, _next_change
    COLOR_CYCLE_SEC = max(0.1, float(seconds))
    _next_change = time.perf_counter() + COLOR_CYCLE_SEC


def set_bg_color(rgb_tuple):
    """背景色を変更（RGBタプル）。"""
    global bg_color
    bg_color = tuple(int(v) for v in rgb_tuple)

def set_max_radius(px):
    """
    円の半径上限を設定する。px に None を渡すと制限を無効化。
    例) set_max_radius(200), set_max_radius(None)
    """
    global MAX_RADIUS
    MAX_RADIUS = None if px is None else int(max(1, px))



# ------------------------------
# 直接実行時の簡易デモ（任意）
# ------------------------------
if __name__ == "__main__":
    import math
    t0 = time.perf_counter()
    r  = base_unit // 20
    try:
        # デモでは 's' キーで撮影開始、'e' キーで終了を擬似
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit(); sys.exit()
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_s:
                        notify_capture_started()
                    elif event.key == pygame.K_e:
                        notify_capture_stopped()

            t = time.perf_counter() - t0
            cx = width//2  + int(120 * math.cos(t))
            cy = height//2 + int(120 * math.sin(t))
            step(cx, cy, r, fps=60)
    except KeyboardInterrupt:
        pygame.quit(); sys.exit()

import pygame
import random
import sys

# ------------------------------
# 初期設定
# ------------------------------
pygame.init()
width, height = 650,650
screen = pygame.display.set_mode((width, height))
pygame.display.set_caption("外からループ制御する描画")
clock = pygame.time.Clock()

# スケーリングと色の初期値
base_unit = min(width, height)
circle_radius = 100
radius_step = base_unit // 180
min_radius = base_unit // 100

circle_color = (0, 200, 255)
bg_color = (255, 255, 255)

# ------------------------------
# 1フレームごとの描画＋イベント処理関数
# ------------------------------
def step(x, y, circle_radius, fps=32):
    #global circle_radius, circle_color, bg_color
    global  circle_color, bg_color
    
    
    # 座標をウィンドウ内に制限
    # x = max(0, min(width, x))
    # y = max(0, min(height, y))


    # イベント処理（キー入力）
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            sys.exit()
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_UP:
                circle_radius += radius_step
            elif event.key == pygame.K_DOWN:
                circle_radius = max(min_radius, circle_radius - radius_step)
            elif event.key == pygame.K_1:
                circle_color = (255, 0, 0)
                bg_color = (255, 255, 255)
            elif event.key == pygame.K_2:
                circle_color = (0, 0, 255)
                bg_color = (255, 255, 255)
            elif event.key == pygame.K_3:
                circle_color = (255, 255, 0)
                bg_color = (255, 255, 255)
            elif event.key == pygame.K_4:
                circle_color = (255, 255, 255)
                bg_color = (0, 0, 0)
            elif event.key == pygame.K_5:
                circle_radius = 2*circle_radius
            elif event.key == pygame.K_6:
                circle_radius = 1/2*circle_radius

    # 描画処理
    screen.fill(bg_color)
    pygame.draw.circle(screen, circle_color, (int(x), int(y)), circle_radius)
    pygame.display.flip()
    clock.tick(fps)

# ------------------------------
# メイン：外部ループでランダムウォーク制御
# ------------------------------
# cx, cy = width // 2, height // 2
# step_size = 20

# sample version
# for t in range(1000):
#     # ランダムウォーク
#     cx += random.randint(-step_size, step_size)
#     cy += random.randint(-step_size, step_size)

#     # 描画（1フレーム）
#     step(cx, cy)

# 魚の重心(x,y)を計算したら
# step(x,y)

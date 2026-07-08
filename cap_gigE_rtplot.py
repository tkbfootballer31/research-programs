import csv
from itertools import combinations
import cv2
import numpy as np
import time
import os
from pathlib import Path
from collections import deque
from threading import Thread
from queue import Queue, Full
from harvesters.core import Harvester
from ultralytics import YOLO
import CM_chase as CM  # 撮影開始/終了を通知して色サイクルを同期させる
try:
    from compute_powerlaw_interval_only import analyze_trajectory_array, save_result as save_powerlaw_result
except Exception as e:
    analyze_trajectory_array = None
    save_powerlaw_result = None
    POWERLAW_IMPORT_ERROR = e
else:
    POWERLAW_IMPORT_ERROR = None
# CM.set_max_radius(150)
# =============================================================
#  保存（撮影）関連のユーザー設定
# =============================================================
SAVE_FOLDER_BASE = r"C:\2025\nishimura\RYB"# 保存ルートフォルダ（環境に合わせて変更）
CAPTURE_FPS      = 5                   # 保存時の目標FPS
CAPTURE_DURATION = 120                  # 保存継続時間(秒)
BMP_WORKERS      = max(4, min(8, (os.cpu_count() or 8) // 2))  # 保存ワーカ数
QUEUE_MAXSIZE    = 128                     # 保存待ちキュー深さ
LOCK_TO_FRAMES   = True                    # True: 必ずN枚保存 / False: 時間優先
USE_WIN_TIMER_BOOST = True                 # Windowsタイマー分解能を1msに

# =============================================================
#  Power-law / Levy Walk 解析用データ出力
# =============================================================
POWERLAW_ENABLED = True                    # True: 撮影中の座標を解析用に保存
POWERLAW_ANALYZE_ON_CAPTURE_END = True     # True: 撮影終了時に判定まで実行
POWERLAW_NUM_FISH = None                   # 既知なら匹数を整数で指定。Noneは検出数から自動拡張
POWERLAW_SERIES_TYPE = "com"               # 群れ重心の移動を解析
POWERLAW_MIN_FRAMES = 30                   # 解析に使う最小フレーム数
POWERLAW_MAX_MATCH_DISTANCE = 80.0         # 同一個体とみなす最大移動距離(px)
POWERLAW_HELPER = "Baysian_power_law_test_with_cutoff.py"
POWERLAW_FLIGHT_INTERVALS_SEC = (0.2, 0.5, 1.0, 2.0, 5.0)  # flight_countを出す時間幅(秒)
POWERLAW_FLIGHT_THRESHOLD_Q = 0.8           # 各時間幅のステップ長分布で使う閾値分位点

# =============================================================
#  リアルタイム可視化関連（NND/IIDグラフ）
# =============================================================
nnd_deque = deque(maxlen=1000)
iid_deque = deque(maxlen=1000)

# =============================================================
#  GigEカメラのセットアップ
# =============================================================
def setup_gige_camera():
    h = Harvester()
    h.add_file(r"C:\Program Files\Allied Vision\Vimba_6.0\VimbaGigETL\Bin\Win64\VimbaGigETL.cti")
    h.update()
    ia = h.create_image_acquirer(0)
    ia.start()
    return ia

# =============================================================
#  保存ワーカ（Bayer8UC1 -> BGR8UC3 -> 24bit BMP）
# =============================================================
def save_worker(q: Queue, folder: str, worker_id: int):
    while True:
        item = q.get()
        if item is None:
            q.task_done(); break
        idx, w, h, bayer = item
        try:
            bgr = cv2.cvtColor(bayer.reshape(h, w), cv2.COLOR_BAYER_BG2BGR)
            filename = os.path.join(folder, f"frame_{idx:06d}.bmp")
            ok = cv2.imwrite(filename, bgr)
            if not ok:
                print(f"[SAVE-ERR][worker {worker_id}] write failed: {filename}")
        except Exception as e:
            print(f"[SAVE-ERR][worker {worker_id}] idx={idx}: {e}")
        finally:
            q.task_done()


class PowerlawTrajectoryRecorder:
    """Build a (T, 2, N) trajectory array from per-frame detection centroids."""

    def __init__(self, num_fish=None, max_match_distance=80.0):
        self.num_fish = num_fish
        self.max_match_distance = float(max_match_distance)
        self.tracks = [None] * int(num_fish) if num_fish is not None else []
        self.rows = []
        self.frame_ids = []
        self.timestamps = []
        self.detected_counts = []

    def update(self, frame_id, centroids, timestamp):
        detections = [np.asarray(c, dtype=float) for c in centroids]
        assigned = [None] * len(self.tracks)
        unmatched = set(range(len(detections)))

        candidates = []
        for track_idx, prev in enumerate(self.tracks):
            if prev is None or not np.all(np.isfinite(prev)):
                continue
            for det_idx, det in enumerate(detections):
                candidates.append((float(np.linalg.norm(det - prev)), track_idx, det_idx))

        for dist, track_idx, det_idx in sorted(candidates, key=lambda x: x[0]):
            if dist > self.max_match_distance:
                continue
            if assigned[track_idx] is not None or det_idx not in unmatched:
                continue
            assigned[track_idx] = detections[det_idx]
            unmatched.remove(det_idx)

        for det_idx in list(unmatched):
            empty_idx = self._first_empty_slot(assigned)
            if empty_idx is None:
                if self.num_fish is not None:
                    continue
                self.tracks.append(None)
                assigned.append(None)
                empty_idx = len(assigned) - 1
            assigned[empty_idx] = detections[det_idx]
            unmatched.remove(det_idx)

        for track_idx, det in enumerate(assigned):
            if det is not None:
                self.tracks[track_idx] = det

        self.rows.append(assigned)
        self.frame_ids.append(int(frame_id))
        self.timestamps.append(float(timestamp))
        self.detected_counts.append(len(detections))

    def _first_empty_slot(self, assigned):
        for idx, det in enumerate(assigned):
            prev = self.tracks[idx] if idx < len(self.tracks) else None
            if det is None and (prev is None or not np.all(np.isfinite(prev))):
                return idx
        return None

    def to_arrays(self):
        frame_count = len(self.rows)
        track_count = len(self.tracks)
        if frame_count == 0 or track_count == 0:
            return None, None

        raw = np.full((frame_count, 2, track_count), np.nan, dtype=float)
        for t, row in enumerate(self.rows):
            for n, det in enumerate(row[:track_count]):
                if det is not None:
                    raw[t, :, n] = det

        if self.num_fish is None:
            valid_tracks = np.any(np.all(np.isfinite(raw), axis=1), axis=0)
            raw = raw[:, :, valid_tracks]
            if raw.shape[2] == 0:
                return None, None

        return raw, fill_missing_positions(raw)


def fill_missing_positions(raw_positions):
    filled = np.asarray(raw_positions, dtype=float).copy()
    frame_count = filled.shape[0]
    frame_index = np.arange(frame_count)
    for n in range(filled.shape[2]):
        for axis in range(2):
            series = filled[:, axis, n]
            valid = np.isfinite(series)
            if not np.any(valid):
                filled[:, axis, n] = 0.0
            elif np.sum(valid) == 1:
                filled[:, axis, n] = series[valid][0]
            else:
                filled[:, axis, n] = np.interp(frame_index, frame_index[valid], series[valid])
    return filled


def flight_lengths_from_step_series(series, threshold):
    flights = []
    current = 0.0
    for value in np.asarray(series, dtype=float):
        if np.isfinite(value) and value >= threshold:
            current += float(value)
        elif current > 0.0:
            flights.append(current)
            current = 0.0
    if current > 0.0:
        flights.append(current)
    return np.asarray(flights, dtype=float)


def compute_interval_flight_counts(positions, timestamps, intervals_sec, threshold_q=0.8):
    positions = np.asarray(positions, dtype=float)
    timestamps = np.asarray(timestamps, dtype=float)
    if positions.ndim != 3 or positions.shape[1] != 2:
        raise ValueError(f"positions must have shape (T, 2, N), got {positions.shape}")
    if timestamps.shape[0] != positions.shape[0]:
        raise ValueError("timestamps length must match positions time length")

    valid_time = np.isfinite(timestamps)
    positions = positions[valid_time]
    timestamps = timestamps[valid_time]
    if timestamps.size < 2:
        return []

    order = np.argsort(timestamps)
    timestamps = timestamps[order]
    positions = positions[order]
    strictly_increasing = np.r_[True, np.diff(timestamps) > 0]
    timestamps = timestamps[strictly_increasing]
    positions = positions[strictly_increasing]
    if timestamps.size < 2:
        return []

    com_x = np.nanmean(positions[:, 0, :], axis=1)
    com_y = np.nanmean(positions[:, 1, :], axis=1)
    duration = float(timestamps[-1] - timestamps[0])
    rows = []

    for interval_sec in intervals_sec:
        interval_sec = float(interval_sec)
        if not np.isfinite(interval_sec) or interval_sec <= 0:
            continue

        sample_count = int(np.floor(duration / interval_sec)) + 1
        if sample_count < 2:
            rows.append({
                "interval_sec": interval_sec,
                "sample_count": sample_count,
                "step_count": 0,
                "threshold_q": float(threshold_q),
                "threshold": np.nan,
                "flight_count": 0,
                "mean_step": np.nan,
                "median_step": np.nan,
                "max_step": np.nan,
                "total_flight_length": 0.0,
                "mean_flight_length": np.nan,
            })
            continue

        grid = timestamps[0] + np.arange(sample_count, dtype=float) * interval_sec
        x = np.interp(grid, timestamps, com_x)
        y = np.interp(grid, timestamps, com_y)
        steps = np.hypot(np.diff(x), np.diff(y))
        steps = steps[np.isfinite(steps)]
        if steps.size == 0:
            threshold = np.nan
            flights = np.asarray([], dtype=float)
        else:
            threshold = float(np.quantile(steps, threshold_q))
            flights = flight_lengths_from_step_series(steps, threshold)

        rows.append({
            "interval_sec": interval_sec,
            "sample_count": int(sample_count),
            "step_count": int(steps.size),
            "threshold_q": float(threshold_q),
            "threshold": threshold,
            "flight_count": int(flights.size),
            "mean_step": float(np.mean(steps)) if steps.size else np.nan,
            "median_step": float(np.median(steps)) if steps.size else np.nan,
            "max_step": float(np.max(steps)) if steps.size else np.nan,
            "total_flight_length": float(np.sum(flights)) if flights.size else 0.0,
            "mean_flight_length": float(np.mean(flights)) if flights.size else np.nan,
        })

    return rows


def save_interval_flight_counts(rows, output_path):
    fieldnames = [
        "interval_sec",
        "sample_count",
        "step_count",
        "threshold_q",
        "threshold",
        "flight_count",
        "mean_step",
        "median_step",
        "max_step",
        "total_flight_length",
        "mean_flight_length",
    ]
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def finalize_powerlaw_recording(recorder, folder):
    if not POWERLAW_ENABLED or recorder is None:
        return

    raw_positions, positions = recorder.to_arrays()
    if positions is None:
        print("[POWERLAW] 解析用座標が記録されていません。")
        return
    if positions.shape[0] < POWERLAW_MIN_FRAMES:
        print(f"[POWERLAW] フレーム数不足のため解析をスキップ: T={positions.shape[0]}")
        return

    output_dir = Path(folder) if folder else Path(".")
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectory_path = output_dir / "powerlaw_trajectory.npz"
    np.savez_compressed(
        trajectory_path,
        pos=positions,
        pos_raw=raw_positions,
        frame_id=np.asarray(recorder.frame_ids, dtype=int),
        timestamp=np.asarray(recorder.timestamps, dtype=float),
        detected_count=np.asarray(recorder.detected_counts, dtype=int),
        time_length=np.asarray([positions.shape[0]], dtype=int),
        degrees_of_freedom=np.asarray([positions.shape[1]], dtype=int),
        num_fish=np.asarray([positions.shape[2]], dtype=int),
    )
    print(f"[POWERLAW] trajectory saved: {trajectory_path}")
    print(f"[POWERLAW] shape: T={positions.shape[0]}, dof={positions.shape[1]}, N={positions.shape[2]}")

    try:
        interval_rows = compute_interval_flight_counts(
            positions,
            recorder.timestamps,
            POWERLAW_FLIGHT_INTERVALS_SEC,
            threshold_q=POWERLAW_FLIGHT_THRESHOLD_Q,
        )
        interval_path = output_dir / "flight_count_by_interval.csv"
        save_interval_flight_counts(interval_rows, interval_path)
        print(f"[POWERLAW] interval flight_count saved: {interval_path}")
    except Exception as e:
        print(f"[POWERLAW] 時間幅別flight_countの保存に失敗しました: {e}")

    if not POWERLAW_ANALYZE_ON_CAPTURE_END:
        return
    if analyze_trajectory_array is None or save_powerlaw_result is None:
        print(f"[POWERLAW] 解析モジュールを読み込めないため判定をスキップ: {POWERLAW_IMPORT_ERROR}")
        return

    try:
        result = analyze_trajectory_array(
            positions,
            helper=POWERLAW_HELPER,
            series_type=POWERLAW_SERIES_TYPE,
            keep_arrays=False,
        )
        result["trajectory_path"] = str(trajectory_path)
        result_path = output_dir / "powerlaw_result.json"
        save_powerlaw_result(result, result_path)
        print(f"[POWERLAW] judgment: {result.get('judgment')}")
    except Exception as e:
        print(f"[POWERLAW] 解析に失敗しました: {e}")

# =============================================================
#  YOLO モデルのロード（環境に合わせてパスを調整）
# =============================================================
MODEL_PATH = r"D:\doropbox\ultralytics-main\runs\detect\train16\weights\best.pt"
model = YOLO(MODEL_PATH).to("cuda")

# =============================================================
#  CSV 出力（NND, IID）
# =============================================================
distances_csv = open('frame_distances.csv', 'w', newline='')
csv_writer = csv.writer(distances_csv)
csv_writer.writerow(['frame_id', 'NND', 'IID'])

# =============================================================
#  カメラ初期化とウィンドウ
# =============================================================
ia = setup_gige_camera()
print("GigEカメラが接続されました。")

WINDOW_W, WINDOW_H = 650, 650
cv2.namedWindow("YOLO Detection", cv2.WINDOW_NORMAL)
cv2.resizeWindow("YOLO Detection", WINDOW_W, WINDOW_H)

# =============================================================
#  Windows タイマー分解能ブースト（任意）
# =============================================================
timeEndPeriod = None
if USE_WIN_TIMER_BOOST and os.name == "nt":
    try:
        import ctypes
        ctypes.windll.winmm.timeBeginPeriod(1)
        timeEndPeriod = ctypes.windll.winmm.timeEndPeriod
    except Exception:
        timeEndPeriod = None

# =============================================================
#  メインループ
# =============================================================
frame_id = 0
target_fps = 32
frame_time = 1.0 / target_fps

# 撮影制御用
capturing = False
q = None
workers = []
frame_idx = 0
target_frames = 0
frame_interval = 0.0
start_perf = 0.0
overruns = 0
put_retries = 0
save_folder = None
powerlaw_recorder = None

try:
    while True:
        start_time = time.time()
        frame_id += 1

        # -----------------------------------------------------
        # フレーム取得（Bayerをcopy→BGRへ変換）
        # -----------------------------------------------------
        with ia.fetch_buffer() as buffer:
            comp = buffer.payload.components[0]
            w, h = comp.width, comp.height
            bayer = np.frombuffer(comp.data, dtype=np.uint8, count=w*h).copy()
            frame = cv2.cvtColor(bayer.reshape(h, w), cv2.COLOR_BAYER_BG2BGR)

        # -----------------------------------------------------
        # 撮影スケジューラ（必要なときだけ）
        # -----------------------------------------------------
        if capturing:
            now_perf = time.perf_counter()

            # 保存スケジュール到達？
            scheduled_t = start_perf + frame_idx * frame_interval
            if now_perf >= scheduled_t:
                while True:
                    try:
                        q.put((frame_idx, w, h, bayer.copy()), timeout=0.05)
                        break
                    except Full:
                        put_retries += 1
                        # 保存が追いつくまでリトライ
                        pass

                frame_idx += 1
                if LOCK_TO_FRAMES:
                    done = (frame_idx >= target_frames)
                else:
                    done = ((now_perf - start_perf) >= CAPTURE_DURATION)

                if done:
                    # 終了処理（ワーカ停止）
                    for _ in workers:
                        q.put(None)
                    for t in workers:
                        t.join()
                    workers.clear()
                    capturing = False
                    elapsed_cap = time.perf_counter() - start_perf
                    print(f"[CAPTURE END] 保存枚数: {frame_idx}")
                    print(f"[CAPTURE END] 実測時間: {elapsed_cap:.3f} s, 平均FPS(保存基準): {frame_idx/max(elapsed_cap,1e-9):.3f}")
                    print(f"[CAPTURE END] スケジュール遅延(overruns): {overruns}, キュー満杯再試行(put_retries): {put_retries}")
                    finalize_powerlaw_recording(powerlaw_recorder, save_folder)
                    powerlaw_recorder = None
                    # CM側の自動色サイクルを停止
                    try:
                        CM.notify_capture_stopped()
                    except Exception:
                        pass

        # -----------------------------------------------------
        # YOLO 推論
        # -----------------------------------------------------
        results = model.predict(frame, conf=0.5, iou=0.5, verbose=False)

        # -----------------------------------------------------
        # 検出ボックス・重心計算
        # -----------------------------------------------------
        centroids = []
        if results and results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            for box in boxes:
                x1, y1, x2, y2 = map(int, box[:4])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                centroids.append((cx, cy))

        if capturing and powerlaw_recorder is not None:
            powerlaw_recorder.update(frame_id, centroids, time.time())
        # -----------------------------------------------------
        # 群れの重心と追従円の描画（半径=重心から最遠個体まで）
        # -----------------------------------------------------
        if centroids:
            avg_cx = sum(c[0] for c in centroids) // len(centroids)
            avg_cy = sum(c[1] for c in centroids) // len(centroids)

            # cap 側表示：重心点＋グレーの追従円（色変化はCM側に任せる）
            dists  = [np.hypot(cx - avg_cx, cy - avg_cy) for (cx, cy) in centroids]
            radius = int(max(dists)) if dists else 0
            cv2.circle(frame, (avg_cx, avg_cy), 5, (0, 255, 255), -1)
            cv2.circle(frame, (avg_cx, avg_cy), radius, (200, 200, 200), 2)

            

            # CM_chase に重心と半径を送る（ウィンドウ幅に合わせてスケーリング）
            scale_x = WINDOW_W / frame.shape[1]
            scale_y = WINDOW_W / frame.shape[0]
            scale_r = (scale_x + scale_y) * 0.5
            try:
                CM.step(int(avg_cx * scale_x), int(avg_cy * scale_y), 100) #int(radius * scale_r)
            except TypeError:
                # 旧API (x, y) 互換
                CM.step(int(avg_cx * scale_x), int(avg_cy * scale_y))

            # print(int(radius * scale_r))

        # -----------------------------------------------------
        # NND & IID 計算（個体配置の指標）
        # -----------------------------------------------------
        if len(centroids) < 2:
            nnd, iid = np.nan, np.nan
        else:
            dists_pairs = [np.linalg.norm(np.array(p) - np.array(q)) for p, q in combinations(centroids, 2)]
            iid = float(np.mean(dists_pairs))
            nn_dists = []
            for i, c in enumerate(centroids):
                others = [np.linalg.norm(np.array(c) - np.array(o)) for j, o in enumerate(centroids) if j != i]
                nn_dists.append(min(others))
            nnd = float(np.mean(nn_dists))

        # CSV ログ
        csv_writer.writerow([frame_id, nnd, iid])
        distances_csv.flush()
        # print(f"Frame {frame_id}: NND={nnd:.2f}, IID={iid:.2f}")

        # -----------------------------------------------------
        # グラフエリア生成と描画（簡易）
        # -----------------------------------------------------
        nnd_deque.append(0 if np.isnan(nnd) else nnd)
        iid_deque.append(0 if np.isnan(iid) else iid)

        graph_h, graph_w = 200, WINDOW_W
        graph = np.zeros((graph_h, graph_w, 3), dtype=np.uint8)
        max_val = max(1, max(nnd_deque, default=1), max(iid_deque, default=1))

        for i in range(1, len(nnd_deque)):
            x1 = int((i - 1) * graph_w / 1000)
            x2 = int(i * graph_w / 1000)
            y1_n = graph_h - int(nnd_deque[i - 1] / max_val * graph_h)
            y2_n = graph_h - int(nnd_deque[i] / max_val * graph_h)
            y1_i = graph_h - int(iid_deque[i - 1] / max_val * graph_h)
            y2_i = graph_h - int(iid_deque[i] / max_val * graph_h)
            cv2.line(graph, (x1, y1_n), (x2, y2_n), (0, 255, 0), 1)   # NND: 緑
            cv2.line(graph, (x1, y1_i), (x2, y2_i), (0, 0, 255), 1)   # IID: 赤

        cv2.putText(graph, "NND", (10, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(graph, "IID", (60, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        # -----------------------------------------------------
        # 表示（フレーム + グラフ）
        # -----------------------------------------------------
        resized_frame = cv2.resize(frame, (WINDOW_W, WINDOW_W))
        combined = cv2.vconcat([resized_frame, graph])
        cv2.imshow("YOLO Detection", combined)

        # -----------------------------------------------------
        # FPS 調整
        # -----------------------------------------------------
        elapsed = time.time() - start_time
        if elapsed < frame_time:
            time.sleep(frame_time - elapsed)
        else:
            overruns += 1

        # -----------------------------------------------------
        # キー操作：'q' 終了 / '1' 撮影開始
        # -----------------------------------------------------
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('1') and not capturing:
            save_folder = os.path.join(SAVE_FOLDER_BASE, time.strftime("%Y%m%d_%H%M%S"))
            os.makedirs(save_folder, exist_ok=True)

            q = Queue(maxsize=QUEUE_MAXSIZE)
            workers = []
            for wid in range(BMP_WORKERS):
                t = Thread(target=save_worker, args=(q, save_folder, wid), daemon=True)
                t.start()
                workers.append(t)

            frame_interval = 1.0 / CAPTURE_FPS
            target_frames  = int(round(CAPTURE_FPS * CAPTURE_DURATION))
            start_perf     = time.perf_counter()
            frame_idx      = 0
            overruns       = 0
            put_retries    = 0
            powerlaw_recorder = PowerlawTrajectoryRecorder(
                num_fish=POWERLAW_NUM_FISH,
                max_match_distance=POWERLAW_MAX_MATCH_DISTANCE,
            ) if POWERLAW_ENABLED else None

            print(f"[CAPTURE START] {CAPTURE_FPS} fps × {CAPTURE_DURATION} s = {target_frames} 枚 → {save_folder}")
            capturing = True

            # CM側の色サイクルを撮影開始に同期してスタート
            try:
                CM.notify_capture_started()  # 先頭色から始める。Falseにすれば現在色から継続
            except Exception:
                pass

except KeyboardInterrupt:
    print("停止中...")

finally:
    try:
        if capturing and q is not None:
            for _ in workers:
                q.put(None)
            for t in workers:
                t.join()
            finalize_powerlaw_recording(powerlaw_recorder, save_folder)
            powerlaw_recorder = None
    except Exception:
        pass

    ia.stop(); ia.destroy()
    distances_csv.close()
    cv2.destroyAllWindows()

    # CM側の色サイクルを停止（安全のため）
    try:
        CM.notify_capture_stopped()
    except Exception:
        pass

    if timeEndPeriod:
        try:
            timeEndPeriod(1)
        except Exception:
            pass

    print("終了しました。")

import os, time, gc, shutil, signal
import pandas as pd
import torch
from ultralytics import YOLO
from ultralytics.utils import SETTINGS

# ================== CONFIG ==================
DATA_YAML = r"D:\NCKH\Farm\data\combined\data.yaml"

MODEL_BASE = "yolov8n.pt"
TOTAL_EPOCHS = 150

IMGSZ = 640
BATCH = 8
WORKERS = 0

# Train theo chặng (để luôn save & có thể pause)
EPOCHS_PER_CHUNK = 1          # 1 = an toàn nhất (save từng epoch)
REST_MINUTES = 0           # nghỉ sau mỗi chunk (0 = không nghỉ)

PROJECT_DIR = r"D:\NCKH\Farm\data\runs_local"
RUN_NAME = "combined_yolov8n_break_v2"
DEVICE = None                 # None=auto, hoặc 0 / 'cpu'

# Nếu muốn train lại từ đầu 0->150 (xóa run cũ) bật True
FORCE_RESTART = False

# Nếu checkpoint hỏng thì xóa
DELETE_CORRUPT_CHECKPOINT = True
# ===========================================

stop_requested = False
def _handle_sigint(sig, frame):
    global stop_requested
    stop_requested = True
    print("\n🛑 Pause requested (Ctrl+C). Will stop AFTER current epoch finishes...")

signal.signal(signal.SIGINT, _handle_sigint)


def run_dir():
    # Ultralytics default: {project}/detect/{name}
    return os.path.join(PROJECT_DIR, "detect", RUN_NAME)

def weights_dir():
    return os.path.join(run_dir(), "weights")

def paths():
    wdir = weights_dir()
    return {
        "results_csv": os.path.join(run_dir(), "results.csv"),
        "last": os.path.join(wdir, "last.pt"),
        "best": os.path.join(wdir, "best.pt"),
        "last_backup": os.path.join(wdir, "last_backup.pt"),
    }

def cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def smart_sleep(minutes: int):
    if minutes <= 0:
        return
    secs = minutes * 60
    for left in range(secs, 0, -10):
        if stop_requested:
            break
        print(f"🛌 Resting... {left}s remaining", end="\r", flush=True)
        time.sleep(10)
    print("\n✅ Rest done.")

def pick_device():
    if DEVICE is None:
        return 0 if torch.cuda.is_available() else "cpu"
    return DEVICE

def safe_load_yolo(pt_path: str):
    try:
        return YOLO(pt_path)
    except Exception as e:
        print(f"⚠️ Failed to load: {pt_path}")
        print(f"   -> {type(e).__name__}: {e}")
        if DELETE_CORRUPT_CHECKPOINT:
            try:
                os.remove(pt_path)
                print(f"🧹 Deleted corrupt file: {pt_path}")
            except Exception as ee:
                print(f"⚠️ Could not delete: {ee}")
        return None

def ensure_base_weights_ok():
    # nếu base weight trong cache bị hỏng -> xóa để nó tự tải lại
    base_path = os.path.join(SETTINGS["weights_dir"], MODEL_BASE)
    if os.path.exists(base_path):
        try:
            _ = YOLO(base_path)
        except Exception:
            print("⚠️ Base weight seems corrupt, deleting:", base_path)
            try:
                os.remove(base_path)
            except Exception as e:
                print("⚠️ Delete failed:", e)

def backup_last():
    p = paths()
    if os.path.exists(p["last"]):
        try:
            shutil.copy2(p["last"], p["last_backup"])
            print("🧷 Backup last -> last_backup.pt")
        except Exception as e:
            print("⚠️ Backup failed:", e)

def done_epochs() -> int:
    """
    Đếm epoch đã train:
    - Ưu tiên đọc từ last.pt (chuẩn, không bị results.csv lock)
    - Fallback đọc results.csv
    """
    p = paths()

    # 1) last.pt
    if os.path.exists(p["last"]):
        try:
            ckpt = torch.load(p["last"], map_location="cpu")
            ep = ckpt.get("epoch", None)
            if isinstance(ep, int) and ep >= 0:
                return ep + 1  # epoch lưu dạng 0-index
        except Exception as e:
            print("⚠️ Cannot read last.pt epoch:", e)

    # 2) results.csv (retry)
    csv_path = p["results_csv"]
    if os.path.exists(csv_path):
        for _ in range(5):
            try:
                df = pd.read_csv(csv_path)
                return len(df)
            except Exception:
                time.sleep(0.3)

    return 0

def pick_model_and_resume_flag():
    p = paths()

    # Resume thật từ last
    if os.path.exists(p["last"]):
        m = safe_load_yolo(p["last"])
        if m is not None:
            return m, True

    # Resume từ backup
    if os.path.exists(p["last_backup"]):
        print("↩️ Trying last_backup.pt ...")
        m = safe_load_yolo(p["last_backup"])
        if m is not None:
            return m, True

    # Fallback best (không optimizer resume)
    if os.path.exists(p["best"]):
        print("⭐ last/bak failed -> trying best.pt (no resume)")
        m = safe_load_yolo(p["best"])
        if m is not None:
            return m, False

    # Start fresh
    print("🆕 Start from base:", MODEL_BASE)
    return YOLO(MODEL_BASE), False


def main():
    if not os.path.isfile(DATA_YAML):
        raise FileNotFoundError(f"❌ data.yaml not found: {DATA_YAML}")

    if FORCE_RESTART and os.path.exists(run_dir()):
        print("🧨 FORCE_RESTART=True -> deleting run dir:", run_dir())
        shutil.rmtree(run_dir(), ignore_errors=True)

    os.makedirs(PROJECT_DIR, exist_ok=True)
    os.makedirs(weights_dir(), exist_ok=True)

    device_arg = pick_device()
    print("DEVICE =", device_arg)

    ensure_base_weights_ok()

    # Loop 0 -> TOTAL_EPOCHS
    while True:
        done = done_epochs()
        if done >= TOTAL_EPOCHS:
            print(f"🎉 Done! {done}/{TOTAL_EPOCHS} epochs.")
            break

        # Train thêm đúng 1 chunk: done -> target
        target = min(TOTAL_EPOCHS, done + EPOCHS_PER_CHUNK)
        print(f"\n🚀 Training: {done} -> {target} / {TOTAL_EPOCHS}")

        model, resume_flag = pick_model_and_resume_flag()

        try:
            model.train(
                data=DATA_YAML,
                epochs=target,          # ✅ train tới đúng target rồi return
                imgsz=IMGSZ,
                batch=BATCH,
                workers=WORKERS,
                device=device_arg,
                project=PROJECT_DIR,
                name=RUN_NAME,
                exist_ok=True,
                resume=resume_flag,
                plots=False,
                cache=False,
                save=True,
                save_period=1,          # ✅ luôn lưu checkpoint mỗi epoch
            )
        except KeyboardInterrupt:
            # nếu Ctrl+C trúng lúc train đang chạy
            print("\n🛑 Interrupted. Will backup and stop safely...")

        backup_last()
        cleanup()

        now_done = done_epochs()
        print(f"📈 Progress: {now_done}/{TOTAL_EPOCHS} epochs done.")

        # Pause theo yêu cầu user (Ctrl+C)
        if stop_requested:
            print("✅ Paused safely. Run the script again later to RESUME.")
            break

        # Nghỉ cho đỡ hại máy
        smart_sleep(REST_MINUTES)


if __name__ == "__main__":
    main()

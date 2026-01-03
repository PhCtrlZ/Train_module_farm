from ultralytics import YOLO

# ======== CONFIG ========
MODEL_PATH = r"D:\NCKH\Farm\data\human.v1i.yolov8\runs_local\human_yolov8s_break\weights\best.pt"
DATA_YAML  = r"D:\NCKH\Farm\data\human.v1i.yolov8\data.yaml"

# ======== EVALUATE ========

def main():
    # Required on Windows to safely start child processes used internally
    from multiprocessing import freeze_support
    freeze_support()

    model = YOLO(MODEL_PATH)

    metrics = model.val(
        data=DATA_YAML,
        split="val",     # hoặc "test" nếu có
        cache=False,     # ✅ không cache ảnh
        save=False,      # ✅ không lưu file predict
        plots=False,     # ✅ không vẽ gì cả
        verbose=False    # ✅ chỉ in khi mình gọi print()
    )

    # ======== IN KẾT QUẢ ========
    print("========== Evaluation Results ==========")

    # --- Print any losses found (scan attributes on both metrics and metrics.box) ---
    def _format_val(v):
        try:
            if isinstance(v, (int, float)):
                return f"{v:.6f}"
            # numpy scalar or 0-d array
            import numpy as _np
            if isinstance(v, _np.generic) or (hasattr(v, 'shape') and getattr(v, 'shape') == ()):  # 0-d array
                return f"{float(v):.6f}"
        except Exception:
            pass
        return str(v)

    def print_losses_from(obj, prefix=''):
        if obj is None:
            return False
        found = False
        # dict-like
        if isinstance(obj, dict):
            items = obj.items()
        else:
            items = ((a, getattr(obj, a)) for a in dir(obj) if not a.startswith('_'))

        for name, val in items:
            if 'loss' in name.lower():
                try:
                    v = val() if callable(val) else val
                except Exception:
                    v = val
                print(f"{(prefix + name):<20} : {_format_val(v)} (lower better)")
                found = True
        return found

    found_losses = False
    # Check box first (common place for losses in some versions)
    box = getattr(metrics, 'box', None)
    found_losses |= print_losses_from(box, 'box.')
    # Check top-level metrics
    found_losses |= print_losses_from(metrics, '')

    if not found_losses:
        print("No loss attributes found in metrics or metrics.box.")

    print("---------------------------------------")

    printed = False
    # Legacy: some versions return a 'box' attribute with losses and metrics
    box = getattr(metrics, 'box', None)
    if box is not None:
        for name, label, fmt in [("loss", "Box loss", "{:.6f}"), ("cls_loss", "Cls loss", "{:.6f}"), ("dfl_loss", "DFL loss", "{:.6f}")]:
            val = getattr(box, name, None)
            if val is not None:
                try:
                    print(f"{label:<12} : {fmt.format(val)}")
                except Exception:
                    print(f"{label:<12} : {val}")
                printed = True

    # Preferred: Metric.mean_results() -> (mp, mr, map50, map)
    if not printed:
        try:
            mp, mr, map50, map_all = metrics.mean_results()
            print(f"Precision  : {mp:.4f} (higher better)")
            print(f"Recall     : {mr:.4f} (higher better)")
            print(f"mAP@0.5    : {map50:.4f} (higher better)")
            print(f"mAP@0.5:0.95 : {map_all:.4f} (higher better)")
            printed = True
        except Exception:
            pass

    # Fallback: try attribute or callable accessors
    if not printed:
        def _get(v, name):
            attr = getattr(v, name, None)
            if callable(attr):
                try:
                    return attr()
                except Exception:
                    return None
            return attr

        mp = _get(metrics, 'mp') or _get(metrics, 'p')
        mr = _get(metrics, 'mr') or _get(metrics, 'r')
        map50 = _get(metrics, 'map50') or (_get(metrics, 'ap50') if hasattr(metrics, 'ap50') else None)
        map_all = _get(metrics, 'map')

        if mp is not None:
            try:
                print(f"Precision  : {mp:.4f} (higher better)")
            except Exception:
                print(f"Precision  : {mp}")
            printed = True
        if mr is not None:
            try:
                print(f"Recall     : {mr:.4f} (higher better)")
            except Exception:
                print(f"Recall     : {mr}")
            printed = True
        if map50 is not None:
            try:
                print(f"mAP@0.5    : {map50:.4f} (higher better)")
            except Exception:
                print(f"mAP@0.5    : {map50}")
            printed = True
        if map_all is not None:
            try:
                print(f"mAP@0.5:0.95 : {map_all:.4f} (higher better)")
            except Exception:
                print(f"mAP@0.5:0.95 : {map_all}")
            printed = True

    if not printed:
        print("No standard scalar metrics found; available attributes:\n", end="")
        attrs = [a for a in dir(metrics) if not a.startswith('_')]
        print(", ".join(attrs[:200]))

    print("========================================")


if __name__ == '__main__':
    main()


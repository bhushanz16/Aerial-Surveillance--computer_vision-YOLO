"""
evaluate.py — Post-training evaluation for the VisDrone model.

Runs model.val() on the validation set and saves:
  output/eval/confusion_matrix.png
  output/eval/PR_curve.png
  output/eval/F1_curve.png
  output/eval/results_summary.json   (per-class AP50 table)
"""
import sys
import json
import shutil
from pathlib import Path
from ultralytics import YOLO

sys.path.append(str(Path(__file__).resolve().parent))
import config


def main():
    eval_dir = config.OUTPUT_DIR / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    model_path = config.MODELS_DIR / "best.pt"
    if not model_path.exists():
        print(f"Error: {model_path} not found. Run train.py first.")
        sys.exit(1)

    print(f"Loading model: {model_path}")
    model = YOLO(str(model_path))

    print("Running validation …")
    metrics = model.val(
        data    = str(config.YOLO_YAML_PATH),
        imgsz   = config.IMAGE_SIZE,
        batch   = config.BATCH_SIZE,
        device  = config.DEVICE,
        workers = 0,
        project = str(config.OUTPUT_DIR / "eval_run"),
        name    = "val",
        exist_ok= True,
        plots   = True,          # generate PR / F1 / confusion-matrix plots
    )

    # ── Copy generated plots to output/eval/ ────────────────────────────────
    plots_src = config.OUTPUT_DIR / "eval_run" / "val"
    plot_files = [
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "PR_curve.png",
        "F1_curve.png",
        "R_curve.png",
        "P_curve.png",
    ]
    for pf in plot_files:
        src = plots_src / pf
        if src.exists():
            shutil.copy(src, eval_dir / pf)
            print(f"  Saved → {(eval_dir / pf).as_posix()}")

    # ── Build per-class summary JSON ─────────────────────────────────────────
    summary = {}
    try:
        ap50_per_class    = metrics.box.ap50          # shape: (nc,)
        ap_per_class      = metrics.box.ap            # mAP50-95 per class
        p_per_class       = metrics.box.p             # precision per class
        r_per_class       = metrics.box.r             # recall per class

        print("\n" + "=" * 65)
        print(f"  {'Class':<22}{'AP50':>8}{'AP50-95':>10}{'Precision':>12}{'Recall':>10}")
        print("=" * 65)

        for idx, cls_name in enumerate(config.CLASSES):
            ap50   = float(ap50_per_class[idx]) if idx < len(ap50_per_class) else 0.0
            ap9595 = float(ap_per_class[idx])   if idx < len(ap_per_class)   else 0.0
            prec   = float(p_per_class[idx])    if idx < len(p_per_class)    else 0.0
            rec    = float(r_per_class[idx])    if idx < len(r_per_class)    else 0.0
            print(f"  {cls_name:<22}{ap50:>8.4f}{ap9595:>10.4f}{prec:>12.4f}{rec:>10.4f}")
            summary[cls_name] = dict(AP50=ap50, AP_50_95=ap9595, Precision=prec, Recall=rec)

        print("=" * 65)
        print(f"  {'ALL (mean)':<22}{metrics.box.map50:>8.4f}{metrics.box.map:>10.4f}")
        print("=" * 65)

    except Exception as e:
        print(f"Warning: could not extract per-class metrics: {e}")

    summary["_overall"] = {
        "mAP50":    float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "Precision": float(metrics.box.mp),
        "Recall":   float(metrics.box.mr),
    }

    summary_path = eval_dir / "results_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults summary → {summary_path.as_posix()}")
    print("Evaluation complete!")


if __name__ == "__main__":
    main()

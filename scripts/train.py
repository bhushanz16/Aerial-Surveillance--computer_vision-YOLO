import sys
import shutil
import csv
from pathlib import Path
from ultralytics import YOLO

sys.path.append(str(Path(__file__).resolve().parent))
import config


def main():
    print("=" * 60)
    print("  YOLOv8 Fine-Tuning on VisDrone — Improved Pipeline")
    print("=" * 60)
    print(f"  Model       : {config.MODEL_CHECKPOINT}")
    print(f"  Epochs      : {config.EPOCHS}  (patience={config.PATIENCE})")
    print(f"  Image size  : {config.IMAGE_SIZE}")
    print(f"  Batch size  : {config.BATCH_SIZE}")
    print(f"  Device      : {config.DEVICE}")
    print("=" * 60)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (config.OUTPUT_DIR / "eval").mkdir(parents=True, exist_ok=True)

    last_pt  = config.MODELS_DIR / "runs" / "visdrone_train" / "weights" / "last.pt"
    best_pt  = config.MODELS_DIR / "runs" / "visdrone_train" / "weights" / "best.pt"

    if last_pt.exists():
        print(f"  Resuming from checkpoint: {last_pt}")
        model = YOLO(str(last_pt))
        model.train(resume=True)
    else:
        print("  Starting fresh training …")
        model = YOLO(config.MODEL_CHECKPOINT)
        model.train(
            data     = str(config.YOLO_YAML_PATH),
            epochs   = config.EPOCHS,
            patience = config.PATIENCE,
            imgsz    = config.IMAGE_SIZE,
            batch    = config.BATCH_SIZE,
            device   = config.DEVICE,
            workers  = 0,
            project  = str(config.MODELS_DIR / "runs"),
            name     = "visdrone_train",
            exist_ok = True,
            **config.AUGMENT_PARAMS,
        )

    # ── Copy best weights ───────────────────────────────────────────────────
    run_dir          = config.MODELS_DIR / "runs" / "visdrone_train"
    best_weights_src = run_dir / "weights" / "best.pt"
    dest_weights     = config.MODELS_DIR / "best.pt"

    if best_weights_src.exists():
        shutil.copy(best_weights_src, dest_weights)
        print(f"\nSaved best checkpoint → {dest_weights}")
    else:
        print(f"\nWarning: {best_weights_src} not found.")

    # ── Extract clean metrics CSV ───────────────────────────────────────────
    results_csv_src = run_dir / "results.csv"
    dest_metrics    = config.MODELS_DIR / "training_metrics.csv"

    if results_csv_src.exists():
        final = {}
        with open(results_csv_src) as f_in, open(dest_metrics, "w", newline="") as f_out:
            reader  = csv.DictReader(f_in)
            headers = [h.strip() for h in reader.fieldnames]
            reader.fieldnames = headers

            epoch_col = "epoch"
            p_col     = next((h for h in headers if "precision" in h.lower()), None)
            r_col     = next((h for h in headers if "recall"    in h.lower()), None)
            m50_col   = next((h for h in headers if "map50"     in h.lower() and "95" not in h.lower()), None)
            m9595_col = next((h for h in headers if "map50-95"  in h.lower()), None)

            writer = csv.writer(f_out)
            writer.writerow(["epoch", "precision", "recall", "mAP50", "mAP50-95"])
            for row in reader:
                writer.writerow([
                    row[epoch_col].strip(),
                    row[p_col].strip()     if p_col     else "",
                    row[r_col].strip()     if r_col     else "",
                    row[m50_col].strip()   if m50_col   else "",
                    row[m9595_col].strip() if m9595_col else "",
                ])
                final = row

        print("\n" + "=" * 60)
        print("  FINAL VALIDATION METRICS")
        print("=" * 60)
        print(f"  Epoch        : {final.get(epoch_col,'').strip()}")
        print(f"  Precision    : {final.get(p_col,'').strip()    if p_col    else 'N/A'}")
        print(f"  Recall       : {final.get(r_col,'').strip()    if r_col    else 'N/A'}")
        print(f"  mAP@0.5      : {final.get(m50_col,'').strip()  if m50_col  else 'N/A'}")
        print(f"  mAP@0.5:0.95 : {final.get(m9595_col,'').strip() if m9595_col else 'N/A'}")
        print("=" * 60)
        print(f"\nMetrics CSV → {dest_metrics}")
    else:
        print(f"Warning: YOLO results.csv not found at {results_csv_src}")

    print("\nTraining complete. Run evaluate.py to generate PR / confusion-matrix plots.")


if __name__ == "__main__":
    main()

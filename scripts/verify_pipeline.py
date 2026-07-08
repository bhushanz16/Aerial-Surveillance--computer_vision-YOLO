"""
verify_pipeline.py — End-to-end test of the async FastAPI pipeline.
  1. Starts uvicorn in background
  2. Waits for /health to become ready
  3. POSTs test_input.mp4 → receives job_id
  4. Polls /status/{job_id} until done
  5. GETs /result/{job_id} → saves and extracts ZIP
  6. Prints zone events summary
  7. Shuts down server
"""
import sys
import time
import json
import zipfile
import subprocess
import requests
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
import config

SERVER_URL = "http://127.0.0.1:8000"

def verify():
    print("=" * 60)
    print("  END-TO-END PIPELINE VERIFICATION  (Async API)")
    print("=" * 60)

    video_path = config.DATA_DIR / "test_input.mp4"
    if not video_path.exists():
        print(f"Error: {video_path} not found. Run make_test_video.py first.")
        sys.exit(1)

    # ── Launch server ─────────────────────────────────────────────────────────
    print("\n[1] Starting FastAPI server …")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.app:app",
         "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(config.BASE_DIR),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )

    # ── Wait for health ───────────────────────────────────────────────────────
    ready = False
    for _ in range(30):
        try:
            r = requests.get(f"{SERVER_URL}/health", timeout=2)
            if r.status_code == 200:
                print(f"   Server healthy: {r.json()}")
                ready = True
                break
        except Exception:
            pass
        time.sleep(1)

    if not ready:
        print("ERROR: Server did not start in 30 s.")
        proc.terminate()
        sys.exit(1)

    # ── Submit job ────────────────────────────────────────────────────────────
    zone = "[[0.2,0.2],[0.8,0.2],[0.8,0.8],[0.2,0.8]]"
    print(f"\n[2] Uploading {video_path.name} …")
    t0 = time.time()
    with open(video_path, "rb") as f:
        resp = requests.post(
            f"{SERVER_URL}/process_video",
            files={"file": (video_path.name, f, "video/mp4")},
            data={"zone": zone, "conf": 0.15},
        )
    resp.raise_for_status()
    job_data = resp.json()
    job_id   = job_data["job_id"]
    print(f"   Job ID: {job_id}")

    # ── Poll status ───────────────────────────────────────────────────────────
    print("\n[3] Polling job status …")
    while True:
        st = requests.get(f"{SERVER_URL}/status/{job_id}").json()
        print(f"   status={st['status']:<12}  {st['message']}")
        if st["status"] in ("done", "error"):
            break
        time.sleep(2)

    if st["status"] == "error":
        print(f"ERROR: Job failed — {st['message']}")
        proc.terminate()
        sys.exit(1)

    elapsed = time.time() - t0
    print(f"\n   Completed in {elapsed:.1f}s  |  {st['event_count']} zone events")

    # ── Download result ───────────────────────────────────────────────────────
    print("\n[4] Downloading result ZIP …")
    out_dir  = config.OUTPUT_DIR / "pipeline" / "api_verification"
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / "pipeline_results.zip"

    r = requests.get(f"{SERVER_URL}/result/{job_id}")
    r.raise_for_status()
    with open(zip_path, "wb") as f:
        f.write(r.content)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
        print(f"   Extracted: {zf.namelist()}")

    # ── Show events ───────────────────────────────────────────────────────────
    events_path = out_dir / "zone_events.json"
    if events_path.exists():
        events = json.loads(events_path.read_text())
        print(f"\n[5] Zone events ({len(events)} total) — first 5:")
        for ev in events[:5]:
            print(f"    {json.dumps(ev)}")
    else:
        print("WARNING: zone_events.json not found in ZIP.")

    # ── Shutdown ──────────────────────────────────────────────────────────────
    print("\n[6] Shutting down server …")
    proc.terminate()
    proc.wait()
    print("    Done.")

    print("\n" + "=" * 60)
    print("  VERIFICATION PASSED ✓")
    print(f"  Output video : {out_dir / 'annotated_output.mp4'}")
    print(f"  Events JSON  : {events_path}")
    print("=" * 60)


if __name__ == "__main__":
    verify()

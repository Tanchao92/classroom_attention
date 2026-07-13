"""E2E smoke test: generate a short synthetic video, run the full
ca.py pipeline, confirm no crash / deadlock and output produced.
Not part of the pytest suite (needs heavy deps + writes files).
Run: python tests/smoke_pipeline_e2e.py
"""
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

VIDEO = "smoke_input.mp4"
OUT = "smoke_output.mp4"


def make_video(path, num_frames=30, w=320, h=240, fps=30.0):
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
    for i in range(num_frames):
        frame = np.full((h, w, 3), 30, dtype=np.uint8)
        # draw a vaguely person-sized blob so YOLO has *something* to chew on
        cv2.rectangle(frame, (120, 60), (200, 220), (200, 200, 200), -1)
        cv2.circle(frame, (160, 80), 25, (220, 220, 220), -1)
        writer.write(frame)
    writer.release()


def main():
    make_video(VIDEO, num_frames=30)
    print(f"Generated {VIDEO} (30 frames)")

    from config import load_config
    from ca import ClassroomAttentionMonitor

    cfg = load_config()
    cfg.save_video = True
    cfg.skip_frames = 2

    monitor = ClassroomAttentionMonitor(VIDEO, cfg)

    t0 = time.time()
    try:
        df, summary = monitor.process(OUT)
    except Exception as e:
        print(f"CRASH: {e}")
        import traceback; traceback.print_exc()
        return 1
    elapsed = time.time() - t0

    print(f"\nPipeline ran in {elapsed:.2f}s")
    print(f"Output video exists: {os.path.exists(OUT)}")
    print(f"Records: {len(monitor.attention_records)}")
    if df is not None:
        print(f"DF rows: {len(df)}")
    # Confirm threads exited
    import threading
    alive = [t.name for t in threading.enumerate() if t is not threading.main_thread()]
    print(f"Background threads still alive: {alive}")
    if alive:
        print("WARN: threads leaked!")
        return 1
    print("OK: pipeline smoke test passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

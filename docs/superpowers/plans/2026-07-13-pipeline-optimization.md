# Performance Pipeline Optimization Plan (Line B)

> **For agentic workers:** Use `superpowers:executing-plans` to implement task-by-task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Overlap frame capture, inference, and rendering via a producer-consumer pipeline so camera-mode FPS rises from ~8 toward ~20+ without changing detection output.

**Architecture:** Three-stage pipeline with bounded `queue.Queue` buffers. A single `FrameGrabber` thread reads frames ahead; the main/inference thread runs YOLO+DeepSORT+MediaPipe+scoring; a `RenderWorker` thread draws annotations, writes video, and handles `imshow`/ESC. A single inference consumer preserves frame ordering, so no reordering buffer is needed.

**Tech Stack:** Python `threading`, `queue.Queue`, OpenCV `VideoCapture`/`VideoWriter`, existing `behavior`/`chat_detector`/`visualizer` modules.

## Global Constraints

- Zero regression: all 60 existing tests must keep passing.
- `StudentStateTracker` and `DeepSort` tracker are stateful and NOT thread-safe → must be accessed by exactly ONE thread (the inference consumer). Never shared across workers.
- Frame ordering must be preserved for tracker continuity and video output (single inference consumer guarantees this).
- Camera vs video mode: camera has `fps`/`total_frames` differences and ESC exit; video has finite frames.
- `skip_frames` logic moves into the grabber (only enqueue processable frames) to avoid filling the queue with skipped frames.
- `stderr` suppression stays inside the inference path, restored in `finally`.

## File Structure

```
classroom_attention/
├── ca.py            # MODIFY: add FrameGrabber, RenderWorker; refactor process()
├── pipeline.py      # NEW: FrameGrabber + RenderWorker thread classes (testable in isolation)
├── tests/
│   └── test_pipeline.py  # NEW: tests for FrameGrabber using synthetic video
```

---

## Current State (baseline)

`ca.py:process()` is single-threaded and serial:

```
cap.read() → yolo() → tracker.update_tracks() → [per-track: pose_landmarker.detect() →
calculate_attention_score()] → detect_chat() → draw_annotations() → video_writer.write() → imshow()
```

All stages run sequentially on the main thread. `cap.read()` blocks during inference; `imshow`/`write` block during the next read. On CPU, YOLO+MediaPipe dominate (~120ms/frame), so the ~5ms read and ~10ms render cannot overlap → effective ~8 FPS.

---

## Target Architecture

```
 ┌──────────────┐  frame_queue    ┌────────────────┐  result_queue   ┌──────────────┐
 │ FrameGrabber │ ──────────────▶ │ InferenceWorker │ ──────────────▶ │ RenderWorker │
 │  (thread)    │  (idx, frame)  │   (thread)      │  (idx, frame,   │  (thread)    │
 │              │  maxsize=4     │  owns: yolo,    │   viz_dets, recs)│              │
 │ cap.read()   │               │  tracker,       │  maxsize=4      │ draw+write+
 │ skip filter  │               │  landmarker,    │                 │ imshow+ESC
 │              │               │  state_tracker  │                 │
 └──────────────┘               └────────────────┘                 └──────────────┘
        │                              │                                    │
        └──────────── stop_event ───────┴────────────────────────────────────┘
```

### Thread responsibilities

**FrameGrabber (Thread)**
- Owns: `cap` (VideoCapture).
- Loop: `cap.read()`; apply `skip_frames` filter; `queue.put((frame_idx, frame), timeout=...)`.
- Exits when: `not ret` (EOF) OR `stop_event.is_set()` OR queue full for too long after stop.
- MUST NOT touch tracker/state_tracker.

**InferenceWorker (Thread)** — single consumer, preserves order
- Owns: `yolo`, `tracker` (DeepSort), `pose_landmarker`, `state_tracker` (StudentStateTracker), `eye_detector`.
- Loop: `frame_queue.get()` → run YOLO+DeepSORT+per-track MediaPipe+`calculate_attention_score`+`detect_chat` → `result_queue.put((frame_idx, frame, viz_detections, new_records))`.
- Writes `new_records` into a thread-safe sink (main collects via the result queue, or a `list` guarded by `Lock`).
- Exits on sentinel (`None`) in frame_queue or `stop_event`.

**RenderWorker (Thread)**
- Owns: `video_writer`, `imshow` window.
- Loop: `result_queue.get()` → `draw_annotations` → `video_writer.write()` → (camera) `imshow`+`waitKey`; on ESC → set `stop_event`.
- Exits on sentinel or `stop_event`.

### Ordering & backpressure
- `frame_queue` and `result_queue` bounded at `maxsize=4` → backpressure stalls the grabber if inference lags (prevents unbounded memory growth on long videos).
- Single inference consumer → frames leave in the same order they entered → `result_queue` is naturally ordered → render writes in order. No reorder buffer needed.

### Shutdown protocol
- FrameGrabber finishes (EOF) → puts sentinel `None` into `frame_queue`.
- InferenceWorker sees sentinel → drains, puts `None` into `result_queue`.
- RenderWorker sees sentinel → finishes, releases writer.
- ESC (camera): RenderWorker sets `stop_event` → grabber/inference unblock and exit.
- Main thread: `join()` all three with timeout, then `finally` releases `cap`/`video_writer`/`eye_detector`.

### Thread-safety checklist
- [x] `StudentStateTracker`: accessed ONLY by InferenceWorker. ✓
- [x] `DeepSort` tracker: accessed ONLY by InferenceWorker. ✓
- [x] `attention_records`: produced by InferenceWorker, consumed via result_queue (no shared mutable list). ✓
- [x] `cv2.imshow`/`waitKey`: ONLY on RenderWorker (OpenCV GUI is main-thread-ish; on Windows GUI calls from a non-main thread can be flaky → ** RenderWorker will be the main thread instead, see note below**).

### GUI-on-main-thread note (Windows)
`cv2.imshow`/`waitKey` must run on the main thread on Windows. So the roles resolve to:
- **Main thread** = RenderWorker (draw + write + imshow + ESC).
- **Thread 1** = FrameGrabber.
- **Thread 2** = InferenceWorker.

This keeps OpenCV GUI happy and still gives full overlap (grab + inference run on background threads while main renders).

---

## Task Breakdown

### Task 37: Design (this document)
- [x] Write this design doc.

### Task 38: FrameGrabber
- New `pipeline.py` with `FrameGrabber(threading.Thread)`.
- Unit test `tests/test_pipeline.py` using a synthetic 15-frame video (generate via `cv2.VideoWriter`, read back via `FrameGrabber`, assert 15 items drained in order, sentinel received).
- `skip_frames`: grabber enqueues only `frame_idx % (skip+1) == 0` frames; test both skip=0 and skip=2.

### Task 39: Inference + render decoupling
- Add `InferenceWorker(threading.Thread)` to `pipeline.py` (owns yolo/tracker/landmarker/state_tracker).
- Refactor `ca.py:process()` to wire grabber → inference → main-thread render loop.
- Move `stderr` suppression into InferenceWorker (per-frame, restored on exit).
- Existing behavior tests stay green (no logic change to scoring).

### Task 40: Verify FPS + no regression
- Benchmark: run a fixed video file for 100 processed frames before/after, report FPS.
- `pytest tests/ -q` → all 60 pass.
- Visually compare one annotated frame pre/post (scores identical).

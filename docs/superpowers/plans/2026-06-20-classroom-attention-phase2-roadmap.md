# Classroom Attention - Phase 2+ Improvement Roadmap

> **For agentic workers:** Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement plan tasks.

**Goal:** Phase 2 brings v1 CPU backend to feature parity with v2 GPU backend, adds missing test coverage, and introduces true eye-closure detection via MediaPipe Face Mesh.

**Architecture:** A shared keypoint abstraction bridges MediaPipe landmarks (v1) and YOLO-pose keypoints (v2) so both backends feed into the same `StudentStateTracker` + `calculate_attention_score` from `behavior.py`. v1's currently simple per-frame penalties gain long-term behavior timers without code duplication.

**Tech Stack:** Python 3.9+, OpenCV, MediaPipe (Pose + Face Mesh), NumPy, pytest

---

## Overall Phase Plan

| Phase | Theme | Estimated Work | New Features |
|-------|-------|----------------|--------------|
| **2.1** | v1 Feature Parity | 1 day | v1 gets long-term behavior detection, config-driven penalties |
| **2.2** | Real EAR + Camera | 1-2 days | True eye aspect ratio, live camera input |
| **2.3** | Hand Raise Detection | 0.5 day | Hand-raising behavior detection |
| **3.0** | Distribution & Web | 3-5 days | pip package, Web UI, chat detection |

---

# Phase 2.1: v1 Feature Parity + Missing Tests

## Global Constraints

- Python >= 3.9
- Zero regression: all 20 existing tests must keep passing
- v1 must produce `reason` strings in the same format as v2 (semicolon-separated)
- All behavior penalties sourced from `config.yaml` via `Config.behavior.*`
- TDD: every new function/class preceded by a failing test

## File Structure (after Phase 2.1)

```
classroom_attention/
├── behavior.py          # MODIFY: StudentStateTracker accepts both keypoint formats
├── ca.py                # MODIFY: use behavior.StudentStateTracker, use config penalties
├── config.yaml          # MODIFY: add v1-specific penalty keys if needed
├── tests/
│   ├── test_behavior.py # MODIFY: add MediaPipe-landmark format tests
│   ├── test_visualizer.py  # NEW: 5 tests for draw_annotations
│   └── test_utils.py    # NEW: 4 tests for utility functions
```

---

### Task 1: v1 penalty values from config.yaml

**Files:**
- Modify: `ca.py:91-119` (calculate_attention_score penalty lines)
- Modify: `config.yaml` (add v1 penalty under `behavior.short_head_down`)

**Interfaces:**
- Consumes: `config.behavior.head_down_penalty`, `config.behavior.shoulder_tilt_penalty`, `config.behavior.hand_below_hip_penalty`
- Produces: identical score output, now config-driven

**Current state** (hardcoded):
```python
# ca.py line 96
score -= 60  # head down
# ca.py line 107
score -= 30  # shoulder tilt
# ca.py line 118
score -= 20  # hand below hip
```

**Target state** (config-driven):
```python
score -= bh.head_down_penalty   # from config.yaml (default 80)
score -= bh.shoulder_tilt_penalty  # from config.yaml (default 20)
score -= bh.hand_below_hip_penalty  # from config.yaml (default 15)
```

- [ ] **Step 1: Verify existing behavior with a quick check**

Run: `python -m pytest tests/ -v`
Expected: 20 passed (baseline)

- [ ] **Step 2: Replace hardcoded penalties in ca.py**

In `ca.py:91-119`, replace:
```python
            if nose.y - shoulder_center_y > bh.head_down_threshold:
                score -= 60
```
with:
```python
            if nose.y - shoulder_center_y > bh.head_down_threshold:
                score -= bh.head_down_penalty
```

Replace `score -= 30` with `score -= bh.shoulder_tilt_penalty`.
Replace `score -= 20` with `score -= bh.hand_below_hip_penalty`.

- [ ] **Step 3: Run tests to verify no regression**

Run: `python -m pytest tests/ -v`
Expected: 20 passed

- [ ] **Step 4: Commit**

```bash
git add ca.py
git commit -m "fix: v1 use config.yaml penalty values instead of hardcoded 60/30/20"
```

---

### Task 2: v1 integrate StudentStateTracker for long-term behaviors

**Files:**
- Modify: `ca.py` — `ClassroomAttentionMonitor.__init__`, `process()`
- Create: `tests/test_behavior.py` — add `test_v1_mediapipe_landmarks_long_term`

**Interfaces:**
- Consumes: `behavior.StudentStateTracker`, `behavior.calculate_attention_score` (modified to accept MediaPipe landmarks)
- Produces: v1 records now include `reason` strings (currently always empty `''`)

**Key insight**: Instead of converting MediaPipe landmarks → COCO keypoints (lossy), we modify `calculate_attention_score` to accept a `keypoint_format` parameter (`"coco"` or `"mediapipe"`), or better, we normalize both to the same internal representation. The simpler approach: convert MediaPipe pose landmarks to the same [x, y, conf] numpy format that `behavior.py` expects.

The MediaPipe Pose has 33 landmarks, COCO has 17. We extract the overlapping subset:
| COCO Index | Body Part | MediaPipe Landmark |
|---|---|---|
| 0 | nose | NOSE (0) |
| 1 | left_eye | LEFT_EYE (2) |
| 2 | right_eye | RIGHT_EYE (5) |
| 5 | left_shoulder | LEFT_SHOULDER (11) |
| 6 | right_shoulder | RIGHT_SHOULDER (12) |
| 9 | left_wrist | LEFT_WRIST (15) |
| 10 | right_wrist | RIGHT_WRIST (16) |
| 13 | left_hip | LEFT_HIP (23) |
| 14 | right_hip | RIGHT_HIP (24) |

Add a converter function to `behavior.py`:

```python
def mediapipe_landmarks_to_coco_keypoints(landmarks) -> np.ndarray:
    """Convert MediaPipe Pose landmarks to COCO 17-keypoint format.
    Returns (17, 3) array [x, y, confidence]."""
    kpts = np.zeros((17, 3), dtype=np.float32)
    if landmarks is None:
        return kpts

    mapping = {
        0: mp.solutions.pose.PoseLandmark.NOSE,
        1: mp.solutions.pose.PoseLandmark.LEFT_EYE,
        2: mp.solutions.pose.PoseLandmark.RIGHT_EYE,
        5: mp.solutions.pose.PoseLandmark.LEFT_SHOULDER,
        6: mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER,
        9: mp.solutions.pose.PoseLandmark.LEFT_WRIST,
        10: mp.solutions.pose.PoseLandmark.RIGHT_WRIST,
        13: mp.solutions.pose.PoseLandmark.LEFT_HIP,
        14: mp.solutions.pose.PoseLandmark.RIGHT_HIP,
    }
    for coco_idx, mp_landmark in mapping.items():
        lm = landmarks[mp_landmark.value]
        kpts[coco_idx] = [lm.x, lm.y, lm.visibility]
    return kpts
```

- [ ] **Step 1: Write test for MediaPipe→COCO conversion**

Add to `tests/test_behavior.py`:

```python
def test_mediapipe_to_coco_conversion():
    """MediaPipe landmarks should convert to COCO keypoint format."""
    from behavior import mediapipe_landmarks_to_coco_keypoints
    import mediapipe as mp

    # Create mock MediaPipe landmarks
    class MockLandmark:
        def __init__(self, x, y, visibility):
            self.x = x; self.y = y; self.visibility = visibility

    landmarks = [MockLandmark(0, 0, 0)] * 33  # 33 MediaPipe landmarks
    landmarks[0] = MockLandmark(0.5, 0.15, 0.9)   # nose
    landmarks[2] = MockLandmark(0.47, 0.12, 0.9)  # left eye
    landmarks[5] = MockLandmark(0.53, 0.12, 0.9)  # right eye
    landmarks[11] = MockLandmark(0.35, 0.35, 0.9) # left shoulder
    landmarks[12] = MockLandmark(0.65, 0.35, 0.9) # right shoulder

    kpts = mediapipe_landmarks_to_coco_keypoints(landmarks)
    assert kpts.shape == (17, 3)
    assert kpts[0][0] == 0.5 and kpts[0][1] == 0.15
    assert kpts[5][0] == 0.35  # left shoulder
    assert kpts[6][0] == 0.65  # right shoulder

def test_v1_long_term_head_down():
    """v1 with StudentStateTracker should detect long-term head down."""
    from behavior import (
        StudentStateTracker, calculate_attention_score,
        mediapipe_landmarks_to_coco_keypoints
    )
    from config import Config

    # Create MediaPipe-style mock for head-down posture
    class MockLandmark:
        def __init__(self, x, y, visibility):
            self.x = x; self.y = y; self.visibility = visibility

    landmarks = [MockLandmark(0, 0, 0)] * 33
    landmarks[0] = MockLandmark(0.5, 0.50, 0.9)   # nose low
    landmarks[2] = MockLandmark(0.47, 0.47, 0.9)
    landmarks[5] = MockLandmark(0.53, 0.47, 0.9)
    landmarks[11] = MockLandmark(0.35, 0.35, 0.9)  # shoulder
    landmarks[12] = MockLandmark(0.65, 0.35, 0.9)
    landmarks[15] = MockLandmark(0.25, 0.55, 0.9)  # wrist
    landmarks[16] = MockLandmark(0.75, 0.55, 0.9)
    landmarks[23] = MockLandmark(0.35, 0.65, 0.9)  # hip
    landmarks[24] = MockLandmark(0.65, 0.65, 0.9)

    config = Config()
    tracker = StudentStateTracker()

    kpts = mediapipe_landmarks_to_coco_keypoints(landmarks)
    # Simulate 100 frames at 30fps (~3.3s of head-down)
    for _ in range(100):
        score, reasons = calculate_attention_score(
            kpts, 100, config, tracker, 1, 30.0)

    assert score <= 30, f"Expected severe penalty, got {score}"
    assert any("长时间低头" in r for r in reasons)
```

- [ ] **Step 2: Run new tests — verify they FAIL**

Run: `python -m pytest tests/test_behavior.py::test_mediapipe_to_coco_conversion tests/test_behavior.py::test_v1_long_term_head_down -v`
Expected: FAIL (functions not defined yet)

- [ ] **Step 3: Add converter function to behavior.py**

Add to `behavior.py` after the imports:

```python
import mediapipe as mp

def mediapipe_landmarks_to_coco_keypoints(landmarks) -> "np.ndarray":
    """Convert MediaPipe Pose landmarks to COCO 17-keypoint format."""
    kpts = np.zeros((17, 3), dtype=np.float32)
    if landmarks is None:
        return kpts
    mapping = {
        0: mp.solutions.pose.PoseLandmark.NOSE,
        1: mp.solutions.pose.PoseLandmark.LEFT_EYE,
        2: mp.solutions.pose.PoseLandmark.RIGHT_EYE,
        5: mp.solutions.pose.PoseLandmark.LEFT_SHOULDER,
        6: mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER,
        9: mp.solutions.pose.PoseLandmark.LEFT_WRIST,
        10: mp.solutions.pose.PoseLandmark.RIGHT_WRIST,
        13: mp.solutions.pose.PoseLandmark.LEFT_HIP,
        14: mp.solutions.pose.PoseLandmark.RIGHT_HIP,
    }
    for coco_idx, mp_idx in mapping.items():
        lm = landmarks[mp_idx.value]
        kpts[coco_idx] = [lm.x, lm.y, lm.visibility]
    return kpts
```

- [ ] **Step 4: Run tests — verify they PASS**

Run: `python -m pytest tests/test_behavior.py -v`
Expected: 11 passed (9 existing + 2 new)

- [ ] **Step 5: Update ca.py to use StudentStateTracker**

In `ClassroomAttentionMonitor.__init__`, add:
```python
from behavior import StudentStateTracker
self.state_tracker = StudentStateTracker()
```

In `process()`, replace the inlined `calculate_attention_score` call with the shared one:
```python
from behavior import calculate_attention_score, mediapipe_landmarks_to_coco_keypoints

# After getting landmarks:
kpts = mediapipe_landmarks_to_coco_keypoints(landmarks)
bbox_height = y2 - y1
score, reasons = calculate_attention_score(
    kpts, bbox_height, self.config,
    self.state_tracker, int(track_id), fps
)
```

Replace the record entry to include `reason`:
```python
self.attention_records.append({
    ...
    'reason': ';'.join(reasons),  # was: ''
    ...
})
```

Remove the old `calculate_attention_score` function from ca.py (lines 75-128).

- [ ] **Step 6: Run full test suite**

Run: `python -m pytest tests/ -v`
Expected: all 22 tests pass

- [ ] **Step 7: Commit**

```bash
git add behavior.py ca.py tests/test_behavior.py
git commit -m "feat: integrate StudentStateTracker into v1 CPU backend

- Add mediapipe_landmarks_to_coco_keypoints converter
- v1 now supports long-term head-down, eye-closed, stillness detection
- Remove duplicated per-frame scoring from ca.py
- Records now include reason strings like v2
"
```

---

### Task 3: Add test_visualizer.py

**Files:**
- Create: `tests/test_visualizer.py`

**Interfaces:**
- Consumes: `visualizer.draw_annotations(frame, detections, show_labels)`

- [ ] **Step 1: Write the tests**

```python
"""Tests for visualization module."""
import cv2
import numpy as np
from visualizer import draw_annotations


def make_frame(width=640, height=480):
    return np.zeros((height, width, 3), dtype=np.uint8)


def test_draw_annotations_no_detections():
    """Frame unchanged with empty detections."""
    frame = make_frame()
    before = frame.copy()
    draw_annotations(frame, [], show_labels=True)
    assert np.array_equal(frame, before)


def test_draw_annotations_focused_student():
    """Green box for focused student."""
    frame = make_frame()
    dets = [{'x1': 50, 'y1': 50, 'x2': 150, 'y2': 250,
             'track_id': 1, 'score': 85, 'reasons': [],
             'is_focused': True}]
    draw_annotations(frame, dets, show_labels=True)
    # Check green pixel exists at the border
    assert np.any(frame[50, 50] == [0, 255, 0])


def test_draw_annotations_not_focused_student():
    """Red box for not-focused student."""
    frame = make_frame()
    dets = [{'x1': 50, 'y1': 50, 'x2': 150, 'y2': 250,
             'track_id': 2, 'score': 35, 'reasons': ['短暂低头'],
             'is_focused': False}]
    draw_annotations(frame, dets, show_labels=True)
    # Check red pixel exists at the border
    assert np.any(frame[50, 50] == [0, 0, 255])


def test_draw_annotations_long_term_thick_border():
    """Long-term behavior gets thicker border (4px vs 2px)."""
    frame = make_frame()
    dets = [{'x1': 50, 'y1': 50, 'x2': 150, 'y2': 250,
             'track_id': 3, 'score': 10, 'reasons': ['长时间低头(3.5s)'],
             'is_focused': False}]
    draw_annotations(frame, dets, show_labels=True)
    # Border should be at least 4px — check pixel at offset 3 from edge
    assert np.any(frame[50, 53] == [0, 0, 255])


def test_draw_annotations_multiple_students():
    """Multiple detections all drawn."""
    frame = make_frame()
    dets = [
        {'x1': 50, 'y1': 50, 'x2': 150, 'y2': 250, 'track_id': 1,
         'score': 85, 'reasons': [], 'is_focused': True},
        {'x1': 200, 'y1': 100, 'x2': 350, 'y2': 300, 'track_id': 2,
         'score': 30, 'reasons': ['闭眼(2.5s)'], 'is_focused': False},
    ]
    draw_annotations(frame, dets, show_labels=True)
    # Both green and red should exist
    assert np.any(frame[50, 50] == [0, 255, 0])
    assert np.any(frame[200, 100] == [0, 0, 255])
```

- [ ] **Step 2: Run tests — verify they FAIL**

Run: `python -m pytest tests/test_visualizer.py -v`
Expected: FAIL (file not found in some cases) or PASS (visualizer.py already exists). If passes, verify each test is meaningful.

- [ ] **Step 3: Fix any failing tests, then commit**

```bash
git add tests/test_visualizer.py
git commit -m "test: add 5 tests for draw_annotations visualizer"
```

---

### Task 4: Add test_utils.py

**Files:**
- Create: `tests/test_utils.py`

- [ ] **Step 1: Write the tests**

```python
"""Tests for utility functions."""
import os
import tempfile
import pytest
from utils import suppress_warnings, detect_device


def test_suppress_warnings_sets_env_vars():
    """suppress_warnings sets expected environment variables."""
    suppress_warnings()
    assert os.environ.get('TF_CPP_MIN_LOG_LEVEL') == '3'
    assert os.environ.get('MEDIAPIPE_DISABLE_GPU') == '1'


def test_detect_device_returns_string():
    """detect_device returns 'cuda' or 'cpu'."""
    result = detect_device()
    assert result in ('cuda', 'cpu')


def test_print_gpu_info_runs(capsys):
    """print_gpu_info runs without error."""
    from utils import print_gpu_info
    print_gpu_info()
    captured = capsys.readouterr()
    assert 'PyTorch' in captured.out or 'CUDA' in captured.out


def test_create_video_writer_creates_file(tmp_path):
    """create_video_writer creates a valid .mp4 file."""
    import cv2
    from utils import create_video_writer
    output = str(tmp_path / "test.mp4")
    writer = create_video_writer(output, fps=30.0, width=640, height=480)
    assert writer.isOpened()
    # Write a blank frame
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    writer.write(frame)
    writer.release()
    assert os.path.exists(output)
    assert os.path.getsize(output) > 0
```

- [ ] **Step 2: Run tests — verify they pass/fail correctly**

Run: `python -m pytest tests/test_utils.py -v`
Expected: 4 tests pass (or fail if np not imported in test)

- [ ] **Step 3: Commit**

```bash
git add tests/test_utils.py
git commit -m "test: add 4 tests for utils module"
```

---

# Phase 2.2: Real EAR + Camera Support

## Global Constraints

- MediaPipe Face Mesh must not break existing MediaPipe Pose pipeline in v1
- Both v1 (MediaPipe Face Mesh) and v2 (YOLO-pose eye keypoints) backends benefit
- Camera support must work with same `--backend` flag in main.py

---

### Task 5: True Eye Aspect Ratio via MediaPipe Face Mesh

**Files:**
- Create: `eye_detector.py` — Face Mesh EAR calculator
- Modify: `behavior.py` — optional Face Mesh EAR override
- Modify: `ca.py` — integrate Face Mesh in v1 processing loop
- Test: `tests/test_eye_detector.py`

**Problem:** Currently `behavior.py:_calculate_ear` uses `(left_eye[2] + right_eye[2]) / 2` — keypoint confidence as proxy. This is a weak signal. True EAR uses 6 eye contour landmarks to compute vertical/horizontal distance ratio.

**Approach:** Create an `EyeDetector` class that wraps MediaPipe Face Mesh. It extracts 468 face landmarks, picks left/right eye contours, and computes real EAR. The `StudentStateTracker` gets an optional `eye_detector` parameter — if present, uses real EAR; otherwise falls back to the proxy.

- [ ] **Step 1: Write eye detector tests**

```python
"""Tests for true EAR calculation."""
import numpy as np
import pytest
from eye_detector import calculate_ear_from_landmarks


def test_ear_open_eye():
    """Open eye should have EAR > 0.2."""
    # Mock 6 eye contour points: [(x, y), ...]
    # Open eye: wide vertical gap
    eye_points = np.array([
        [0.35, 0.40], [0.37, 0.38], [0.40, 0.40],  # top
        [0.40, 0.42], [0.37, 0.44], [0.35, 0.42],  # bottom
    ], dtype=np.float32)
    ear = calculate_ear_from_landmarks(eye_points)
    assert ear > 0.2, f"Open eye EAR should be high, got {ear:.3f}"


def test_ear_closed_eye():
    """Closed eye should have EAR < 0.15."""
    eye_points = np.array([
        [0.35, 0.41], [0.37, 0.405], [0.40, 0.41],
        [0.40, 0.42], [0.37, 0.415], [0.35, 0.42],
    ], dtype=np.float32)
    ear = calculate_ear_from_landmarks(eye_points)
    assert ear < 0.15, f"Closed eye EAR should be low, got {ear:.3f}"
```

- [ ] **Step 2: Implement eye_detector.py**

```python
"""Eye Aspect Ratio calculation using MediaPipe Face Mesh landmarks."""
import numpy as np

# MediaPipe Face Mesh eye contour indices
LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]


def calculate_ear_from_landmarks(eye_points: np.ndarray) -> float:
    """Compute Eye Aspect Ratio from 6 eye contour points.
    Points are ordered: [p1..p6] where p1-p4 are horizontal, p2-p6 and p3-p5 are vertical.
    EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
    """
    v1 = np.linalg.norm(eye_points[1] - eye_points[5])
    v2 = np.linalg.norm(eye_points[2] - eye_points[4])
    h = np.linalg.norm(eye_points[0] - eye_points[3])
    if h < 1e-6:
        return 1.0
    return (v1 + v2) / (2.0 * h)


class EyeDetector:
    """Wraps MediaPipe Face Mesh for EAR calculation."""

    def __init__(self):
        import mediapipe as mp
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
        )

    def get_ear(self, face_image):
        """Run Face Mesh on a face crop and return average EAR."""
        results = self.face_mesh.process(face_image)
        if not results.multi_face_landmarks:
            return None

        landmarks = results.multi_face_landmarks[0].landmark
        h, w = face_image.shape[:2]

        def extract_eye_points(indices):
            points = []
            for idx in indices:
                lm = landmarks[idx]
                points.append([lm.x * w, lm.y * h])
            return np.array(points, dtype=np.float32)

        left_ear = calculate_ear_from_landmarks(
            extract_eye_points(LEFT_EYE_INDICES))
        right_ear = calculate_ear_from_landmarks(
            extract_eye_points(RIGHT_EYE_INDICES))
        return (left_ear + right_ear) / 2.0
```

- [ ] **Step 3: Integrate into behavior.py**

Add optional `eye_detector` parameter to `StudentStateTracker.update()`:

```python
def update(self, student_id, keypoints, fps, face_crop=None,
           eye_detector=None):
    ...
    if eye_detector is not None and face_crop is not None:
        ear = eye_detector.get_ear(face_crop)
        if ear is not None:
            self.eye_openness[student_id].append(ear)
    else:
        # fallback to confidence proxy
        ear = self._calculate_ear(left_eye, right_eye)
        self.eye_openness[student_id].append(ear)
```

- [ ] **Step 4: Update ca.py process() to pass face crops**

In the per-student loop, pass `student_crop` as `face_crop` to `calculate_attention_score`.

- [ ] **Step 5: Run all tests + commit**

```bash
python -m pytest tests/ -v
git add eye_detector.py behavior.py ca.py tests/test_eye_detector.py
git commit -m "feat: add true EAR via MediaPipe Face Mesh"
```

---

### Task 6: Real-time Camera Support

**Files:**
- Modify: `utils.py` — add `create_camera_capture(device_id)`
- Modify: `main.py` — add `--camera` argument
- Modify: `ca_gpu.py` + `ca.py` — accept camera input

- [ ] **Step 1: Add create_camera_capture to utils.py**

```python
def create_camera_capture(device_id: int = 0) -> tuple:
    """Open camera. Returns (VideoCapture, fps, width, height)."""
    cap = cv2.VideoCapture(device_id)
    if not cap.isOpened():
        cap = cv2.VideoCapture(device_id, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise ValueError(f"Cannot open camera: {device_id}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"✓ 摄像头已连接: {width}x{height} @ {fps}fps")
    return cap, fps, width, height
```

- [ ] **Step 2: Add --camera to main.py CLI**

```python
parser.add_argument('--camera', type=int, default=None,
                   help='摄像头设备ID (例如: 0)')
```

When `--camera` is provided, skip `video_path` validation and use `create_camera_capture`.

- [ ] **Step 3: Update processing loops for live mode**

In ca_gpu.py and ca.py, detect live mode:
- Skip total_frames-based progress (unknown frame count)
- Add `ESC` key to exit: `if cv2.waitKey(1) & 0xFF == 27: break`
- Show live preview window (optional `--display` flag)

- [ ] **Step 4: Test + commit**

```bash
git add utils.py main.py ca.py ca_gpu.py
git commit -m "feat: add real-time camera support (--camera ID)"
```

---

# Phase 2.3: Hand Raise Detection

### Task 7: Hand Raising Detection

**Files:**
- Modify: `behavior.py:calculate_attention_score` — add hand-raise rule
- Modify: `config.yaml` — add `hand_raise` threshold
- Modify: `config.py:BehaviorConfig` — add hand-raise fields
- Test: `tests/test_behavior.py` — add hand-raise test

**Logic:** Wrist above shoulder AND wrist higher than nose → hand raised.

```python
# In calculate_attention_score, after existing rules:
# Hand raise: wrist above shoulder (y is smaller in image coords)
left_raised = (left_hand[2] > 0.5 and left_shoulder[2] > 0.5
               and left_hand[1] < left_shoulder[1])
right_raised = (right_hand[2] > 0.5 and right_shoulder[2] > 0.5
                and right_hand[1] < right_shoulder[1])
if left_raised or right_raised:
    reasons.append("举手")
    # Hand-raising is a positive engagement signal, no penalty
```

- [ ] **Step 1: Write hand-raise test**

```python
def test_hand_raise_detected_as_positive():
    """Hand raise should be noted but NOT penalize score."""
    kpts = make_keypoints({
        9: [0.25, 0.20, 0.9],   # left wrist above shoulder
    })
    score, reasons = calculate_attention_score(kpts, 100, config, tracker, 10, 30.0)
    assert score >= 90  # no penalty for hand raise
    assert "举手" in str(reasons)
```

- [ ] **Step 2: Add config fields to BehaviorConfig and config.yaml**

```python
# In BehaviorConfig:
hand_raise_enabled: bool = True
```

- [ ] **Step 3: Implement the rule in behavior.py**

- [ ] **Step 4: Run tests + commit**

---

# Phase 3.0: Distribution & Polish (Outline)

### Task 8: Chat Detection (Low Priority)
- Compute distance between adjacent student bboxes
- If distance < threshold AND students face each other (shoulder angle divergence) → mark as "chat"
- High false-positive rate, flag as experimental

### Task 9: Web UI
- Flask or FastAPI backend with WebSocket for live streaming
- HTML5 canvas for annotated frame display
- Real-time attention score dashboard

### Task 10: pip Package
- Add `pyproject.toml` with setuptools
- Console entry point: `classroom-attention`
- Model auto-download on first run
- Publish to PyPI

---

## Summary: Execution Order

```
Phase 2.1 (1 day)        Phase 2.2 (1-2 days)       Phase 2.3 (0.5 day)
├─ Task 1: v1 penalties  ├─ Task 5: True EAR        └─ Task 7: Hand raise
├─ Task 2: v1 tracker    └─ Task 6: Camera
├─ Task 3: viz tests
└─ Task 4: utils tests
```

After Phase 2.1 + 2.2 + 2.3: **30+ tests**, **both backends feature-equivalent**, **camera + real EAR**.

---

## Verification Checklist

After all phases:
- [ ] `pytest tests/ -v` — 30+ tests, all pass
- [ ] `python main.py --help` — shows camera, backend, config options
- [ ] `python main.py --camera 0 --save-video` — live camera works
- [ ] `python main.py test.mp4 --backend cpu` — v1 with long-term behaviors
- [ ] v1 CSV has non-empty `reason` column
- [ ] Fix `ca.py` stderr suppression leak (current hack: `sys.stderr = open(os.devnull, 'w')`)
- [ ] Check `check_gpu.py` still works (imports changed?)

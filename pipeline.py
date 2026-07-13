"""Producer-consumer pipeline threads for the classroom attention backend.

Three-stage pipeline overlapped with bounded queues:

    FrameGrabber  --frame_queue-->  InferenceWorker  --result_queue-->  (main: render)

The inference consumer is single-threaded so frame order is preserved
(required by DeepSORT and StudentStateTracker, both stateful and not
thread-safe). Bounded queues provide backpressure so long videos do
not accumulate unbounded memory.
"""
import queue
import threading

import cv2


_SENTINEL = None  # value put into queues to signal "no more items / EOF"


class FrameGrabber(threading.Thread):
    """Reads frames from a VideoCapture into a bounded queue.

    Applies the skip_frames filter (only enqueues frames whose index is a
    multiple of skip_frames+1, matching the old serial loop). Emits a
    sentinel (None) when the source is exhausted or stop is requested.

    Lifecycle: start() -> drains cap -> puts (idx, frame) or sentinel -> exits.
    The caller drains via get() until it receives None.
    """

    def __init__(self, cap, skip_frames: int = 0,
                 stop_event: threading.Event | None = None,
                 frame_queue: queue.Queue | None = None,
                 queue_size: int = 4):
        super().__init__(daemon=True, name="FrameGrabber")
        self.cap = cap
        self.skip_frames = int(skip_frames)
        self.stop_event = stop_event or threading.Event()
        self._queue: queue.Queue = (
            frame_queue if frame_queue is not None
            else queue.Queue(maxsize=queue_size))

    def get(self, timeout=2.0):
        """Return the next (frame_idx, frame) tuple, or None (sentinel/EOF)."""
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def run(self):
        frame_idx = 0
        try:
            while not self.stop_event.is_set():
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    # EOF / read failure -> signal end
                    self._put_sentinel()
                    return

                if frame_idx % (self.skip_frames + 1) != 0:
                    frame_idx += 1
                    continue

                # Block on put so backpressure stalls us (not memory).
                while not self.stop_event.is_set():
                    try:
                        self._queue.put((frame_idx, frame), timeout=0.5)
                        break
                    except queue.Full:
                        continue
                if self.stop_event.is_set():
                    self._put_sentinel()
                    return
                frame_idx += 1
        except Exception:
            # On any error, still emit sentinel so consumers don't hang.
            self._put_sentinel()

    def _put_sentinel(self):
        try:
            self._queue.put_nowait(_SENTINEL)
        except queue.Full:
            # If queue is full, drop an item to make room for sentinel.
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(_SENTINEL)
            except queue.Full:
                pass


class InferenceWorker(threading.Thread):
    """Single-consumer inference stage.

    Owns the stateful, non-thread-safe objects (YOLO, DeepSort tracker,
    MediaPipe landmarker, StudentStateTracker, EyeDetector) so they are
    accessed by exactly one thread. Consumes (frame_idx, frame) from
    frame_queue and produces (frame_idx, frame, viz_detections, records)
    into result_queue. A single consumer preserves frame ordering, so the
    render stage receives frames in order with no reorder buffer.
    """

    def __init__(self, frame_queue, result_queue, *, yolo, tracker,
                 pose_landmarker, state_tracker, eye_detector, config,
                 fps, stop_event=None, queue_size=4):
        super().__init__(daemon=True, name="InferenceWorker")
        self.frame_queue = frame_queue
        self.result_queue = result_queue
        self.yolo = yolo
        self.tracker = tracker
        self.pose_landmarker = pose_landmarker
        self.state_tracker = state_tracker
        self.eye_detector = eye_detector
        self.config = config
        self.fps = fps
        self.stop_event = stop_event or threading.Event()

    def run(self):
        # Heavy deps imported here so pipeline.py stays importable without
        # ultralytics/mediapipe installed (lets FrameGrabber tests run).
        import os
        import sys
        import cv2
        import mediapipe as mp
        from datetime import timedelta
        from behavior import (
            calculate_attention_score, mediapipe_landmarks_to_coco_keypoints)
        from chat_detector import detect_chat

        _stderr = sys.stderr
        sys.stderr = open(os.devnull, 'w')
        try:
            while not self.stop_event.is_set():
                try:
                    item = self.frame_queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                if item is None:  # sentinel from grabber (EOF)
                    self._put_sentinel()
                    return

                frame_idx, frame = item
                viz_detections, new_records = self._process_frame(
                    frame_idx, frame, mp=mp, cv2=cv2, detect_chat=detect_chat,
                    calculate_attention_score=calculate_attention_score,
                    mediapipe_landmarks_to_coco_keypoints=mediapipe_landmarks_to_coco_keypoints,
                    timedelta=timedelta)
                self._put_result((frame_idx, frame, viz_detections, new_records))
        except Exception:
            self._put_sentinel()
        finally:
            sys.stderr = _stderr

    def _process_frame(self, frame_idx, frame, *, mp, cv2, detect_chat,
                       calculate_attention_score,
                       mediapipe_landmarks_to_coco_keypoints, timedelta):
        """Run YOLO+DeepSORT+MediaPipe+scoring+chat for one frame."""
        cfg = self.config
        viz_detections = []
        new_records = []

        results = self.yolo(frame, classes=[cfg.person_class_id],
                            conf=cfg.confidence_threshold, verbose=False)

        dets = []
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            dets.append(([x1, y1, x2 - x1, y2 - y1], conf, 'student'))

        tracks = self.tracker.update_tracks(dets, frame=frame)

        for track in tracks:
            if not track.is_confirmed():
                continue
            track_id = track.track_id
            bbox = track.to_ltrb()
            x1, y1, x2, y2 = map(int, bbox)

            student_crop = frame[y1:y2, x1:x2]
            if student_crop.size == 0:
                continue

            rgb_crop = cv2.cvtColor(student_crop, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_crop)
            result = self.pose_landmarker.detect(mp_image)

            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]
                kpts = mediapipe_landmarks_to_coco_keypoints(landmarks)
                crop_w, crop_h = x2 - x1, y2 - y1
                kpts[:, 0] *= crop_w
                kpts[:, 1] *= crop_h
                bbox_height = y2 - y1
                score, reasons = calculate_attention_score(
                    kpts, bbox_height, cfg, self.state_tracker,
                    int(track_id), self.fps, face_crop=student_crop)

                is_not_focused = score < cfg.attention_threshold
                viz_detections.append({
                    'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                    'track_id': track_id,
                    'score': score,
                    'reasons': reasons,
                    'is_focused': not is_not_focused,
                    'keypoints': kpts,
                })

                if is_not_focused:
                    new_records.append({
                        'student_id': int(track_id),
                        'time_sec': round(frame_idx / self.fps, 2),
                        'time_str': str(timedelta(
                            seconds=int(frame_idx / self.fps))),
                        'frame': frame_idx,
                        'score': score,
                        'reason': ';'.join(reasons),
                        'bbox': (x1, y1, x2, y2),
                    })

        chat_pairs = detect_chat(viz_detections, cfg)
        for sid_a, sid_b in chat_pairs:
            for det in viz_detections:
                if det['track_id'] in (sid_a, sid_b):
                    det['score'] = max(0, det['score'] -
                                       cfg.behavior.chat_penalty)
                    if '聊天' not in det['reasons']:
                        det['reasons'].append('聊天')
                    det['is_focused'] = (det['score'] >=
                                         cfg.attention_threshold)

        return viz_detections, new_records

    def _put_result(self, item):
        while not self.stop_event.is_set():
            try:
                self.result_queue.put(item, timeout=0.5)
                return
            except queue.Full:
                continue

    def _put_sentinel(self):
        try:
            self.result_queue.put_nowait(_SENTINEL)
        except queue.Full:
            try:
                self.result_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.result_queue.put_nowait(_SENTINEL)
            except queue.Full:
                pass

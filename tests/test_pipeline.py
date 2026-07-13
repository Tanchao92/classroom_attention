"""Tests for the producer-consumer pipeline (FrameGrabber etc.).

Uses small synthetic videos generated with cv2.VideoWriter — no real
classroom footage or GPU required.
"""
import os
import threading
import time

import cv2
import numpy as np
import pytest


def _make_synthetic_video(path, num_frames=15, width=64, height=48, fps=30.0):
    """Write a tiny synthetic video with solid-color incrementing frames."""
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(path, fourcc, fps, (width, height))
    for i in range(num_frames):
        frame = np.full((height, width, 3), i * 10, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


class TestFrameGrabber:
    def test_grabs_all_frames_in_order(self, tmp_path):
        """FrameGrabber should emit every frame in index order, then stop."""
        from pipeline import FrameGrabber

        video = str(tmp_path / "synthetic.mp4")
        _make_synthetic_video(video, num_frames=15)
        cap = cv2.VideoCapture(video)
        assert cap.isOpened()

        grabber = FrameGrabber(cap, skip_frames=0)
        grabber.start()

        indices = []
        while True:
            item = grabber.get(timeout=2.0)
            if item is None:  # sentinel = EOF
                break
            idx, frame = item
            indices.append(idx)
            assert frame is not None
            assert frame.shape[0] == 48

        grabber.join(timeout=5.0)
        cap.release()

        assert indices == list(range(15)), f"Expected 0..14, got {indices}"
        assert not grabber.is_alive(), "Grabber thread should have exited"

    def test_skip_frames_enqueues_only_processable(self, tmp_path):
        """skip_frames=2 should enqueue frame 0, 3, 6, 9, 12 (every 3rd)."""
        from pipeline import FrameGrabber

        video = str(tmp_path / "synthetic.mp4")
        _make_synthetic_video(video, num_frames=15)
        cap = cv2.VideoCapture(video)

        grabber = FrameGrabber(cap, skip_frames=2)
        grabber.start()

        indices = []
        while True:
            item = grabber.get(timeout=2.0)
            if item is None:
                break
            indices.append(item[0])

        grabber.join(timeout=5.0)
        cap.release()

        assert indices == [0, 3, 6, 9, 12], f"skip=2 wrong: {indices}"

    def test_stop_event_terminates_grabber(self, tmp_path):
        """Setting stop_event should make the grabber exit promptly."""
        from pipeline import FrameGrabber

        video = str(tmp_path / "synthetic.mp4")
        _make_synthetic_video(video, num_frames=1000)  # long, won't EOF
        cap = cv2.VideoCapture(video)

        stop_event = threading.Event()
        grabber = FrameGrabber(cap, skip_frames=0, stop_event=stop_event)
        grabber.start()

        # Drain a couple to confirm it's running
        first = grabber.get(timeout=2.0)
        assert first is not None

        stop_event.set()
        grabber.join(timeout=5.0)
        assert not grabber.is_alive(), "Grabber should exit after stop_event"
        cap.release()

    def test_empty_video_emits_sentinel(self, tmp_path):
        """A zero-frame video should immediately produce the sentinel."""
        from pipeline import FrameGrabber

        # Create then immediately a video with 0 frames (writer writes nothing)
        video = str(tmp_path / "empty.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        w = cv2.VideoWriter(video, fourcc, 30.0, (64, 48))
        w.release()

        cap = cv2.VideoCapture(video)
        grabber = FrameGrabber(cap, skip_frames=0)
        grabber.start()

        item = grabber.get(timeout=2.0)
        assert item is None, f"Expected sentinel None, got {item}"

        grabber.join(timeout=5.0)
        cap.release()

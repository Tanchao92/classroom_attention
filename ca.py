#!/usr/bin/env python3
"""
课堂专注度检测系统 v1 (CPU/MediaPipe backend, Windows compatible)
"""
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from datetime import timedelta
import argparse
import os
import sys
import warnings
import logging

from config import Config, load_config
from reporter import generate_report, print_report
from visualizer import draw_annotations
from utils import suppress_warnings, create_video_capture, create_camera_capture
from behavior import (
    StudentStateTracker, calculate_attention_score,
    mediapipe_landmarks_to_coco_keypoints
)
from chat_detector import detect_chat
from pipeline import FrameGrabber, InferenceWorker
from eye_detector import EyeDetector

# v1-specific: suppress MediaPipe/TF warnings on Windows
os.environ['MEDIAPIPE_DISABLE_GPU'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')
logging.getLogger().setLevel(logging.ERROR)


class ResourceManager:
    """Manage model resources for v1 pipeline."""

    @staticmethod
    def create_yolo(config):
        try:
            model = YOLO(config.yolo_model)
            print("✓ YOLO模型加载成功")
            return model
        except Exception as e:
            print(f"✗ YOLO加载失败: {e}")
            return None

    @staticmethod
    def create_tracker(config):
        try:
            tracker = DeepSort(
                max_age=config.max_age,
                n_init=config.n_init,
                max_iou_distance=config.max_iou_distance
            )
            print("✓ DeepSORT跟踪器初始化成功")
            return tracker
        except Exception as e:
            print(f"✗ DeepSORT初始化失败: {e}")
            return None

    @staticmethod
    def create_pose_landmarker(config):
        """Create MediaPipe PoseLandmarker (tasks API, mediapipe>=0.10)."""
        try:
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core import base_options as base

            options = vision.PoseLandmarkerOptions(
                base_options=base.BaseOptions(
                    model_asset_path='pose_landmarker_lite.task'),
                running_mode=vision.RunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=config.min_detection_confidence,
                min_pose_presence_confidence=config.min_detection_confidence,
                min_tracking_confidence=config.min_tracking_confidence,
            )
            landmarker = vision.PoseLandmarker.create_from_options(options)
            print("✓ MediaPipe PoseLandmarker 初始化成功")
            return landmarker
        except Exception as e:
            print(f"✗ MediaPipe PoseLandmarker 初始化失败: {e}")
            return None


class ClassroomAttentionMonitor:
    """v1 classroom attention monitor (YOLO + DeepSORT + MediaPipe)."""

    def __init__(self, video_path=None, config=None):
        self.video_path = video_path  # None for camera mode
        self.config = config if config is not None else Config()
        self.is_camera = self.config.camera_id is not None
        self.attention_records = []
        try:
            self.eye_detector = EyeDetector()
            print("✓ MediaPipe Face Mesh 初始化成功 (真实闭眼检测)")
        except Exception as e:
            self.eye_detector = None
            print(f"⚠ Face Mesh 不可用，使用置信度代理: {e}")
        self.state_tracker = StudentStateTracker(
            eye_detector=self.eye_detector)

    def process(self, output_path="output_annotated.mp4"):
        print("\n" + "=" * 60)
        print("课堂专注度检测系统启动".center(60))
        print("=" * 60 + "\n")

        # Suppress MediaPipe stderr noise during processing
        _stderr = sys.stderr
        sys.stderr = open(os.devnull, 'w')

        print("步骤1: 初始化模型资源...")
        yolo = ResourceManager.create_yolo(self.config)
        tracker = ResourceManager.create_tracker(self.config)
        pose_landmarker = ResourceManager.create_pose_landmarker(self.config)

        if self.is_camera:
            cap, fps, width, height = create_camera_capture(self.config.camera_id)
            total_frames = float('inf')
        else:
            cap, fps, total_frames, width, height = create_video_capture(
                self.video_path)

        if None in [yolo, tracker, cap, pose_landmarker]:
            print("\n✗ 关键资源初始化失败，程序退出")
            return None, None

        print("\n步骤2: 开始视频处理...")
        if self.is_camera:
            print("提示: 按 ESC 键退出\n")
        else:
            print("提示: 按 Ctrl+C 可安全中断\n")

        video_writer = None
        if self.config.save_video:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            vid_fps = fps / (self.config.skip_frames + 1)
            video_writer = cv2.VideoWriter(output_path, fourcc, vid_fps, (width, height))

        # --- Pipeline: FrameGrabber (thread) -> InferenceWorker (thread) -> main (render) ---
        import queue as _queue
        import threading as _threading
        frame_queue = _queue.Queue(maxsize=4)
        result_queue = _queue.Queue(maxsize=4)
        stop_event = _threading.Event()

        grabber = FrameGrabber(
            cap, skip_frames=self.config.skip_frames, stop_event=stop_event,
            frame_queue=frame_queue)
        worker = InferenceWorker(
            frame_queue, result_queue,
            yolo=yolo, tracker=tracker, pose_landmarker=pose_landmarker,
            state_tracker=self.state_tracker, eye_detector=self.eye_detector,
            config=self.config, fps=fps, stop_event=stop_event)

        grabber.start()
        worker.start()

        frame_idx = 0
        try:
            while True:
                try:
                    item = result_queue.get(timeout=2.0)
                except _queue.Empty:
                    if stop_event.is_set() or not grabber.is_alive():
                        break
                    continue

                if item is None:  # sentinel from inference worker
                    break

                frame_idx, frame, viz_detections, new_records = item

                draw_annotations(frame, viz_detections, True)
                if video_writer:
                    video_writer.write(frame)

                if new_records:
                    self.attention_records.extend(new_records)

                if self.is_camera:
                    cv2.imshow('Classroom Attention (ESC to exit)', frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == 27:
                        print("\n\n用户按 ESC 退出...")
                        stop_event.set()
                        break
                    cv2.setWindowTitle(
                        'Classroom Attention (ESC to exit)',
                        f'Classroom Attention - Frame {frame_idx}')
                elif frame_idx % 100 == 0:
                    print(f"  已处理 {frame_idx}/{total_frames} 帧...", end='\r')

        except KeyboardInterrupt:
            print("\n\n用户中断处理，正在保存已有结果...")
            stop_event.set()

        except Exception as e:
            print(f"\n处理出错: {e}")
            import traceback
            traceback.print_exc()
            stop_event.set()

        finally:
            stop_event.set()
            # Signal queues so blocked workers can exit
            try:
                frame_queue.put_nowait(None)
            except Exception:
                pass
            try:
                result_queue.put_nowait(None)
            except Exception:
                pass
            grabber.join(timeout=5.0)
            worker.join(timeout=5.0)
            sys.stderr = _stderr
            print("\n步骤3: 释放资源...")
            if 'cap' in locals():
                cap.release()
            if video_writer:
                video_writer.release()
            if self.is_camera:
                cv2.destroyAllWindows()
            if self.eye_detector is not None:
                self.eye_detector.close()
            print("✓ 资源已释放\n")

        return self.generate_report()

    def generate_report(self):
        return generate_report(self.attention_records)

    def print_report(self, summary):
        print_report(summary)

    def output_report(self, df, summary, config):
        """Print the report and save the CSV.

        Does NOT suppress stderr globally — process() already suppresses
        MediaPipe noise during inference and restores stderr in its finally
        block. The report/CSV stages emit no stderr noise, so any stderr
        redirection here would leak past program exit.
        """
        self.print_report(summary)
        if df is not None:
            config.csv_path = "attention_report.csv"
            df.to_csv(config.csv_path, index=False, encoding='utf-8-sig')
            print(f"✓ 报告已保存至: {os.path.abspath(config.csv_path)}")


def main():
    parser = argparse.ArgumentParser(
        description='课堂专注度检测系统 v1 (CPU/MediaPipe)'
    )
    parser.add_argument('video_path', help='输入视频文件路径')
    parser.add_argument('--config', default='config.yaml', help='配置文件路径')
    parser.add_argument('--threshold', type=int, default=None, help='专注度阈值(0-100)')
    parser.add_argument('--skip-frames', type=int, default=None, help='跳帧数')

    args = parser.parse_args()

    if not os.path.exists(args.video_path):
        print(f"错误: 文件不存在: {args.video_path}")
        sys.exit(1)

    config = load_config(args.config)
    if args.threshold is not None:
        config.attention_threshold = args.threshold
    if args.skip_frames is not None:
        config.skip_frames = args.skip_frames

    print("\n" + "=" * 60)
    print("课堂专注度检测系统 v1".center(60))
    print("=" * 60 + "\n")

    try:
        monitor = ClassroomAttentionMonitor(args.video_path, config)
        df, summary = monitor.process()

        monitor.output_report(df, summary, config)

        print("=" * 60)
        print("✓ 处理完成！")
        print("=" * 60 + "\n")

    except Exception as e:
        print(f"\n程序出错: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

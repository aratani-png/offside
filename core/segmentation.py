"""
J-SAOT Segmentation Module

YOLOv8で人物検出、SAM3があれば精密マスク生成。
"""

import numpy as np
import cv2
import pickle
from pathlib import Path
from typing import Optional, Callable


class SegmentationEngine:
    """YOLOv8ベースの選手検出エンジン。SAM3対応。"""

    def __init__(self, device: Optional[str] = None):
        if device is None:
            try:
                import torch
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                self.device = "cpu"
        else:
            self.device = device

        # YOLOv8ロード
        from ultralytics import YOLO
        self.yolo = YOLO("yolov8n.pt")
        print(f"YOLOv8n loaded on {self.device}")

        # SAM3: sam3.ptがあれば使う
        self.sam3_predictor = None
        sam3_path = Path("sam3.pt")
        if sam3_path.exists():
            try:
                from ultralytics.models.sam import SAM3SemanticPredictor
                overrides = dict(
                    conf=0.25, task="segment", mode="predict",
                    model=str(sam3_path), half=(self.device == "cuda"),
                )
                self.sam3_predictor = SAM3SemanticPredictor(overrides=overrides)
                print("SAM3 loaded for precise mask generation")
            except Exception as e:
                print(f"SAM3 load failed (will use bbox masks): {e}")
                self.sam3_predictor = None
        else:
            print("SAM3 not found (sam3.pt) - using bbox-based masks")

        self._next_id = 0

    def segment_frame(self, frame: np.ndarray) -> list[dict]:
        """フレームから選手を検出する。

        Returns:
            list[dict]: id, mask, bbox, score, centroid を含むdict のリスト
        """
        if frame is None or frame.size == 0:
            return []

        h, w = frame.shape[:2]
        segments = []

        # YOLOv8で person (class 0) のみ検出
        results = self.yolo.predict(
            frame, classes=[0], conf=0.3, verbose=False, device=self.device
        )

        if not results or len(results[0].boxes) == 0:
            return []

        boxes = results[0].boxes

        # SAM3で精密マスク生成を試みる
        sam3_masks = None
        if self.sam3_predictor is not None:
            try:
                sam3_masks = self._sam3_refine(frame, boxes)
            except Exception:
                sam3_masks = None

        for i, box in enumerate(boxes):
            # bbox: xyxy形式
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            bbox_w = x2 - x1
            bbox_h = y2 - y1

            if bbox_w < 2 or bbox_h < 2:
                continue

            score = float(box.conf[0])

            # マスク生成
            if sam3_masks is not None and i < len(sam3_masks):
                mask = sam3_masks[i]
            else:
                mask = self._bbox_to_mask(frame, x1, y1, x2, y2)

            # centroid
            y_coords, x_coords = np.where(mask)
            if len(x_coords) == 0:
                cx, cy = x1 + bbox_w // 2, y1 + bbox_h // 2
            else:
                cx, cy = int(np.mean(x_coords)), int(np.mean(y_coords))

            segments.append({
                "id": self._next_id,
                "mask": mask,
                "bbox": (x1, y1, bbox_w, bbox_h),
                "score": score,
                "centroid": (cx, cy),
            })
            self._next_id += 1

        return segments

    def _sam3_refine(self, frame: np.ndarray, boxes) -> list[np.ndarray]:
        """SAM3でbboxから精密マスクを生成。"""
        self.sam3_predictor.set_image(frame)
        bboxes = boxes.xyxy.cpu().numpy().tolist()
        results = self.sam3_predictor(bboxes=bboxes)

        masks = []
        if results and len(results) > 0 and results[0].masks is not None:
            for m in results[0].masks.data:
                mask_np = m.cpu().numpy().astype(bool)
                if mask_np.shape != frame.shape[:2]:
                    mask_np = cv2.resize(
                        mask_np.astype(np.uint8),
                        (frame.shape[1], frame.shape[0])
                    ).astype(bool)
                masks.append(mask_np)
        return masks

    def _bbox_to_mask(self, frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
        """bbox内の非緑ピクセルを簡易マスクとして生成。"""
        h, w = frame.shape[:2]
        mask = np.zeros((h, w), dtype=bool)

        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            mask[y1:y2, x1:x2] = True
            return mask

        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # 緑（ピッチ）を除外
        lower_green = np.array([35, 40, 40])
        upper_green = np.array([85, 255, 255])
        green_mask = cv2.inRange(hsv_roi, lower_green, upper_green)
        non_green = green_mask == 0

        # モルフォロジーでノイズ除去
        non_green_u8 = non_green.astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        non_green_u8 = cv2.morphologyEx(non_green_u8, cv2.MORPH_CLOSE, kernel)
        non_green_u8 = cv2.morphologyEx(non_green_u8, cv2.MORPH_OPEN, kernel)

        mask[y1:y2, x1:x2] = non_green_u8 > 0

        # マスクが空なら bbox 全体をマスクにする
        if not np.any(mask):
            mask[y1:y2, x1:x2] = True

        return mask

    def segment_video_offline(
        self,
        video_path: str,
        output_path: str,
        frame_range: Optional[tuple[int, int]] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None
    ):
        """動画の全フレームを処理してpickle保存。"""
        video_path = Path(video_path)
        output_path = Path(output_path)

        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        start_frame = max(0, frame_range[0]) if frame_range else 0
        end_frame = min(total_frames, frame_range[1]) if frame_range else total_frames

        results = {}
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        current_frame = start_frame
        try:
            while current_frame < end_frame:
                ret, frame = cap.read()
                if not ret:
                    break
                segments = self.segment_frame(frame)
                results[current_frame] = segments
                if progress_callback:
                    progress_callback(current_frame - start_frame + 1, end_frame - start_frame)
                current_frame += 1
        finally:
            cap.release()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'wb') as f:
            pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)

    def load_offline_results(self, path: str) -> dict:
        """事前計算済みセグメンテーション結果を読み込む。"""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Results file not found: {path}")
        with open(path, 'rb') as f:
            return pickle.load(f)

    def reset_id_counter(self):
        self._next_id = 0


# ユーティリティ関数

def visualize_segments(frame: np.ndarray, segments: list[dict], show_masks: bool = True) -> np.ndarray:
    """セグメント結果を描画する。"""
    vis_frame = frame.copy()

    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255),
        (255, 255, 0), (255, 0, 255), (0, 255, 255),
        (128, 0, 0), (0, 128, 0), (0, 0, 128),
        (128, 128, 0), (128, 0, 128), (0, 128, 128)
    ]

    for i, segment in enumerate(segments):
        color = colors[i % len(colors)]

        if show_masks and "mask" in segment:
            mask = segment["mask"]
            overlay = vis_frame.copy()
            overlay[mask] = color
            cv2.addWeighted(overlay, 0.3, vis_frame, 0.7, 0, vis_frame)

        if "bbox" in segment:
            x, y, w, h = segment["bbox"]
            cv2.rectangle(vis_frame, (x, y), (x + w, y + h), color, 2)

            label = f"ID:{segment['id']}"
            if "score" in segment:
                label += f" {segment['score']:.2f}"
            if "team" in segment:
                label += f" [{segment['team']}]"

            cv2.putText(vis_frame, label, (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        if "centroid" in segment:
            cx, cy = segment["centroid"]
            cv2.circle(vis_frame, (cx, cy), 5, color, -1)

    return vis_frame


def filter_segments_by_region(segments: list[dict], region_mask: np.ndarray) -> list[dict]:
    """指定領域内のセグメントのみフィルタする。"""
    filtered = []
    for segment in segments:
        if "centroid" in segment:
            cx, cy = segment["centroid"]
            if region_mask[cy, cx]:
                filtered.append(segment)
    return filtered

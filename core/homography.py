"""
Homography Transform Module for J-SAOT Offside Detection

フレームごとにピッチ白線を検出し、ピクセル座標⇔ピッチ座標変換を行う。
"""

import numpy as np
import cv2
from typing import Tuple, List, Optional


class HomographyTransform:
    """ピクセル座標とピッチ座標間のホモグラフィ変換を管理する。"""

    def __init__(self):
        self.matrix = None
        self.inv_matrix = None
        self.pitch_length = 105.0  # meters
        self.pitch_width = 68.0

    def set_manual_points(self, pixel_points: np.ndarray, pitch_points: np.ndarray):
        """4点以上の対応点からホモグラフィ行列を算出する。"""
        if len(pixel_points) < 4 or len(pitch_points) < 4:
            raise ValueError("At least 4 point correspondences are required")
        if len(pixel_points) != len(pitch_points):
            raise ValueError("Number of pixel points and pitch points must match")

        pixel_points = np.float32(pixel_points)
        pitch_points = np.float32(pitch_points)

        self.matrix, _ = cv2.findHomography(pixel_points, pitch_points, cv2.RANSAC, 5.0)

        if self.matrix is not None:
            self.inv_matrix = np.linalg.inv(self.matrix)

    def detect_pitch_lines(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """フレームからピッチの白線を検出する。"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, w = frame.shape[:2]

        # 白線検出（高明度・低彩度）
        lower_white = np.array([0, 0, 180])
        upper_white = np.array([180, 60, 255])
        white_mask = cv2.inRange(hsv, lower_white, upper_white)

        # 緑のピッチ領域を検出してマスク
        lower_green = np.array([30, 30, 30])
        upper_green = np.array([85, 255, 255])
        green_mask = cv2.inRange(hsv, lower_green, upper_green)

        # 緑を膨張させてピッチ領域を拡大
        kernel_large = np.ones((15, 15), np.uint8)
        pitch_region = cv2.dilate(green_mask, kernel_large, iterations=2)

        # ピッチ領域内の白線のみ
        white_mask = cv2.bitwise_and(white_mask, pitch_region)

        kernel = np.ones((3, 3), np.uint8)
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel)

        edges = cv2.Canny(white_mask, 50, 150, apertureSize=3)

        lines = cv2.HoughLinesP(
            edges, rho=1, theta=np.pi / 180,
            threshold=40,
            minLineLength=max(50, w // 20),
            maxLineGap=15
        )

        if lines is None:
            return []

        line_segments = [(int(x1), int(y1), int(x2), int(y2))
                        for line in lines for x1, y1, x2, y2 in line]

        return line_segments

    def _classify_lines(self, lines: List[Tuple[int, int, int, int]]) -> Tuple[list, list]:
        """
        線分を角度で水平系（ピッチ幅方向＝ゴールライン系）と
        垂直系（ピッチ長さ方向＝タッチライン系）に分類する。

        放送映像ではカメラがピッチ長辺側にあるので:
        - 水平系: ゴールライン、ペナルティエリアの短辺等（画像上で概ね水平）
        - 垂直系: タッチライン、ペナルティエリアの長辺等（画像上でやや斜め〜垂直）
        """
        horizontal = []  # ゴールライン方向
        vertical = []    # タッチライン方向

        for x1, y1, x2, y2 in lines:
            dx = x2 - x1
            dy = y2 - y1
            length = np.sqrt(dx * dx + dy * dy)
            if length < 1:
                continue
            angle = abs(np.degrees(np.arctan2(dy, dx)))
            # 0-30度 or 150-180度 → 水平系
            if angle < 35 or angle > 145:
                horizontal.append((x1, y1, x2, y2))
            # 55-125度 → 垂直系
            elif 55 < angle < 125:
                vertical.append((x1, y1, x2, y2))

        return horizontal, vertical

    def _find_line_intersections(self, lines: List[Tuple[int, int, int, int]]) -> List[Tuple[float, float]]:
        """線分の交点を計算する。"""
        intersections = []

        for i, line1 in enumerate(lines):
            x1, y1, x2, y2 = line1
            for line2 in lines[i+1:]:
                x3, y3, x4, y4 = line2
                denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
                if abs(denom) < 1e-6:
                    continue
                px = ((x1*y2 - y1*x2) * (x3 - x4) - (x1 - x2) * (x3*y4 - y3*x4)) / denom
                py = ((x1*y2 - y1*x2) * (y3 - y4) - (y1 - y2) * (x3*y4 - y3*x4)) / denom

                if (min(x1, x2) - 50 <= px <= max(x1, x2) + 50 and
                    min(y1, y2) - 50 <= py <= max(y1, y2) + 50 and
                    min(x3, x4) - 50 <= px <= max(x3, x4) + 50 and
                    min(y3, y4) - 50 <= py <= max(y3, y4) + 50):
                    intersections.append((px, py))

        return intersections

    def _cluster_points(self, points: List[Tuple[float, float]], threshold: float = 20.0) -> List[Tuple[float, float]]:
        """近傍の点をクラスタリングして中心を返す。"""
        if not points:
            return []

        points = np.array(points)
        clusters = []
        used = np.zeros(len(points), dtype=bool)

        for i, point in enumerate(points):
            if used[i]:
                continue
            distances = np.linalg.norm(points - point, axis=1)
            cluster_mask = distances < threshold
            cluster_points = points[cluster_mask]
            used[cluster_mask] = True
            center = np.mean(cluster_points, axis=0)
            clusters.append((float(center[0]), float(center[1])))

        return clusters

    def auto_calibrate(self, frame: np.ndarray) -> bool:
        """
        フレームからピッチ白線を検出して自動キャリブレーションする。

        方針:
        1. 白線を検出し、水平系と垂直系に分類
        2. 水平系×垂直系の交点を求める
        3. 交点をクラスタリングして4点を選出
        4. ピッチ座標に対応させてホモグラフィを算出
        """
        lines = self.detect_pitch_lines(frame)
        if len(lines) < 4:
            return False

        h, w = frame.shape[:2]

        horizontal, vertical = self._classify_lines(lines)

        # 水平×垂直の交点を求める（直交する線同士の交点が信頼性が高い）
        cross_intersections = []
        for h_line in horizontal:
            for v_line in vertical:
                pts = self._find_line_intersections([h_line, v_line])
                for p in pts:
                    # フレーム内の交点のみ
                    if 0 <= p[0] <= w and 0 <= p[1] <= h:
                        cross_intersections.append(p)

        # 足りなければ全交点も使う
        if len(cross_intersections) < 4:
            all_intersections = self._find_line_intersections(lines)
            for p in all_intersections:
                if 0 <= p[0] <= w and 0 <= p[1] <= h:
                    cross_intersections.append(p)

        if len(cross_intersections) < 4:
            return False

        clustered = self._cluster_points(cross_intersections, threshold=30.0)
        if len(clustered) < 4:
            return False

        points = np.array(clustered)

        # 4角を選出（凸包の外側の点を優先）
        try:
            hull = cv2.convexHull(points.astype(np.float32))
            hull_pts = hull.reshape(-1, 2)
        except Exception:
            hull_pts = points

        if len(hull_pts) < 4:
            hull_pts = points

        # 上下左右でソートして4隅を取得
        sorted_by_y = hull_pts[hull_pts[:, 1].argsort()]
        top_half = sorted_by_y[:max(2, len(sorted_by_y) // 2)]
        bottom_half = sorted_by_y[max(2, len(sorted_by_y) // 2):]

        top_half = top_half[top_half[:, 0].argsort()]
        bottom_half = bottom_half[bottom_half[:, 0].argsort()]

        if len(top_half) < 2 or len(bottom_half) < 2:
            return False

        pixel_corners = np.array([
            top_half[0],       # top-left
            top_half[-1],      # top-right
            bottom_half[-1],   # bottom-right
            bottom_half[0]     # bottom-left
        ], dtype=np.float32)

        # 検出された4点間の面積が小さすぎる場合はスキップ（ノイズ回避）
        area = cv2.contourArea(pixel_corners)
        frame_area = w * h
        if area < frame_area * 0.01:
            return False

        # ピッチ座標の対応（ペナルティエリアの4隅を想定）
        # 放送映像では片方のペナルティエリアが見えることが多い
        pitch_corners = np.array([
            [0.0, 13.84],      # ゴールライン × ペナルティエリア上端
            [0.0, 54.16],      # ゴールライン × ペナルティエリア下端
            [16.5, 54.16],     # ペナルティエリア × 下端
            [16.5, 13.84],     # ペナルティエリア × 上端
        ], dtype=np.float32)

        try:
            self.set_manual_points(pixel_corners, pitch_corners)
            return self.is_calibrated
        except Exception:
            return False

    def pixel_to_pitch(self, pixel_point: np.ndarray) -> np.ndarray:
        """ピクセル座標をピッチ座標（メートル）に変換する。"""
        if not self.is_calibrated:
            raise ValueError("Homography matrix not calibrated.")

        pixel_point = np.array(pixel_point, dtype=np.float32)
        if pixel_point.ndim == 1:
            pixel_point = pixel_point.reshape(1, 1, 2)
            result = cv2.perspectiveTransform(pixel_point, self.matrix)
            return result.reshape(2)
        else:
            pixel_point = pixel_point.reshape(-1, 1, 2)
            result = cv2.perspectiveTransform(pixel_point, self.matrix)
            return result.reshape(-1, 2)

    def pitch_to_pixel(self, pitch_point: np.ndarray) -> np.ndarray:
        """ピッチ座標（メートル）をピクセル座標に変換する。"""
        if not self.is_calibrated:
            raise ValueError("Homography matrix not calibrated.")

        pitch_point = np.array(pitch_point, dtype=np.float32)
        if pitch_point.ndim == 1:
            pitch_point = pitch_point.reshape(1, 1, 2)
            result = cv2.perspectiveTransform(pitch_point, self.inv_matrix)
            return result.reshape(2)
        else:
            pitch_point = pitch_point.reshape(-1, 1, 2)
            result = cv2.perspectiveTransform(pitch_point, self.inv_matrix)
            return result.reshape(-1, 2)

    def get_goalline_direction(self) -> np.ndarray:
        """ゴールライン方向のピクセル空間での単位ベクトルを返す。"""
        if not self.is_calibrated:
            raise ValueError("Homography matrix not calibrated.")

        mid_length = self.pitch_length / 2.0
        point1_pixel = self.pitch_to_pixel(np.array([mid_length, 0.0]))
        point2_pixel = self.pitch_to_pixel(np.array([mid_length, self.pitch_width]))

        direction = point2_pixel - point1_pixel
        norm = np.linalg.norm(direction)
        if norm < 1e-6:
            return np.array([0.0, 1.0])
        return direction / norm

    @property
    def is_calibrated(self) -> bool:
        """キャリブレーション済みかどうかを返す。"""
        return self.matrix is not None

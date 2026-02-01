import numpy as np
import cv2
from typing import Optional


class WallRenderer:
    def __init__(self, homography_transform):
        self.homography = homography_transform
        self.wall_height_pixels = 150  # visual height of the 3D wall
        self.wall_alpha = 0.4  # transparency

    def draw_offside_visualization(self, frame: np.ndarray, judgment: dict, all_segments: list) -> np.ndarray:
        """Main rendering function. Takes the frame, judgment result, and all segments.

        1. Dim all non-key players (apply semi-transparent overlay on non-judgment segments)
        2. Highlight the two key players (attacker + defender) at full opacity with colored outline
        3. Draw the offside wall
        4. If offside, highlight the protruding body part with heatmap

        Returns the rendered frame (copy, don't modify original).
        """
        # Work on a copy
        result = frame.copy()

        # Get key player IDs
        key_ids = set()
        if judgment.get('attacker') is not None:
            key_ids.add(id(judgment['attacker']))
        if judgment.get('defender') is not None:
            key_ids.add(id(judgment['defender']))

        # 1. Dim background players
        result = self._dim_background_players(result, key_ids, all_segments)

        # 2. Draw the offside wall
        result = self._draw_wall(result, judgment)

        # 3. Highlight key players
        result = self._highlight_key_players(result, judgment)

        # 4. If offside, draw heatmap on protruding body part
        if judgment.get('is_offside', False):
            result = self._draw_heatmap_protrusion(result, judgment)

        return result

    def _draw_wall(self, frame: np.ndarray, judgment: dict) -> np.ndarray:
        """Draw 3D offside wall at the defender's position.

        1. Get the offside line position from judgment
        2. Convert to pixel line across the frame using homography
        3. Draw a semi-transparent vertical "wall" extending upward from the line
        4. Color: green if onside, red if offside

        The wall is drawn as a filled polygon:
        - Bottom edge: the offside line on the pitch
        - Top edge: shifted upward by wall_height_pixels
        - Fill with semi-transparent color
        """
        result = frame.copy()

        offside_line_x = judgment.get('offside_line_x')
        if offside_line_x is None:
            return result

        is_offside = judgment.get('is_offside', False)

        # Choose color: red if offside, green if onside
        color = (0, 0, 255) if is_offside else (0, 255, 0)  # BGR format

        # Create points along the offside line in pitch coordinates
        # We'll sample points along the y-axis of the pitch
        pitch_points = []
        y_min, y_max = 0.0, 68.0  # Standard pitch width in meters

        # Sample points along the line
        num_points = 50
        for i in range(num_points):
            y = y_min + (y_max - y_min) * i / (num_points - 1)
            pitch_points.append((offside_line_x, y))

        # Convert pitch points to pixel coordinates
        pixel_points_bottom = []
        for px, py in pitch_points:
            pixel_coord = self.homography.pitch_to_pixel(np.array([px, py], dtype=np.float32))
            pixel_points_bottom.append((float(pixel_coord[0]), float(pixel_coord[1])))

        if len(pixel_points_bottom) < 2:
            return result

        # Create top edge of wall by shifting bottom points upward
        pixel_points_top = [(int(x), int(y - self.wall_height_pixels))
                            for x, y in pixel_points_bottom]
        pixel_points_bottom = [(int(x), int(y)) for x, y in pixel_points_bottom]

        # Create polygon points (bottom line + top line reversed)
        polygon_points = pixel_points_bottom + pixel_points_top[::-1]
        polygon_points = np.array(polygon_points, dtype=np.int32)

        # Create overlay for transparency
        overlay = result.copy()
        cv2.fillPoly(overlay, [polygon_points], color)

        # Blend with original frame
        cv2.addWeighted(overlay, self.wall_alpha, result, 1 - self.wall_alpha, 0, result)

        # Draw the bottom line more prominently
        for i in range(len(pixel_points_bottom) - 1):
            cv2.line(result, pixel_points_bottom[i], pixel_points_bottom[i + 1],
                    color, 3, cv2.LINE_AA)

        return result

    def _highlight_key_players(self, frame: np.ndarray, judgment: dict) -> np.ndarray:
        """Draw colored outlines around the two key players.
        Attacker: blue outline. Defender: yellow outline.
        Use cv2.drawContours on their masks."""
        result = frame.copy()

        # Highlight attacker in blue
        attacker = judgment.get('attacker')
        if attacker is not None:
            mask = attacker.get('mask')
            if mask is not None:
                result = self._draw_segment_outline(result, mask, (255, 0, 0), thickness=3)

        # Highlight defender in yellow
        defender = judgment.get('defender')
        if defender is not None:
            mask = defender.get('mask')
            if mask is not None:
                result = self._draw_segment_outline(result, mask, (0, 255, 255), thickness=3)

        return result

    def _dim_background_players(self, frame: np.ndarray, key_ids: set, all_segments: list) -> np.ndarray:
        """Apply 50% darkening to all players except the key ones."""
        result = frame.copy()

        # Create a dimming mask
        dim_mask = np.zeros(frame.shape[:2], dtype=np.uint8)

        for seg in all_segments:
            # Skip key players
            if id(seg) in key_ids:
                continue

            mask = seg.get('mask')
            if mask is not None:
                dim_mask = np.logical_or(dim_mask, mask)

        # Convert to uint8
        dim_mask = dim_mask.astype(np.uint8) * 255

        # Apply darkening where mask is True
        darkened = (result * 0.5).astype(np.uint8)
        result = np.where(dim_mask[:, :, np.newaxis] > 0, darkened, result)

        return result

    def _draw_heatmap_protrusion(self, frame: np.ndarray, judgment: dict) -> np.ndarray:
        """If offside, highlight the part of attacker's body past the line.
        Get the attacker mask pixels that are past the offside line.
        Apply a red-yellow heatmap coloring based on distance past the line."""
        result = frame.copy()

        attacker = judgment.get('attacker')
        offside_line_x = judgment.get('offside_line_x')

        if attacker is None or offside_line_x is None:
            return result

        mask = attacker.get('mask')
        if mask is None:
            return result

        # Get all mask pixel coordinates
        y_coords, x_coords = np.where(mask)
        if len(x_coords) == 0:
            return result

        # Convert each mask pixel to pitch coordinates and check if past line
        heatmap_overlay = np.zeros_like(frame, dtype=np.uint8)

        # Determine attack direction from judgment or use default
        # We need to know which direction is "past" the line
        margin_cm = judgment.get('margin_cm', 0)
        if margin_cm <= 0:
            return result  # No protrusion

        max_distance = 0
        pixel_distances = []

        for i in range(len(x_coords)):
            px_x, px_y = x_coords[i], y_coords[i]

            # Convert to pitch coordinates
            pitch_coord = self.homography.pixel_to_pitch(np.array([px_x, px_y], dtype=np.float32))
            pitch_x, pitch_y = pitch_coord[0], pitch_coord[1]

            # Calculate distance past the line (considering attack direction)
            # If margin is positive, attacker_x > offside_line_x in attack direction
            # We need to determine attack direction from the judgment
            attacker_furthest = judgment.get('attacker_furthest_point')
            if attacker_furthest:
                attacker_pitch = self.homography.pixel_to_pitch(np.array(attacker_furthest, dtype=np.float32))
                if attacker_pitch is not None:
                    # Determine attack direction
                    if attacker_pitch[0] > offside_line_x:
                        # Attacking right (left-to-right)
                        distance_past = pitch_x - offside_line_x
                    else:
                        # Attacking left (right-to-left)
                        distance_past = offside_line_x - pitch_x

                    if distance_past > 0:
                        pixel_distances.append((px_x, px_y, distance_past))
                        max_distance = max(max_distance, distance_past)

        if max_distance == 0:
            return result

        # Apply heatmap coloring
        for px_x, px_y, distance in pixel_distances:
            # Normalize distance (0 to 1)
            normalized = min(distance / max_distance, 1.0)

            # Create color gradient: yellow (close) to red (far)
            # Yellow = (0, 255, 255), Red = (0, 0, 255)
            b = 0
            g = int(255 * (1 - normalized))
            r = 255
            color = (b, g, r)

            heatmap_overlay[px_y, px_x] = color

        # Blend heatmap with result
        heatmap_mask = np.any(heatmap_overlay > 0, axis=2).astype(np.uint8) * 255
        overlay_result = result.copy()

        for i in range(3):
            overlay_result[:, :, i] = np.where(
                heatmap_mask > 0,
                cv2.addWeighted(result[:, :, i], 0.5, heatmap_overlay[:, :, i], 0.5, 0),
                result[:, :, i]
            )

        return overlay_result

    def _draw_segment_outline(self, frame: np.ndarray, mask: np.ndarray,
                              color: tuple, thickness: int = 2) -> np.ndarray:
        """Draw an outline around a segment mask."""
        result = frame.copy()

        # Convert mask to uint8
        mask_uint8 = (mask.astype(np.uint8) * 255)

        # Find contours
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Draw contours
        cv2.drawContours(result, contours, -1, color, thickness, cv2.LINE_AA)

        return result

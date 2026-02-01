import numpy as np
from typing import Optional


class OffsideJudge:
    def __init__(self, homography_transform):
        """Takes a HomographyTransform instance for coordinate conversion."""
        self.homography = homography_transform
        self.attack_direction = 1  # 1 = left-to-right, -1 = right-to-left

    def set_attack_direction(self, direction: int):
        """Set which direction the attacking team is going. 1=left-to-right, -1=right-to-left."""
        self.attack_direction = direction

    def find_offside_line_defender(self, defending_segments: list[dict]) -> Optional[dict]:
        """Find the second-to-last defender (last = GK typically).

        1. Convert each defender's lowest point (feet) to pitch coordinates
        2. Sort by position along attack axis
        3. Return the second-to-last defender
        Returns the segment dict or None.
        """
        if len(defending_segments) < 2:
            return None

        # Convert each defender's foot position to pitch coordinates
        defenders_with_pos = []
        for seg in defending_segments:
            foot_pixel = self.get_segment_foot_position(seg)
            if foot_pixel is None:
                continue

            # Convert to pitch coordinates
            pitch_coords = self.homography.pixel_to_pitch(np.array(foot_pixel, dtype=np.float32))
            pitch_x, pitch_y = pitch_coords[0], pitch_coords[1]
            defenders_with_pos.append({
                'segment': seg,
                'pitch_x': pitch_x,
                'pitch_y': pitch_y,
                'foot_pixel': foot_pixel
            })

        if len(defenders_with_pos) < 2:
            return None

        # Sort by position along attack axis
        # If attacking left-to-right (direction=1), we want highest x values first
        # If attacking right-to-left (direction=-1), we want lowest x values first
        defenders_with_pos.sort(key=lambda d: d['pitch_x'] * self.attack_direction, reverse=True)

        # Return the second-to-last defender (index 1)
        return defenders_with_pos[1]['segment']

    def find_frontmost_attacker(self, attacking_segments: list[dict]) -> Optional[dict]:
        """Find the attacker closest to the opponent's goal.

        1. Convert each attacker's foremost point to pitch coordinates
        2. Return the one furthest in attack direction
        """
        if not attacking_segments:
            return None

        attackers_with_pos = []
        for seg in attacking_segments:
            foremost_pixel = self.get_segment_foremost_position(seg)
            if foremost_pixel is None:
                continue

            # Convert to pitch coordinates
            pitch_coords = self.homography.pixel_to_pitch(np.array(foremost_pixel, dtype=np.float32))
            pitch_x, pitch_y = pitch_coords[0], pitch_coords[1]
            attackers_with_pos.append({
                'segment': seg,
                'pitch_x': pitch_x,
                'pitch_y': pitch_y,
                'foremost_pixel': foremost_pixel
            })

        if not attackers_with_pos:
            return None

        # Sort by position along attack axis (furthest in attack direction first)
        attackers_with_pos.sort(key=lambda a: a['pitch_x'] * self.attack_direction, reverse=True)

        return attackers_with_pos[0]['segment']

    def judge(self, attacking_segments: list, defending_segments: list) -> dict:
        """Main judgment function. Returns:
        {
            "is_offside": bool,
            "offside_line_x": float (pitch meters),
            "attacker": segment dict or None,
            "defender": segment dict or None,
            "margin_cm": float (positive = offside, negative = onside),
            "attacker_furthest_point": (x, y) pixel coords,
            "defender_line_point": (x, y) pixel coords,
        }
        """
        result = {
            "is_offside": False,
            "offside_line_x": None,
            "attacker": None,
            "defender": None,
            "margin_cm": None,
            "attacker_furthest_point": None,
            "defender_line_point": None,
        }

        # Find the offside line defender
        defender = self.find_offside_line_defender(defending_segments)
        if defender is None:
            return result

        # Get defender's foot position
        defender_foot_pixel = self.get_segment_foot_position(defender)
        if defender_foot_pixel is None:
            return result

        defender_pitch = self.homography.pixel_to_pitch(np.array(defender_foot_pixel, dtype=np.float32))
        offside_line_x = defender_pitch[0]

        # Find the frontmost attacker
        attacker = self.find_frontmost_attacker(attacking_segments)
        if attacker is None:
            result["offside_line_x"] = offside_line_x
            result["defender"] = defender
            result["defender_line_point"] = defender_foot_pixel
            return result

        # Get attacker's foremost position
        attacker_foremost_pixel = self.get_segment_foremost_position(attacker)
        if attacker_foremost_pixel is None:
            result["offside_line_x"] = offside_line_x
            result["defender"] = defender
            result["defender_line_point"] = defender_foot_pixel
            return result

        attacker_pitch = self.homography.pixel_to_pitch(np.array(attacker_foremost_pixel, dtype=np.float32))
        attacker_x = attacker_pitch[0]

        # Calculate margin in meters, then convert to cm
        # Positive margin = offside (attacker is past the line)
        margin_m = (attacker_x - offside_line_x) * self.attack_direction
        margin_cm = margin_m * 100.0

        # Determine if offside (margin > 0 means attacker is past the line)
        is_offside = margin_cm > 0

        result.update({
            "is_offside": is_offside,
            "offside_line_x": offside_line_x,
            "attacker": attacker,
            "defender": defender,
            "margin_cm": margin_cm,
            "attacker_furthest_point": attacker_foremost_pixel,
            "defender_line_point": defender_foot_pixel,
        })

        return result

    def detect_kick_point(self, segments_prev: list, segments_curr: list) -> bool:
        """Detect if a kick happened between two frames.
        Check if any 'ball' segment was overlapping with a foot/player segment
        in prev frame but separated in curr frame.
        Returns True if kick detected.
        """
        # Find ball segments in both frames
        ball_prev = [s for s in segments_prev if s.get('class_name') == 'ball']
        ball_curr = [s for s in segments_curr if s.get('class_name') == 'ball']

        if not ball_prev or not ball_curr:
            return False

        # Get player segments
        players_prev = [s for s in segments_prev if s.get('class_name') in ['player', 'goalkeeper']]

        # Check for each ball
        for b_prev in ball_prev:
            mask_prev = b_prev.get('mask')
            if mask_prev is None:
                continue

            # Check if ball was overlapping with any player in prev frame
            was_overlapping = False
            for p_prev in players_prev:
                p_mask_prev = p_prev.get('mask')
                if p_mask_prev is None:
                    continue

                # Check for overlap
                if self._masks_overlap(mask_prev, p_mask_prev):
                    was_overlapping = True
                    break

            if was_overlapping:
                # Now check if ball is separated in current frame
                for b_curr in ball_curr:
                    mask_curr = b_curr.get('mask')
                    if mask_curr is None:
                        continue

                    # Check if ball center moved significantly
                    prev_center = self._get_mask_center(mask_prev)
                    curr_center = self._get_mask_center(mask_curr)

                    if prev_center and curr_center:
                        distance = np.sqrt((curr_center[0] - prev_center[0])**2 +
                                         (curr_center[1] - prev_center[1])**2)
                        # If ball moved significantly, it's likely a kick
                        if distance > 10:  # threshold in pixels
                            return True

        return False

    def get_segment_foot_position(self, segment: dict) -> Optional[tuple]:
        """Get the lowest point of a segment mask (feet position).
        Returns (x, y) pixel coordinates of the bottom-most mask pixel."""
        mask = segment.get('mask')
        if mask is None:
            return None

        # Find rows that contain True values
        rows_with_mask = np.any(mask, axis=1)
        if not np.any(rows_with_mask):
            return None

        # Get the lowest (maximum) row index
        lowest_row = np.max(np.where(rows_with_mask)[0])

        # Find columns with True values in that row
        cols_in_lowest_row = np.where(mask[lowest_row, :])[0]
        if len(cols_in_lowest_row) == 0:
            return None

        # Get the center x position
        center_x = int(np.mean(cols_in_lowest_row))

        return (center_x, lowest_row)

    def get_segment_foremost_position(self, segment: dict) -> Optional[tuple]:
        """Get the foremost point of segment in attack direction.
        Considers the full mask boundary, not just centroid."""
        mask = segment.get('mask')
        if mask is None:
            return None

        # Get all mask pixel coordinates
        y_coords, x_coords = np.where(mask)
        if len(x_coords) == 0:
            return None

        # Find the foremost position based on attack direction
        if self.attack_direction == 1:
            # Attacking left-to-right: find maximum x
            foremost_idx = np.argmax(x_coords)
        else:
            # Attacking right-to-left: find minimum x
            foremost_idx = np.argmin(x_coords)

        foremost_x = x_coords[foremost_idx]
        foremost_y = y_coords[foremost_idx]

        return (int(foremost_x), int(foremost_y))

    def _masks_overlap(self, mask1: np.ndarray, mask2: np.ndarray) -> bool:
        """Check if two masks overlap."""
        # Ensure masks are the same shape
        if mask1.shape != mask2.shape:
            return False

        # Check for any overlapping True pixels
        overlap = np.logical_and(mask1, mask2)
        return np.any(overlap)

    def _get_mask_center(self, mask: np.ndarray) -> Optional[tuple]:
        """Get the center of a mask."""
        y_coords, x_coords = np.where(mask)
        if len(x_coords) == 0:
            return None

        center_x = int(np.mean(x_coords))
        center_y = int(np.mean(y_coords))

        return (center_x, center_y)

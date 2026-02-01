import numpy as np


class BroadcastMasker:
    def __init__(self, margin_top_pct=0.08, margin_bottom_pct=0.12):
        """Default margins for typical J-League broadcast overlay zones."""
        self.margin_top_pct = margin_top_pct
        self.margin_bottom_pct = margin_bottom_pct
        self.static_mask = None

    def detect_static_overlay(self, frames: list[np.ndarray]) -> np.ndarray:
        """Analyze multiple frames to detect static overlays (scoreboards, logos).

        Algorithm:
        1. Compute pixel-wise variance across frames
        2. Areas with very low variance (static content) in non-pitch regions are overlays
        3. Also mark top margin_top_pct and bottom margin_bottom_pct as overlay zones
        4. Return binary mask (True = overlay area to exclude)
        """
        if len(frames) == 0:
            return None

        # Stack frames for variance computation
        frame_stack = np.array(frames)

        # Compute variance across frames (per pixel, averaged over RGB channels)
        variance = np.var(frame_stack, axis=0)
        avg_variance = np.mean(variance, axis=2)  # Average over RGB

        # Low variance indicates static content
        # Threshold: areas with variance < 10 are considered static
        static_threshold = 10
        static_regions = avg_variance < static_threshold

        # Create margin-based mask
        height, width = frames[0].shape[:2]
        margin_mask = np.zeros((height, width), dtype=bool)

        # Mark top and bottom margins
        top_margin = int(height * self.margin_top_pct)
        bottom_margin = int(height * self.margin_bottom_pct)

        margin_mask[:top_margin, :] = True
        margin_mask[height - bottom_margin:, :] = True

        # Combine static regions with margin mask
        self.static_mask = np.logical_or(static_regions, margin_mask)

        return self.static_mask

    def apply_mask(self, segments: list[dict], frame_shape: tuple) -> list[dict]:
        """Filter out segments that overlap significantly (>50%) with overlay areas.
        Returns filtered segment list."""
        overlay_mask = self.get_overlay_mask(frame_shape)

        if overlay_mask is None:
            return segments

        filtered_segments = []

        for segment in segments:
            mask = segment['mask']

            # Calculate overlap with overlay area
            segment_pixels = np.sum(mask > 0)

            if segment_pixels == 0:
                continue

            # Count pixels that overlap with overlay
            overlay_overlap = np.sum(np.logical_and(mask > 0, overlay_mask))
            overlap_ratio = overlay_overlap / segment_pixels

            # Keep segment only if overlap is less than 50%
            if overlap_ratio < 0.5:
                filtered_segments.append(segment)

        return filtered_segments

    def get_overlay_mask(self, frame_shape: tuple) -> np.ndarray:
        """Return the current overlay mask. If static detection not run, use margin-based defaults."""
        if self.static_mask is not None:
            return self.static_mask

        # Create default margin-based mask
        height, width = frame_shape[:2]
        margin_mask = np.zeros((height, width), dtype=bool)

        top_margin = int(height * self.margin_top_pct)
        bottom_margin = int(height * self.margin_bottom_pct)

        margin_mask[:top_margin, :] = True
        margin_mask[height - bottom_margin:, :] = True

        return margin_mask

import numpy as np
from sklearn.cluster import KMeans
import cv2


class TeamClassifier:
    def __init__(self, team_a_color: tuple, team_b_color: tuple):
        """Colors are RGB tuples (0-255). team_a = attacking, team_b = defending."""
        self.team_a_color = np.array(team_a_color)
        self.team_b_color = np.array(team_b_color)

    def classify_segments(self, frame: np.ndarray, segments: list[dict]) -> list[dict]:
        """For each segment, add 'team' key: 'A' (attack), 'B' (defend), or 'unknown'.

        Algorithm:
        1. For each segment mask, extract pixels from the frame
        2. Use KMeans(n_clusters=2) on the HSV pixels to find dominant color
        3. Compare dominant color (convert back to RGB) to team_a_color and team_b_color using Euclidean distance
        4. Assign to nearest team if distance < threshold (80), else 'unknown' (referee, GK with different kit)

        Returns the same segments list with 'team' field added.
        """
        frame_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        for segment in segments:
            mask = segment['mask']

            # Extract pixels from the segment
            pixels = frame_hsv[mask > 0]

            if len(pixels) < 10:
                segment['team'] = 'unknown'
                continue

            # Use KMeans to find 2 dominant colors in HSV space
            kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
            kmeans.fit(pixels)

            # Get cluster centers and sizes
            centers = kmeans.cluster_centers_
            labels = kmeans.labels_
            unique, counts = np.unique(labels, return_counts=True)

            # Select the dominant cluster (largest count)
            dominant_idx = unique[np.argmax(counts)]
            dominant_color_hsv = centers[dominant_idx]

            # Convert dominant color back to RGB
            dominant_color_rgb = cv2.cvtColor(
                np.uint8([[dominant_color_hsv]]),
                cv2.COLOR_HSV2RGB
            )[0][0]

            # Calculate Euclidean distance to team colors
            dist_a = np.linalg.norm(dominant_color_rgb - self.team_a_color)
            dist_b = np.linalg.norm(dominant_color_rgb - self.team_b_color)

            # Assign to nearest team if within threshold
            threshold = 80
            min_dist = min(dist_a, dist_b)

            if min_dist > threshold:
                segment['team'] = 'unknown'
            elif dist_a < dist_b:
                segment['team'] = 'A'
            else:
                segment['team'] = 'B'

        return segments

    def update_colors(self, team_a_color: tuple, team_b_color: tuple):
        """Update team colors (for UI color picker changes)."""
        self.team_a_color = np.array(team_a_color)
        self.team_b_color = np.array(team_b_color)

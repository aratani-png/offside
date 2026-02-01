import cv2
import numpy as np
from functools import lru_cache
from typing import Optional


class VideoProcessor:
    """
    A class for processing video files with frame access and timecode conversion.
    """

    def __init__(self, video_path: str):
        """
        Initialize the VideoProcessor with a video file.

        Args:
            video_path: Path to the MP4 video file
        """
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)

        if not self.cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        # Cache for frames (limit to 100 frames)
        self._frame_cache = {}
        self._max_cache_size = 100

        # 正確な動画長さをミリ秒ベースで取得
        self._duration_ms = self.cap.get(cv2.CAP_PROP_POS_MSEC)
        # POS_MSEC is current position; seek to end to get duration
        self.cap.set(cv2.CAP_PROP_POS_AVI_RATIO, 1.0)
        self._duration_ms = self.cap.get(cv2.CAP_PROP_POS_MSEC)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # reset to start

    @property
    def total_frames(self) -> int:
        """Get total number of frames in the video."""
        return int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    @property
    def fps(self) -> float:
        """Get frames per second of the video."""
        return self.cap.get(cv2.CAP_PROP_FPS)

    @property
    def width(self) -> int:
        """Get width of the video in pixels."""
        return int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    @property
    def height(self) -> int:
        """Get height of the video in pixels."""
        return int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    @property
    def duration_sec(self) -> float:
        """Get duration of the video in seconds (millisecond-based for accuracy)."""
        if self._duration_ms > 0:
            return self._duration_ms / 1000.0
        return self.total_frames / self.fps if self.fps > 0 else 0.0

    def get_frame(self, frame_number: int) -> Optional[np.ndarray]:
        """
        Get a specific frame from the video.

        Args:
            frame_number: The frame number to retrieve (0-indexed)

        Returns:
            BGR numpy array of the frame, or None if frame cannot be retrieved
        """
        # Check cache first
        if frame_number in self._frame_cache:
            return self._frame_cache[frame_number].copy()

        # Validate frame number
        if frame_number < 0 or frame_number >= self.total_frames:
            return None

        # Set the frame position
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

        # Read the frame
        ret, frame = self.cap.read()

        if not ret:
            return None

        # Update cache with LRU behavior
        if len(self._frame_cache) >= self._max_cache_size:
            # Remove oldest item (first item in dict)
            oldest_key = next(iter(self._frame_cache))
            del self._frame_cache[oldest_key]

        # Store in cache
        self._frame_cache[frame_number] = frame.copy()

        return frame

    def frame_to_timecode(self, frame_number: int) -> str:
        """
        Convert frame number to timecode string.

        Args:
            frame_number: The frame number to convert

        Returns:
            Timecode string in format "MM:SS.ff" where ff is frame number within the second
        """
        if self.fps <= 0:
            return "00:00.00"

        total_seconds = frame_number / self.fps
        minutes = int(total_seconds // 60)
        seconds = int(total_seconds % 60)
        frame_in_second = int(frame_number % self.fps)

        return f"{minutes:02d}:{seconds:02d}.{frame_in_second:02d}"

    def timecode_to_frame(self, timecode_str: str) -> int:
        """
        Convert timecode string to frame number.

        Args:
            timecode_str: Timecode string in format "MM:SS.ff"

        Returns:
            Frame number (0-indexed)
        """
        try:
            # Parse "MM:SS.ff" format
            time_part, frame_part = timecode_str.split('.')
            minutes, seconds = map(int, time_part.split(':'))
            frame_in_second = int(frame_part)

            # Calculate total frame number
            total_seconds = minutes * 60 + seconds
            frame_number = int(total_seconds * self.fps + frame_in_second)

            return frame_number
        except (ValueError, AttributeError):
            return 0

    def release(self):
        """Release the video capture resource."""
        if self.cap is not None:
            self.cap.release()
            self._frame_cache.clear()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.release()
        return False

    def __del__(self):
        """Destructor to ensure resources are released."""
        self.release()

"""Paced local playback and a one-frame mailbox for independent analysis.

The capture owner advances the media clock, never the detector. A slow detector
replaces pending analysis input with the newest image; it cannot seek or speed up
the displayed video. No unbounded queue of frames is retained.
"""
from dataclasses import dataclass
import math
import threading
from typing import Any


def sanitize_fps(value, fallback=25.0):
    try:
        value = float(value)
    except (ValueError, TypeError):
        return fallback
    return value if math.isfinite(value) and 0 < value <= 240 else fallback


def display_stride(source_fps, fps_limit=0):
    """A configured output cap samples regularly, not according to detector delay."""
    return max(1, math.ceil(source_fps / fps_limit)) if fps_limit > 0 else 1


class PlaybackClock:
    """Schedule each media timestamp, rebasing after real overruns (no burst catch-up)."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.previous_media = None
        self.previous_output = None

    def deadline(self, media_time, now):
        if self.previous_media is None or media_time <= self.previous_media:
            return now
        # Use the actual last presentation time. A missed deadline slows playback
        # rather than skipping frames or rapidly playing them to catch up.
        return max(now, self.previous_output + media_time - self.previous_media)

    def presented(self, media_time, now):
        self.previous_media = media_time
        self.previous_output = now


@dataclass(frozen=True)
class FramePacket:
    generation: int
    index: int
    media_time: float
    image: Any
    detections: Any = None


class LatestFrame:
    """Thread-safe one-slot mailbox; each consumer sees only the latest arrival."""
    def __init__(self):
        self._condition = threading.Condition()
        self._serial = 0
        self._packet = None

    def publish(self, packet):
        with self._condition:
            self._serial += 1
            self._packet = packet
            self._condition.notify_all()

    def clear(self):
        with self._condition:
            self._packet = None
            self._condition.notify_all()

    def receive(self, last_serial, stop_event, timeout=.25):
        with self._condition:
            self._condition.wait_for(
                lambda: stop_event.is_set() or
                (self._packet is not None and self._serial != last_serial),
                timeout=timeout,
            )
            if stop_event.is_set() or self._packet is None or self._serial == last_serial:
                return last_serial, None
            return self._serial, self._packet

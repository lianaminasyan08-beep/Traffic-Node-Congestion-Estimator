"""Video-only overlay propagation; never feeds inferred boxes into traffic metrics."""
from dataclasses import dataclass

import cv2
import numpy as np

COLORS = {'ascending': (162, 210, 69), 'descending': (46, 178, 238), 'unknown': (190, 190, 190)}


def draw_vehicles(frame, vehicles):
    """Render direction-colored boxes without opaque lane boundaries."""
    for vehicle in vehicles:
        x1, y1, x2, y2 = vehicle['bbox']
        color = COLORS.get(vehicle.get('direction'), COLORS['unknown'])
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"#{vehicle['track_id']} {vehicle['class_name']}"
        if vehicle.get('role') == 'emergency':
            text += ' EMERGENCY'
        cv2.putText(frame, text, (max(0, x1), max(17, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, .43, color, 1, cv2.LINE_AA)
    return frame


def fit_frame(frame, max_width, max_height):
    """Fit within the display budget without stretching or upscaling the camera."""
    h,w=frame.shape[:2]
    scale=min(1.,max_width/w,max_height/h)
    if scale==1.:return frame
    return cv2.resize(frame,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)


def _gray(frame):
    # Small images reduce the cost of the display-only optical flow.
    h, w = frame.shape[:2]
    width = min(w, 640)
    height = max(1, round(h * width / w))
    return cv2.cvtColor(cv2.resize(frame, (width, height)), cv2.COLOR_BGR2GRAY)


@dataclass
class OverlaySnapshot:
    generation: int
    index: int
    media_time: float
    vehicles: list
    gray: np.ndarray
    points: np.ndarray
    owners: np.ndarray
    frame_shape: tuple

    @classmethod
    def from_analysis(cls, packet, vehicles):
        gray = _gray(packet.image)
        h, w = packet.image.shape[:2]
        gh, gw = gray.shape
        points, owners = [], []
        # Store only immutable-by-convention copies of real detections.
        boxes = [{k: v[k] for k in ('bbox', 'track_id', 'class_name', 'role', 'direction')
                  if k in v} for v in vehicles]
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = box['bbox']
            a, b = max(0, int(x1 * gw / w)), max(0, int(y1 * gh / h))
            c, d = min(gw, int(x2 * gw / w)), min(gh, int(y2 * gh / h))
            if c - a < 5 or d - b < 5:
                continue
            corners = cv2.goodFeaturesToTrack(gray[b:d, a:c], maxCorners=10,
                                             qualityLevel=.015, minDistance=3)
            if corners is not None:
                pts = corners.reshape(-1, 2) + np.array([a, b], dtype=np.float32)
                points.extend(pts)
                owners.extend([i] * len(pts))
        return cls(packet.generation, packet.index, packet.media_time, boxes,
                   gray, np.asarray(points, dtype=np.float32).reshape(-1, 1, 2),
                   np.asarray(owners, dtype=np.int32), (h, w))

    def project(self, packet, max_age=.65):
        """Exact boxes on the analyzed frame; brief tracked positions on other frames.

        Reject old generations, future detections and unreliable flow. A projected box
        is purely visual, not counted as a new detection or sent into the ontology.
        """
        age = packet.media_time - self.media_time
        if packet.generation != self.generation or age < -1e-6 or age > max_age:
            return [], 'pending'
        if not self.vehicles:
            return [], 'empty'
        if packet.index == self.index:
            return self.vehicles, 'detected'
        if self.frame_shape != packet.image.shape[:2]:
            return [], 'pending'
        if len(self.points) == 0:
            return [], 'pending'
        current = _gray(packet.image)
        moved, status, error = cv2.calcOpticalFlowPyrLK(
            self.gray, current, self.points, None, winSize=(21, 21), maxLevel=3)
        if moved is None or status is None or error is None:
            return [], 'pending'
        # Forward/backward agreement filters points lost to occlusion or scene changes.
        back, back_status, _ = cv2.calcOpticalFlowPyrLK(
            current, self.gray, moved, None, winSize=(21, 21), maxLevel=3)
        if back is None or back_status is None:
            return [], 'pending'
        delta = moved.reshape(-1, 2) - self.points.reshape(-1, 2)
        roundtrip = np.linalg.norm(back.reshape(-1, 2) - self.points.reshape(-1, 2), axis=1)
        valid = (status.ravel() == 1) & (back_status.ravel() == 1) & (error.ravel() < 30) & (roundtrip < 2.0) & np.isfinite(delta).all(axis=1)
        h, w = self.frame_shape
        scale = np.array([w / self.gray.shape[1], h / self.gray.shape[0]])
        result = []
        for i, vehicle in enumerate(self.vehicles):
            shifts = delta[(self.owners == i) & valid]
            if len(shifts) < 2:
                continue
            median = np.median(shifts, axis=0)
            consistent = np.linalg.norm(shifts - median, axis=1) <= 3.5
            if consistent.sum() < 2 or consistent.sum() < len(shifts) / 2:
                continue
            dx, dy = np.median(shifts[consistent], axis=0) * scale
            x1, y1, x2, y2 = vehicle['bbox']
            if abs(dx) > max(100, (x2-x1)*2) or abs(dy) > max(100, (y2-y1)*2):
                continue
            x1, x2 = int(np.clip(x1+dx, 0, w-1)), int(np.clip(x2+dx, 0, w-1))
            y1, y2 = int(np.clip(y1+dy, 0, h-1)), int(np.clip(y2+dy, 0, h-1))
            if x2 > x1 and y2 > y1:
                result.append({**vehicle, 'bbox': (x1, y1, x2, y2)})
        return result, 'tracked' if result else 'pending'

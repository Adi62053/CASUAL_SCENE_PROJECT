import cv2
import numpy as np
import pickle
import os
import sys
from collections import deque
from ultralytics import YOLO
from sklearn.neighbors import NearestNeighbors

# ---------- SimpleTracker (unchanged) ----------
class SimpleTracker:
    def __init__(self, iou_threshold=0.5, max_age=10, history_len=10):
        self.tracks = {}
        self.next_id = 0
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.history_len = history_len

    @staticmethod
    def compute_iou(box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2]-box1[0])*(box1[3]-box1[1])
        area2 = (box2[2]-box2[0])*(box2[3]-box2[1])
        union = area1 + area2 - inter
        return inter / union if union > 0 else 0

    def update(self, detections, frame_idx):
        for tid in self.tracks:
            self.tracks[tid]['matched'] = False

        for det in detections:
            best_iou = 0
            best_tid = None
            for tid, track in self.tracks.items():
                if frame_idx - track['last_frame'] > self.max_age:
                    continue
                if track['class'] != det['class_name']:
                    continue
                iou = self.compute_iou(track['bboxes'][-1], det['bbox'])
                if iou > best_iou:
                    best_iou = iou
                    best_tid = tid
            if best_iou >= self.iou_threshold:
                track = self.tracks[best_tid]
                track['positions'].append(self._center(det['bbox']))
                track['bboxes'].append(det['bbox'])
                track['last_frame'] = frame_idx
                track['matched'] = True
                if len(track['positions']) >= 2:
                    p1 = track['positions'][-2]
                    p2 = track['positions'][-1]
                    speed = np.linalg.norm(np.array(p2) - np.array(p1))
                    track['speeds'].append(speed)
                det['track_id'] = best_tid
            else:
                new_id = self.next_id
                self.next_id += 1
                self.tracks[new_id] = {
                    'class': det['class_name'],
                    'positions': deque([self._center(det['bbox'])], maxlen=self.history_len),
                    'bboxes': deque([det['bbox']], maxlen=self.history_len),
                    'speeds': deque(maxlen=self.history_len),
                    'last_frame': frame_idx,
                    'matched': True
                }
                det['track_id'] = new_id

        to_remove = [tid for tid, track in self.tracks.items()
                     if not track.get('matched', False) and
                     frame_idx - track['last_frame'] > self.max_age]
        for tid in to_remove:
            del self.tracks[tid]

        return detections

    def _center(self, bbox):
        return ((bbox[0]+bbox[2])/2, (bbox[1]+bbox[3])/2)

# ---------- AnomalyDetector ----------
class AnomalyDetector:
    def __init__(self, model_path):
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        self.speed_models = self.model.get('speed_models', {})
        self.path_clusters = self.model.get('path_clusters', {})
        self.distance_models = self.model.get('distance_models', {})
        self.spatial_grids = self.model.get('spatial_grids', {})
        self.frame_dim = self.model.get('frame_dimensions', (640, 640))
        self.grid_size = self.model.get('grid_size', 40)

        self.path_nn = {}
        for cls, centers in self.path_clusters.items():
            if centers:
                self.path_nn[cls] = NearestNeighbors(n_neighbors=1).fit(centers)

    def compute_speed_score(self, cls, speed):
        if cls not in self.speed_models:
            return 0.0
        mean, std = self.speed_models[cls]
        if std == 0:
            return 0.0
        z = abs(speed - mean) / std
        return min(z / 5.0, 1.0)

    def compute_path_score(self, cls, position):
        if cls not in self.path_nn:
            return 0.0
        nn = self.path_nn[cls]
        pos = np.array(position).reshape(1, -1)
        dist, _ = nn.kneighbors(pos)
        dist = dist[0][0]
        return min(dist / 100.0, 1.0)

    def compute_distance_score(self, cls, min_dist):
        if cls not in self.distance_models:
            return 0.0
        mean, std = self.distance_models[cls]
        if std == 0:
            return 0.0
        if min_dist >= mean:
            return 0.0
        z = (mean - min_dist) / std
        return min(z / 5.0, 1.0)

    def compute_zone_score(self, cls, position):
        if cls not in self.spatial_grids:
            return 0.0
        grid = self.spatial_grids[cls]
        x, y = position
        cell_x = int(x * self.grid_size / self.frame_dim[0])
        cell_y = int(y * self.grid_size / self.frame_dim[1])
        if 0 <= cell_x < self.grid_size and 0 <= cell_y < self.grid_size:
            prob = grid[cell_y, cell_x]
            if prob < 0.01:
                return 1.0
            elif prob < 0.05:
                return 0.5
            else:
                return 0.0
        return 0.0

    def detect(self, obj, min_dist):
        cls = obj['class_name']
        speed = obj.get('speed', 0)
        position = obj.get('position', (0,0))

        speed_score = self.compute_speed_score(cls, speed)
        path_score = self.compute_path_score(cls, position)
        distance_score = self.compute_distance_score(cls, min_dist)
        zone_score = self.compute_zone_score(cls, position)

        total_score = (0.4 * speed_score +
                       0.2 * path_score +
                       0.3 * distance_score +
                       0.1 * zone_score)
        return total_score, speed_score, path_score, distance_score, zone_score

# ---------- Helper functions ----------
def get_color(score, is_collision):
    if is_collision:
        return (0, 0, 255)
    if score >= 0.7:
        return (0, 0, 255)
    elif score >= 0.3:
        return (0, 255, 255)
    else:
        return (0, 255, 0)

def main():
    if len(sys.argv) > 1:
        test_video = sys.argv[1]
    else:
        test_video = input("Enter path to test video: ").strip()

    if not os.path.exists(test_video):
        print("Video not found.")
        return

    model = YOLO('yolov8n.pt')
    detector = AnomalyDetector('models/learned/improved_normal_model.pkl')

    cap = cv2.VideoCapture(test_video)
    if not cap.isOpened():
        print("Cannot open video")
        return

    base, ext = os.path.splitext(test_video)
    out_video = base + "_collision_improved" + ext
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_video, fourcc, fps, (width, height))

    tracker = SimpleTracker(iou_threshold=0.5, max_age=10, history_len=10)
    frame_idx = 0
    speed_history = {}

    # Collision events tracking
    active_event = None
    all_events = []
    event_gap = 10               # frames without collision to end an event

    # Parameters for collision detection
    DANGEROUS_CLASSES = {'car', 'motorcycle', 'truck', 'bus', 'person', 'bicycle'}
    MIN_SPEED_DROP_RATIO = 0.4   # current speed < 0.4 * previous average speed
    MIN_SPEED_DROP_THRESH = 2.0  # only consider if previous speed > 2.0 px/frame
    PROXIMITY_DIST = 20          # pixels (strict)
    PROXIMITY_IOU = 0.2          # if IoU > 0.2, treat as collision
    RELATIVE_DIST = 1.0          # distance / average width < 1.0 (very close)
    SPEED_ANOMALY_THRESH = 0.8   # speed score > 0.8 (high speed anomaly)

    print("Processing video...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Detection
        results = model(frame, conf=0.5)
        detections = []
        for r in results:
            boxes = r.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = box.conf[0].item()
                    cls = int(box.cls[0].item())
                    detections.append({
                        'bbox': [x1, y1, x2, y2],
                        'confidence': conf,
                        'class_name': model.names[cls]
                    })

        tracked = tracker.update(detections, frame_idx)

        # Build objects info
        objects_info = []
        for det in tracked:
            tid = det['track_id']
            track = tracker.tracks[tid]
            pos = track['positions'][-1] if track['positions'] else None
            bbox = track['bboxes'][-1] if track['bboxes'] else None
            if pos is not None and bbox is not None:
                objects_info.append((tid, det['class_name'], pos, bbox))

        # Min distances for anomaly scoring (optional)
        min_dist_per_track = {}
        for i, (tid1, _, pos1, _) in enumerate(objects_info):
            min_d = float('inf')
            for j, (tid2, _, pos2, _) in enumerate(objects_info):
                if i == j:
                    continue
                d = np.linalg.norm(np.array(pos1) - np.array(pos2))
                if d < min_d:
                    min_d = d
            if min_d != float('inf'):
                min_dist_per_track[tid1] = min_d

        # Compute anomaly scores and store speed history
        for det in tracked:
            tid = det['track_id']
            track = tracker.tracks[tid]
            speed = track['speeds'][-1] if track['speeds'] else 0
            position = track['positions'][-1] if track['positions'] else (0,0)
            min_dist = min_dist_per_track.get(tid, float('inf'))
            total_score, s, p, d, z = detector.detect(det, min_dist)
            det['total_score'] = total_score
            det['speed_score'] = s
            det['path_score'] = p
            det['dist_score'] = d
            det['zone_score'] = z
            det['speed'] = speed
            det['position'] = position

            if tid not in speed_history:
                speed_history[tid] = deque(maxlen=5)
            speed_history[tid].append(speed)

        # -------- Improved collision detection --------
        dangerous_objects = [det for det in tracked if det['class_name'] in DANGEROUS_CLASSES]

        candidate_pairs = []
        for i, obj1 in enumerate(dangerous_objects):
            for j, obj2 in enumerate(dangerous_objects):
                if i >= j:
                    continue
                pos1 = np.array(obj1['position'])
                pos2 = np.array(obj2['position'])
                bbox1 = obj1['bbox']
                bbox2 = obj2['bbox']
                dist = np.linalg.norm(pos1 - pos2)
                iou = SimpleTracker.compute_iou(bbox1, bbox2)

                # Compute relative distance (distance / average width)
                w1 = bbox1[2] - bbox1[0]
                w2 = bbox2[2] - bbox2[0]
                avg_width = (w1 + w2) / 2
                rel_dist = dist / avg_width if avg_width > 0 else 100

                # Candidate if IoU > 0.1 OR rel_dist < 1.5 OR dist < 30
                if iou > 0.1 or rel_dist < 1.5 or dist < 30:
                    candidate_pairs.append((obj1, obj2, dist, iou, rel_dist))

        confirmed_ids = set()
        for obj1, obj2, dist, iou, rel_dist in candidate_pairs:
            tid1 = obj1['track_id']
            tid2 = obj2['track_id']

            # Function to check speed drop (using last 3 speeds)
            def has_speed_drop(tid):
                hist = speed_history.get(tid, [])
                if len(hist) >= 3:
                    recent = list(hist)[-3:]
                    if recent[0] > MIN_SPEED_DROP_THRESH:
                        avg_prev = np.mean(recent[:-1])
                        if avg_prev > 0 and recent[-1] < MIN_SPEED_DROP_RATIO * avg_prev:
                            return True
                return False

            drop1 = has_speed_drop(tid1)
            drop2 = has_speed_drop(tid2)

            # High speed anomaly (from detector)
            speed_anomaly1 = obj1.get('speed_score', 0)
            speed_anomaly2 = obj2.get('speed_score', 0)

            # Strict proximity criteria (close enough to be a real collision)
            close_proximity = (dist < PROXIMITY_DIST) or (iou > PROXIMITY_IOU) or (rel_dist < RELATIVE_DIST)

            # We require a speed drop OR high speed anomaly, and close proximity
            if close_proximity and (drop1 or drop2 or speed_anomaly1 > SPEED_ANOMALY_THRESH or speed_anomaly2 > SPEED_ANOMALY_THRESH):
                confirmed_ids.add(tid1)
                confirmed_ids.add(tid2)

        # --- Event management ---
        current_collision = bool(confirmed_ids)
        if current_collision:
            if active_event is None:
                # Start new event
                active_event = {
                    'start_frame': frame_idx,
                    'end_frame': frame_idx,
                    'peak_frame': frame_idx,
                    'peak_objects': len(confirmed_ids),
                    'involved_ids': confirmed_ids.copy()
                }
            else:
                # Extend existing event
                active_event['end_frame'] = frame_idx
                if len(confirmed_ids) > active_event['peak_objects']:
                    active_event['peak_frame'] = frame_idx
                    active_event['peak_objects'] = len(confirmed_ids)
        else:
            if active_event is not None:
                if frame_idx - active_event['end_frame'] > event_gap:
                    all_events.append(active_event)
                    active_event = None

        # --- Drawing ---
        display_text = (active_event is not None and frame_idx == active_event['peak_frame'])

        for det in tracked:
            tid = det['track_id']
            is_collision = tid in confirmed_ids
            color = get_color(det.get('total_score', 0), is_collision)
            bbox = det['bbox']
            cv2.rectangle(frame, (int(bbox[0]), int(bbox[1])),
                          (int(bbox[2]), int(bbox[3])), color, 3)
            label = f"{det['class_name']}_{tid} ({det['confidence']:.2f})"
            if is_collision:
                label += " COLLISION"
            elif det.get('total_score', 0) >= 0.3:
                label += f" A:{det['total_score']:.2f}"
                if det.get('speed_score', 0) > 0.2:
                    label += f" S:{det['speed_score']:.2f}"
                if det.get('path_score', 0) > 0.2:
                    label += f" P:{det['path_score']:.2f}"
                if det.get('dist_score', 0) > 0.2:
                    label += f" D:{det['dist_score']:.2f}"
                if det.get('zone_score', 0) > 0.2:
                    label += f" Z:{det['zone_score']:.2f}"
            cv2.putText(frame, label, (int(bbox[0]), int(bbox[1])-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        if display_text:
            cv2.putText(frame, "COLLISION CONFIRMED", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

        out.write(frame)
        if frame_idx % 100 == 0:
            print(f"Processed {frame_idx} frames...")
        frame_idx += 1

    # End of video: finalize active event
    if active_event is not None:
        all_events.append(active_event)

    cap.release()
    out.release()
    print(f"Done. Annotated video saved to {out_video}")
    print(f"Detected {len(all_events)} collision events.")
    for i, ev in enumerate(all_events):
        print(f"Event {i+1}: frames {ev['start_frame']}–{ev['end_frame']}, peak at {ev['peak_frame']} with {ev['peak_objects']} objects involved.")

if __name__ == "__main__":
    main()
import cv2
import numpy as np
import pickle
import os
from ultralytics import YOLO
from sklearn.neighbors import NearestNeighbors
from collections import defaultdict

# ---------- SimpleTracker (same as before) ----------
class SimpleTracker:
    def __init__(self, iou_threshold=0.5, max_age=10):
        self.tracks = {}
        self.next_id = 0
        self.iou_threshold = iou_threshold
        self.max_age = max_age

    def compute_iou(self, box1, box2):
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
                    'positions': [self._center(det['bbox'])],
                    'bboxes': [det['bbox']],
                    'last_frame': frame_idx,
                    'speeds': [],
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
        self.speed_models = self.model['speed_models']
        self.path_clusters = self.model['path_clusters']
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
        score = min(z / 5.0, 1.0)
        return score

    def compute_path_score(self, cls, position):
        if cls not in self.path_nn:
            return 0.0
        nn = self.path_nn[cls]
        pos = np.array(position).reshape(1, -1)
        dist, _ = nn.kneighbors(pos)
        dist = dist[0][0]
        score = min(dist / 100.0, 1.0)
        return score

    def detect(self, obj):
        cls = obj['class_name']
        speed = obj.get('speed', 0)
        position = obj.get('position', (0,0))
        speed_score = self.compute_speed_score(cls, speed)
        path_score = self.compute_path_score(cls, position)
        total_score = 0.5 * speed_score + 0.5 * path_score
        return total_score, speed_score, path_score

# ---------- Helper ----------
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

# ---------- Main ----------
def main():
    test_video = input("Enter path to test video: ").strip()
    if not os.path.exists(test_video):
        print("Video not found.")
        return

    model = YOLO('yolov8n.pt')
    detector = AnomalyDetector('models/learned/normal_model.pkl')

    cap = cv2.VideoCapture(test_video)
    if not cap.isOpened():
        print("Cannot open video")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Video FPS: {fps}")

    frame_idx = 0
    tracker = SimpleTracker(iou_threshold=0.5, max_age=10)

    events = []          # list of anomaly events (speed, path, collision)
    critical_events = [] # list of collisions (with details)

    print("Processing video for causal analysis...")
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

        # Anomaly detection per object
        for det in tracked:
            tid = det['track_id']
            track = tracker.tracks[tid]
            if len(track['positions']) >= 2:
                speed = track['speeds'][-1] if track['speeds'] else 0
            else:
                speed = 0
            position = track['positions'][-1] if track['positions'] else (0,0)

            total_score, speed_score, path_score = detector.detect({
                'class_name': det['class_name'],
                'speed': speed,
                'position': position
            })

            if speed_score > 0.5:
                events.append({
                    'frame': frame_idx,
                    'obj_id': tid,
                    'type': 'speed_anomaly',
                    'details': {'speed': speed, 'score': speed_score}
                })
            if path_score > 0.5:
                events.append({
                    'frame': frame_idx,
                    'obj_id': tid,
                    'type': 'path_anomaly',
                    'details': {'position': position, 'score': path_score}
                })

        # Collision detection between tracked objects
        tracked_ids = [det['track_id'] for det in tracked]
        for i, id1 in enumerate(tracked_ids):
            for j, id2 in enumerate(tracked_ids):
                if i >= j:
                    continue
                track1 = tracker.tracks[id1]
                track2 = tracker.tracks[id2]
                if not track1['bboxes'] or not track2['bboxes']:
                    continue
                bbox1 = track1['bboxes'][-1]
                bbox2 = track2['bboxes'][-1]
                iou = compute_iou(bbox1, bbox2)
                if iou > 0.3:  # collision threshold
                    critical_events.append({
                        'frame': frame_idx,
                        'type': 'collision',
                        'objects': [id1, id2],
                        'iou': iou
                    })
                    events.append({
                        'frame': frame_idx,
                        'obj_ids': [id1, id2],
                        'type': 'collision',
                        'details': {'iou': iou}
                    })

        frame_idx += 1

    cap.release()
    print(f"Processed {frame_idx} frames.")
    print(f"Collected {len(events)} events, {len(critical_events)} critical events.")

    # Causal reasoning
    if not critical_events:
        print("No critical events (collisions) found.")
        return

    print("\n=== Causal Analysis ===")
    lookback_frames = int(fps)  # 1 second window
    for crit in critical_events:
        print(f"\nCritical Event at frame {crit['frame']}: {crit['type']} involving objects {crit['objects']}")
        window_events = [e for e in events if e['frame'] < crit['frame'] and e['frame'] >= crit['frame'] - lookback_frames]
        window_events.sort(key=lambda x: x['frame'])

        # Gather causal factors
        causal_factors = []
        speed_events = [e for e in window_events if e['type'] == 'speed_anomaly' and e['obj_id'] in crit['objects']]
        path_events = [e for e in window_events if e['type'] == 'path_anomaly' and e['obj_id'] in crit['objects']]

        for se in speed_events:
            factor = f"Object {se['obj_id']} excessive speed ({se['details']['speed']:.1f} px/f)"
            causal_factors.append((factor, 0.9))
        for pe in path_events:
            factor = f"Object {pe['obj_id']} path deviation"
            causal_factors.append((factor, 0.7))

        print("Causal factors:")
        for factor, conf in causal_factors:
            print(f"  - {factor} (confidence {conf:.2f})")

        if not causal_factors:
            print("  No preceding anomalies found; collision may be due to other factors.")
        else:
            chain = []
            for factor, _ in causal_factors:
                if 'speed' in factor:
                    chain.append("excessive speed")
                elif 'path' in factor:
                    chain.append("path deviation")
            chain.append("collision")
            print(f"Causal chain: {' → '.join(chain)}")
            print("Explanation: The collision likely resulted from a combination of excessive speed and/or path deviation.")

    # Save events for later
    import json
    with open('causal_events.json', 'w') as f:
        json.dump(events, f, indent=2)
    print("\nDetailed events saved to causal_events.json")

if __name__ == '__main__':
    main()
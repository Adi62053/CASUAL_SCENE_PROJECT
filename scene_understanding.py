import cv2
import numpy as np
import pickle
import os
from collections import deque
from ultralytics import YOLO
from sklearn.neighbors import NearestNeighbors
import json

# ---------- SimpleTracker ----------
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

        total_score = (0.5 * speed_score +
                       0.1 * path_score +
                       0.3 * distance_score +
                       0.1 * zone_score)
        return total_score, speed_score, path_score, distance_score, zone_score


# ---------- Helper functions ----------
def get_color(score):
    if score >= 0.7:
        return (0, 0, 255)   # red
    elif score >= 0.3:
        return (0, 255, 255) # yellow
    else:
        return (0, 255, 0)   # green

def draw_annotated_frame(frame, objects):
    for obj in objects:
        bbox = obj['bbox']
        score = obj.get('total_score', 0)
        color = get_color(score)
        cv2.rectangle(frame, (int(bbox[0]), int(bbox[1])),
                      (int(bbox[2]), int(bbox[3])), color, 3)
        label = f"{obj['class_name']}_{obj['track_id']} ({obj['confidence']:.2f})"
        if score >= 0.3:
            label += f" A:{score:.2f}"
            if obj.get('speed_score', 0) > 0.2:
                label += f" S:{obj['speed_score']:.2f}"
            if obj.get('path_score', 0) > 0.2:
                label += f" P:{obj['path_score']:.2f}"
            if obj.get('dist_score', 0) > 0.2:
                label += f" D:{obj['dist_score']:.2f}"
            if obj.get('zone_score', 0) > 0.2:
                label += f" Z:{obj['zone_score']:.2f}"
        cv2.putText(frame, label, (int(bbox[0]), int(bbox[1])-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return frame


# ---------- Collision scoring function ----------
def compute_pair_collision_score(obj1, obj2, dist, iou, speed_drop1, speed_drop2):
    """
    Computes a collision score between two dangerous objects.
    Returns a score in [0,1].
    """
    # Proximity score: 1 if dist < 30, linearly decreases to 0 at 100
    proximity = max(0.0, min(1.0, (100 - dist) / 70.0)) if dist < 100 else 0.0
    if iou > 0.2:
        proximity = 1.0

    speed_anomaly = max(obj1.get('speed_score', 0), obj2.get('speed_score', 0))
    drop_anomaly = max(speed_drop1, speed_drop2)

    # Increased weight on proximity to boost collision scores
    collision_score = (0.7 * proximity +
                       0.2 * speed_anomaly +
                       0.1 * drop_anomaly)
    return min(collision_score, 1.0)


# ---------- Main analysis function ----------
def analyze_video(video_path, model_path='models/learned/improved_normal_model.pkl',
                  output_dir='outputs'):
    """
    Process the video, detect anomalies, and return:
      - top_frames: list of dicts with frame_idx, score, annotated_frame, objects
      - Also saves top 5 frames as JPG images in output_dir with explanations.
    """
    os.makedirs(output_dir, exist_ok=True)

    yolo_model = YOLO('yolov8n.pt')
    detector = AnomalyDetector(model_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Cannot open video")

    tracker = SimpleTracker(iou_threshold=0.5, max_age=10, history_len=10)
    frame_idx = 0
    frame_data = []
    previous_objects = {}

    dangerous_classes = {'car', 'motorcycle', 'truck', 'bus', 'person', 'bicycle'}

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = yolo_model(frame, conf=0.5)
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
                        'class_name': yolo_model.names[cls]
                    })

        tracked = tracker.update(detections, frame_idx)

        # Build object info for this frame
        objects_info = []
        for det in tracked:
            tid = det['track_id']
            track = tracker.tracks[tid]
            pos = track['positions'][-1] if track['positions'] else None
            bbox = track['bboxes'][-1] if track['bboxes'] else None
            if pos is not None and bbox is not None:
                objects_info.append((tid, det['class_name'], pos, bbox))

        # Compute min distance for each object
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

        # Compute individual object anomaly scores
        obj_scores = []
        for det in tracked:
            tid = det['track_id']
            track = tracker.tracks[tid]
            speed = track['speeds'][-1] if track['speeds'] else 0
            position = track['positions'][-1] if track['positions'] else (0,0)
            min_dist = min_dist_per_track.get(tid, float('inf'))
            total_score, s, p, d, z = detector.detect(det, min_dist)

            # Speed drop detection
            prev_speed = previous_objects.get(tid, {}).get('speed', speed)
            drop = 0.0
            if prev_speed > 0:
                drop = max(0, (prev_speed - speed) / prev_speed)
            speed_drop = min(drop, 1.0)

            obj_scores.append({
                'track_id': tid,
                'class_name': det['class_name'],
                'confidence': det['confidence'],
                'bbox': det['bbox'],
                'total_score': total_score,
                'speed_score': s,
                'path_score': p,
                'dist_score': d,
                'zone_score': z,
                'speed': speed,
                'position': position,
                'speed_drop': speed_drop
            })

            previous_objects[tid] = {'speed': speed}

        # Frame scoring based on dangerous pairs
        dangerous_objects = [o for o in obj_scores if o['class_name'] in dangerous_classes]

        pair_scores = []
        for i, obj1 in enumerate(dangerous_objects):
            for j, obj2 in enumerate(dangerous_objects):
                if i >= j:
                    continue
                pos1 = np.array(obj1['position'])
                pos2 = np.array(obj2['position'])
                dist = np.linalg.norm(pos1 - pos2)
                bbox1 = obj1['bbox']
                bbox2 = obj2['bbox']
                iou = SimpleTracker.compute_iou(bbox1, bbox2)
                drop1 = obj1['speed_drop']
                drop2 = obj2['speed_drop']
                pair_score = compute_pair_collision_score(obj1, obj2, dist, iou, drop1, drop2)
                pair_scores.append(pair_score)

                # Boost object scores for objects involved in a collision
                obj1['total_score'] = max(obj1['total_score'], pair_score)
                obj2['total_score'] = max(obj2['total_score'], pair_score)

        if pair_scores:
            frame_score = max(pair_scores)
        elif dangerous_objects:
            frame_score = max(o['total_score'] for o in dangerous_objects)
        else:
            frame_score = max([o['total_score'] for o in obj_scores]) if obj_scores else 0

        frame_data.append({
            'frame': frame_idx,
            'combined_score': frame_score,
            'objects': obj_scores,
            'frame_image': frame.copy()
        })
        frame_idx += 1

    cap.release()

    if not frame_data:
        raise ValueError("No frames processed")

    top_frames = sorted(frame_data, key=lambda x: x['combined_score'], reverse=True)[:5]

    result = []
    for rank, data in enumerate(top_frames, start=1):
        annotated = draw_annotated_frame(data['frame_image'].copy(), data['objects'])
        expl_parts = [f"Frame {data['frame']} (Score: {data['combined_score']:.3f})"]
        dangerous = [o for o in data['objects'] if o['class_name'] in dangerous_classes]
        collision_pair_found = False
        for i, obj1 in enumerate(dangerous):
            for j, obj2 in enumerate(dangerous):
                if i >= j:
                    continue
                pos1 = np.array(obj1['position'])
                pos2 = np.array(obj2['position'])
                dist = np.linalg.norm(pos1 - pos2)
                if dist < 60:
                    bbox1 = obj1['bbox']
                    bbox2 = obj2['bbox']
                    iou = SimpleTracker.compute_iou(bbox1, bbox2)
                    if iou > 0.1 or dist < 30:
                        collision_pair_found = True
                        expl_parts.append(
                            f"Collision between {obj1['class_name']}_{obj1['track_id']} "
                            f"and {obj2['class_name']}_{obj2['track_id']} (dist={dist:.1f}px, IoU={iou:.2f})"
                        )
                        break
            if collision_pair_found:
                break
        if not collision_pair_found:
            top_obj = max(data['objects'], key=lambda x: x['total_score'])
            expl_parts.append(
                f"Anomalous object: {top_obj['class_name']}_{top_obj['track_id']} "
                f"(Speed: {top_obj['speed_score']:.2f}, Path: {top_obj['path_score']:.2f}, "
                f"Dist: {top_obj['dist_score']:.2f}, Zone: {top_obj['zone_score']:.2f})"
            )
        explanation = " | ".join(expl_parts)

        base_name = os.path.splitext(os.path.basename(video_path))[0]
        img_filename = f"{base_name}_rank{rank}_frame{data['frame']}_score{data['combined_score']:.3f}.jpg"
        img_path = os.path.join(output_dir, img_filename)
        cv2.imwrite(img_path, annotated)

        txt_filename = os.path.join(output_dir, f"{base_name}_rank{rank}_explanation.txt")
        with open(txt_filename, 'w') as f:
            f.write(explanation)

        result.append({
            'frame_idx': data['frame'],
            'score': data['combined_score'],
            'annotated_frame': annotated,
            'objects': data['objects'],
            'short_explanation': explanation,
            'image_path': img_path,
            'text_path': txt_filename
        })

    summary_path = os.path.join(output_dir, f"{base_name}_summary.txt")
    with open(summary_path, 'w') as f:
        f.write(f"Analysis summary for {video_path}\n")
        f.write("Top 5 anomalous frames:\n")
        for i, res in enumerate(result, start=1):
            f.write(f"{i}. Frame {res['frame_idx']}, Score {res['score']:.3f}\n")
            f.write(f"   {res['short_explanation']}\n\n")

    return result

if __name__ == "__main__":
    # Replace with your actual video path
    video_path = "data/test/car crash video 1.mp4"
    top_frames = analyze_video(video_path, output_dir="outputs")
    print(f"Processed {len(top_frames)} top frames. Images and explanations saved in 'outputs/'.")
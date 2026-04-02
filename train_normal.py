import cv2
import numpy as np
import os
import pickle
from collections import defaultdict
from ultralytics import YOLO
from sklearn.cluster import DBSCAN
import json
from datetime import datetime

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

    def get_all_trajectories(self):
        trajectories = []
        for tid, track in self.tracks.items():
            if len(track['positions']) > 5:
                trajectories.append({
                    'class': track['class'],
                    'positions': track['positions'],
                    'speeds': track['speeds'],
                    'bboxes': track['bboxes']   # added for possible size analysis
                })
        return trajectories

def build_spatial_grid(positions, frame_width, frame_height, grid_size=40):
    """Create a 2D occupancy count for given positions."""
    grid = np.zeros((grid_size, grid_size))
    for (x, y) in positions:
        cell_x = int(x * grid_size / frame_width)
        cell_y = int(y * grid_size / frame_height)
        if 0 <= cell_x < grid_size and 0 <= cell_y < grid_size:
            grid[cell_y, cell_x] += 1
    return grid

def save_video_summary(video_file, frame_count, trajectories, output_dir='outputs/summaries'):
    """Save a summary text file for one video."""
    os.makedirs(output_dir, exist_ok=True)
    summary_path = os.path.join(output_dir, os.path.splitext(os.path.basename(video_file))[0] + '_summary.txt')
    with open(summary_path, 'w') as f:
        f.write(f"Video: {video_file}\n")
        f.write(f"Frames processed: {frame_count}\n")
        f.write(f"Number of object trajectories: {len(trajectories)}\n\n")
        # Group by class
        class_summary = defaultdict(list)
        for obj in trajectories:
            cls = obj['class']
            class_summary[cls].append(obj)
        for cls, objs in class_summary.items():
            f.write(f"Class: {cls}\n")
            f.write(f"  Number of objects: {len(objs)}\n")
            all_speeds = []
            for obj in objs:
                all_speeds.extend(obj['speeds'])
            if all_speeds:
                mean_speed = np.mean(all_speeds)
                std_speed = np.std(all_speeds)
                f.write(f"  Average speed: {mean_speed:.2f} ± {std_speed:.2f} px/f\n")
            else:
                f.write("  No speed data\n")
        f.write("\n--- End of summary ---\n")
    print(f"  Summary saved to {summary_path}")

def main():
    # Paths
    train_dir = 'data/train'
    model_save_path = 'models/learned/improved_normal_model.pkl'
    os.makedirs('models/learned', exist_ok=True)

    # Load YOLO
    model = YOLO('yolov8n.pt')

    # Data containers for global learning
    all_speeds_by_class = defaultdict(list)
    all_positions_by_class = defaultdict(list)
    all_distances_by_class_pair = defaultdict(list)   # e.g., key = "car-person"
    # For spatial grids, we need frame dimensions; we'll get from first video
    frame_width = None
    frame_height = None

    # Process each video
    video_files = [f for f in os.listdir(train_dir) if f.endswith('.mp4')]
    print(f"Found {len(video_files)} training videos.")

    for video_file in video_files:
        video_path = os.path.join(train_dir, video_file)
        print(f"\nProcessing: {video_file}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"  Skipping {video_file}: cannot open")
            continue

        # Get frame dimensions from the first frame
        ret, frame = cap.read()
        if ret:
            frame_height, frame_width = frame.shape[:2]
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # reset to start

        tracker = SimpleTracker(iou_threshold=0.5, max_age=10)
        frame_idx = 0
        # For per‑video storage of trajectories
        video_trajectories = []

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

            # Update tracker
            tracked = tracker.update(detections, frame_idx)

            # For interaction distances: compute distances between all pairs in this frame
            tracked_objects = [det for det in tracked]   # each has track_id
            # Build list of (track_id, class, position)
            objects_info = []
            for det in tracked:
                tid = det['track_id']
                track = tracker.tracks[tid]
                pos = track['positions'][-1] if track['positions'] else None
                if pos is not None:
                    objects_info.append((tid, det['class_name'], pos))
            # For each object, find minimum distance to any other object
            for i, (tid1, cls1, pos1) in enumerate(objects_info):
                min_dist = float('inf')
                for j, (tid2, cls2, pos2) in enumerate(objects_info):
                    if i == j:
                        continue
                    dist = np.linalg.norm(np.array(pos1) - np.array(pos2))
                    if dist < min_dist:
                        min_dist = dist
                if min_dist != float('inf'):
                    # Record distance for this class pair (cls1 - any)
                    # We'll store for (cls1, cls2) but for simplicity we can store per class of the object itself
                    # We'll store as (cls1, "any") or per class pair
                    # For anomaly detection we can later compute z-scores per class-pair
                    # Here we just record for the class of the object, ignoring the other class (simpler)
                    all_distances_by_class_pair[cls1].append(min_dist)

            frame_idx += 1

        cap.release()

        # After video, collect trajectories from tracker
        trajectories = tracker.get_all_trajectories()
        video_trajectories = trajectories
        print(f"  Extracted {len(trajectories)} object trajectories")

        # Save per‑video summary
        save_video_summary(video_file, frame_idx, video_trajectories)

        # Update global data
        for obj in trajectories:
            cls = obj['class']
            all_speeds_by_class[cls].extend(obj['speeds'])
            all_positions_by_class[cls].extend(obj['positions'])

    # --- Build speed models ---
    speed_models = {}
    for cls, speeds in all_speeds_by_class.items():
        if speeds:
            mean = np.mean(speeds)
            std = np.std(speeds)
            speed_models[cls] = (mean, std)
            print(f"Speed model for {cls}: mean={mean:.2f}, std={std:.2f}")

    # --- Build path clusters (DBSCAN) ---
    path_clusters = {}
    for cls, positions in all_positions_by_class.items():
        if len(positions) > 10:
            positions_arr = np.array(positions)
            # eps=30 (pixels) – adjust if needed
            clustering = DBSCAN(eps=30, min_samples=5).fit(positions_arr)
            centers = []
            for label in set(clustering.labels_):
                if label == -1:
                    continue
                cluster_points = positions_arr[clustering.labels_ == label]
                center = np.mean(cluster_points, axis=0)
                centers.append(center.tolist())
            path_clusters[cls] = centers
            print(f"Path clusters for {cls}: {len(centers)} clusters found")
        else:
            path_clusters[cls] = []

    # --- Build interaction distance models ---
    distance_models = {}
    for cls, distances in all_distances_by_class_pair.items():
        if distances:
            mean = np.mean(distances)
            std = np.std(distances)
            distance_models[cls] = (mean, std)
            print(f"Distance model for {cls} (to any object): mean={mean:.2f}, std={std:.2f}")
        else:
            distance_models[cls] = (float('inf'), 0)

    # --- Build spatial occupancy grids per class ---
    # We'll create a grid of size 40x40 (adjustable)
    spatial_grids = {}
    grid_size = 40
    for cls, positions in all_positions_by_class.items():
        if positions:
            # For grid, we need frame dimensions (we'll use the first video's dimensions)
            if frame_width is None or frame_height is None:
                print("Warning: frame dimensions not captured, cannot build spatial grid.")
                continue
            grid = np.zeros((grid_size, grid_size))
            for (x, y) in positions:
                cell_x = int(x * grid_size / frame_width)
                cell_y = int(y * grid_size / frame_height)
                if 0 <= cell_x < grid_size and 0 <= cell_y < grid_size:
                    grid[cell_y, cell_x] += 1
            # Normalize to probability (optional)
            total = np.sum(grid)
            if total > 0:
                grid = grid / total
            spatial_grids[cls] = grid
            print(f"Spatial grid for {cls}: built with {np.sum(grid>0)} occupied cells")

    # --- Save the model ---
    normal_model = {
        'speed_models': speed_models,
        'path_clusters': path_clusters,
        'distance_models': distance_models,
        'spatial_grids': spatial_grids,
        'frame_dimensions': (frame_width, frame_height),
        'grid_size': grid_size
    }
    with open(model_save_path, 'wb') as f:
        pickle.dump(normal_model, f)
    print(f"\nModel saved to {model_save_path}")

if __name__ == '__main__':
    main()
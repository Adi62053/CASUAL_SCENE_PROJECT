import cv2
import numpy as np
import pickle
import os
import sys
import requests
from collections import deque
from ultralytics import YOLO
from sklearn.neighbors import NearestNeighbors
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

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

# ---------- SimpleTracker (with velocity vectors) ----------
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
                    vel = (np.array(p2) - np.array(p1)) / 1.0
                    track['velocities'].append(vel)
                det['track_id'] = best_tid
            else:
                new_id = self.next_id
                self.next_id += 1
                self.tracks[new_id] = {
                    'class': det['class_name'],
                    'positions': deque([self._center(det['bbox'])], maxlen=self.history_len),
                    'bboxes': deque([det['bbox']], maxlen=self.history_len),
                    'speeds': deque(maxlen=self.history_len),
                    'velocities': deque(maxlen=self.history_len),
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

    def get_velocity_vector(self, tid):
        track = self.tracks.get(tid)
        if track and track['velocities']:
            return track['velocities'][-1]
        return np.array([0.0, 0.0])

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

# ---------- Motion analysis helpers ----------
def compute_closing_rate(pos1, vel1, pos2, vel2):
    r = pos2 - pos1
    dist = np.linalg.norm(r)
    if dist < 1e-6:
        return 0.0
    unit_r = r / dist
    relative_vel = vel2 - vel1
    closing_rate = np.dot(relative_vel, unit_r)
    return closing_rate

def trajectory_intersection(pos1, vel1, pos2, vel2, t_horizon=5):
    delta_v = vel1 - vel2
    delta_p = pos2 - pos1
    if np.linalg.norm(delta_v) < 1e-6:
        return False
    t = np.dot(delta_v, delta_p) / np.dot(delta_v, delta_v)
    return 0 <= t <= t_horizon

def detect_impact_optical_flow(prev_gray, gray, bbox):
    flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    x1, y1, x2, y2 = map(int, bbox)
    roi_flow = flow[y1:y2, x1:x2]
    if roi_flow.size == 0:
        return 0.0
    mag = np.sqrt(roi_flow[...,0]**2 + roi_flow[...,1]**2)
    mean_mag = np.mean(mag)
    var_mag = np.var(mag)
    return var_mag / (mean_mag + 1e-6)

# ---------- LLM call ----------
def call_groq(prompt, api_key):
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    data = {
        "model": "llama-3.3-70b-versatile",
        "messages": [
            {"role": "system", "content": "You are an expert in traffic accident analysis. Provide concise, factual explanations."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.7,
        "max_tokens": 500
    }
    try:
        response = requests.post(url, json=data, headers=headers)
        response.raise_for_status()
        result = response.json()
        return result['choices'][0]['message']['content'].strip()
    except Exception as e:
        print(f"Groq API error: {e}")
        if hasattr(e, 'response') and e.response is not None:
            print(f"Response body: {e.response.text}")
        return None

# ---------- Main analysis function ----------
def analyze_video_with_explanation(video_path, model_path='models/learned/improved_normal_model.pkl',
                                   output_video=True, groq_api_key=None, progress_callback=None):
    """
    Process video, detect collisions, and generate explanations using Groq LLM.
    If progress_callback is provided, it will be called with (current_frame, total_frames).
    """
    abs_path = os.path.abspath(video_path)
    print(f"Looking for video at: {abs_path}")
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Video file not found: {abs_path}")

    yolo_model = YOLO('yolov8n.pt')
    detector = AnomalyDetector(model_path)

    cap = cv2.VideoCapture(abs_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {abs_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = None
    if output_video:
        base, ext = os.path.splitext(abs_path)
        out_video = base + "_explained.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(out_video, fourcc, fps, (width, height))

    tracker = SimpleTracker(iou_threshold=0.5, max_age=10, history_len=10)
    frame_idx = 0
    speed_history = {}
    prev_gray = None

    # --- Tuned parameters (less permissive) ---
    DANGEROUS_CLASSES = {'car', 'motorcycle', 'truck', 'bus', 'person', 'bicycle'}
    MIN_SPEED_DROP_RATIO = 0.5        # 50% drop required
    MIN_SPEED_DROP_THRESH = 2.0       # Minimum speed before drop to consider
    MIN_SPEED_AFTER_DROP = 5.0        # Final speed must be very low
    CLOSING_RATE_THRESH = 5.0         # px/frame – stronger approach
    INTERSECTION_HORIZON = 5
    PROXIMITY_DIST = 12               # pixels – stricter proximity
    PROXIMITY_IOU = 0.2
    RELATIVE_DIST = 1.0
    SPEED_ANOMALY_THRESH = 0.9        # higher threshold
    OPTICAL_FLOW_THRESH = 6.0

    # Temporal persistence: require collision to be detected in 3 consecutive frames
    COLLISION_REQUIRED_CONSECUTIVE = 3
    collision_consecutive = 0

    active_event = None
    all_events = []
    event_gap = 10

    print("Processing video...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detection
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

        # Build objects info
        objects_info = []
        for det in tracked:
            tid = det['track_id']
            track = tracker.tracks[tid]
            pos = track['positions'][-1] if track['positions'] else None
            bbox = track['bboxes'][-1] if track['bboxes'] else None
            if pos is not None and bbox is not None:
                objects_info.append((tid, det['class_name'], pos, bbox))

        # Min distances for anomaly scoring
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

        # Compute anomaly scores and speed history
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

        # ----- Collision detection -----
        dangerous_objects = [det for det in tracked if det['class_name'] in DANGEROUS_CLASSES]
        confirmed_ids = set()
        best_pair = None
        best_score = 0

        # Helper for speed drop (with final speed check)
        def has_speed_drop(tid):
            hist = speed_history.get(tid, [])
            if len(hist) >= 3:
                recent = list(hist)[-3:]
                avg_prev = np.mean(recent[:-1]) if len(recent) > 1 else recent[0]
                if avg_prev > MIN_SPEED_DROP_THRESH:
                    if recent[-1] < MIN_SPEED_DROP_RATIO * avg_prev and recent[-1] < MIN_SPEED_AFTER_DROP:
                        return True
            return False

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
                w1 = bbox1[2] - bbox1[0]
                w2 = bbox2[2] - bbox2[0]
                avg_width = (w1 + w2) / 2
                rel_dist = dist / avg_width if avg_width > 0 else 100

                # Quick filter: only consider if they are close enough
                if not (iou > 0.1 or rel_dist < 1.5 or dist < 30):
                    continue

                vel1 = tracker.get_velocity_vector(obj1['track_id'])
                vel2 = tracker.get_velocity_vector(obj2['track_id'])
                closing_rate = compute_closing_rate(pos1, vel1, pos2, vel2)
                moving_toward = closing_rate > CLOSING_RATE_THRESH
                intersect = trajectory_intersection(pos1, vel1, pos2, vel2, INTERSECTION_HORIZON)

                drop1 = has_speed_drop(obj1['track_id'])
                drop2 = has_speed_drop(obj2['track_id'])
                speed_anomaly1 = obj1.get('speed_score', 0)
                speed_anomaly2 = obj2.get('speed_score', 0)

                impact_score = 0.0
                if prev_gray is not None:
                    for bbox in [bbox1, bbox2]:
                        impact_score = max(impact_score, detect_impact_optical_flow(prev_gray, gray, bbox))

                close_proximity = (dist < PROXIMITY_DIST) or (iou > PROXIMITY_IOU) or (rel_dist < RELATIVE_DIST)
                motion_evidence = moving_toward or intersect or (impact_score > OPTICAL_FLOW_THRESH)
                deceleration_evidence = drop1 or drop2 or speed_anomaly1 > SPEED_ANOMALY_THRESH or speed_anomaly2 > SPEED_ANOMALY_THRESH

                if close_proximity and (motion_evidence or deceleration_evidence):
                    confirmed_ids.add(obj1['track_id'])
                    confirmed_ids.add(obj2['track_id'])
                    pair_score = (closing_rate if moving_toward else 0) + (impact_score if impact_score > OPTICAL_FLOW_THRESH else 0) + (1 if drop1 or drop2 else 0)
                    if pair_score > best_score:
                        best_score = pair_score
                        best_pair = (obj1, obj2, dist, iou, rel_dist, closing_rate, intersect, drop1, drop2,
                                     speed_anomaly1, speed_anomaly2, impact_score,
                                     tuple(pos1), tuple(pos2), vel1.copy(), vel2.copy())

        # Determine if a collision is detected in this frame
        current_collision = bool(confirmed_ids)

        # Compute frame severity score for peak frame selection
        frame_severity = 0
        if best_pair:
            (obj1, obj2, dist, iou, rel_dist, closing_rate, intersect, drop1, drop2,
             speed_anomaly1, speed_anomaly2, impact_score, _, _, _, _) = best_pair
            # Higher severity: closer distance, higher IoU, larger speed drops, higher impact
            frame_severity = (1.0 / (dist + 1)) * 20 + (iou * 30) + ((drop1 + drop2) * 15) + impact_score
        else:
            frame_severity = len(confirmed_ids)  # fallback

        # Update consecutive counter
        if current_collision:
            collision_consecutive += 1
        else:
            collision_consecutive = 0

        # Only trigger event if we have enough consecutive frames with collision
        if collision_consecutive >= COLLISION_REQUIRED_CONSECUTIVE:
            # Start or update active event
            if active_event is None:
                # Start event at the first frame that met the consecutive threshold
                active_event = {
                    'start_frame': frame_idx - COLLISION_REQUIRED_CONSECUTIVE + 1,
                    'end_frame': frame_idx,
                    'peak_frame': frame_idx,
                    'peak_severity': frame_severity,
                    'peak_objects': len(confirmed_ids),
                    'involved_ids': confirmed_ids.copy(),
                    'best_pair': best_pair,
                }
            else:
                # Update ongoing event
                active_event['end_frame'] = frame_idx
                # Update peak if current frame severity is higher
                if frame_severity > active_event.get('peak_severity', 0):
                    active_event['peak_frame'] = frame_idx
                    active_event['peak_severity'] = frame_severity
                    active_event['peak_objects'] = len(confirmed_ids)
                    active_event['involved_ids'] = confirmed_ids.copy()
                    active_event['best_pair'] = best_pair
        else:
            # No collision this frame, but if we had an ongoing event, finalize it after a gap
            if active_event is not None:
                if frame_idx - active_event['end_frame'] > event_gap:
                    # Assign event severity (for sorting later)
                    active_event['severity'] = active_event.get('peak_severity', 0)
                    all_events.append(active_event)
                    active_event = None

        # Draw (if output video)
        if output_video and out is not None:
            for det in tracked:
                tid = det['track_id']
                is_collision = tid in confirmed_ids
                color = (0, 0, 255) if is_collision else get_color(det.get('total_score', 0), False)
                bbox = det['bbox']
                cv2.rectangle(frame, (int(bbox[0]), int(bbox[1])),
                              (int(bbox[2]), int(bbox[3])), color, 3)
                label = f"{det['class_name']}_{tid} ({det['confidence']:.2f})"
                if is_collision:
                    label += " COLLISION"
                elif det.get('total_score', 0) >= 0.3:
                    label += f" A:{det['total_score']:.2f}"
                cv2.putText(frame, label, (int(bbox[0]), int(bbox[1])-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            if current_collision:
                cv2.putText(frame, "COLLISION CONFIRMED", (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

            out.write(frame)

        prev_gray = gray
        frame_idx += 1

        # Progress callback
        if progress_callback and frame_idx % 10 == 0:
            progress_callback(frame_idx, total_frames)

    # End of video
    if active_event is not None:
        active_event['severity'] = active_event.get('peak_severity', 0)
        all_events.append(active_event)

    # Sort events by severity (most severe first)
    all_events.sort(key=lambda e: e.get('severity', 0), reverse=True)

    if progress_callback:
        progress_callback(total_frames, total_frames)

    cap.release()
    if out:
        out.release()
        print(f"Annotated video saved to {out_video}")

    if not all_events:
        print("No collision events detected.")
        return []

    # Helper to convert severity to percentage confidence
    def severity_to_confidence(sev):
        if sev <= 0:
            return 0
        # Typical severe collisions get >80% with multiplier 3.0
        conf = min(100, int(sev * 3.0))
        return conf

    # Generate explanations using the stored best_pair
    events_data = []
    for ev in all_events:
        if ev['best_pair'] is None:
            involved_objs = []
            for tid in ev['involved_ids']:
                track = tracker.tracks.get(tid)
                if track:
                    speed_hist = speed_history.get(tid, [])
                    speed = speed_hist[-1] if speed_hist else 0
                    total, s, p, d, z = detector.detect({'class_name': track['class']}, 0)
                    involved_objs.append({
                        'class': track['class'],
                        'track_id': tid,
                        'speed': speed,
                        'speed_score': s,
                        'path_score': p,
                        'dist_score': d,
                        'zone_score': z
                    })
            if len(involved_objs) < 2:
                explanation = "Insufficient data to generate explanation (single object detected)."
                events_data.append({'peak_frame': ev['peak_frame'], 'involved': involved_objs, 'explanation': explanation, 'score': severity_to_confidence(ev.get('severity', 0))})
                continue
            obj1, obj2 = involved_objs[0], involved_objs[1]
            prompt = f"""
A collision occurred between {obj1['class']} {obj1['track_id']} and {obj2['class']} {obj2['track_id']} at frame {ev['peak_frame']}.
Before the collision:
- {obj1['class']} was moving at {obj1['speed']:.1f} px/frame, with a speed anomaly score of {obj1['speed_score']:.2f}.
- {obj2['class']} was moving at {obj2['speed']:.2f} px/frame, with a speed anomaly score of {obj2['speed_score']:.2f}.
Based on this information, explain the likely cause of the accident and what the driver should have done to avoid it.
"""
        else:
            (obj1, obj2, dist, iou, rel_dist, closing_rate, intersect, drop1, drop2,
             speed_anomaly1, speed_anomaly2, impact_score,
             pos1, pos2, vel1, vel2) = ev['best_pair']
            speed1 = obj1['speed']
            speed2 = obj2['speed']

            def get_drop_percent(tid):
                hist = speed_history.get(tid, [])
                if len(hist) >= 3:
                    recent = list(hist)[-3:]
                    prev_avg = np.mean(recent[:-1])
                    if prev_avg > 0:
                        return max(0, (prev_avg - recent[-1]) / prev_avg)
                return 0.0
            drop_percent1 = get_drop_percent(obj1['track_id'])
            drop_percent2 = get_drop_percent(obj2['track_id'])

            def direction(vel):
                if np.linalg.norm(vel) < 1:
                    return "stationary"
                angle = np.arctan2(vel[1], vel[0]) * 180 / np.pi
                if -45 <= angle < 45:
                    return "moving right"
                elif 45 <= angle < 135:
                    return "moving up"
                elif -135 <= angle < -45:
                    return "moving down"
                else:
                    return "moving left"
            dir1 = direction(vel1)
            dir2 = direction(vel2)
            side1 = "left side" if pos1[0] < pos2[0] else "right side"
            side2 = "right side" if pos1[0] < pos2[0] else "left side"

            prompt = f"""
You are an expert traffic accident analyst. Based on the following data, reconstruct what likely happened just before and during the collision. Provide a clear, human‑readable explanation. Use the numbers to support your reasoning, but keep it natural.

Event details:
- {obj1['class_name']} (ID {obj1['track_id']}) was at position ({pos1[0]:.0f}, {pos1[1]:.0f}) and was {dir1} ({vel1[0]:.1f}, {vel1[1]:.1f} px/frame). Speed anomaly score: {obj1['speed_score']:.2f} (0 = normal, 1 = highly unusual).
- {obj2['class_name']} (ID {obj2['track_id']}) was at position ({pos2[0]:.0f}, {pos2[1]:.0f}) and was {dir2} ({vel2[0]:.1f}, {vel2[1]:.1f} px/frame). Speed anomaly score: {obj2['speed_score']:.2f}.
- {obj1['class_name']} was on the {side1} relative to {obj2['class_name']}.
- Their centers were {dist:.0f} pixels apart (IoU {iou:.2f}), and they were approaching each other with a closing rate of {closing_rate:.1f} px/frame (positive = moving toward each other).
- Their predicted trajectories intersected? {intersect}
At impact:
- {obj1['class_name']} experienced a speed drop of {drop_percent1:.1%}; {obj2['class_name']} dropped by {drop_percent2:.1%}.
- A sudden spike in motion was detected (optical flow impact score {impact_score:.2f}, higher means a sharp impact).

Now, write a short explanation (3‑5 sentences) that:
1. Describes the likely sequence of events (e.g., who was moving, from which side, any unexpected actions).
2. Identifies the most likely cause (e.g., failure to yield, sudden lane change, tailgating, etc.).
3. Suggests what each driver could have done to avoid the accident.
4. Give explanation point wise so it is well organised.
5. Always give point wise explanation in easy english language.

Use a natural, conversational tone.
"""
        if groq_api_key:
            explanation = call_groq(prompt, groq_api_key)
            if explanation is None:
                explanation = "LLM explanation unavailable. Use template: The collision was likely due to insufficient braking distance or failure to yield."
        else:
            explanation = "LLM not configured. Use template: The collision was likely due to insufficient braking distance or failure to yield."

        # Compute confidence percentage from severity
        confidence = severity_to_confidence(ev.get('severity', ev.get('peak_severity', 0)))

        events_data.append({
            'peak_frame': ev['peak_frame'],
            'involved': [{'class': obj1['class_name'], 'track_id': obj1['track_id'], 'speed': obj1['speed']},
                         {'class': obj2['class_name'], 'track_id': obj2['track_id'], 'speed': obj2['speed']}] if ev['best_pair'] else involved_objs,
            'explanation': explanation,
            'score': confidence
        })

    return events_data

if __name__ == "__main__":
    # Load environment variables
    load_dotenv()
    
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
    else:
        video_path = input("Enter video path: ").strip()

    # Get API key from environment variable (no hardcoded fallback)
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        print("❌ GROQ_API_KEY not found. Please set it in a .env file.")
        sys.exit(1)
    
    events = analyze_video_with_explanation(video_path, groq_api_key=api_key)
    for i, ev in enumerate(events):
        print(f"\n--- Event {i+1} ---")
        print(f"Peak frame: {ev['peak_frame']}")
        print(f"Explanation: {ev['explanation']}")
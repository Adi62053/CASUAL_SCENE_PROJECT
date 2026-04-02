import cv2
import numpy as np
import os
from collections import defaultdict
from ultralytics import YOLO

class SimpleTracker:
    def __init__(self, iou_threshold=0.5, max_age=10):
        self.tracks = {}          # track_id -> {class, positions, bboxes, last_frame, speeds}
        self.next_id = 0
        self.iou_threshold = iou_threshold
        self.max_age = max_age

    def compute_iou(self, box1, box2):
        # boxes in [x1, y1, x2, y2]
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
        # detections: list of dicts with 'bbox', 'class_name', 'confidence'
        # Mark all existing tracks as potentially unmatched
        for tid in self.tracks:
            self.tracks[tid]['matched'] = False

        # For each detection, find best matching track
        for det in detections:
            best_iou = 0
            best_tid = None
            for tid, track in self.tracks.items():
                # skip if track is too old or different class (optional)
                if frame_idx - track['last_frame'] > self.max_age:
                    continue
                if track['class'] != det['class_name']:
                    continue
                iou = self.compute_iou(track['bboxes'][-1], det['bbox'])
                if iou > best_iou:
                    best_iou = iou
                    best_tid = tid
            if best_iou >= self.iou_threshold:
                # Update existing track
                track = self.tracks[best_tid]
                track['positions'].append(self._center(det['bbox']))
                track['bboxes'].append(det['bbox'])
                track['last_frame'] = frame_idx
                track['matched'] = True
                # Compute speed (pixels per frame) between last two positions
                if len(track['positions']) >= 2:
                    p1 = track['positions'][-2]
                    p2 = track['positions'][-1]
                    speed = np.linalg.norm(np.array(p2) - np.array(p1))
                    track['speeds'].append(speed)
                # Update detection with track_id
                det['track_id'] = best_tid
            else:
                # No match -> new track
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

        # Remove tracks that have not been matched for too long
        to_remove = [tid for tid, track in self.tracks.items() 
                     if not track.get('matched', False) and 
                     frame_idx - track['last_frame'] > self.max_age]
        for tid in to_remove:
            del self.tracks[tid]

        return detections

    def _center(self, bbox):
        return ((bbox[0]+bbox[2])/2, (bbox[1]+bbox[3])/2)

def draw_trails(frame, track, color, trail_length=20):
    """Draw the trail of a track on the frame."""
    positions = track['positions']
    if len(positions) < 2:
        return
    # Use last 'trail_length' positions
    pts = positions[-trail_length:]
    for i in range(1, len(pts)):
        pt1 = (int(pts[i-1][0]), int(pts[i-1][1]))
        pt2 = (int(pts[i][0]), int(pts[i][1]))
        cv2.line(frame, pt1, pt2, color, 2)

def get_color(track_id):
    # Generate a consistent color per track_id
    np.random.seed(track_id)
    return (int(np.random.randint(0,255)), 
            int(np.random.randint(0,255)), 
            int(np.random.randint(0,255)))

def main():
    # Model
    model = YOLO('yolov8n.pt')

    # Video
    video_path = os.path.join('data', 'train', 'normal car on highway video 19sec.mp4')
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Could not open video")
        return

    # Tracker
    tracker = SimpleTracker(iou_threshold=0.5, max_age=10)

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run detection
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

        # Draw bounding boxes, IDs, and trails
        for det in tracked:
            track_id = det['track_id']
            color = get_color(track_id)
            bbox = det['bbox']
            cv2.rectangle(frame, (int(bbox[0]), int(bbox[1])), 
                         (int(bbox[2]), int(bbox[3])), color, 2)
            label = f"{det['class_name']}_{track_id} ({det['confidence']:.2f})"
            cv2.putText(frame, label, (int(bbox[0]), int(bbox[1])-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            # Draw trail
            track = tracker.tracks[track_id]
            draw_trails(frame, track, color, trail_length=20)

        cv2.imshow('Tracking', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
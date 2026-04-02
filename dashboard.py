import streamlit as st
import cv2
import os
import tempfile
import shutil
import time
from pathlib import Path
from dotenv import load_dotenv
from collision_explanation import analyze_video_with_explanation

# Load environment variables from .env file
load_dotenv()

st.set_page_config(page_title="Causal Scene Understanding Dashboard", layout="wide")

st.markdown("""
    <style>
        .stVideo video { max-width: 100% !important; height: auto !important; }
        .explanation-box {
            background-color: #f0f2f6;
            padding: 15px;
            border-radius: 10px;
            color: #000000;
            font-family: sans-serif;
            word-wrap: break-word;
        }
        .debug-info {
            background-color: #e8f4f8;
            padding: 10px;
            border-radius: 5px;
            font-family: monospace;
            font-size: 0.8em;
            margin: 10px 0;
            color: #000000;
        }
    </style>
""", unsafe_allow_html=True)

st.title("🚗 Self‑Supervised Causal Scene Understanding with llm")
st.markdown("Detect, explain, and visualize traffic collisions using self‑supervised learning and causal reasoning.")

st.sidebar.header("Settings")
video_source = st.sidebar.radio("Select video source", ["Upload new video", "Use test video"])
video_path = None

if video_source == "Upload new video":
    uploaded_file = st.sidebar.file_uploader("Upload a video", type=["mp4", "avi", "mov"])
    if uploaded_file:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(uploaded_file.read())
        video_path = tfile.name
        st.sidebar.success(f"Uploaded: {uploaded_file.name}")
else:
    test_videos_dir = Path("data/test")
    if test_videos_dir.exists():
        test_videos = [f.name for f in test_videos_dir.glob("*.mp4") if "explained" not in f.name]
        if test_videos:
            selected_test = st.sidebar.selectbox("Select test video", test_videos)
            video_path = str(test_videos_dir / selected_test)
        else:
            st.sidebar.warning("No test videos found")
    else:
        st.sidebar.warning("data/test/ not found")

model_path = st.sidebar.text_input("Normal model path", "models/learned/improved_normal_model.pkl")
output_dir = st.sidebar.text_input("Output directory", "outputs")
process_button = st.sidebar.button("Process Video", type="primary")

# Session state
if 'processed' not in st.session_state:
    st.session_state.processed = False
if 'events' not in st.session_state:
    st.session_state.events = []
if 'explanation' not in st.session_state:
    st.session_state.explanation = ""
if 'peak_frame' not in st.session_state:
    st.session_state.peak_frame = None
if 'annotated_video_path' not in st.session_state:
    st.session_state.annotated_video_path = None
if 'collision_frame_img' not in st.session_state:
    st.session_state.collision_frame_img = None

def extract_frame(video_path, frame_number):
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ret, frame = cap.read()
    cap.release()
    if ret:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return None

# Create placeholders for videos
col1, col2 = st.columns(2)
with col1:
    st.subheader("Original Video")
    original_placeholder = st.empty()
    if video_path and os.path.exists(video_path):
        original_placeholder.video(video_path, format="video/mp4")
    else:
        original_placeholder.info("No video selected.")

with col2:
    st.subheader("Annotated Video")
    annotated_placeholder = st.empty()
    if st.session_state.annotated_video_path and os.path.exists(st.session_state.annotated_video_path):
        clean_path = st.session_state.annotated_video_path.replace("\\", "/")
        annotated_placeholder.video(clean_path, format="video/mp4")
        st.markdown(f"<div class='debug-info'>✓ Displaying: {clean_path}</div>", unsafe_allow_html=True)
    else:
        annotated_placeholder.info("Annotated video will appear after processing.")

if process_button and video_path:
    progress_bar = st.progress(0)
    status_text = st.empty()

    def update_progress(current, total):
        percent = int(current / total * 100)
        progress_bar.progress(percent)
        status_text.text(f"Processing... {percent}%")

    try:
        # Get API key from environment variable (no hardcoded fallback)
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            st.error("❌ GROQ_API_KEY not found. Please set it in a .env file.")
            st.stop()

        events = analyze_video_with_explanation(
            video_path,
            model_path=model_path,
            output_video=True,
            groq_api_key=api_key,
            progress_callback=update_progress
        )

        st.session_state.events = events
        if events:
            ev = events[0]
            st.session_state.explanation = ev['explanation']
            st.session_state.peak_frame = ev['peak_frame']
            st.session_state.involved_objects = ev['involved']
        else:
            st.session_state.explanation = "No collision detected."
            st.session_state.peak_frame = None
            st.session_state.collision_frame_img = None

        # Determine annotated video path
        base, ext = os.path.splitext(video_path)
        temp_annotated = base + "_explained.mp4"
        temp_annotated = os.path.abspath(temp_annotated)

        if os.path.exists(temp_annotated):
            if video_source == "Upload new video":
                os.makedirs(output_dir, exist_ok=True)
                original_filename = os.path.basename(video_path)
                permanent_path = os.path.join(output_dir, f"annotated_{original_filename}")
                shutil.copy2(temp_annotated, permanent_path)
                time.sleep(0.5)
                st.session_state.annotated_video_path = permanent_path
            else:
                st.session_state.annotated_video_path = temp_annotated

            # Update the annotated video placeholder
            clean_path = st.session_state.annotated_video_path.replace("\\", "/")
            annotated_placeholder.video(clean_path, format="video/mp4")
            st.markdown(f"<div class='debug-info'>✅ Annotated video ready: {clean_path}</div>", unsafe_allow_html=True)
        else:
            st.error(f"Annotated video not found at {temp_annotated}")
            st.session_state.annotated_video_path = None

        # Extract collision frame
        if events and st.session_state.annotated_video_path and st.session_state.peak_frame:
            img = extract_frame(st.session_state.annotated_video_path, st.session_state.peak_frame)
            if img is not None:
                st.session_state.collision_frame_img = img

        st.session_state.processed = True
        st.rerun()

    except Exception as e:
        st.error(f"Processing failed: {e}")
    finally:
        progress_bar.empty()
        status_text.empty()

# Results section
if st.session_state.processed:
    st.markdown("---")
    st.subheader("Results")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Collision Frame")
        if st.session_state.collision_frame_img is not None:
            st.image(st.session_state.collision_frame_img, caption=f"Frame {st.session_state.peak_frame}", width=400)
        else:
            st.info("No collision frame extracted.")
    with col2:
        st.markdown("### 🔍 Analysis")
        if st.session_state.events:
            ev = st.session_state.events[0]
            st.write(f"**Peak frame:** {ev['peak_frame']}")
            st.write(f"**Involved objects:** {', '.join([f'{obj['class']} (ID {obj['track_id']})' for obj in ev['involved']])}")
            st.write(f"**Collision confidence:** {ev['score']}%")
            st.markdown("### 📝 Explanation")
            st.markdown(f"<div class='explanation-box'>{ev['explanation']}</div>", unsafe_allow_html=True)
        else:
            st.info("No collision detected in this video.")

    with st.expander("📊 Project Details & Methodology"):
        st.markdown("""
        ### 🧠 Self‑Supervised Learning
        - **Training videos:** 15 normal traffic videos (cars, trucks, buses) with no accidents.
        - **Learned patterns:** Speed distributions, path clusters, inter‑object distance distributions, spatial occupancy grids per object class.
        - **Model saved as:** `models/learned/improved_normal_model.pkl`

        ### 🔍 Anomaly Detection Pipeline
        1. **Object Detection:** YOLOv8 (trained on COCO) – detects cars, motorcycles, trucks, buses, persons, bicycles.
        2. **Tracking:** IoU‑based tracker with velocity history.
        3. **Anomaly Scoring per object:**
           - Speed anomaly (deviation from normal speed distribution)
           - Path anomaly (distance from normal trajectory clusters)
           - Distance anomaly (unusually close to other objects)
           - Zone anomaly (unusual spatial location)
        4. **Frame‑level scoring** based on the maximum of the above.

        ### 💥 Collision Detection Enhancements
        - **Relative motion direction:** Closing rate > 5 px/frame to detect approaching vehicles.
        - **Trajectory intersection prediction:** If paths intersect within 5 frames, collision likely.
        - **Speed drop detection:** 50% drop in speed over 3 frames and final speed < 5 px/frame.
        - **Optical flow impact detection:** Sudden variance spike in bounding box region.
        - **Strict proximity criteria:** Center distance < 12 px **or** IoU > 0.2 **or** relative distance (distance/avg width) < 1.0.
        - **Collision confirmed** when close proximity **and** (motion evidence OR deceleration evidence) **for at least 3 consecutive frames**.

        ### 🧠 Causal Explanation (LLM)
        - Extracted features: speeds, speed anomaly scores, closing rate, trajectory intersection, speed drop percentages, optical flow impact score.
        - Prompt engineered to ask the LLM to reconstruct the event, identify cause, and suggest avoidance.
        - Model used: `llama-3.3-70b-versatile` (free via Groq API).

        ### 🎯 Accuracy & Performance
        - **Collision detection** correctly identifies actual collisions in test videos (ground truth verified).
        - **False positives** minimized by stricter thresholds and temporal persistence.
        - **Confidence score** is the severity‑based percentage (0–100%).
        """)

st.sidebar.markdown("---")
st.sidebar.markdown("**Note:** The model is trained only on normal videos. Anomalies are detected by deviation from learned patterns.")
st.sidebar.markdown("**Collision detection** uses speed drop, closing rate, trajectory intersection, and optical flow.")
st.sidebar.markdown("**LLM explanations** require a Groq API key (set as environment variable GROQ_API_KEY).")
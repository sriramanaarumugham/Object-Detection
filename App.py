import streamlit as st
import cv2
from ultralytics import YOLO
import time
from datetime import datetime

st.set_page_config(page_title="YOLOv10 Webcam Detection", layout="wide")
st.title("YOLOv10 Real-Time Webcam Detection")

@st.cache_resource
def load_model(model_name):
    return YOLO(model_name)

if 'running' not in st.session_state:
    st.session_state.running = False

st.sidebar.header("Settings")
model_choice = st.sidebar.selectbox("Model", ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"], index=0)
model = load_model(model_choice)

conf_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.25, 0.05)
iou_threshold = st.sidebar.slider("IOU Threshold", 0.0, 1.0, 0.45, 0.05)
img_size = st.sidebar.selectbox("Image Size", [320, 416, 640], index=1)

class_names = list(model.names.values())
selected_classes = st.sidebar.multiselect("Filter Classes", class_names, default=[])

save_detection = st.sidebar.checkbox("Enable Save Detection")

col1, col2 = st.columns(2)
with col1:
    if st.button("Start Webcam", disabled=st.session_state.running):
        st.session_state.running = True
with col2:
    if st.button("Stop Webcam", disabled=not st.session_state.running):
        st.session_state.running = False

frame_window = st.empty()
fps_text = st.empty()
status_text = st.empty()

if st.session_state.running:
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        st.error("Cannot access webcam")
        st.session_state.running = False
    else:
        prev_time = time.time()
        frame_count = 0
        
        while st.session_state.running:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.resize(frame, (img_size, img_size))
            results = model.predict(frame, conf=conf_threshold, iou=iou_threshold, verbose=False)
            
            if selected_classes:
                class_ids = [list(model.names.keys())[list(model.names.values()).index(c)] for c in selected_classes]
                boxes = results[0].boxes
                mask = sum([boxes.cls == cid for cid in class_ids]) > 0
                results[0].boxes = boxes[mask]
            
            annotated_frame = results[0].plot()
            annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            
            frame_count += 1
            if frame_count % 2 == 0:
                curr_time = time.time()
                fps = 2 / (curr_time - prev_time)
                prev_time = curr_time
                frame_window.image(annotated_frame, channels="RGB", use_container_width=True)
                fps_text.metric("FPS", f"{fps:.1f}")
            
            if save_detection and len(results[0].boxes) > 0:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                cv2.imwrite(f"detection_{timestamp}.jpg", cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR))
                status_text.success(f"Saved: detection_{timestamp}.jpg")
        
        cap.release()
        status_text.success("Webcam Off")



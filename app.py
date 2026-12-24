import av
import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from detector import FaceAnalyzer, draw

st.set_page_config(page_title="AI Face, Age & Gender Detector", page_icon="🧑", layout="centered")


@st.cache_resource
def load_analyzer():
    return FaceAnalyzer()


def ice_servers():
    servers = [{"urls": ["stun:stun.l.google.com:19302"]}]
    try:  # optional TURN server, set in Streamlit "Secrets"
        servers.append({
            "urls": [st.secrets["TURN_URL"]],
            "username": st.secrets["TURN_USERNAME"],
            "credential": st.secrets["TURN_CREDENTIAL"],
        })
    except Exception:
        pass
    return servers


def show_results(file, min_score):
    photo = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    image = cv2.cvtColor(np.array(photo), cv2.COLOR_RGB2BGR)
    image, results = analyzer.analyze(image, min_score)
    output = draw(image, results)
    st.image(cv2.cvtColor(output, cv2.COLOR_BGR2RGB), width="stretch")

    if not results:
        st.warning("No face found. Try a clearer, front-facing photo or lower the sensitivity slider.")
        return

    st.success(f"Faces detected: {len(results)}")
    st.table([
        {
            "Face": i,
            "Gender": r["gender"],
            "Age group": r["age"],
            "Age confidence": f'{r["age_confidence"]:.0%}',
            "Gender confidence": f'{r["gender_confidence"]:.0%}',
        }
        for i, r in enumerate(results, 1)
    ])
    ok, png = cv2.imencode(".png", output)
    if ok:
        st.download_button("Download result", png.tobytes(), "result.png", "image/png")


analyzer = load_analyzer()

st.title("🧑 AI Face, Age & Gender Detector")
st.caption("Age and gender are AI estimates and can be wrong. Photos are processed in memory and not saved.")

min_score = st.sidebar.slider("Face detection threshold", 0.3, 0.95, 0.7, 0.05,
                              help="Lower value finds more faces, but may give false detections.")

upload_tab, live_tab, snap_tab = st.tabs(["📁 Upload Photo", "🎥 Live Camera", "📸 Take Photo"])

with upload_tab:
    file = st.file_uploader("Choose a photo", type=["jpg", "jpeg", "png", "webp"])
    if file:
        show_results(file, min_score)

with live_tab:
    st.write("Press **START** and allow camera access.")

    def process(frame):
        image = frame.to_ndarray(format="bgr24")
        image, results = analyzer.analyze(image, min_score)
        return av.VideoFrame.from_ndarray(draw(image, results), format="bgr24")

    webrtc_streamer(
        key="live",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration={"iceServers": ice_servers()},
        video_frame_callback=process,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )
    st.info("If the video does not start on your network, use the 'Take Photo' tab.")

with snap_tab:
    if st.toggle("Turn camera on"):
        snapshot = st.camera_input("Take a photo")
        if snapshot:
            show_results(snapshot, min_score)

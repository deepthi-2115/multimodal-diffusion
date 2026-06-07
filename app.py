import streamlit as st

st.set_page_config(
    page_title="Multimodal Diffusion Studio",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a research-grade look
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');

    /* Global Typography & Background */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif !important;
    }
    
    .stApp {
        background: radial-gradient(circle at top left, #0f172a, #020617 80%);
        color: #f8fafc;
    }

    /* Typography Polish */
    h1, h2, h3, h4 {
        letter-spacing: -0.02em;
    }
    
    /* Main App Titles */
    .main-title {
        font-family: 'Outfit', sans-serif;
        font-weight: 800;
        font-size: 4rem;
        background: linear-gradient(135deg, #38bdf8 0%, #818cf8 50%, #c084fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
        animation: gradient-shift 8s ease infinite;
        background-size: 200% 200%;
    }
    
    @keyframes gradient-shift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    .sub-title {
        color: #94a3b8;
        font-size: 1.3rem;
        font-weight: 300;
        margin-bottom: 3rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        padding-bottom: 1rem;
    }

    /* Sidebar Glassmorphism */
    [data-testid="stSidebar"] {
        background: rgba(15, 23, 42, 0.6) !important;
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border-right: 1px solid rgba(255,255,255,0.05);
    }
    
    /* Native Streamlit Element Enhancements */
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #4f46e5 0%, #9333ea 100%); /* Darker indigo to purple for higher contrast */
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 0 4px 15px -3px rgba(147, 51, 234, 0.4);
    }
    .stButton > button p {
        color: #ffffff !important; /* Force pure white text */
        font-weight: 800 !important; /* Extra bold text for readability */
        font-size: 1.1rem !important;
        text-shadow: 0 1px 2px rgba(0, 0, 0, 0.2); /* Add shadow for extra contrast */
        margin: 0;
    }
    .stButton > button:hover {
        transform: translateY(-2px) scale(1.02);
        box-shadow: 0 10px 25px -5px rgba(147, 51, 234, 0.6);
        border: none;
    }
    .stButton > button:active {
        transform: translateY(1px) scale(0.98);
    }

    /* File Uploader Box */
    [data-testid="stFileUploadDropzone"] {
        background: rgba(255, 255, 255, 0.03);
        border: 2px dashed rgba(56, 189, 248, 0.4);
        border-radius: 16px;
        transition: all 0.3s ease;
    }
    [data-testid="stFileUploadDropzone"]:hover {
        background: rgba(56, 189, 248, 0.05);
        border-color: rgba(56, 189, 248, 0.8);
    }

    /* Metric Cards */
    [data-testid="stMetricValue"] {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #4ade80, #3b82f6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    /* Info Boxes */
    div[data-testid="stAlert"] {
        background: rgba(56, 189, 248, 0.1);
        border: 1px solid rgba(56, 189, 248, 0.2);
        border-radius: 12px;
        backdrop-filter: blur(8px);
        color: #e0f2fe;
    }
    
    /* Images / Charts Hover effect */
    [data-testid="stImage"] img, .stPlotlyChart {
        border-radius: 12px;
        transition: transform 0.4s ease, box-shadow 0.4s ease;
    }
    [data-testid="stImage"] img:hover {
        transform: scale(1.02);
        box-shadow: 0 10px 30px -10px rgba(0,0,0,0.5);
    }
    
    /* General module/container styling */
    .block-container {
        padding-top: 3rem !important;
    }
    
    /* Hide top header bar of Streamlit */
    header[data-testid="stHeader"] {
        background: transparent;
    }
</style>
""", unsafe_allow_html=True)

from modules.image_module import render_image_module
from modules.audio_module import render_audio_module
from modules.video_module import render_video_module
from modules.text_module import render_text_module
from modules.explain_module import render_explain_module

def main():
    st.sidebar.markdown("<h2 style='text-align: center; color: #38BDF8;'>Diffusion Studio</h2>", unsafe_allow_html=True)
    st.sidebar.markdown("---")
    
    app_mode = st.sidebar.radio(
        "Select Modality",
        ["🖼️ Image Diffusion", "🎵 Audio Diffusion", "🎞️ Video Diffusion", "📝 Text & Story Diffusion", "🧠 How Diffusion Works"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.info("This application demonstrates forward and reverse diffusion processes across multiple modalities using PyTorch and Hugging Face.")
    
    st.markdown("<h1 class='main-title'>Multimodal Diffusion Studio</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-title'>Explore generative AI from the inside out.</p>", unsafe_allow_html=True)
    
    if app_mode == "🖼️ Image Diffusion":
        render_image_module()
    elif app_mode == "🎵 Audio Diffusion":
        render_audio_module()
    elif app_mode == "🎞️ Video Diffusion":
        render_video_module()
    elif app_mode == "📝 Text & Story Diffusion":
        render_text_module()
    elif app_mode == "🧠 How Diffusion Works":
        render_explain_module()

if __name__ == "__main__":
    main()

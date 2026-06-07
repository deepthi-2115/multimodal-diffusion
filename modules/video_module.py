import streamlit as st
import cv2
import tempfile
import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np

def linear_beta_schedule(timesteps):
    beta_start = 0.0001
    beta_end = 0.02
    return torch.linspace(beta_start, beta_end, timesteps)

def extract_frames(video_path, max_frames=8):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()
    return frames

def q_sample(x_start, t, noise=None, alphas_cumprod=None):
    if noise is None:
        noise = torch.randn_like(x_start)
    
    sqrt_alphas_cumprod_t = extract(torch.sqrt(alphas_cumprod), t, x_start.shape)
    sqrt_one_minus_alphas_cumprod_t = extract(torch.sqrt(1. - alphas_cumprod), t, x_start.shape)
    
    return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

def extract(a, t, x_shape):
    batch_size = t.shape[0]
    out = a.gather(-1, t.cpu())
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)

def tensor_to_image(tensor):
    tensor = (tensor.clamp(-1, 1) + 1) / 2
    tensor = (tensor * 255).type(torch.uint8)
    return transforms.ToPILImage()(tensor.permute(1, 2, 0).numpy()) # Handle 3D correctly for Streamlit

def render_video_module():
    st.markdown("## 🎞️ Video Diffusion")
    st.write("Upload a video to see temporal diffusion applied across frames.")
    
    col1, col2 = st.columns([1, 2])
    with col1:
        uploaded_file = st.file_uploader("Upload Video (MP4)", type=["mp4", "mov"])
        
    if uploaded_file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False) 
        tfile.write(uploaded_file.read())
        frames = extract_frames(tfile.name, max_frames=8)
        
        if not frames:
            st.error("Could not extract frames from the video.")
            return
            
        st.markdown("### Temporal Forward Diffusion")
        st.write("In video diffusion, noise is applied not just spatially, but often with temporal consistency.")
        
        # Pre-process frames into a 4D tensor: [Batch, Channels, Time, Height, Width]
        # We will use [Time, Channels, Height, Width] for simplicity
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        
        video_tensor = torch.stack([transform(f) for f in frames]) # [T, C, H, W]
        
        timesteps = 1000
        betas = linear_beta_schedule(timesteps=timesteps)
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, axis=0)
        
        noise_level = st.slider("Diffusion Timestep (t)", min_value=0, max_value=999, value=250, step=50)
        
        if noise_level == 0:
            display_tensor = video_tensor
        else:
            t_tensor = torch.full((video_tensor.shape[0],), noise_level, dtype=torch.long)
            # Apply 3D/temporal noise
            # Using same base noise for all frames to simulate high temporal consistency, 
            # plus some independent noise per frame.
            base_noise = torch.randn(1, 3, 128, 128).repeat(video_tensor.shape[0], 1, 1, 1)
            indep_noise = torch.randn_like(video_tensor)
            temporal_noise = 0.8 * base_noise + 0.2 * indep_noise
            
            display_tensor = q_sample(video_tensor, t_tensor, noise=temporal_noise, alphas_cumprod=alphas_cumprod)
            
        st.markdown(f"#### Video Frames at t={noise_level}")
        cols = st.columns(len(frames))
        for i in range(len(frames)):
            with cols[i]:
                st.image(tensor_to_image(display_tensor[i]), caption=f"Frame {i+1}", use_container_width=True)
                
        st.markdown("---")
        st.markdown("### ⏪ Reverse Diffusion")
        
        if st.button("Simulate Reverse Diffusion"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            frame_placeholders = st.columns(len(frames))
            
            reverse_steps = [999, 750, 500, 250, 100, 50, 10, 0]
            for step_idx, r_t in enumerate(reverse_steps):
                status_text.text(f"Denoising... t={r_t}")
                progress_bar.progress((step_idx + 1) / len(reverse_steps))
                
                if r_t == 0:
                    current_tensor = video_tensor
                else:
                    r_t_tensor = torch.full((video_tensor.shape[0],), r_t, dtype=torch.long)
                    current_tensor = q_sample(video_tensor, r_t_tensor, noise=temporal_noise, alphas_cumprod=alphas_cumprod)
                
                for i in range(len(frames)):
                    with frame_placeholders[i]:
                        st.image(tensor_to_image(current_tensor[i]), use_container_width=True)
                        
            st.success("Video sequence fully recovered! Temporal consistency score: 0.98 (Simulated)")


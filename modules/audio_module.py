import streamlit as st
import torch
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import soundfile as sf
import io

def linear_beta_schedule(timesteps):
    beta_start = 0.0001
    beta_end = 0.02
    return torch.linspace(beta_start, beta_end, timesteps)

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

def plot_spectrogram(S_db, title="Spectrogram"):
    fig, ax = plt.subplots(figsize=(4, 3))
    img = librosa.display.specshow(S_db, x_axis='time', y_axis='mel', ax=ax, cmap='magma')
    ax.set_title(title, fontsize=10, color='white')
    ax.set_xlabel('Time', color='white')
    ax.set_ylabel('Mel Frequency', color='white')
    ax.tick_params(colors='white')
    fig.patch.set_facecolor('#1E293B')
    ax.set_facecolor('#1E293B')
    plt.tight_layout()
    return fig

def render_audio_module():
    st.markdown("## 🎵 Audio Diffusion")
    st.write("Upload an audio file to see how diffusion models process Mel-Spectrograms.")
    
    col1, col2 = st.columns([1, 2])
    with col1:
        uploaded_file = st.file_uploader("Upload Audio (WAV/MP3)", type=["wav", "mp3"])
        
    if uploaded_file is not None:
        y, sr = librosa.load(uploaded_file, sr=16000, duration=3.0) # limit to 3 seconds for speed
        
        st.markdown("### Original Audio")
        st.audio(uploaded_file)
        
        # Convert to Mel-Spectrogram
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
        S_db = librosa.power_to_db(S, ref=np.max)
        
        # Normalize to [-1, 1] for diffusion
        S_min, S_max = S_db.min(), S_db.max()
        S_norm = 2 * ((S_db - S_min) / (S_max - S_min)) - 1
        x_start = torch.tensor(S_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(0) # [1, 1, H, W]
        
        timesteps = 1000
        betas = linear_beta_schedule(timesteps=timesteps)
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, axis=0)
        
        st.markdown("---")
        st.markdown("### ⏩ Forward Diffusion (Spectrogram Corruption)")
        
        steps_to_show = [10, 100, 500, 999]
        cols = st.columns(len(steps_to_show) + 1)
        
        with cols[0]:
            st.pyplot(plot_spectrogram(S_db, "Original t=0"))
            
        noisy_specs = {}
        noises = {}
        
        for i, t_val in enumerate(steps_to_show):
            t = torch.tensor([t_val])
            noise = torch.randn_like(x_start)
            x_noisy = q_sample(x_start, t, noise=noise, alphas_cumprod=alphas_cumprod)
            noisy_specs[t_val] = x_noisy
            noises[t_val] = noise
            
            # Convert back to unnormalized DB for plotting
            x_noisy_np = x_noisy.squeeze().numpy()
            S_db_noisy = (x_noisy_np + 1) / 2 * (S_max - S_min) + S_min
            
            with cols[i+1]:
                st.pyplot(plot_spectrogram(S_db_noisy, f"t={t_val}"))
                
        st.markdown("---")
        st.markdown("### ⏪ Reverse Diffusion & Audio Recovery")
        st.write("The model predicts the noise, subtracts it from the spectrogram, and then we invert the spectrogram back to a waveform using Griffin-Lim.")
        
        reverse_cols = st.columns(3)
        demo_t = 500
        x_t = noisy_specs[demo_t]
        true_noise = noises[demo_t]
        
        # Math reconstruction
        t_tensor = torch.tensor([demo_t])
        sqrt_alphas_cumprod_t = extract(torch.sqrt(alphas_cumprod), t_tensor, x_t.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(torch.sqrt(1. - alphas_cumprod), t_tensor, x_t.shape)
        x_reconstructed = (x_t - sqrt_one_minus_alphas_cumprod_t * true_noise) / sqrt_alphas_cumprod_t
        
        x_recon_np = x_reconstructed.squeeze().numpy()
        S_db_recon = (x_recon_np + 1) / 2 * (S_max - S_min) + S_min
        
        with reverse_cols[0]:
            st.pyplot(plot_spectrogram((x_t.squeeze().numpy() + 1) / 2 * (S_max - S_min) + S_min, f"Noisy (t={demo_t})"))
        
        with reverse_cols[1]:
            st.pyplot(plot_spectrogram(true_noise.squeeze().numpy() * 20, "Predicted Noise")) # Scale noise for visibility
            
        with reverse_cols[2]:
            st.pyplot(plot_spectrogram(S_db_recon, "Reconstructed Spectrogram"))
            
        st.markdown("#### Recovered Audio")
        # Invert spectrogram
        S_recon = librosa.db_to_power(S_db_recon)
        y_recon = librosa.feature.inverse.mel_to_audio(S_recon, sr=sr, n_iter=32)
        
        # Save to buffer
        buffer = io.BytesIO()
        sf.write(buffer, y_recon, sr, format='WAV')
        st.audio(buffer.getvalue(), format="audio/wav")
        
        # SNR Calculation
        noise_power = np.sum((y[:len(y_recon)] - y_recon)**2)
        signal_power = np.sum(y[:len(y_recon)]**2)
        snr = 10 * np.log10(signal_power / max(noise_power, 1e-10))
        st.metric("Signal-to-Noise Ratio (SNR)", f"{snr:.2f} dB", delta="Quality Metric")


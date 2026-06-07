import streamlit as st

def render_explain_module():
    st.markdown("## 🧠 How Diffusion Works")
    st.write("A deep dive into the mathematics and concepts of Denoising Diffusion Probabilistic Models (DDPM).")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 1. Forward Process (Adding Noise)")
        st.info("The forward process is a Markov chain that gradually adds Gaussian noise to the data over $T$ steps.")
        
        st.write("Given a data point $x_0$ sampled from a real data distribution $q(x)$, we define the forward noise process as:")
        st.latex(r"q(x_t | x_{t-1}) = \mathcal{N}(x_t; \sqrt{1 - \beta_t} x_{t-1}, \beta_t \mathbf{I})")
        
        st.write("Where $\\beta_1, \dots, \\beta_T$ is a variance schedule. Thanks to the properties of Gaussians, we can sample $x_t$ directly from $x_0$ without simulating every step:")
        st.latex(r"q(x_t | x_0) = \mathcal{N}(x_t; \sqrt{\bar{\alpha}_t} x_0, (1 - \bar{\alpha}_t) \mathbf{I})")
        
        st.write("Where $\\alpha_t = 1 - \\beta_t$ and $\\bar{\alpha}_t = \\prod_{s=1}^t \\alpha_s$. As $t \\to T$, $x_T$ becomes pure isotropic Gaussian noise.")

    with col2:
        st.markdown("### 2. Reverse Process (Denoising)")
        st.success("The reverse process aims to undo the forward process. If we can learn the reverse distribution $q(x_{t-1} | x_t)$, we can sample from noise to generate data.")
        
        st.write("Since the exact reverse distribution is intractable, we approximate it with a neural network $p_\\theta$:")
        st.latex(r"p_\theta(x_{t-1} | x_t) = \mathcal{N}(x_{t-1}; \mu_\theta(x_t, t), \Sigma_\theta(x_t, t))")
        
        st.write("In practice, the model is trained to predict the noise $\epsilon$ that was added to the data:")
        st.latex(r"x_{t-1} = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{1 - \alpha_t}{\sqrt{1 - \bar{\alpha}_t}} \epsilon_\theta(x_t, t) \right) + \sigma_t z")
        
        st.write("Where $z \sim \mathcal{N}(0, \mathbf{I})$ and $\epsilon_\\theta$ is the predicted noise (typically from a U-Net architecture).")

    st.markdown("---")
    st.markdown("### 3. Training Objective")
    st.write("The neural network is trained by minimizing the variational lower bound. The simplified objective function is the mean squared error between the true noise $\epsilon$ and the predicted noise $\epsilon_\\theta$:")
    st.latex(r"L_{simple} = \mathbb{E}_{t, x_0, \epsilon} \left[ \left\| \epsilon - \epsilon_\theta(\sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t} \epsilon, t) \right\|^2 \right]")
    
    st.markdown("---")
    st.markdown("### Multi-Modal Implementations")
    
    tab1, tab2, tab3, tab4 = st.tabs(["🖼️ Image", "🎵 Audio", "🎞️ Video", "📝 Text"])
    
    with tab1:
        st.markdown("**Image Diffusion (Stable Diffusion, DALL-E 2)**")
        st.write("Uses a 2D U-Net to predict noise in pixel space or latent space. Conditioned on text embeddings via Cross-Attention.")
    with tab2:
        st.markdown("**Audio Diffusion (AudioLDM, DiffWave)**")
        st.write("Can operate on 1D waveforms directly, or 2D Mel-Spectrograms (similar to images). Converts spectrograms back to audio using vocoders (e.g., HiFi-GAN) or Griffin-Lim.")
    with tab3:
        st.markdown("**Video Diffusion (Stable Video Diffusion)**")
        st.write("Extends the 2D U-Net to 3D by adding temporal attention layers. Ensures frames are consistent over time.")
    with tab4:
        st.markdown("**Text Diffusion (Diffusion-LM)**")
        st.write("Instead of continuous Gaussian noise, applies discrete corruption (e.g., absorbing states like `[MASK]`). The model predicts categorical distributions to recover tokens.")


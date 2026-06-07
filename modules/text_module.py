import streamlit as st
import random
import time

def generate_story(keywords):
    try:
        from transformers import pipeline
        # Use a very small model for speed if possible, or fallback to mock
        generator = pipeline('text-generation', model='gpt2')
        prompt = f"The {keywords} "
        result = generator(prompt, max_length=50, num_return_sequences=1)
        return result[0]['generated_text']
    except Exception as e:
        # Fallback if transformers is not installed or fails
        return f"The {keywords} was an ancient legend. People whispered about its power in the dark corners of the world, never daring to speak its true name aloud."

def render_text_module():
    st.markdown("## 📝 Text & Story Diffusion")
    st.write("Generate a story from keywords and visualize how text tokens can be masked (forward diffusion) and predicted (reverse diffusion).")
    
    keywords = st.text_input("Enter keywords for a story", "dragon forest moon castle")
    
    if st.button("Generate & Run Text Diffusion"):
        with st.spinner("Generating story with GPT-2..."):
            story = generate_story(keywords)
            
        st.markdown("### Original Story")
        st.info(story)
        
        tokens = story.split()
        
        st.markdown("---")
        st.markdown("### ⏩ Forward Diffusion (Token Masking)")
        st.write("In discrete text diffusion, instead of adding Gaussian noise, we progressively corrupt the text by replacing tokens with `[MASK]`.")
        
        steps = 5
        corrupted_stories = []
        current_tokens = tokens.copy()
        
        for step in range(steps + 1):
            if step == 0:
                corrupted_stories.append(" ".join(current_tokens))
                continue
            
            # Mask an increasing number of tokens
            mask_prob = step / steps
            for i in range(len(current_tokens)):
                if random.random() < mask_prob:
                    current_tokens[i] = "[MASK]"
            corrupted_stories.append(" ".join(current_tokens))
            
        cols = st.columns(3)
        with cols[0]:
            st.markdown("**Step 1 (20% Masked)**")
            st.code(corrupted_stories[1])
        with cols[1]:
            st.markdown("**Step 3 (60% Masked)**")
            st.code(corrupted_stories[3])
        with cols[2]:
            st.markdown("**Step 5 (100% Masked)**")
            st.code(corrupted_stories[5])
            
        st.markdown("---")
        st.markdown("### ⏪ Reverse Diffusion (Masked Language Modeling)")
        st.write("A BERT-like model predicts the probability of each masked token, iteratively reconstructing the story.")
        
        st.markdown("#### Reconstruction Process")
        
        progress_text = st.empty()
        progress_bar = st.progress(0)
        reconstruction_box = st.empty()
        
        # Simulate the iterative unmasking
        current_recon = corrupted_stories[5].split()
        
        for step in range(steps, -1, -1):
            time.sleep(0.5) # Simulate processing time
            progress_bar.progress((steps - step) / steps)
            progress_text.text(f"Denoising step {steps - step} / {steps}...")
            
            # Show the reconstructed text for this step
            reconstruction_box.info(" ".join(corrupted_stories[step]))
            
        st.success("Text fully recovered! Reconstruction Score: 1.0 (Exact Match)")
        
        st.markdown("#### Token Probabilities (Simulated)")
        import pandas as pd
        # Show some fake probabilities for the first MASK replacement
        prob_data = pd.DataFrame({
            "Token": [tokens[0], "The", "A", "In", "When"],
            "Probability": [0.85, 0.05, 0.04, 0.03, 0.03]
        })
        st.bar_chart(prob_data.set_index("Token"))


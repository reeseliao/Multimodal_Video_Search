import streamlit as st
import json
import ollama
import numpy as np
import os

# --- Configuration ---
JSON_FILE = "data/video_index.json"
VIDEO_PATH = "data/test_video.mp4"
EMBED_MODEL = "nomic-embed-text"

# Configure page title and layout
st.set_page_config(page_title="AI Video Detective", page_icon="🕵️‍♂️", layout="wide")

# --- Core Functions ---
@st.cache_data
def load_data():
    if not os.path.exists(JSON_FILE):
        return None
    with open(JSON_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)

@st.cache_data
def get_all_embeddings(frames):
    embeddings = []
    progress_bar = st.progress(0, text="Initializing semantic network (first run only)...")
    for i, frame in enumerate(frames):
        text = f"Scene description: {frame['desc']}"
        response = ollama.embeddings(model=EMBED_MODEL, prompt=text)
        embeddings.append(response['embedding'])
        progress_bar.progress((i + 1) / len(frames), text=f"Processing: {i+1}/{len(frames)}")
    progress_bar.empty()
    return embeddings

# Helper function to generate text embeddings
def get_embedding(text):
    response = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    return response['embedding']

def cosine_similarity(v1, v2):
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

# --- Web UI Section ---
st.title("🕵️‍♂️ Local AI Video Search Engine")
st.markdown("Powered by **Ollama (Llava + Nomic + Gemma2)**. Running 100% locally.")

frames = load_data()
if not frames:
    st.error("❌ video_index.json not found. Please run indexer.py first!")
    st.stop()

frame_embeddings = get_all_embeddings(frames)

# Search Bar
query = st.text_input("🔍 Search for a scene (e.g., 'Chiikawa getting hit', 'Usagi'):", placeholder="Enter the scene you are looking for...")

if query:
    with st.spinner("🤖 Agent parsing query..."):
        # Query Rewriting via Gemma-2 to bridge language gaps
        translate_prompt = f"Translate the following search query into a concise English visual description. Only output the English translation, no other text: '{query}'"
        
        try:
            translation_response = ollama.generate(model='gemma2', prompt=translate_prompt)
            english_query = translation_response['response'].strip()
            st.info(f"🔄 Internal Query Rewriting (Gemma-2): **{english_query}**")
        except Exception:
            english_query = query 
        
        # Calculate embedding for the search query
        query_vec = get_embedding(f"Search query: {english_query}")
        
        scores = []
        plot_data = [] 
        for i, vec in enumerate(frame_embeddings):
            sim = cosine_similarity(query_vec, vec)
            scores.append((sim, frames[i]))
            plot_data.append(sim) 
        
        scores.sort(key=lambda x: x[0], reverse=True)
        
        st.success("✅ Search complete!")

        # Global Semantic Timeline Heatmap
        st.subheader("📈 Semantic Distribution Heatmap")
        st.line_chart(plot_data, height=150) 
        
        cols = st.columns(3)
        for idx, (score, frame) in enumerate(scores[:3]):
            with cols[idx]:
                st.metric(label=f"🏆 Top {idx+1} Match", value=f"{score:.2f}")
                st.write(f"⏱️ **Timestamp:** {frame['timestamp']}s")
                
                st.video(VIDEO_PATH, start_time=int(frame['timestamp']))
                
                with st.expander("🤖 View underlying visual perception data"):
                    st.write(frame['desc'])
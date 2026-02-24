import json
import ollama
import numpy as np
import os

# --- Core Configuration ---
JSON_FILE = "data/video_index.json"
EMBED_MODEL = "nomic-embed-text"
def load_data():
    if not os.path.exists(JSON_FILE):
        print("❌ Error: video_index.json not found. Please run indexer.py first.")
        return []
    with open(JSON_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)

def get_embedding(text):
    # Invoke Ollama to convert text into a high-dimensional vector embedding
    response = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    return response['embedding']

def cosine_similarity(v1, v2):
    # Calculate cosine similarity between two vectors (higher value = greater similarity)
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    return dot_product / (norm_v1 * norm_v2)

def main():
    print("⏳ Loading visual indices (video_index.json)...")
    frames = load_data()
    if not frames: return

    print(f"🧠 Building semantic vector network for {len(frames)} frames (this may take a few seconds)...")
    frame_embeddings = []
    
    for frame in frames:
        # Append contextual prefix to enhance retrieval accuracy
        text_to_embed = f"Scene description: {frame['desc']}"
        vec = get_embedding(text_to_embed)
        frame_embeddings.append(vec)
    
    print("\n✅ Semantic brain loaded successfully! (Enter 'q' to quit)")
    print("=" * 50)

    # Enter interactive search loop
    while True:
        query = input("\n🔍 What kind of scene are you looking for? (e.g., 'rabbit', 'crying'): ")
        if query.lower() in ['q', 'exit', 'quit']:
            print("👋 Search terminated.")
            break
            
        print("🤔 Thinking...")
        # Convert the user's search query into a vector embedding
        query_vec = get_embedding(f"Search query: {query}")
        
        # Compute similarity scores between the query and all frame descriptions
        scores = []
        for i, frame_vec in enumerate(frame_embeddings):
            score = cosine_similarity(query_vec, frame_vec)
            scores.append((score, frames[i]))
        
        # Sort results by similarity score in descending order
        scores.sort(key=lambda x: x[0], reverse=True)
        
        print(f"\n🎯 Top 3 matching scenes:")
        for score, frame in scores[:3]:
            # Apply threshold: scores below 0.4 indicate low relevance (potential hallucinations)
            if score > 0.4: 
                print(f"   ⏱️ [{frame['timestamp']}s] (Match Score: {score:.2f})")
                print(f"      📝 Scene Description: {frame['desc']}")
            else:
                print(f"   ⚠️ [{frame['timestamp']}s] (Low Match Score: {score:.2f}, potentially inaccurate)")
                print(f"      📝 Scene Description: {frame['desc']}")

if __name__ == "__main__":
    main()
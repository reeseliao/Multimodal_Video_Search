import cv2
import ollama
import json
import os
import time
from tqdm import tqdm

# --- Core Configuration ---
# Target video file path
VIDEO_PATH = "data/test_video.mp4"
# Sampling interval in seconds (2s provides a good balance between density and processing time)
SAMPLE_INTERVAL = 2  
# Vision Language Model (VLM) selection
MODEL_NAME = "llava"

def process_video(video_path):
    if not os.path.exists(video_path):
        print(f"❌ Error: Video file not found at {video_path}")
        return []

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps
    
    print(f"🎥 Opening video stream: {video_path}")
    print(f"⏱️ Video duration: {duration/60:.1f} minutes")
    print(f"⚡ VLM Analysis Frequency: 1 frame every {SAMPLE_INTERVAL} seconds...")

    results = []
    # Calculate the frame step based on the desired interval and FPS
    frame_step = int(fps * SAMPLE_INTERVAL)
    
    # Progress bar for visual feedback
    for frame_idx in tqdm(range(0, total_frames, frame_step), desc="AI is watching"):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret: break
        
        # Convert frame from OpenCV's default BGR to RGB for accurate VLM perception
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Encode the frame to JPEG format for API transmission
        _, buffer = cv2.imencode('.jpg', frame_rgb)
        image_bytes = buffer.tobytes()

        # --- Core Engine: Invoke Ollama Vision Model ---
        try:
            response = ollama.generate(
                model=MODEL_NAME,
                prompt="Describe this image concisely in English (what objects, actions, or text are visible?).",
                images=[image_bytes]
            )
            
            desc = response['response'].strip()
            timestamp = frame_idx / fps
            
            # Append to the results payload
            results.append({
                "timestamp": round(timestamp, 2),
                "desc": desc
            })
            
            # (Optional) Real-time logging of VLM output
            # tqdm.write(f"[{timestamp:.1f}s] {desc[:50]}...")
            
        except Exception as e:
            print(f"Error at frame {frame_idx}: {e}")

    cap.release()
    return results

if __name__ == "__main__":
    print("🚀 Initializing AI Video Parsing Engine...")
    data = process_video(VIDEO_PATH)
    
    if data:
        # Persist the indexed data to JSON
        output_file = "data/video_index.json"
        with open(output_file, "w", encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            
        print(f"\n✅ Analysis complete! Index saved to {output_file}")
        print(f"📊 Generated a total of {len(data)} semantic visual indices.")
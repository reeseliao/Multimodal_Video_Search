# 🎬 Local Multimodal Video Semantic Search (PoC)

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-Native_Extraction-green.svg)
![Ollama](https://img.shields.io/badge/Ollama-LLaVA%20%7C%20Gemma2-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-UI%20%26%20Heatmap-red.svg)

## 🚀 UI Demo
*Showcasing Cross-lingual Query Rewriting & Semantic Heatmap Localization*
![Demo Search Interface](assets/demo1.png)
![Demo Results](assets/demo2.png)

## 📌 Project Overview
This repository contains a **Proof of Concept (PoC)** for a fully localized, privacy-preserving Multimodal Retrieval-Augmented Generation (RAG) system. It is specifically designed to index and search non-standard video data (e.g., animated videos like *Chiikawa* without standard embedded subtitles) using Vision-Language Models (VLMs) and LLM-based query translation.

## ⚙️ Architecture & Pipeline
The system operates entirely locally with the following automated pipeline:

1. **Vision Ingestion (OpenCV):** Extracts keyframes from local video files at a fixed interval (e.g., 1 frame per 2 seconds).
2. **Semantic Captioning (LLaVA via Ollama):** Processes each extracted frame through LLaVA to generate dense contextual descriptions. Timestamps and descriptions are paired and stored in a structured JSON database.
3. **Cross-Lingual Query Understanding (Gemma 2):** When a user inputs a query in their native language (e.g., Chinese "乌萨奇"), Gemma 2 interprets the context and translates it into optimized English keywords (e.g., "Usagi") to maximize retrieval accuracy.
4. **Vector Embedding & Retrieval (Nomic):** Both the generated video captions and the optimized user queries are embedded into high-dimensional vectors. Cosine similarity is calculated to rank the Top-3 closest matches.
5. **Interactive UI (Streamlit):** Visualizes the relevance scores using a heatmap and automatically seeks the source video file to the exact matched timestamp for playback.

```mermaid
graph TD
    subgraph Local Ingestion
        A[Non-standard Video] -->|OpenCV| B(Frame Extraction)
        B -->|1 Frame / 2 Secs| C{Ollama: LLaVA}
        C -->|Generate Dense Captions| D[(Local JSON VectorDB)]
    end

    subgraph User Query & Retrieval
        E[User Native Query e.g. 乌萨奇] -->|Ollama: Gemma 2| F[Optimized English Query]
        F -->|Nomic Embeddings| G[Cosine Similarity Search]
        D -->|Nomic Embeddings| G
    end

    subgraph UI & Playback
        G -->|Top-3 Matches| H[Streamlit Interactive UI]
        H -->|Render Heatmap| I(Exact Timestamp Playback)
    end

```
## 🚧 Current Bottlenecks & Future Roadmap
While this pure Python/Ollama pipeline successfully proves the concept of local multimodal search, it exposes critical bottlenecks typical of AI PC environments:

* **Performance Overhead:** Currently, processing a 68-second video takes approximately 10 minutes (computation ratio ~10:1) relying on Python wrappers.
* **Memory Constraints:** Loading large VLMs (LLaVA) alongside embedding models causes significant RAM/VRAM spikes.

## Evaluation notes (Dec 2026)

- Tested on a 68-second Chiikawa episode (about 35 keyframes, one every 2 s).
- Scene queries work: for "洗澡" (bath), all top-3 results land on the bath scene, including a bathtub frame just before it.
- Character queries don't: the three main characters appear in almost every frame, so scores stay in a narrow band and the ranking is close to random.
- Cosine scores sit around 0.4–0.55 for every query. The embedding model has a high baseline, so the ranking matters more than the absolute number.
- Query rewriting: Gemma 2 rewrote 乌萨奇 as "Ussach's" instead of the official name "Usagi". Small models miss niche proper nouns.
- Next steps: a glossary of names before rewriting; merge neighbouring frames into one segment so the top results are distinct moments; drop intro/outro frames; and a small labelled query set to measure precision properly.

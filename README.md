# 🎯 SkillForge AI — Premium RAG Interview Coach

SkillForge AI is an ultra-premium, light-themed, AI-powered interview prep assistant. It conducts highly realistic, personalized technical and HR mock interviews by grounding its question-generation in your actual resume using an advanced retrieval-augmented generation (RAG) architecture. 

It also features high-fidelity local voice transcription via **OpenAI's Whisper**, a real-time progress dashboard, and AI-curated study guides.

---

## ✨ Features

- **📄 Resume Grounding (RAG)**: Automatically parses PDF resumes and indexes them in a local vector database (**ChromaDB**) using semantic sentence-transformers. The AI interviewer asks highly personalized, situational questions based on your actual experience.
- **🎙️ Speech-to-Text Integration**: Speak your answers directly! The app transcribes your voice in real-time using a local **OpenAI Whisper (Tiny/Base)** model, fully running on your CPU.
- **📊 Performance Analytics Dashboard**: Real-time progress metric cards (aggregate scores, completed sessions, peak performance) and a detailed interview timeline.
- **📚 AI-Curated Study Guides**: Dynamically analyzes your performance weaknesses and past failures to generate a highly detailed 7-day custom syllabus, including curated architectural topics and STAR behavioral tips.
- **🎨 Premium Light Theme UI**: A stunning, modern, high-contrast light design styled with HSL color parameters, glassmorphic card boundaries, custom tabs, and vibrant indigo-to-magenta gradients.

---

## 🛠️ Architecture & Tech Stack

- **Core Logic**: Python 3.13
- **Frontend UI**: Gradio Blocks (Vanilla JS & HTML5 integrations)
- **Styling**: Modern CSS (`custom.css`) with premium light aesthetics
- **LLM Engine**: Google Gemini API (`gemini-2.5-flash` / `gemini-2.5-pro`)
- **Semantic Search (RAG)**: ChromaDB & HuggingFace Sentence-Transformers
- **Transcription**: OpenAI Whisper (Local PyTorch CPU)

---

## 🚀 Installation & Local Setup

### 1. Clone & Navigate
```bash
git clone https://github.com/Vethanarrthana/SkillForge-Agent.git
cd SkillForge-Agent
```

### 2. Install Dependencies
Ensure you have Python 3.10+ (Python 3.13 recommended) and run:
```bash
pip install -r requirements.txt
```
*(Note: Whisper requires `ffmpeg` installed on your operating system for audio decoding.)*

### 3. Run the Server
Start the application server locally:
```bash
python app.py
```
Open your browser and navigate to **`http://127.0.0.1:7860`** to begin.

---

## 🔒 Configuration (Settings Tab)
- **API Key**: Input your `GEMINI_API_KEY` directly inside the secure Settings tab to initialize the interviewer.
- **Model Version**: Choose between speed (`gemini-2.5-flash`) or reasoning depth (`gemini-2.5-pro`).
- **Whisper Size**: Toggle between `tiny` (blazing fast on standard CPUs) and `base` (higher transcription accuracy).

---

## 📄 License
This project is open-source and available under the [MIT License](LICENSE).

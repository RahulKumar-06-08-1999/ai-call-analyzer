# Call Center Recording Analyzer

An AI-powered call center analysis tool that transcribes audio, identifies speakers, and extracts actionable insights from customer conversations.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## Overview

This project provides a complete solution for analyzing call center recordings. It uses state-of-the-art machine learning models to:

- **Transcribe** audio conversations to text using OpenAI Whisper
- **Identify speakers** (Employee vs Customer) using pyannote speaker diarization
- **Extract insights** including customer pain points and objections
- **Generate summaries** and sentiment analysis using local LLM (Ollama/Dolphin)

## Architecture

```
├── app.py                          # FastAPI web server
├── call_analyzer.py                # Core analysis logic (Whisper + pyannote)
├── numpy_compat.py                 # NumPy 2.0+ compatibility layer
├── scripts/
│   ├── main.py                     # Alternative analyzer with Ollama integration
│   └── process_call_with_dolphin.py # Dolphin LLM summarization script
├── sounds/                         # Audio files directory
└── requirements.txt                # Python dependencies
```

## Features

### Core Capabilities

| Feature | Description |
|---------|-------------|
| Audio Transcription | Convert speech to text using Whisper (base/small/medium models) |
| Speaker Diarization | Separate Employee vs Customer speech patterns |
| Pain Point Detection | Identify customer issues from predefined categories |
| Objection Handling | Detect price, time, process, and trust objections |
| Sentiment Analysis | Analyze conversation tone (via Ollama) |
| Conversation Summary | Generate executive summaries (via Ollama) |

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Health check |
| `/analyze-call/` | POST | Upload and analyze audio file |
| `/results/{filename}` | GET | Retrieve previous analysis results |

## Installation

### Prerequisites

- Python 3.8+
- Hugging Face account (for pyannote speaker diarization)
- Ollama (optional, for summary/sentiment features)

### Step-by-Step Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd call-center-recording-analyzer
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/Mac
   # or
   venv\Scripts\activate     # Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download NLTK data**
   ```python
   import nltk
   nltk.download('punkt')
   ```

5. **Configure Hugging Face token**
   - Accept terms at: https://hf.co/pyannote/speaker-diarization
   - Get your token from: https://huggingface.co/settings/tokens
   - Set the environment variable `HF_TOKEN` in the shell that runs the scripts. Use a read token with access to the required model. The sample value `XXXXXXXXXXXXXXXXXXXXXXXXXX` is a placeholder.

6. **Create sounds directory**
   ```bash
   mkdir sounds
   ```

## Usage

### Running the API Server

```bash
python app.py
```

The server will start at `http://localhost:8000`

### API Documentation

Once running, access interactive docs at:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### Example API Request

```bash
printf '%s' "$HF_TOKEN" | curl -X POST "http://localhost:8000/analyze-call/" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@path/to/your/audio.wav" \
  -F "hf_auth_token=<-"
```

### Running Scripts Directly

```bash
# Using call_analyzer.py
python call_analyzer.py

# Using Dolphin summarization
python scripts/process_call_with_dolphin.py
```

## Supported Audio Formats

- WAV (recommended)
- MP3
- FLAC
- OGG
- Any format supported by ffmpeg

## Output Format

Analysis results include:

```
Full Transcription:
[Complete text of the conversation]

Employee Sentences:
[List of sentences spoken by employee]

Customer Sentences:
[List of sentences spoken by customer]

Customer Pain Points:
- Multiple shipments
- Documentation issues
- Email communication

Customer Objections:
- Price objection
- Time objection
```

## Configuration

### Whisper Model Selection

Edit `call_analyzer.py` to change transcription accuracy/speed:

```python
whisper_model = whisper.load_model("base")  # Options: tiny, base, small, medium, large
```

| Model | Speed | Accuracy | VRAM |
|-------|-------|----------|------|
| tiny | Fastest | Lower | ~1 GB |
| base | Fast | Good | ~1 GB |
| small | Medium | Better | ~2 GB |
| medium | Slow | High | ~5 GB |
| large | Slowest | Best | ~10 GB |

## Project Structure

```
call-center-recording-analyzer/
├── app.py                          # FastAPI REST API server
├── call_analyzer.py                # Main analysis module
├── numpy_compat.py                 # NumPy 2.0 compatibility fix
├── requirements.txt                # All Python dependencies
├── README.md                       # This file
├── scripts/
│   ├── main.py                     # Alternative analyzer
│   └── process_call_with_dolphin.py # Ollama integration
├── sounds/                         # Place audio files here
│   ├── Call01.wav
│   ├── Call02.wav
│   └── en.mp3
└── call_analysis_*.txt             # Generated analysis reports
```

## Dependencies

Key packages:
- **openai-whisper** - Audio transcription
- **pyannote.audio** - Speaker diarization
- **fastapi** + **uvicorn** - REST API
- **speechbrain** - Speech processing
- **nltk** - Text tokenization
- **ollama** - Local LLM (optional)

## Limitations

- Speaker diarization requires Hugging Face authentication
- Speaker labeling (Employee/Customer) uses heuristics and may need manual verification
- Pain point detection uses keyword matching (rule-based)
- Ollama integration requires local Ollama installation

## Security Notes

- Keep real tokens in your shell environment or a secrets manager. The CLI reads `HF_TOKEN`. The API accepts a token from the caller in the `hf_auth_token` form field.
- CORS is enabled for all origins in development - restrict for production

## Troubleshooting

### NumPy Compatibility Error
The `numpy_compat.py` module provides compatibility for NumPy 2.0+ with pyannote.audio.

### Speaker Diarization Fails
- Ensure you've accepted terms at https://hf.co/pyannote/speaker-diarization
- Verify your Hugging Face token is valid

### No Transcription Generated
- Check audio file format and quality
- Ensure ffmpeg is installed on your system

## License

MIT License - See LICENSE file for details

## Acknowledgments

- [OpenAI Whisper](https://github.com/openai/whisper) for transcription
- [pyannote.audio](https://github.com/pyannote/pyannote-audio) for speaker diarization
- [Ollama](https://ollama.ai) for local LLM capabilities

---

**Built for call center quality assurance, compliance monitoring, and customer experience analysis.**

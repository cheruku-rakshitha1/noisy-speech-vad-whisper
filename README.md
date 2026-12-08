# noisy-speech-vad-whisper
# Noisy Speech VAD + Whisper

A Python pipeline for transcribing noisy speech audio using audio preprocessing, Voice Activity Detection (VAD), and OpenAI's Whisper.

## Features
* **Audio Preprocessing:** Resamples input audio to 16 kHz and prepares it for speech detection.
* **Voice Activity Detection (VAD):** Filters out silence and background noise so only speech segments are processed.
* **Speech-to-Text:** Transcribes detected speech segments using Whisper.

## Project Structure
```text
noisy-speech-vad-whisper/
│
├── audio/
│   ├── sample.wav        # Input audio file
│   └── processed.wav     # Preprocessed 16 kHz audio
│
├── preprocess.py         # Audio loading and preprocessing script
├── main.py               # VAD + Whisper transcription pipeline
├── requirements.txt      # Python dependencies
└── venv/                 # Virtual environment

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
 Virtual environment

## Setup & Installation

1. **Clone the repository:**
   
   git clone [https://github.com/](https://github.com/)<cheruku-rakshitha1>/noisy-speech-vad-whisper.git
   cd noisy-speech-vad-whisper

2. **Create and activate a virtual environment:**

'python -m venv venv'
# On Windows:
.\venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

3. **Install dependencies:**

'pip install -r requirements.txt'

**Usage**

Place your input .wav file inside the audio/ folder as sample.wav.

- Run the preprocessing script:

'python preprocess.py'

- Run the VAD and Whisper transcription pipeline:

'python main.py'

**Tech Stack**

Python

OpenAI Whisper

Voice Activity Detection (VAD)

SoundFile / NumPy

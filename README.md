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

#audio preprocessing code

import webrtcvad
import soundfile as sf
import numpy as np
import whisper


def extract_speech_frames(audio_path, aggressiveness=2, frame_duration_ms=30):
    # Load the 16 kHz mono audio produced by preprocess.py
    audio, sr = sf.read(audio_path, dtype="int16")
    if sr != 16000:
        raise ValueError(f"Expected 16000 Hz sample rate, got {sr} Hz")

    vad = webrtcvad.Vad(aggressiveness)  # 0 (least aggressive) to 3 (most aggressive)
    frame_size = int(sr * frame_duration_ms / 1000)  # 480 samples for 30 ms at 16 kHz

    speech_frames = []
    for start in range(0, len(audio) - frame_size + 1, frame_size):
        frame = audio[start : start + frame_size]
        if vad.is_speech(frame.tobytes(), sr):
            speech_frames.append(frame)

    if not speech_frames:
        return np.array([], dtype=np.float32)

    # Concatenate speech frames and convert int16 -> float32 for Whisper
    speech_audio = np.concatenate(speech_frames).astype(np.float32) / 32768.0
    return speech_audio


def main():
    input_audio = "audio/processed.wav"

    print("Running Voice Activity Detection (VAD)...")
    speech_audio = extract_speech_frames(input_audio, aggressiveness=2)

    if len(speech_audio) == 0:
        print("No speech detected in the audio.")
        return

    print(f"Speech detected: {round(len(speech_audio) / 16000, 2)} seconds")

    print("Loading Whisper model and transcribing...")
    model = whisper.load_model("base")
    result = model.transcribe(speech_audio, language="en", condition_on_previous_text=False)

    print("\n--- Transcription ---")
    print(result["text"].strip())


if __name__ == "__main__":
    main()

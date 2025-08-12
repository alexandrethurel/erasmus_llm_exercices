# scripts/speech_to_text.py

"""Module for converting audio input into text using the Vosk speech recognition model."""

import queue
import sounddevice as sd
import sys
import json
from vosk import Model, KaldiRecognizer

VOSK_MODEL_PATH = "models/vosk-model-small-en-us-0.15"

SAMPLE_RATE = 16000

q = queue.Queue()


def callback(indata, frames, time, status):
    """Callback for audio input"""
    if status:
        print(f"[VOSK] Audio status: {status}", file=sys.stderr)
    q.put(bytes(indata))


def listen_and_transcribe(timeout=10) -> str:
    """
    Records audio and transcribes it using Vosk.
    
    Returns:
        str: Transcribed text
    """
    print("🎤 Listening... (speak clearly)")
    model = Model(VOSK_MODEL_PATH)
    recognizer = KaldiRecognizer(model, SAMPLE_RATE)
    recognizer.SetWords(True)

    # Open audio stream
    with sd.RawInputStream(samplerate=SAMPLE_RATE, blocksize=8000, dtype='int16',
                           channels=1, callback=callback):
        transcript = ""
        try:
            while True:
                data = q.get()
                if recognizer.AcceptWaveform(data):
                    result = json.loads(recognizer.Result())
                    transcript = result.get("text", "")
                    break  # stop on first sentence
        except KeyboardInterrupt:
            print("\n[!] Interrupted by user")
        except Exception as e:
            print(f"[ERROR] Audio error: {e}")

    return transcript

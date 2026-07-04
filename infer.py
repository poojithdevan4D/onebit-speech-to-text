"""
OneBit STT Inference Script
===========================
Loads the trained 1.58-bit model and transcribes a given audio file.
"""

import sys
import torch
import torchaudio
import config
from transcribe import TranscribeModel
from tokenizer import get_tokenizer
from ctc_utils import decode_ctc_output

def transcribe_audio(audio_path, model_path="models/onebit_stt_v1/model_latest.pth"):
    device = torch.device(config.DEVICE)
    print(f"Using device: {device}")

    # 1. Load Tokenizer
    tokenizer = get_tokenizer(save_path=config.TOKENIZER_PATH)
    blank_token = tokenizer.token_to_id(config.CTC_BLANK_TOKEN)

    # 2. Load Model
    print(f"Loading OneBit STT model from {model_path}...")
    try:
        model = TranscribeModel.load(model_path, map_location=device)
        model = model.to(device)
        model.eval()
    except Exception as e:
        print(f"Failed to load model: {e}")
        print("Make sure you have trained the model first!")
        return

    # 3. Load and preprocess audio
    print(f"Processing audio: {audio_path}")
    import soundfile as sf
    waveform_np, sr = sf.read(audio_path)
    waveform = torch.tensor(waveform_np, dtype=torch.float32)
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0) # add channel dim
    
    # Convert to mono if stereo
    if waveform.dim() > 1 and waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    
    # Resample if needed
    if sr != config.SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(sr, config.SAMPLE_RATE)
        waveform = resampler(waveform)

    # The model expects shape: (batch, time)
    waveform = waveform.squeeze(0).unsqueeze(0).to(device)

    # 4. Run Inference
    print("Running 1.58-bit inference...")
    with torch.no_grad():
        log_probs, _ = model(waveform)
        predicted_texts = decode_ctc_output(log_probs, tokenizer, blank_token)

    print("\n--- Transcription ---")
    print(predicted_texts[0])
    print("---------------------\n")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python infer.py <path_to_audio.wav>")
    else:
        transcribe_audio(sys.argv[1])

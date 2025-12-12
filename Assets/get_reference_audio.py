import numpy as np
import soundfile as sf
import torch
import torchaudio
import librosa
import time
import onnxruntime as ort

to_mel = torchaudio.transforms.MelSpectrogram(n_mels=80, n_fft=2048, win_length=1200, hop_length=300)
mean, std = -4, 4
def preprocess(wave):
    """Preprocess audio wave to mel spectrogram."""
    wave_tensor = torch.from_numpy(wave).float()
    mel_tensor = to_mel(wave_tensor)
    mel_tensor = (torch.log(1e-5 + mel_tensor.unsqueeze(0)) - mean) / std
    return mel_tensor
if __name__ == "__main__":
    # Load ONNX models
    style_encoder = ort.InferenceSession("trained_models/style_encoder_simp.onnx", providers=['CPUExecutionProvider'])
    predictor_encoder = ort.InferenceSession("trained_models/predictor_encoder_simp.onnx", providers=['CPUExecutionProvider'])
    wave, sr = librosa.load("VO_Archive_March_7th_14.wav", sr=24000)
    audio, _ = librosa.effects.trim(wave, top_db=30)
    if sr != 24000:
        audio = librosa.resample(audio, sr, 24000)
    
    mel_tensor = preprocess(audio)
    # Run style and predictor encoders
    ref_s = style_encoder.run(None, {"x": mel_tensor.unsqueeze(1).numpy()})[0]
    ref_p = predictor_encoder.run(None, {"x": mel_tensor.unsqueeze(1).numpy()})[0]

    ref_s = ref_s.astype(np.float32)
    ref_p = ref_p.astype(np.float32)
    ref_s.tofile('ref_s.bin')
    ref_p.tofile('ref_p.bin')

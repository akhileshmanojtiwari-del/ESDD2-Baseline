import os
import torch
import torch.utils.data as dat
import numpy as np
import csv
import soundfile as sf
from torch.utils.data import Dataset
from scipy import signal

# =========================================================
# 1. DataLoader Entry Point
# =========================================================
def make_dataloader(train=True,
                    data_kwargs=None,
                    num_workers=4,
                    batch_size=8,
                    target_samples=63920): # Fixed: 63920 samples = exactly 398 frames
    """
    Standardizes input length for Ensemble model compatibility (EAT & Dasheng).
    """
    meta_dir = os.path.dirname(data_kwargs) 
    split_dir = os.path.dirname(meta_dir)    
    dataset_root = os.path.dirname(split_dir)

    label_map = {
        "original": 0, "bonafide_bonafide": 1, "spoof_bonafide": 2, 
        "bonafide_spoof": 3, "spoof_spoof": 4, "-": -1 
    }

    sample_list = []
    with open(data_kwargs, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            full_path = os.path.join(dataset_root, row["audio_path"])
            item = {
                "audio_path": full_path,
                "label": label_map.get(row["label"], -1),
                "file_id": row.get("file_id", os.path.basename(full_path))
            }
            sample_list.append(item)

    dataset = ESDDDataset(sample_list, max_len=target_samples, train=train)

    return dat.DataLoader(dataset, batch_size=batch_size, num_workers=num_workers,
                          pin_memory=True, shuffle=train, drop_last=train)

# =========================================================
# 2. Dataset Definition
# =========================================================
class ESDDDataset(Dataset):
    def __init__(self, sample_list, max_len=63920, train=True):
        self.samples = sample_list
        self.max_len = max_len
        self.train = train

    def __len__(self):
        return len(self.samples)

    def _load_audio(self, path):
        """
        Loads and standardizes audio to fixed samples to satisfy BatchNorm1d(398).
        """
        try:
            if not path or not os.path.isfile(path):
                return np.zeros(self.max_len, dtype=np.float32)
                
            wav, sr = sf.read(path)
            if len(wav.shape) > 1: 
                wav = wav[:, 0]
        except Exception:
            return np.zeros(self.max_len, dtype=np.float32)

        # 1. ENFORCE EXACT LENGTH
        wav_len = wav.shape[0]
        if wav_len < self.max_len:
            # Zero-padding for shorter clips
            pad_width = self.max_len - wav_len
            wav = np.pad(wav, (0, pad_width), mode='constant')
        else:
            # Smart cropping for longer clips
            if self.train:
                # Random crop during training for variety
                start = np.random.randint(0, wav_len - self.max_len + 1)
                wav = wav[start : start + self.max_len]
            else:
                # Center crop during eval for consistency
                start = (wav_len - self.max_len) // 2
                wav = wav[start : start + self.max_len]
        
        return wav.astype(np.float32)

    def algo_process(self, x):
        """
        RawBoost-style augmentation to improve generalization on spoof classes (1-4).
        Carefully tuned to maintain Class 0 (Original) integrity.
        """
        # 1. Linear Convolution (Simulate Mic/Channel variations)
        if np.random.rand() < 0.5:
            n_taps = np.random.randint(5, 15)
            filt = np.random.randn(n_taps)
            filt /= (np.sum(np.abs(filt)) + 1e-8) # Normalize energy
            x = signal.lfilter(filt, 1, x)

        # 2. Non-Linearity (Simulate Vocoder/Deepfake artifacts)
        if np.random.rand() < 0.3:
            gain = np.random.uniform(1.0, 3.0) # Lowered gain for Class 0 stability
            x = np.tanh(x * gain)

        # 3. Additive Gaussian Noise
        if np.random.rand() < 0.3:
            noise = np.random.randn(len(x))
            snr_db = np.random.uniform(20, 40) # Cleaner SNR for original signal preservation
            signal_power = np.mean(x**2) + 1e-8
            noise_power = signal_power / (10**(snr_db/10))
            x += np.sqrt(noise_power) * noise

        # Peak normalization to prevent clipping
        peak = np.max(np.abs(x))
        if peak > 0:
            x = x / peak
            
        return x

    def __getitem__(self, index):
        item = self.samples[index]
        audio_np = self._load_audio(item["audio_path"])
        
        # Apply augmentation only during training (50% chance)
        if self.train and np.random.rand() < 0.5:
             audio_np = self.algo_process(audio_np)
        
        # Convert to tensor at the final stage for efficiency
        return {
            "mix": torch.from_numpy(audio_np),     
            "label": item["label"], 
            "file": item["file_id"]
        }

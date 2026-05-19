import os
import torch
import librosa
import numpy as np
from torch.utils.data import Dataset, DataLoader

class ESDDDataset(Dataset):
    def __init__(self, data_list, train=True, target_sr=16000, duration=4):
        """
        Args:
            data_list (list): List of dicts containing 'file' path and 'label'
            train (bool): Whether in training mode (enables augmentations)
            target_sr (int): Sample rate expected by EAT/Dasheng (default 16kHz)
            duration (int): Audio duration in seconds
        """
        self.data_list = data_list
        self.train = train
        self.sr = target_sr
        self.max_samples = target_sr * duration

    def _inject_noise(self, audio):
        """
        Targets the 'High Flatness = Spoof' bias. 
        Injecting white noise into training samples forces the model to find
        forensic artifacts rather than relying on spectral purity.
        """
        noise_factor = np.random.uniform(0.001, 0.012)
        noise = np.random.normal(0, noise_factor, audio.shape)
        return (audio + noise).astype(np.float32)

    def _time_stretch(self, audio):
        """
        Changes speed without changing pitch to handle varied recording conditions.
        """
        rate = np.random.uniform(0.8, 1.2)
        return librosa.effects.time_stretch(audio, rate=rate)

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, index):
        item = self.data_list[index]
        file_path = item["file"]
        label = item["label"]

        # 1. Load Audio
        try:
            audio, _ = librosa.load(file_path, sr=self.sr)
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            audio = np.zeros(self.max_samples)

        # 2. Training Augmentations
        if self.train:
            # 40% chance to add Gaussian Noise
            # Crucial for fixing the Bonafide_S vs Spoof_S confusion
            if np.random.rand() < 0.4:
                audio = self._inject_noise(audio)
            
            # 20% chance for time stretching
            if np.random.rand() < 0.2:
                audio = self._time_stretch(audio)

        # 3. Pad or Truncate to fixed duration (4 seconds)
        if len(audio) > self.max_samples:
            # Random crop during training, center crop during eval
            if self.train:
                start = np.random.randint(0, len(audio) - self.max_samples)
                audio = audio[start : start + self.max_samples]
            else:
                audio = audio[: self.max_samples]
        else:
            audio = np.pad(audio, (0, self.max_samples - len(audio)))

        return {
            "mix": torch.from_numpy(audio).float(),
            "label": torch.tensor(label, dtype=torch.long),
            "file": os.path.basename(file_path)
        }

# =========================================================
# Helper function to create the loader
# =========================================================
def make_dataloader(data_list, train=True, batch_size=8, num_workers=4):
    dataset = ESDDDataset(data_list, train=train)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        drop_last=train
    )

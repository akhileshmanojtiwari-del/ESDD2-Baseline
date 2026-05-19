import torch
import torch.nn as nn
import fairseq
from conf import xlsr2_300m_path

class SSLModel(nn.Module):
    def __init__(self):
        super(SSLModel, self).__init__()
        
        cp_path = xlsr2_300m_path
        
        # Load model with gradient checkpointing ON
        model, cfg, task = fairseq.checkpoint_utils.load_model_ensemble_and_task(
            [cp_path], 
            arg_overrides={
                "device_id": -1, 
                "checkpoint_activations": True 
            }
        )

        self.model = model[0]
        self.out_dim = 1024
        
        # 1. Freeze CNN Feature Extractor (Standard Practice)
        self.model.feature_extractor.eval()
        for param in self.model.feature_extractor.parameters():
            param.requires_grad = False

        # 2. FORCE Encoder to be Trainable (Fixes 'does not require grad' error)
        self.model.encoder.train()
        for param in self.model.encoder.parameters():
            param.requires_grad = True
            
        # 3. Enable Gradient Checkpointing on Encoder layers (if supported by fairseq version)
        if hasattr(self.model.encoder, "layers"):
             for layer in self.model.encoder.layers:
                 layer.checkpoint_activations = True

        return

    def extract_feat(self, input_data):
        # Force train mode for the forward pass
        self.model.train()

        if input_data.ndim == 3:
            input_tmp = input_data[:, :, 0]
        else:
            input_tmp = input_data
            
        # Extract features
        emb = self.model(input_tmp, mask=False, features_only=True)['x']
        return emb

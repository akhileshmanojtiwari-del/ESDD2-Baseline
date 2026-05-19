import torch
import torch.nn as nn
import torch.nn.functional as F
from .ssl_model import SSLModel
from conf import aasist_conf

# --- HELPER CLASSES (REQUIRED) ---
class Residual_block(nn.Module):
    def __init__(self, nb_filts, first=False):
        super().__init__()
        self.first = first
        if not self.first:
            self.bn1 = nn.BatchNorm2d(num_features=nb_filts[0])
        self.conv1 = nn.Conv2d(in_channels=nb_filts[0], out_channels=nb_filts[1], kernel_size=(2, 3), padding=(1, 1), stride=1)
        self.selu = nn.SELU(inplace=True)
        self.bn2 = nn.BatchNorm2d(num_features=nb_filts[1])
        self.conv2 = nn.Conv2d(in_channels=nb_filts[1], out_channels=nb_filts[1], kernel_size=(2, 3), padding=(0, 1), stride=1)
        if nb_filts[0] != nb_filts[1]:
            self.downsample = True
            self.conv_downsample = nn.Conv2d(in_channels=nb_filts[0], out_channels=nb_filts[1], padding=(0, 1), kernel_size=(1, 3), stride=1)
        else:
            self.downsample = False
    def forward(self, x):
        identity = x
        if not self.first:
            out = self.bn1(x)
            out = self.selu(out)
        else:
            out = x
        out = self.conv1(x)
        out = self.bn2(out)
        out = self.selu(out)
        out = self.conv2(out)
        if self.downsample:
            identity = self.conv_downsample(identity)
        out += identity
        return out

class CrossModalAttention(nn.Module):
    def __init__(self, feature_dim, num_heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=feature_dim, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(feature_dim)
    def forward(self, query, key_value):
        if query.dim() == 2: query = query.unsqueeze(1)
        if key_value.dim() == 2: key_value = key_value.unsqueeze(1)
        attn_output, _ = self.attn(query, key_value, key_value)
        return self.norm(query + attn_output).squeeze(1)

# --- MAIN MODEL ---
class XLSR2_AASIST(nn.Module):
    def __init__(self, args, device='cuda'):
        super().__init__()
        self.ssl_model = SSLModel()
        self.LL = nn.Linear(self.ssl_model.out_dim, 128)

        # AASIST Encoder
        filts = [128, [1, 32], [32, 32], [32, 64], [64, 64]]
        self.first_bn = nn.BatchNorm2d(num_features=1)
        self.selu = nn.SELU(inplace=True)
        self.encoder = nn.Sequential(
            nn.Sequential(Residual_block(nb_filts=filts[1], first=True)),
            nn.Sequential(Residual_block(nb_filts=filts[2])),
            nn.Sequential(Residual_block(nb_filts=filts[3])),
            nn.Sequential(Residual_block(nb_filts=filts[4])),
            nn.Sequential(Residual_block(nb_filts=filts[4])),
            nn.Sequential(Residual_block(nb_filts=filts[4])))

        self.attention = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=(1,1)),
            nn.SELU(inplace=True),
            nn.BatchNorm2d(128),
            nn.Conv2d(128, 64, kernel_size=(1,1))
        )

        # Output Dimension
        self.feature_dim = 160 
        self.s2e_attn = CrossModalAttention(self.feature_dim)
        self.e2s_attn = CrossModalAttention(self.feature_dim)
        
        # --- NEW: MULTI-TASK HEADS ---
        self.speech_binary_head = nn.Linear(self.feature_dim, 2) # Speech: Real(0) vs Fake(1)
        self.env_binary_head = nn.Linear(self.feature_dim, 2)    # Env: Real(0) vs Fake(1)
        # -----------------------------
        
        self.out_layer = nn.Linear(self.feature_dim * 2, 5)

    def forward(self, x, Freq_aug=False):
        # 1. SSL Feature Extraction
        x_ssl_feat = self.ssl_model.extract_feat(x.squeeze(-1))
        x = self.LL(x_ssl_feat) # (Batch, Time, 128)
        
        # 2. AASIST Processing
        x = x.transpose(1, 2)   # (Batch, 128, Time)
        x = x.unsqueeze(dim=1)  # (Batch, 1, 128, Time)
        x = F.max_pool2d(x, (3, 3))
        x = self.first_bn(x)
        x = self.selu(x)
        x = self.encoder(x)
        
        # 3. Pooling (Simplification for E2E speed)
        # Instead of complex GAT, we use Attentive Pooling to get fixed vectors
        w = self.attention(x)
        w = F.softmax(w, dim=-1)
        
        # Create separate vectors for Speech (S) and Env (E) conceptualization
        # In this simplified E2E model, we split the channels or pool differently
        m = torch.sum(x * w, dim=-1) # (Batch, 64, Time_Reduced)
        m = m.view(m.size(0), -1)    # Flatten to (Batch, Features)
        
        # --- ROBUST POOLING FIX ---
        if not hasattr(self, 'pool_proj'):
             self.pool_proj = nn.AdaptiveAvgPool1d(160).to(x.device)
        
        m_flat = m.unsqueeze(1) # (Batch, 1, Features)
        out_vec = self.pool_proj(m_flat).squeeze(1) # (Batch, 160)
        
        # For Cross-Attention
        out_S = out_vec
        out_E = out_vec
        
        # 4. Cross Attention Fusion
        speech_fused = self.s2e_attn(query=out_S, key_value=out_E)
        env_fused = self.e2s_attn(query=out_E, key_value=out_S)
        
        # --- NEW: AUXILIARY OUTPUTS ---
        logits_speech_binary = self.speech_binary_head(speech_fused)
        logits_env_binary = self.env_binary_head(env_fused)
        # ------------------------------
        
        last_hidden = torch.cat([speech_fused, env_fused], dim=1) # (Batch, 320)
        output = self.out_layer(last_hidden)
        
        # Return all logits for the new Multi-Task Loss
        return last_hidden, output, logits_speech_binary, logits_env_binary

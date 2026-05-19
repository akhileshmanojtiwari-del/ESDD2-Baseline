import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from tqdm import tqdm
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import f1_score, confusion_matrix
from libs.utils import get_logger

# =========================================================
# 1. Helper: Device Offloading
# =========================================================
def load_obj(obj, device):
    def cuda(o):
        return o.to(device) if isinstance(o, torch.Tensor) else o
    if isinstance(obj, dict):
        return {k: load_obj(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [load_obj(v, device) for v in obj]
    return cuda(obj)

# =========================================================
# 2. Loss: Focal Loss (Defined BEFORE Trainer)
# =========================================================
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        loss = ((1 - pt) ** self.gamma) * ce
        return loss.mean()

# =========================================================
# 3. Main Trainer
# =========================================================
class Trainer(object):
    def __init__(self, nnet, checkpoint="checkpoint", gpuid=0, 
                 optimizer_kwargs=None, resume=None, eval=None, 
                 test=None, no_impr=5, start_joint=0, **kwargs):
        
        # GPU Setup
        self.device = f"cuda:{gpuid[0]}" if isinstance(gpuid, tuple) else f"cuda:{gpuid}"
        self.nnet = nnet.to(self.device)

        # Handle optimizer arguments from conf.py
        self.opt_args = optimizer_kwargs or kwargs
        lr = self.opt_args.get('lr_spr', 1e-4)
        wd = self.opt_args.get('weight_decay', 1e-4)

        self.optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, self.nnet.parameters()),
            lr=lr, weight_decay=wd
        )

        self.checkpoint = checkpoint
        os.makedirs(checkpoint, exist_ok=True)
        self.logger = get_logger(os.path.join(checkpoint, "trainer.log"), file=True)
        
        self.criterion = FocalLoss(gamma=2.0)
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode="max", factor=0.5, patience=5)

    def train(self, data_loader, epoch):
        self.nnet.train()
        total_loss = 0.0
        pbar = tqdm(data_loader, desc=f"Train Epoch {epoch}")

        for egs in pbar:
            egs = load_obj(egs, self.device)
            self.optimizer.zero_grad()
            
            # FIX: Pass ONLY the audio tensor 'mix' to the model
            # Unpack the 4 outputs from XLSR2_AASIST
            _, logits, logits_speech, logits_env = self.nnet(egs["mix"])
            
            labels = egs["label"].long()
            
            # 1. Main 5-Class Loss
            loss_main = self.criterion(logits, labels)
            
            # 2. Binary Auxiliary Targets (Logic from your nice prediction script)
            target_speech = ((labels == 2) | (labels == 4)).long()
            target_env    = ((labels == 3) | (labels == 4)).long()
            
            loss_aux_speech = F.cross_entropy(logits_speech, target_speech)
            loss_aux_env    = F.cross_entropy(logits_env, target_env)
            
            # Total Loss (Weighted for stability)
            loss = loss_main + 1.0 * loss_aux_speech + 1.0 * loss_aux_env

            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix(total=f"{loss.item():.4f}", main=f"{loss_main.item():.4f}")

        return total_loss / len(data_loader)

    def eval_fn(self, data_loader):
        self.nnet.eval()
        all_labels, all_preds = [], []

        with torch.no_grad():
            for egs in tqdm(data_loader, desc="Validating"):
                egs = load_obj(egs, self.device)
                # FIX: Pass ONLY egs["mix"]
                _, logits, _, _ = self.nnet(egs["mix"])
                
                preds = logits.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(egs["label"].cpu().numpy())

        y_true, y_pred = np.array(all_labels), np.array(all_preds)
        valid = y_true != -1
        y_true, y_pred = y_true[valid], y_pred[valid]

        f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        classes = sorted(np.unique(y_true))
        class_f1 = f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
        cm = confusion_matrix(y_true, y_pred, labels=classes)

        return f1, classes, class_f1, cm

    def run(self, train_loader, dev_loader, eval_loader, test_loader, num_epochs=50):
        best_f1 = 0.0
        for epoch in range(1, num_epochs + 1):
            train_loss = self.train(train_loader, epoch)
            f1, classes, class_f1, cm = self.eval_fn(dev_loader)
            
            self.scheduler.step(f1)
            if f1 > best_f1:
                best_f1 = f1
                torch.save({"model_state_dict": self.nnet.state_dict()}, 
                           os.path.join(self.checkpoint, "best.pt"))
            
            print(f"\n--- Epoch {epoch} Results ---")
            print(f"F1: {f1:.4f} | Loss: {train_loss:.4f}")
            print(f"Class-wise F1: {class_f1}")
            print(f"Confusion Matrix:\n{cm}")

class Trainer_All(Trainer):
    def __init__(self, *args, **kwargs):
        super(Trainer_All, self).__init__(*args, **kwargs)


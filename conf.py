import os

# --- SYSTEM SETTINGS ---
fs = 16000
num_epochs = 50       
batch_size = 32  # V100 can handle this easily
num_workers = 4   

# --- PATH CONFIGURATION ---
work_root = '/home/ubuntu/Desktop/ESDD2-Baseline/'
data_root = '/home/ubuntu/Desktop/ESDD2-Baseline/fairseq_dir/CompSpoofV2'

# Metadata paths (Exact names for main.py)
train_data = f'{data_root}/development/metadata/train_small.csv'
dev_data = f'{data_root}/development/metadata/val.csv'
eval_data = f'{data_root}/test/metadata/test.csv'
test_data = f'{data_root}/test/metadata/test.csv'
# Checkpoint directory
checkpoint = f'{work_root}weight/improved_ensemble_v100'
os.makedirs(checkpoint, exist_ok=True)

# --- HYPERPARAMETERS ---
lr_spr = 1e-5     
weight_decay = 1e-4
gpuid = 0

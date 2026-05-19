import pprint
import argparse
import torch
from trainer import Trainer_All
from libs.dataset import make_dataloader
from libs.utils import dump_json, get_logger

# Import the new model
from model.model import XLSR2_AASIST 

# Import trainer_conf to fix the error
from conf import trainer_conf, train_data, dev_data, eval_data, checkpoint, epochs, batch_size, start_joint, test_data, num_workers

logger = get_logger(__name__)

def str2bool(v):
    if isinstance(v, bool): return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'): return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'): return False
    else: raise argparse.ArgumentTypeError('Boolean value expected.')

def run(args):
    gpuids = tuple(map(int, args.gpus.split(",")))
    device = 'cuda' if torch.cuda.is_available() and len(gpuids) > 0 else 'cpu'

    # Instantiate Model
    nnet = XLSR2_AASIST(args, device=device)

    trainer = Trainer_All(nnet,
                          gpuid=gpuids,
                          checkpoint=checkpoint,
                          resume=args.resume,
                          eval=args.eval,
                          test=args.test,
                          **trainer_conf,
                          start_joint=start_joint)

    data_conf = {"train": train_data, "dev": dev_data, "eval": eval_data, "test": test_data}
    
    for conf, fname in zip([trainer_conf, data_conf], ["trainer.json", "data.json"]):
        dump_json(conf, checkpoint, fname)

    train_loader = make_dataloader(train=True, data_kwargs=train_data, batch_size=batch_size, num_workers=num_workers)
    dev_loader = make_dataloader(train=False, data_kwargs=dev_data, batch_size=batch_size, num_workers=num_workers)
    eval_loader = make_dataloader(train=False, data_kwargs=eval_data, batch_size=batch_size, num_workers=num_workers)
    test_loader = make_dataloader(train=False, data_kwargs=test_data, batch_size=batch_size, num_workers=num_workers)

    trainer.run(train_loader, dev_loader, eval_loader, test_loader, num_epochs=epochs)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", type=str, default="0", help="GPUs to use")
    parser.add_argument("--resume", type=str, default="", help="Checkpoint to resume")
    parser.add_argument("--eval", type=str2bool, default=False, help="Eval mode")
    parser.add_argument("--test", type=str2bool, default=False, help="Test mode")

    args = parser.parse_args()
    run(args)

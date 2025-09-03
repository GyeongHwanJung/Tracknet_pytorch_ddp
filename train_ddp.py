import yaml
import os
import random
import argparse
from easydict import EasyDict as edict
from pathlib import Path
import torch
import torch.distributed as dist
import numpy as np
from training.trainer_ddp import Train
from utils import check_dir


def init_distributed():
    try:
        torch.distributed.init_process_group(
            backend="nccl" if dist.is_nccl_available() else "gloo",
            init_method="env://",
            # rank=rank,
            # world_size=world_size,
        )
        torch.distributed.barrier()
        rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
        device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(device)
        enable_print(rank == 0)
        print(f"Init ddp mode. {device}")
        set_seed(42, rank)

    except:
        print("Not visible GPU")


def set_seed(seed, device):
    # fix the seed for reproducibility
    seed = seed + int(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def enable_print(is_master):
    """
    This function disables printing when not in master process
    """
    import builtins as __builtin__

    builtin_print = __builtin__.print

    def print(*args, **kwargs):
        force = kwargs.pop("force", False)
        if is_master or force:
            builtin_print(*args, **kwargs)

    __builtin__.print = print


def main(args):
    with open(args.config, "r") as f:
        cfg = edict(yaml.load(f, Loader=yaml.FullLoader))
    cfg["weights"] = args.weights
    cfg["resume"] = args.resume
    # cfg["amp"] = args.amp
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.device
        cfg["device"] = args.device
        cfg["main_device"] = 0  # '0,1,2,3'->'0'
        cfg["world_size"] = len(args.device.split(","))
    # set ddp
    init_distributed()

    trainer = Train(cfg)
    trainer()
    torch.distributed.destroy_process_group()


def parsing_args():
    parser = argparse.ArgumentParser(description="Training")
    parser.add_argument(
        "--config", type=str, default="config/train.yaml", help="config file"
    )
    parser.add_argument("--weights", type=str, default=None, help="weights file")
    parser.add_argument("--resume", type=str, default=None, help="resume file")
    parser.add_argument("--epochs", type=int, default=None, help="epochs")
    parser.add_argument("--seed", type=int, default=42, help="batch size")
    parser.add_argument("--batch_size", type=int, default=None, help="batch size")
    parser.add_argument("--device", type=str, default="0")
    # parser.add_argument("--amp", type=bool, default=True, help="amp")
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parsing_args()
    main(args)

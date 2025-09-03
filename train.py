import yaml
import argparse
from training.trainer_copy import Train
from easydict import EasyDict as edict


def main(args):
    with open(args.config, "r") as f:
        cfg = edict(yaml.load(f, Loader=yaml.FullLoader))
    cfg["weights"] = args.weights
    cfg["resume"] = args.resume
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    print(cfg)
    train = Train(cfg)
    train()


def parsing_args():
    parser = argparse.ArgumentParser(description="Training")
    parser.add_argument(
        "--config", type=str, default="config/train.yaml", help="config file"
    )
    parser.add_argument("--weights", type=str, default=None, help="weights file")
    parser.add_argument("--resume", type=str, default=None, help="resume file")
    parser.add_argument("--epochs", type=int, default=None, help="epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="batch size")
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parsing_args()
    main(args)

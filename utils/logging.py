import time
import os
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter


class Logger:
    def __init__(self, path, cfg=None) -> None:
        self.log_path = os.path.join(path, "logs")
        print(
            f"TensorBoard: start with 'tensorboard --logdir {Path.cwd() / 'runs' / 'train'} --bind_all --load_fast=false', view at http://localhost:6006/"
        )
        self.log_txt = os.path.join(self.log_path, "log.txt")
        self.tb = SummaryWriter(self.log_path)
        # os.path.exists(self.log_txt)
        with open(self.log_txt, "a") as f:
            f.write(str(time.asctime(time.localtime(time.time()))) + "\n")
        if cfg is not None:
            txt = "Train Model: {} | Optimizer: {} | Learning rate: {} | Scheduler: {} | Batch size: {} | Epoch: {} | Img_channel: {}".format(
                cfg.model,
                cfg.optimizer,
                cfg.lr,
                cfg.scheduler,
                cfg.batch_size,
                cfg.epochs,
                cfg.img_channel,
            )
            with open(self.log_txt, "a") as f:
                f.write(txt + "\n")

    def save_log(self, str):
        with open(self.log_txt, "a") as f:
            f.write(str + "\n")

    def write_tb(self, val, epoch, mode="train"):
        self.tb.add_scalar(f"{mode}_Loss/WBCE", val["loss"], epoch)
        self.tb.add_scalar(f"{mode}_Metric/accuracy", val["accuracy"], epoch)
        self.tb.add_scalar(f"{mode}_Metric/precision", val["precision"], epoch)
        self.tb.add_scalar(f"{mode}_Metric/recall", val["recall"], epoch)
        self.tb.add_scalar(f"{mode}_Metric/f1", val["f1"], epoch)
        self.tb.add_scalar(f"{mode}_Metric/miss_rate", val["miss_rate"], epoch)
        self.tb.add_scalar(f"{mode}_Results/TP", val["TP"], epoch)
        self.tb.add_scalar(f"{mode}_Results/TN", val["TN"], epoch)
        self.tb.add_scalar(f"{mode}_Results/FP1", val["FP1"], epoch)
        self.tb.add_scalar(f"{mode}_Results/FP2", val["FP2"], epoch)
        self.tb.add_scalar(f"{mode}_Results/FN", val["FN"], epoch)
        self.tb.flush()

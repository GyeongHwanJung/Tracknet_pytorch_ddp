import os
import torch
import torchvision
from pathlib import Path
from tqdm import tqdm
from utils.logging import Logger
from utils.metric import get_metric, outcome, wbce_loss
from utils import check_dir
from models import get_model, get_optimizer, get_scheduler
from dataloaders import create_dataloader, check_dataset


class Train:
    def __init__(self, cfg):
        checkpoint = None
        self.cfg = cfg
        self.start_epoch = 0
        self.bast_val_loss = float("inf")
        if cfg.resume is not None:
            if os.path.exists(cfg.resume):
                print("Loading checkpoint: {}".format(cfg.resume))
                checkpoint = torch.load(cfg.resume)
                # print(checkpoint)
                cfg.sq = checkpoint["sq"]
                self.save_dir = checkpoint["save_dir"]
                self.bast_val_loss = checkpoint["best_val_loss"]
        if checkpoint is None:
            dir = Path().cwd() / "runs" / "train"
            self.save_dir = check_dir(dir, cfg.project)
        self.model = get_model(cfg.model, cfg.sq, cfg.img_channel)
        self.logger = Logger(self.save_dir, cfg)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        if cfg.weights is not None:
            if os.path.exists(cfg.weights):
                print("Loading weights: {}".format(cfg.weights))
                self.model.load_state_dict(torch.load(cfg.weights))
            else:
                print("No weights found at {}".format(cfg.weights))
        self.optimizer = get_optimizer(cfg.optimizer, self.model, cfg.lr)
        self.scheduler = get_scheduler(
            cfg.scheduler, self.optimizer, int(cfg.epochs / 3), cfg.gamma
        )
        if checkpoint is not None:
            self.model.load_state_dict(checkpoint["net"])
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.scheduler.load_state_dict(checkpoint["scheduler"])
            self.start_epoch = checkpoint["epoch"] + 1
            print(self.start_epoch)
        data_dict = check_dataset(str(cfg.path))
        self.train_path = data_dict["train"]
        self.val_path = data_dict["val"]
        self.train_loader = create_dataloader(
            self.train_path, cfg.imgsz, cfg.batch_size, cfg.sq, shuffle=False
        )
        self.val_loader = create_dataloader(
            self.val_path, cfg.imgsz, cfg.batch_size, cfg.sq, shuffle=False
        )
        self.epochs = cfg.epochs

    def __call__(self):
        self.training_loop()
        self.logger.tb.close()

    def training_loop(self):
        for epoch in range(self.start_epoch, self.epochs):
            self.running_loss = 0.0
            self.TP = self.TN = self.FP1 = self.FP2 = self.FN = 0
            txt = "Epoch: {} / {}".format(epoch, self.epochs)
            self.logger.save_log(txt)
            tqdm.write(txt)
            self.model.train()
            self.pbar = tqdm(self.train_loader, ncols=200)
            train = self.train(epoch)
            self.logger.write_tb(train, epoch, mode="train")
            val = self.validation_loop()
            if val == True:
                break
            self.logger.write_tb(val, epoch, mode="val")
            print("lr: {}".format(self.scheduler.get_last_lr()))
            self.scheduler.step()
            self.checkpoint(epoch)

    def train(self, epoch):
        log_period = 10000
        running_loss = 0.0
        for batch_index, (X, y) in enumerate(self.pbar):
            X, y = X.to(self.device), y.to(self.device)
            self.optimizer.zero_grad()
            y_pred = self.model(X)
            loss = wbce_loss(y, y_pred)
            loss.backward()
            self.optimizer.step()
            running_loss += loss.item()
            y_ = y.detach().cpu().numpy()
            y_pred_ = y_pred.detach().cpu().numpy()
            y_pred_ = (y_pred_ > 0.5).astype("float32")
            (tp, tn, fp1, fp2, fn) = outcome(y_pred_, y_, sq=self.cfg.sq)
            self.TP += tp
            self.TN += tn
            self.FP1 += fp1
            self.FP2 += fp2
            self.FN += fn
            (accuracy, precision, recall, f1, miss_rate) = get_metric(
                self.TP, self.TN, self.FP1, self.FP2, self.FN
            )
            txt = "Train loss: {:.4f} | TP: {}, TN: {}, FP1: {}, FP2: {}, FN: {} | Acc: {:.3f}, Prec: {:.3f}, Recall: {:.3f}, f1: {:.3f}, Miss Rate: {:.3f}".format(
                running_loss / ((batch_index + 1) * X.shape[0]),
                self.TP,
                self.TN,
                self.FP1,
                self.FP2,
                self.FN,
                accuracy,
                precision,
                recall,
                f1,
                miss_rate,
            )
            if batch_index % log_period == 0:
                with torch.inference_mode():
                    images = [
                        torch.unsqueeze(y[0, 0, :, :], 0).repeat(3, 1, 1).cpu(),
                        torch.unsqueeze(y_pred[0, 0, :, :], 0).repeat(3, 1, 1).cpu(),
                    ]

                    # # transform = torchvision.transforms.ToPILImage()

                    # # print(X[0, (0, 1, 2), :, :].cpu().numpy().shape)
                    # # exit()
                    # # img = transform(X[0, (0, 1, 2), :, :].cpu().numpy())
                    # tensor = X[0, (0, 1, 2), :, :] * 300
                    # # print(tensor.cpu())
                    # # exit()
                    # images.append(tensor.cpu())

                    images.append(X[0, (0, 1, 2), :, :].cpu())
                    res = X[0, (0, 1, 2), :, :] * y[0, 0, :, :]
                    images.append(res.cpu())
                    grid = torchvision.utils.make_grid(images, nrow=1)

                    torchvision.utils.save_image(
                        grid,
                        "{}/epoch_{}_batch{}.png".format(
                            self.logger.log_path, epoch, batch_index
                        ),
                    )
            self.pbar.set_description(txt)
        self.logger.save_log(txt)
        val = {
            "loss": running_loss / len(self.train_loader),
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "miss_rate": miss_rate,
            "TP": self.TP,
            "TN": self.TN,
            "FP1": self.FP1,
            "FP2": self.FP2,
            "FN": self.FN,
        }
        return val

    def validation_loop(self):
        self.model.eval()
        loss_sum = 0.0
        TP = TN = FP1 = FP2 = FN = 0
        with torch.inference_mode():
            pbar = tqdm(self.val_loader, ncols=200)
            for batch_index, (X, y) in enumerate(pbar):
                X, y = X.to(self.device), y.to(self.device)
                y_pred = self.model(X)
                loss_sum = wbce_loss(y, y_pred).item()
                y_ = y.detach().cpu().numpy()
                y_pred_ = y_pred.detach().cpu().numpy()
                y_pred_ = (y_pred_ > 0.5).astype("float32")
                (tp, tn, fp1, fp2, fn) = outcome(y_pred_, y_, sq=self.cfg.sq)
                TP += tp
                TN += tn
                FP1 += fp1
                FP2 += fp2
                FN += fn
                (accuracy, precision, recall, f1, miss_rate) = get_metric(
                    TP, TN, FP1, FP2, FN
                )
                txt = "Val loss: {:.4f} | TP: {}, TN: {}, FP1: {}, FP2: {}, FN: {} | Acc: {:.3f}, Prec: {:.3f}, Recall: {:.3f}, f1: {:.3f}, Miss Rate: {:.3f}".format(
                    loss_sum / ((batch_index + 1) * X.shape[0]),
                    TP,
                    TN,
                    FP1,
                    FP2,
                    FN,
                    accuracy,
                    precision,
                    recall,
                    f1,
                    miss_rate,
                )
                pbar.set_description(txt)
        self.logger.save_log(txt)
        val_loss = loss_sum / len(self.val_loader)
        best = False
        if val_loss < self.bast_val_loss:
            self.bast_val_loss = val_loss
            best = True
        tqdm.write("\n--- Saving weights to: {}/last.pt ---".format(self.save_dir))
        torch.save(self.model.state_dict(), "{}/last.pt".format(self.save_dir))
        if best:
            tqdm.write("--- Saving weights to: {}/best.pt ---".format(self.save_dir))
            torch.save(self.model.state_dict(), "{}/best.pt".format(self.save_dir))
        val = {
            "loss": val_loss,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "miss_rate": miss_rate,
            "TP": TP,
            "TN": TN,
            "FP1": FP1,
            "FP2": FP2,
            "FN": FN,
            "best": best,
        }
        return val

    def checkpoint(self, epoch=0):
        ckpt_dir = "{}/checkpoints".format(self.save_dir)
        if not os.path.exists(ckpt_dir):
            os.mkdir(ckpt_dir)
        latest = "{}/ckpt.pt".format(ckpt_dir)
        if os.path.exists(latest):
            os.remove(latest)

        checkpoint = {
            "net": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "epoch": epoch,
            "save_dir": self.save_dir,
            "sq": self.cfg.sq,
            "best_val_loss": self.bast_val_loss,
        }
        torch.save(checkpoint, latest)

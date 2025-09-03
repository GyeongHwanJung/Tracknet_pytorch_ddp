import os
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.nn.functional as F
import torchvision
from accelerate import Accelerator
from pathlib import Path
from tqdm import tqdm
import random
from utils.logging import Logger
from utils.metric import get_metric, outcome, wbce_loss
from utils import check_dir
from models import get_model, get_optimizer, get_scheduler
from dataloaders import create_distributed_dataloader, check_dataset


class Train:
    def __init__(self, cfg):
        checkpoint = None
        self.cfg = cfg
        self.start_epoch = 0
        self.bast_val_loss = float("inf")
        self.val_f1 = 0
        ## DDP model
        ## load model
        self.model = get_model(cfg.model, cfg.sq)
        self.rank = torch.distributed.get_rank()
        self.device = torch.device(f"cuda:{self.rank}")
        self.main_device = torch.device(f"cuda:{cfg.main_device}")  # ex) 'cuda:0'
        # print("check 1", self.rank, self.device, self.main_device)
        self.model = self.model.to(self.device)
        self.model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(self.model)
        self.model = DDP(
            self.model,
            device_ids=[self.rank],
            output_device=self.rank,
            find_unused_parameters=True,
        )
        ## save dir
        if checkpoint is None:
            if self.device == self.main_device:
                dir = Path().cwd() / "runs" / "train"
                self.save_dir = check_dir(dir, cfg.project)
                self.logger = Logger(self.save_dir, cfg)
                # self.save_dir = f"{dir}/{random.randint(0, 50)}"
        if cfg.resume is not None:
            if os.path.exists(cfg.resume):
                print("Loading checkpoint: {}".format(cfg.resume))
                checkpoint = torch.load(cfg.resume)
                cfg.sq = checkpoint["sq"]
                self.save_dir = checkpoint["save_dir"]
                self.bast_val_loss = checkpoint["best_val_loss"]
                print(self.start_epoch)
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
        # self.model_without_ddp = self.model.module  # source model
        # self.optimizer = get_optimizer(cfg.optimizer, self.model_without_ddp, cfg.lr)
        # self.scheduler = get_scheduler(
        #     cfg.scheduler, self.optimizer, int(cfg.epochs / 3), cfg.gamma
        # )
        if checkpoint is not None:
            self.model.load_state_dict(checkpoint["net"])
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.scheduler.load_state_dict(checkpoint["scheduler"])
            self.start_epoch = checkpoint["epoch"] + 1
            print(self.start_epoch)
        # data loader
        self.data_dict = check_dataset(str(cfg.path))
        self.train_path = self.data_dict["train"]
        self.val_path = self.data_dict["val"]
        self.train_loader, self.train_sampler = create_distributed_dataloader(
            self.train_path,
            cfg.imgsz,
            cfg.batch_size,
            cfg.sq,
            cfg.world_size,
            self.rank,
            shuffle=False,
            num_workers=cfg.num_workers * cfg.world_size,
        )
        self.val_loader, self.val_sampler = create_distributed_dataloader(
            self.val_path,
            cfg.imgsz,
            cfg.batch_size,
            cfg.sq,
            cfg.world_size,
            self.rank,
            shuffle=False,
            num_workers=cfg.num_workers * cfg.world_size,
        )
        self.epochs = cfg.epochs
        self.accumulation_steps = 2
        self.accelerator = Accelerator(gradient_accumulation_steps=2)
        # self.scaler = torch.cuda.amp.GradScaler(self.cfg.amp)  # amp : True or False

    def __call__(self):
        self.running()
        self.logger.tb.close()

    def running(self):
        for epoch in range(self.start_epoch, self.epochs):
            self.train_sampler.set_epoch(epoch)
            self.running_loss = 0.0
            txt = "Epoch: {} / {}".format(epoch, self.epochs)
            if self.device == self.main_device:
                self.logger.save_log(txt)
            tqdm.write(txt)
            self.pbar = tqdm(self.train_loader, ncols=200)
            train_results = self.train(epoch)
            print("lr: {}".format(self.scheduler.get_last_lr()))
            self.scheduler.step()
            if (epoch + 1) % self.accumulation_steps == 0:
                self.optimizer.step()
                self.optimizer.zero_grad()
                if self.device == self.main_device:  # main process (rank : 0)
                    valid_results = self.validation()
                    # global_results = [torch.zeros_like(valid_results) for _ in range(self.world_size)]
                    self.logger.write_tb(train_results, epoch, mode="train")
                    self.logger.write_tb(valid_results, epoch, mode="val")
                    self.checkpoint(epoch)
                torch.distributed.destroy_process_group()
            torch.distributed.destroy_process_group()
            torch.cuda.empty_cache()

    def train(self, epoch):
        self.model.train()
        log_period = 1000
        running_loss = 0.0
        TP, TN, FP1, FP2, FN = 0, 0, 0, 0, 0
        for batch_index, (X, y) in enumerate(self.pbar):
            X, y = X.to(self.device), y.to(self.device)
            # forward
            # with torch.cuda.amp.autocast():
            y_pred = self.model(X)
            loss = wbce_loss(y, y_pred)
            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()
            # backward
            # self.scaler.scale(loss).backward()
            # self.scaler.step(self.optimizer)
            # self.scaler.update()
            # metrics
            running_loss += loss.item()
            y_ = y.detach().cpu().numpy()
            y_pred_ = y_pred.detach().cpu().numpy()
            y_pred_ = (y_pred_ > 0.5).astype("float32")

            # from PIL import Image, ImageDraw, ImageFont
            # import numpy as np
            # import time

            # print(y_.shape, y_pred_.shape)
            # y_ = y_ * 255
            # y_pred_ = y_pred_ * 255
            # true = y_.astype(np.uint8)
            # true_squeezed = np.squeeze(true)
            # if true_squeezed.ndim > 2:
            #     true_squeezed = true_squeezed[0]
            # true_squeezed = true_squeezed.transpose((1, 2, 0))
            # true_image = Image.fromarray(true_squeezed)

            # pred = y_pred_.astype(np.uint8)
            # pred_squeezed = np.squeeze(pred)
            # if pred_squeezed.ndim > 2:
            #     pred_squeezed = pred_squeezed[0]
            # pred_squeezed = pred_squeezed.transpose((1, 2, 0))
            # pred_image = Image.fromarray(pred_squeezed)
            # # 두 이미지의 크기를 계산
            # width1, height1 = true_image.size
            # width2, height2 = pred_image.size

            # # 최종 이미지의 크기를 계산 (높이는 두 이미지 중 더 큰 높이를 사용)
            # total_width = width1 + width2
            # max_height = max(height1, height2) + 50  # 텍스트를 위한 여백 추가

            # # 새로운 이미지 생성
            # new_image = Image.new("RGB", (total_width, max_height), (255, 255, 255))

            # # 새 이미지에 원본 이미지 붙여넣기
            # new_image.paste(true_image, (0, 50))
            # new_image.paste(pred_image, (width1, 50))

            # # 텍스트 추가
            # draw = ImageDraw.Draw(new_image)
            # font = ImageFont.load_default()  # 기본 폰트 사용
            # draw.text((10, 10), "true", (0, 0, 0), font=font)  # 이미지1 제목
            # draw.text((width1 + 10, 10), "pred", (0, 0, 0), font=font)  # 이미지2 제목

            # # 이미지 출력
            # new_image.show()
            # time.sleep(2)

            (tp, tn, fp1, fp2, fn) = outcome(y_pred_, y_, sq=self.cfg.sq)
            TP += tp
            TN += tn
            FP1 += fp1
            FP2 += fp2
            FN += fn
            (accuracy, precision, recall, f1, miss_rate) = get_metric(
                TP, TN, FP1, FP2, FN
            )
            # logging
            txt = "Train loss: {:.4f} | TP: {}, TN: {}, FP1: {}, FP2: {}, FN: {} | Acc: {:.3f}, Prec: {:.3f}, Recall: {:.3f}, f1: {:.3f}, Miss Rate: {:.3f}".format(
                running_loss / ((batch_index + 1) * X.shape[0]),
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
            self.pbar.set_description(txt)
            # batch visualization
            if batch_index % log_period == 0:
                with torch.inference_mode():
                    images = [
                        torch.unsqueeze(y[0, 0, :, :], 0).repeat(3, 1, 1).cpu(),
                        torch.unsqueeze(y_pred[0, 0, :, :], 0).repeat(3, 1, 1).cpu(),
                    ]
                    images.append(X[0, (0, 1, 2), :, :].cpu())
                    res = X[0, (0, 1, 2), :, :] * y[0, 0, :, :]
                    images.append(res.cpu())
                    # grid = torchvision.utils.make_grid(images, nrow=1)

                    # 수정!
                    # 가정: images는 여러 크기의 이미지 텐서들을 포함하는 리스트입니다.
                    # 예를 들어, images = [torch.rand(3, 288, 512), torch.rand(3, 144, 256)]
                    resized_images = []
                    target_size = (288, 512)
                    for img in images:
                        # img가 이미 [N, C, H, W] 형태라면 unsqueeze가 필요 없습니다.
                        img = img.unsqueeze(
                            0
                        )  # 만약 img의 차원이 [C, H, W]라면 주석 해제하세요.
                        img_resized = F.interpolate(
                            img, size=target_size, mode="bilinear", align_corners=False
                        )
                        img_resized = img_resized.squeeze(
                            0
                        )  # 만약 img의 차원이 [C, H, W]였다면 주석 해제하세요.
                        resized_images.append(img_resized)
                    # resized_images = self.resize_tensors([images])
                    # 이제 모든 텐서의 크기가 같으므로 torchvision.utils.make_grid를 사용할 수 있습니다.
                    grid = torchvision.utils.make_grid(resized_images, nrow=1)

                    if self.device == self.main_device:
                        torchvision.utils.save_image(
                            grid,
                            "{}/epoch_{}_batch{}.png".format(
                                self.logger.log_path, epoch, batch_index
                            ),
                        )
        if self.device == self.main_device:
            self.logger.save_log(txt)
        train_loss = running_loss / len(self.train_loader)
        results = {
            "loss": train_loss,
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
        }
        return results

    def validation(self):
        self.model.eval()
        # self.model_without_ddp.eval()
        loss_sum = 0.0
        TP, TN, FP1, FP2, FN = 0, 0, 0, 0, 0
        with torch.inference_mode(), torch.no_grad():
            with tqdm(self.val_loader, ncols=200, unit="batch") as pbar:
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
        if self.device == self.main_device:
            self.logger.save_log(txt)
        val_loss = loss_sum / len(self.val_loader)
        best = False
        # if val_loss < self.bast_val_loss:
        #     self.bast_val_loss = val_loss
        #     best = True
        if f1 >= self.val_f1:
            self.val_f1 = f1
            best = True
        tqdm.write("\n--- Saving weights to: {}/last.pt ---".format(self.save_dir))
        torch.save(self.model.state_dict(), "{}/last.pt".format(self.save_dir))
        if best:
            tqdm.write("--- Saving weights to: {}/best.pt ---".format(self.save_dir))
            torch.save(self.model.state_dict(), "{}/best.pt".format(self.save_dir))
        results = {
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
        return results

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

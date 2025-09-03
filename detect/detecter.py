from dataloaders.dataloader import PredictDataloader
import torchvision
import torch
import cv2
import time
from collections import deque
import numpy as np
from models import get_model


class Predict:
    def __init__(self, config) -> None:
        self.cfg = config
        self.dataloader = PredictDataloader(config.source)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = get_model(config.model, config.sq, config.img_channel)
        self.model.to(self.device)
        self.model.load_state_dict(torch.load(config.weights))
        self.fps = None
        self.total = None
        self.w = None
        self.h = None
        self.fourcc = None
        self.video_end = False

    def run(self):
        for video in self.dataloader:
            self.read(str(video))

    def read(self, video):
        cap = cv2.VideoCapture(video)
        self.fps = cap.get(cv2.CAP_PROP_FPS)
        self.total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.out = cv2.VideoWriter(
            "output.mp4", self.fourcc, self.fps, (int(self.w), int(self.h))
        )
        # self.pbar = tqdm(total=self.total)
        self.count = 0
        self.start(cap)

    def start(self, cap):
        imgs = deque(maxlen=self.cfg.sq)
        while cap.isOpened():
            ret, img = cap.read()
            if not ret:
                break
            self.count += 1
            imgs.append(img)
            # print(len(imgs))
            if len(imgs) != self.cfg.sq:
                continue
            pret = time.perf_counter()
            imgs_torch = self.preprocessing(imgs)
            pret = round((time.perf_counter() - pret) * 1000, 2)

            infert = time.perf_counter()
            preds = self.model(imgs_torch)
            torch.cuda.synchronize()
            # print(1e3 * (time.perf_counter() - t))
            preds = preds[0].detach().cpu().numpy()
            infert = round((time.perf_counter() - infert) * 1000, 2)
            # print(preds.max())

            postt = time.perf_counter()
            self.postprocessing(preds, imgs)
            postt = round((time.perf_counter() - postt) * 1000, 2)
            print(
                f"{self.count}/{self.total} preprocessing: {pret}ms, inference: {infert}ms, postprocessing: {postt}ms"
            )
            imgs.clear()
        cap.release()
        self.out.release()
        cv2.destroyAllWindows()

    def preprocessing(self, imgs):
        imgs_torch = []
        for img in imgs:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_torch = torchvision.transforms.ToTensor()(img).to(self.device)
            img_torch = torchvision.transforms.functional.resize(
                img_torch, self.cfg.imgsz, antialias=True
            )
            imgs_torch.append(img_torch)
        return torch.cat(imgs_torch, dim=0).unsqueeze(0)

    def postprocessing(self, preds, imgs):
        y_preds = preds > 0.5
        y_preds = y_preds.astype("float32")
        y_preds = y_preds * 255
        y_preds = y_preds.astype("uint8")

        for i in range(self.cfg.sq):
            if np.amax(y_preds[i]) <= 0:
                self.out.write(imgs[i])
            else:
                pred_img = cv2.resize(
                    y_preds[i], (self.w, self.h), interpolation=cv2.INTER_AREA
                )
                (cnts, _) = cv2.findContours(
                    pred_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                rects = [cv2.boundingRect(ctr) for ctr in cnts]
                max_area_idx = 0
                max_area = rects[max_area_idx][2] * rects[max_area_idx][3]

                for ii in range(len(rects)):
                    area = rects[ii][2] * rects[ii][3]
                    if area > max_area:
                        max_area_idx = ii
                        max_area = area

                target = rects[max_area_idx]
                # (cx_pred, cy_pred) = (
                #     int(target[0] + target[2] / 2),
                #     int(target[1] + target[3] / 2),
                # )
                cv2.rectangle(
                    imgs[i],
                    (target[0], target[1]),
                    (target[0] + target[2], target[1] + target[3]),
                    (0, 0, 255),
                    2,
                )
                # cv2.circle(imgs[i], (cx_pred, cy_pred), 5, (0, 0, 255), -1)
                self.out.write(imgs[i])

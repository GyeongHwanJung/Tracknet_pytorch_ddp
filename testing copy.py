import cv2
import os
import torch, torchvision
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt

from models.tracknet.v0 import TrackNetV0
from models.tracknet.v1 import TrackNetV1
from models.tracknet.v2 import TrackNetV2
from models.tracknet.v3 import TrackNetV3


def re_con(gt, input_shape):
    meta = list(map(float, gt.readline().split()))
    label, norm_c_x, norm_c_y, norm_w, norm_h = meta
    label = int(label)
    img_h, img_w = input_shape

    # scale up
    c_x = norm_c_x * img_w
    c_y = norm_c_y * img_h
    w = norm_w * img_w
    h = norm_h * img_h

    # cxcywh to xyxy
    x1 = c_x - w / 2
    y1 = c_y - h / 2
    x2 = c_x + w / 2
    y2 = c_y + h / 2

    return [x1, y1, x2, y2, label]


# test

device = "cuda:0" if torch.cuda.is_available() else "cpu"
path = "./runs/train/VGG+concat_V2/best.pt"
model = TrackNetV1().to(device)
model.load_state_dict(torch.load(path))
model.eval()

input_shape = (720, 1280)
imgsz = [288, 512]

results_dict = defaultdict(dict)

# root = "./test_images&gt"
# for p in sorted(os.listdir(root)):
#     img_dir = os.path.join(root, p, "frame")
#     gt_dir = os.path.join(root, p, "gt")

root = "./test_images&gt/test07/"
img_dir = os.path.join(root, "frame")
gt_dir = os.path.join(root, "gt")
total = 0
collect = 0
no_det = 0
imgs = []
gts = []

video = cv2.VideoWriter(
    root + "test07.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720)
)

for i in sorted(os.listdir(img_dir)):
    total += 1
    n, d = i.split(".")

    img_path = os.path.join(img_dir, f"{n}.jpg")
    gt_path = os.path.join(gt_dir, f"{n}.txt")

    img = cv2.imread(img_path)
    gt = open(gt_path, "r")
    gt_info = re_con(gt, input_shape)
    img_out = cv2.rectangle(
        img,
        (int(gt_info[0]), int(gt_info[1])),
        (int(gt_info[2]), int(gt_info[3])),
        (0, 255, 255),
        2,
    )

    w = int(img.shape[1])
    h = int(img.shape[0])

    if len(imgs) < 3:
        imgs.append(img)
        gts.append(gt_info)
        continue

    # inference
    imgs_torch = []
    for img in imgs:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        img_torch = torchvision.transforms.ToTensor()(img).to(device)
        img_torch = torchvision.transforms.functional.resize(
            img_torch, imgsz, antialias=True
        )

        imgs_torch.append(img_torch)

    imgs_torch = torch.cat(imgs_torch, dim=0).unsqueeze(0)
    preds = model(imgs_torch)
    preds = preds[0].detach().cpu().numpy()

    y_preds = preds > 0.5
    y_preds = y_preds.astype("float32")
    y_preds = y_preds * 255
    y_preds = y_preds.astype("uint8")

    # t = None
    # for r in range(len(y_preds)):
    #     print()
    #     print(r, y_preds[r].shape)

    #     if np.amax(y_preds[r]) > 0:
    #         print("chekcpoint")
    #         print(r, y_preds[r].shape)

    t = 1
    if np.amax(y_preds[t]) <= 0:
        no_det += 1
        # imgs[t] = cv2.cvtColor(imgs[t], cv2.COLOR_BGR2RGB)
        video.write(img_out)
    else:
        pred_img = cv2.resize(y_preds[t], (w, h), interpolation=cv2.INTER_AREA)
        # x, y, w, h = get_ball_position(pred_frame, original_img_=frames[i])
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
        (cx_pred, cy_pred) = (
            int(target[0] + target[2] / 2),
            int(target[1] + target[3] / 2),
        )
        # print(cx_pred, cy_pred)

        # print(gts[t])
        # if t:
        # imgs[t] = cv2.cvtColor(imgs[t], cv2.COLOR_BGR2RGB)
        img_out = cv2.circle(imgs[t], (cx_pred, cy_pred), 3, (255, 0, 255), -1)
        video.write(img_out)

        # plt.figure(figsize=(54, 20))
        # plt.imshow(img_out)
        # plt.title("predict : {}".format(i))
        # plt.show()
        # else:
        #     print("no detect")

        # # if t:
        if ((gts[t][0] - 5) <= cx_pred <= (gts[t][2] + 5)) and (
            (gts[t][1] - 5) <= cy_pred <= (gts[t][3] + 5)
        ):
            # print("predict correct")
            collect += 1
        else:
            # print("predict false")
            no_det += 1

    imgs.pop(0)
    gts.pop(0)

    # no_det = total - collect
    results_dict = {"total": total, "collect": collect, "no-detected": no_det}

video.release()
print(results_dict)

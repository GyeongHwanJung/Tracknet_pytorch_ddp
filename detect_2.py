import torch
from torch import nn
import torch.nn.utils.prune as prune
import torchvision

from tqdm import tqdm
import time
import os
import sys
import cv2
import numpy as np
from pathlib import Path
from argparse import ArgumentParser
from collections import deque
from models import get_model

from models.tracknet.v0 import TrackNetV0
from models.tracknet.v1 import TrackNetV1
from models.tracknet.v2 import TrackNetV2
from models.tracknet.v3 import TrackNetV3
from models.tracknet.v4 import TrackNetV4
from models.tracknet.v5 import TrackNetV4N, TrackNetV4S


# from yolov5 detect.py
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # YOLOv5 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative


def get_ball_position(img, original_img_=None):
    ret, thresh = cv2.threshold(img, 128, 1, 0)
    thresh = cv2.convertScaleAbs(thresh)

    contours, hierarchy = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    print(len(contours))
    if len(contours) != 0:
        # find the biggest area of the contour
        c = max(contours, key=cv2.contourArea)

        if original_img_ is not None:
            # the contours are drawn here
            cv2.drawContours(original_img_, [c], -1, 255, 3)

        x, y, w, h = cv2.boundingRect(c)
        print("Center: ({}, {}) | Width: {} | Height: {}".format(x, y, w, h))

        return x, y, w, h


def parse_opt():
    parser = ArgumentParser()

    parser.add_argument(
        "--source",
        type=str,
        default=ROOT / "./infer_video/test01.mp4",
        help="Path to video.",
    )
    parser.add_argument("--save-txt", action="store_true", help="save results to *.csv")
    parser.add_argument("--view-img", action="store_true", help="show results")
    parser.add_argument(
        "--weights",
        type=str,
        default=ROOT / "best.pt",
        help="Path to trained model weights.",
    )
    parser.add_argument(
        "--project", default=ROOT / "runs/detect", help="save results to project/name"
    )
    parser.add_argument("--confidence", default=0.5, help="Confidence Threshold")

    opt = parser.parse_args()

    return opt


def main(opt):
    imgsz = [288, 512]

    source_name = os.path.splitext(os.path.basename(opt.source))[0]
    b_save_txt = opt.save_txt
    b_view_img = opt.view_img
    d_save_dir = str(opt.project)
    f_weights = str(opt.weights)
    f_source = str(opt.source)
    conf = float(opt.confidence)

    if not os.path.exists(d_save_dir):
        os.makedirs(d_save_dir)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = get_model("tracknetv4s", sq=1, img_channel=3)
    # model = TrackNetV4S().to(device)
    # prune.random_unstructured(model.dow함n_block_1.conv_1.conv, name="weight", amount=0.5)
    model.to(device)

    # model = nn.DataParallel(model)
    model.load_state_dict(torch.load(f_weights))
    model.eval()

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    vid_cap = cv2.VideoCapture(f_source)
    video_end = False

    video_len = vid_cap.get(cv2.CAP_PROP_FRAME_COUNT)
    fps = vid_cap.get(cv2.CAP_PROP_FPS)
    w = int(vid_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(vid_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(
        "{}/{}.mp4".format(d_save_dir, source_name), fourcc, fps, (w, h)
    )

    if b_save_txt:
        f_save_txt = open("{}/{}.csv".format(d_save_dir, source_name), "w")
        f_save_txt.write("frame_num,visible,x,y\n")

    if b_view_img:
        cv2.namedWindow(source_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(source_name, (w, h))

    pbar = tqdm(total=video_len)
    count = 0
    imgs = deque(maxlen=3)
    i = -1  # 아웃풋 3장 중 마지막 장을 사용함

    while vid_cap.isOpened():
        ret, img = vid_cap.read()
        if not ret:
            video_end = True
            if b_save_txt:
                f_save_txt.write("{:05},0,0,0\n".format(count + 1))
                f_save_txt.write("{:05},0,0,0\n".format(count + 2))
            break
        imgs.append(img)

        if video_end:
            break

        if len(imgs) == 3:
            imgs_torch = []
            for img in imgs:
                # https://www.geeksforgeeks.org/converting-an-image-to-a-torch-tensor-in-python/

                # # 흑백!
                # img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                # tf = torchvision.transforms.ToTensor()
                # img_torch = tf(img).to(device)

                # img_torch = torchvision.transforms.functional.resize(
                #     img_torch, imgsz, antialias=True
                # )
                # img_torch = img_torch.type(torch.float32)
                # img_torch *= 1 / 255

                # 컬러
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img_torch = torchvision.transforms.ToTensor()(img).to(
                    device
                )  # already [0, 1]

                img_torch = torchvision.transforms.functional.resize(
                    img_torch, imgsz, antialias=True
                )

                imgs_torch.append(img_torch)

            imgs_torch = torch.cat(imgs_torch, dim=0).unsqueeze(0)

            # t1 = time.time()
            start_event.record()
            preds = model(imgs_torch)
            end_event.record()
            torch.cuda.synchronize()
            # t2 = time.time()
            # runtime = round((t2 - t1) * 1000, 2)
            runtime = round(start_event.elapsed_time(end_event), 2)
            preds = preds[0].detach().cpu().numpy()
            # print(preds)

            y_preds = preds > conf
            y_preds = y_preds.astype("float32")
            y_preds = y_preds * 255
            # print(np.amax(y_preds), count)
            y_preds = y_preds.astype("uint8")
            # print(np.amax(y_preds))

            # combined_img_0 = cv2.add(y_preds[0], y_preds[1])
            # combined_img = cv2.add(combined_img_0, y_preds[2])
            if np.amax(y_preds[i]) <= 0:
                if b_save_txt:
                    f_save_txt.write("{:05},0,0,0\n".format(count))

                if b_view_img:
                    cv2.imshow(source_name, imgs[i])
                    cv2.waitKey(1)

                cv2.putText(
                    imgs[i],
                    f"infer_time: {runtime}ms",
                    (0, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                    False,
                )
                out.write(imgs[i])
                # cv2.imwrite(
                #     "{}/{:05}.jpg".format(f"{d_save_dir}/images", count), imgs[i]
                # )
                # print("{} cx: 0  cy: 0".format(count))

            else:
                pred_img = cv2.resize(y_preds[i], (w, h), interpolation=cv2.INTER_AREA)
                # image_blurry = cv2.blur(pred_img, (20, 20))

                # cv2.imshow("", image_blurry)
                # cv2.waitKey(100)
                # cv2.imshow("img", pred_img)
                # cv2.waitKey(100)
                # t3 = time.time()
                # # x, y, w, h = get_ball_position(pred_frame, original_img_=frames[i])
                (cnts, _) = cv2.findContours(
                    pred_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                rects = [cv2.boundingRect(ctr) for ctr in cnts]
                max_area_idx = 0
                max_area = rects[max_area_idx][2] * rects[max_area_idx][3]

                for ii in range(len(rects)):
                    area = rects[ii][2] * rects[ii][3]
                    if area > max_area:
                        # print(123)
                        max_area_idx = ii
                        max_area = area

                # print(max_area_idx, "\n")
                target = rects[max_area_idx]
                (cx_pred, cy_pred) = (
                    int(target[0] + target[2] / 2),
                    int(target[1] + target[3] / 2),
                )

                # a = np.argwhere(pred_img == 255)
                # y_mean = np.mean(a[:, 0])
                # x_mean = np.mean(a[:, 1])
                # (cx_pred, cy_pred) = (int(x_mean), int(y_mean))

                # t4 = time.time()
                # print(round((t4 - t3) * 1000, 2))
                # print(cx_pred, cy_pred)
                # exit()

                if b_save_txt:
                    f_save_txt.write(
                        "{:05},1,{},{}\n".format(count, cx_pred / 1280, cy_pred / 720)
                    )

                if b_view_img:
                    cv2.circle(imgs[i], (cx_pred, cy_pred), 5, (0, 0, 255), -1)
                    cv2.imshow(source_name, imgs[i])
                    cv2.waitKey(1)

                cv2.putText(
                    imgs[i],
                    f"infer_time: {runtime}ms",
                    (0, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                    False,
                )
                # cv2.circle(imgs[i], (cx_pred, cy_pred), 3, (0, 0, 255), -1)
                cv2.drawMarker(
                    imgs[i],
                    (cx_pred, cy_pred),
                    color=[0, 0, 255],
                    markerType=cv2.MARKER_CROSS,
                    markerSize=30,
                    thickness=2,
                )
                out.write(imgs[i])
                # cv2.imwrite(
                #     "{}/{:05}.jpg".format(f"{d_save_dir}/images", count), imgs[i]
                # )
                # print("{} cx: {}  cy: {}".format(count, cx_pred, cy_pred))

            count += 1
            pbar.update(1)

            if count >= video_len:
                break

        # else:  # 맨 앞의 2장은 버려지기 때문에 원본 이미지와 빈 좌표를 저장
        #     # print(count)
        #     if b_save_txt:
        #         f_save_txt.write("{:05},0,0,0\n".format(count))

        #     if b_view_img:
        #         cv2.imshow(source_name, imgs[i])
        #         cv2.waitKey(1)

        #         out.write(imgs[i])

        #     count += 1
        #     pbar.update(1)

        #     if count >= video_len:
        #         break

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # # 마지막 장을 쓰므로 필요 없는 코드
    # if b_save_txt:
    #     while count < video_len:
    #         f_save_txt.write("{:05},0,0,0\n".format(count))
    #         count += 1

    #     f_save_txt.close()

    pbar.close()
    out.release()
    vid_cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    opt = parse_opt()
    main(opt)

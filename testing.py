import cv2
import os
import pandas as pd
import numpy as np
from collections import defaultdict
from argparse import ArgumentParser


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


results_dict = defaultdict(dict)

# root = "./test_images&gt"
# for p in sorted(os.listdir(root)):
#     img_dir = os.path.join(root, p, "frame")
#     gt_dir = os.path.join(root, p, "gt")


def parse_opt():
    parser = ArgumentParser()

    parser.add_argument(
        "--vid_num",
        type=str,
        default="7",
        help="test video number.",
    )
    opt = parser.parse_args()

    return opt


def main(opt):
    vid_num = list(str(opt.vid_num).split(","))
    Acc_list = []
    for i in vid_num:
        root = f"./test_gt/test0{i}/"
        pred_dir = os.path.join(f"./test_gt/vid/test0{i}.csv")
        gt_dir = os.path.join(root, "gt")
        total = 0
        collect = 0
        no_det = 0

        input_shape = (720, 1280)

        df = pd.read_csv(pred_dir)

        for j in sorted(os.listdir(gt_dir)):
            total += 1
            n, d = j.split(".")

            gt_path = os.path.join(gt_dir, f"{n}.txt")

            gt = open(gt_path, "r")
            gt_info = re_con(gt, input_shape)

            cx_pred = (df["x"][total - 1]) * 1280
            cy_pred = (df["y"][total - 1]) * 720

            if ((gt_info[0] - 5) <= cx_pred <= (gt_info[2] + 5)) and (
                (gt_info[1] - 5) <= cy_pred <= (gt_info[3] + 5)
            ):
                # print("predict correct")
                collect += 1
            else:
                # print("predict false")
                no_det += 1

            # no_det = total - collect
            results_dict = {"total": total, "collect": collect, "no-detected": no_det}

        Acc = (collect / total) * 100
        Acc_list.append(Acc)
        print(f"[test0{i} : {results_dict}], Accuracy : {round(Acc, 2)}")

    print(f"평균 정확도 : {np.mean(Acc_list)}")


if __name__ == "__main__":
    opt = parse_opt()
    main(opt)

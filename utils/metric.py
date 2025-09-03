import torch
import cv2
import numpy as np
import torch.nn.functional as F


def WBCELoss(y_pred, y, reduce=True):
    """Weighted Binary Cross Entropy loss function defined in TrackNetV2 paper.

    Args:
        y_pred (torch.Tensor): Predicted values with shape (N, 1, H, W)
        y (torch.Tensor): Ground truth values with shape (N, 1, H, W)
        reduce (bool): Whether to reduce the loss to a single value or not

    Returns:
        (torch.Tensor): Loss value with shape (1,) if reduce, else (N, 1)
    """

    loss = (-1) * (
        torch.square(1 - y_pred) * y * torch.log(torch.clamp(y_pred, 1e-7, 1))
        + torch.square(y_pred) * (1 - y) * torch.log(torch.clamp(1 - y_pred, 1e-7, 1))
    )
    if reduce:
        return torch.mean(loss)
    else:
        return torch.mean(torch.flatten(loss, start_dim=1), 1)


def get_metric(TP, TN, FP1, FP2, FN):
    """Helper function to calculate accuracy, precision, recall, f1, miss_rate

    Args:
        TP (int): Number of true positive samples
        TN (int): Number of true negative samples
        FP1 (int): Number of type 1 false positive samples
        FP2 (int): Number of type 2 false positive samples
        FN (int): Number of false negative samples

    Returns:
        accuracy (float): Accuracy
        precision (float): Precision
        recall (float): Recall
        f1 (float): F1-score
        miss_rate (float): Miss rate
    """

    accuracy = (
        (TP + TN) / (TP + TN + FP1 + FP2 + FN) if (TP + TN + FP1 + FP2 + FN) > 0 else 0
    )
    precision = TP / (TP + FP1 + FP2) if (TP + FP1 + FP2) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1 = (
        2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    )
    miss_rate = FN / (TP + FN) if (TP + FN) > 0 else 0

    return accuracy, precision, recall, f1, miss_rate


def outcome(y_pred, y_true, tol=3, sq=3):  # [batch, 3, h, w]
    n = y_pred.shape[0]
    i = 0
    TP = TN = FP1 = FP2 = FN = 0
    while i < n:
        for j in range(sq):
            # 수정! 학습시 시퀀스의 마지막 장만 사용
            # j = -1
            if np.amax(y_pred[i][j]) == 0 and np.amax(y_true[i][j]) == 0:
                TN += 1
            elif np.amax(y_pred[i][j]) > 0 and np.amax(y_true[i][j]) == 0:
                FP2 += 1
            elif np.amax(y_pred[i][j]) == 0 and np.amax(y_true[i][j]) > 0:
                FN += 1
            elif np.amax(y_pred[i][j]) > 0 and np.amax(y_true[i][j]) > 0:
                h_pred = y_pred[i][j] * 255
                h_true = y_true[i][j] * 255
                h_pred = h_pred.astype("uint8")
                h_true = h_true.astype("uint8")

                # cv2.imshow("img", h_true)
                # cv2.waitKey(100)

                # h_pred
                (cnts, _) = cv2.findContours(
                    h_pred.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                rects = [cv2.boundingRect(ctr) for ctr in cnts]
                max_area_idx = 0
                max_area = rects[max_area_idx][2] * rects[max_area_idx][3]
                # print(j, "======================================")
                for j in range(len(rects)):
                    area = rects[j][2] * rects[j][3]
                    # print("o = ", j, "\n")
                    if area > max_area:
                        max_area_idx = j
                        max_area = area
                target = rects[max_area_idx]
                (cx_pred, cy_pred) = (
                    int(target[0] + target[2] / 2),
                    int(target[1] + target[3] / 2),
                )

                # a = np.argwhere(h_pred == 255)
                # y_mean = np.mean(a[:, 0])
                # x_mean = np.mean(a[:, 1])
                # # if int(x_mean) != cx_pred and int(y_mean) != cy_pred:
                # # print((int(x_mean), int(y_mean)), (cx_pred, cy_pred))
                # (cx_pred, cy_pred) = (int(x_mean), int(y_mean))

                # h_true
                (cnts, _) = cv2.findContours(
                    h_true.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                rects = [cv2.boundingRect(ctr) for ctr in cnts]
                max_area_idx = 0
                max_area = rects[max_area_idx][2] * rects[max_area_idx][3]
                for j in range(len(rects)):
                    area = rects[j][2] * rects[j][3]
                    # print("p = ", j, "\n")
                    if area > max_area:
                        max_area_idx = j
                        max_area = area
                target = rects[max_area_idx]
                (cx_true, cy_true) = (
                    int(target[0] + target[2] / 2),
                    int(target[1] + target[3] / 2),
                )

                # a = np.argwhere(h_true == 255)
                # y_mean = np.mean(a[:, 0])
                # x_mean = np.mean(a[:, 1])
                # # if int(x_mean) != cx_true and int(y_mean) != cy_true:
                # #     print((x_mean, y_mean), (cx_true, cy_true))
                # (cx_true, cy_true) = (int(x_mean), int(y_mean))

                dist = np.sqrt(pow(cx_pred - cx_true, 2) + pow(cy_pred - cy_true, 2))

                if dist > tol:
                    FP1 += 1
                else:
                    TP += 1
        i += 1
        # exit()
    return (TP, TN, FP1, FP2, FN)


def wbce_loss(y_true, y_pred, pos_weight=2.0):
    return (
        -1
        * (
            pos_weight
            * ((1 - y_pred) ** 2)
            * y_true
            * torch.log(torch.clamp(y_pred, min=1e-07, max=1))
            + (y_pred**2)
            * (1 - y_true)
            * torch.log(torch.clamp(1 - y_pred, min=1e-07, max=1))
        ).sum()
    )

    # # 수정!
    # # 예측된 텐서의 크기 조정 예시
    # # y_pred의 크기를 y_true와 동일하게 조정
    # y_pred_resized = F.interpolate(
    #     y_pred, size=y_true.shape[2:], mode="bilinear", align_corners=False
    # )
    # return (
    #     -1
    #     * (
    #         pos_weight
    #         * ((1 - y_pred_resized) ** 2)
    #         * y_true
    #         * torch.log(torch.clamp(y_pred_resized, min=1e-07, max=1))
    #         + (y_pred_resized**2)
    #         * (1 - y_true)
    #         * torch.log(torch.clamp(1 - y_pred_resized, min=1e-07, max=1))
    #     ).sum()
    # )

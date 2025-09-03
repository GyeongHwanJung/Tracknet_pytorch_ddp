import os
import time
import copy
import math
from collections import deque
import cv2
import numpy as np
import torch
import torchvision
import onnxruntime
import traceback
from utils import non_max_suppression, scale_boxes, LetterBox

from ultralytics.utils.checks import check_imgsz


class ONNXInference:
    def __init__(self, onnx_path):
        self.onnx_path = onnx_path

        self.session = self.get_session()
        self.input_name, self.output_names = self.get_names()
        self.input_shape = self.get_input_shape()

    def get_session(self):
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        session = onnxruntime.InferenceSession(self.onnx_path, providers=providers)
        return session

    def get_names(self):
        input_name = self.session.get_inputs()[0].name
        output_names = self.session.get_outputs()[0].name
        return input_name, output_names

    def get_input_shape(self):
        return self.session.get_inputs()[0].shape

    def __call__(self, blob):
        """output : (1,1,5,1280*1280)"""
        return self.session.run([self.output_names], {self.input_name: blob})


def preprocessing(frame, imgsz, letterbox):

    # torch.cuda.synchronize()
    # preds = preds[0].detach().cpu().numpy()

    # y_preds = preds > conf
    # y_preds = y_preds.astype("float32")
    # y_preds = y_preds * 255
    # y_preds = y_preds.astype("uint8")

    inputs = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    inputs = cv2.cvtColor(inputs, cv2.COLOR_GRAY2BGR)

    inputs = letterbox(inputs)  # (736, 1280, 3)

    inputs = np.expand_dims(inputs, axis=0)  # (1, 736, 1280, 3)
    inputs = inputs.transpose((0, 3, 1, 2))  # (1, 3, 736, 1280)
    inputs = np.ascontiguousarray(inputs)

    inputs = inputs / 255  # norm
    inputs = inputs.astype(np.float32)

    return inputs


def postprocessing(preds, inp, orig_img):
    """Post-processes predictions and returns a list of Results objects."""

    preds = torch.from_numpy(preds).to("cuda")
    preds = non_max_suppression(preds, conf_thres=0.25)

    objs = []
    for i, pred in enumerate(preds):
        pred[:, :4] = scale_boxes(
            inp.shape[2:], pred[:, :4], orig_img.shape
        )  # (x1, y1, x2, y2, conf, cls)
        objs.append(pred[0])

    return objs


def test():

    img_test = False
    vid_test = True

    onnx_path = "./save/yolov8s_best.onnx"
    # onnx_path = './save/yolov8n-p6-last.onnx'
    # onnx_path = './save/yolov8s-p2-last.onnx'
    # onnx_path = './save/yolov8s-p6-last.onnx'

    inference = ONNXInference(onnx_path)
    input_shape = inference.input_shape[-2:]

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    imgsz = (288, 512)
    h, w = imgsz
    letterbox = LetterBox(input_shape)

    ## image test
    if img_test:
        img = cv2.imread("./dataset/Professional/match1/images/game01/00000.jpg")
        img2 = cv2.imread("./dataset/Professional/match1/images/game01/00001.jpg")
        img3 = cv2.imread("./dataset/Professional/match1/images/game01/00002.jpg")
        imgs = [img, img2, img3]
        imgs_torch = []
        for img in imgs:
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
        imgs_numpy = imgs_torch.cpu().numpy()

        # img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

        # inputs = preprocessing(img, imgsz, letterbox)
        outputs = inference(imgs_numpy)[0]
        # print(type(outputs))
        # print(outputs.dtype)
        # print(outputs)
        import matplotlib.pyplot as plt

        first_channel = outputs[0, 1, :, :]
        first_channel = cv2.resize(first_channel, (1280, 720))
        plt.figure(figsize=(54, 20), facecolor="gray")
        plt.subplot(1, 2, 1)
        plt.imshow(first_channel, cmap="gray")
        plt.subplot(1, 2, 2)
        plt.imshow(img2)
        plt.show()
        # boxes = postprocessing(outputs, inputs, img)

        # x1, y1, x2, y2, conf, clss = boxes[0]
        # cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (225, 0, 255), 2)
        # cv2.putText(
        #     img,
        #     str(round(conf.item(), 2)),
        #     (int(x1), int(y1)),
        #     cv2.FONT_HERSHEY_SIMPLEX,
        #     1,
        #     (255, 0, 255),
        #     2,
        # )
        # cv2.imwrite(f"{onnx_path}.jpg", img)

    # -------------------------------------------------------------------------------

    ## video test
    if vid_test:
        video = "./inf_video/front_view1_1080p_25fps.mp4"
        # video = './test/front_view2_1080p_60fps.mp4'
        # video = './test/front_view3_4k_60fps.mkv'
        # video = './test/side_view1_1080p_30fps.mp4'
        # video = './test/side_view2_1080p_60fps.mp4'
        # video = './test/side_view3_720p_60fps.mp4'

        video_end = False
        frames = deque(maxlen=3)
        cap = cv2.VideoCapture(video)

        while cap.isOpened():
            ret, frame = cap.read()
            if ret:
                frames.append(frame)
                if len(frames) == 3:
                    imgs_torch = []
                    t1 = time.time()
                    for img in frames:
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
                    imgs_numpy = imgs_torch.cpu().numpy()

                    # frame = cv2.resize(
                    #     frame, (w, h), interpolation=cv2.INTER_AREA
                    # )  # scaling

                    # inputs = preprocessing(frame, imgsz, letterbox)
                    # print(inputs.shape)
                    t2 = time.time()
                    outputs = inference(imgs_numpy)[0]  # (1,5,1280*1280)
                    t3 = time.time()
                    # objs = postprocessing(outputs, inputs, frame)

                    preds = outputs[0]

                    y_preds = preds > 0.5
                    y_preds = y_preds.astype("float32")
                    y_preds = y_preds * 255
                    y_preds = y_preds.astype("uint8")

                    for i in range(3):
                        if np.amax(y_preds[i]) > 0:
                            pred_img = cv2.resize(
                                y_preds[i], (w, h), interpolation=cv2.INTER_AREA
                            )
                            (cnts, _) = cv2.findContours(
                                pred_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                            )
                            rects = [cv2.boundingRect(ctr) for ctr in cnts]
                            # print(rects)
                            max_area_idx = 0
                            max_area = rects[max_area_idx][2] * rects[max_area_idx][3]

                            # cv2.circle(imgs[i], (cx_pred, cy_pred), 3, (0, 0, 255), -1)
                            for target in rects:
                                (cx_pred, cy_pred) = (
                                    int((target[0] + target[2] / 2) * 3.75),
                                    int((target[1] + target[3] / 2) * 3.75),
                                )
                                # print(cx_pred, cy_pred)
                                # cv2.circle(imgs[i], (cx_pred, cy_pred), 5, (0, 0, 255), -1)
                                cv2.drawMarker(
                                    frames[i],
                                    (cx_pred, cy_pred),
                                    color=[0, 0, 255],
                                    markerType=cv2.MARKER_CROSS,
                                    markerSize=30,
                                    thickness=2,
                                )

                    t4 = time.time()
                    runtime = {
                        f"runtime : {round((t4-t1)*1000,1)}ms / "
                        f"preprocessing : {round((t2-t1)*1000,1)}ms / "
                        f"inference : {round((t3-t2)*1000,1)}ms / "
                        f"postprocessing : {round((t4-t3)*1000,1)}ms"
                    }
                    cv2.putText(
                        frames[i],
                        f"infer_time: {runtime}ms",
                        (0, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        2,
                        cv2.LINE_AA,
                        False,
                    )

            cv2.imshow("title", frame)
            if cv2.waitKey(20) == 27:
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    test()

import cv2
import torch
import torchvision

import os
import numpy as np
import time
import copy

import json
import tensorrt as trt
from collections import OrderedDict, namedtuple, deque

from utils import non_max_suppression, scale_boxes, LetterBox


class TRTInference:
    def __init__(self, engine_path, device="cpu", max_batch_size=32, verbose=False):
        self.engine_path = engine_path
        self.device = device
        self.max_batch_size = max_batch_size

        self.logger = (
            trt.Logger(trt.Logger.VERBOSE) if verbose else trt.Logger(trt.Logger.INFO)
        )

        self.engine = self.load_engine(engine_path)
        self.context = self.engine.create_execution_context()

        self.synchronize()

        self.bindings = self.get_bindings(
            self.engine, self.context, self.max_batch_size, self.device
        )
        self.bindings_addr = OrderedDict((n, v.ptr) for n, v in self.bindings.items())

        self.input_names, self.output_names = self.get_names()
        self.input_shape = self.engine.get_binding_shape(0)

    def load_engine(self, path):
        trt.init_libnvinfer_plugins(self.logger, "")
        with open(path, "rb") as f, trt.Runtime(self.logger) as runtime:
            return runtime.deserialize_cuda_engine(f.read())

    def get_names(self):
        input_names, output_names = [], []
        for _, name in enumerate(self.engine):
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                input_names.append(name)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                output_names.append(name)
        return input_names, output_names

    def get_bindings(self, engine, context, max_batch_size=32, device=None):
        """build binddings"""

        Binding = namedtuple("Binding", ("name", "dtype", "shape", "data", "ptr"))
        bindings = OrderedDict()

        for i, name in enumerate(engine):
            shape = engine.get_tensor_shape(name)
            dtype = trt.nptype(engine.get_tensor_dtype(name))

            if shape[0] == -1:
                dynamic = True
                shape[0] = max_batch_size
                if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:  # dynamic
                    context.set_input_shape(name, shape)
            data = torch.from_numpy(np.empty(shape, dtype=dtype)).to(device)
            bindings[name] = Binding(name, dtype, shape, data, data.data_ptr())

        return bindings

    def __call__(self, blob):

        for n in self.input_names:
            if self.bindings[n].shape != blob.shape:
                self.context.set_input_shape(n, blob.shape)
                self.bindings[n] = self.bindings[n]._replace(shape=blob.shape)

        self.bindings_addr.update({n: blob.data_ptr() for n in self.input_names})
        self.context.execute_v2(list(self.bindings_addr.values()))
        # outputs = {n: self.bindings[n].data for n in self.output_names}
        outputs = {n: self.bindings[n].data for n in self.output_names}

        return outputs

    def synchronize(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()


def preprocessing(frame, device, letterbox):

    inputs = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    inputs = cv2.cvtColor(inputs, cv2.COLOR_GRAY2BGR)

    inputs = letterbox(inputs)  # (736, 1280, 3)

    inputs = torch.from_numpy(inputs).to(device)
    inputs = inputs.unsqueeze(0).permute(0, 3, 1, 2).contiguous()  # (1, 3, 736, 1280)

    inputs = inputs / 255
    return inputs


def postprocessing(preds, inp, orig_img):
    """Post-processes predictions and returns a list of Results objects."""

    preds = non_max_suppression(preds, conf_thres=0.01)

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

    # engine_path = './save/yolov8n-p2-reg_max_12-last.engine'
    engine_path = "./save/yolov8s_best.engine"
    # engine_path = './save/yolov8s-p2-reg_max_8-last.engine'
    # engine_path = './save/yolov8s-p6-reg_max_8-last.engine'

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    inference = TRTInference(
        engine_path, device=device, max_batch_size=32, verbose=False
    )

    input_shape = inference.input_shape[-2:]
    imgsz = (288, 512)
    h, w = imgsz
    letterbox = LetterBox(input_shape)

    # image test
    if img_test:
        img = cv2.imread("./test/test.png")  # raw (901, 1604, 3)
        img = cv2.resize(
            img, (w, h), interpolation=cv2.INTER_AREA
        )  # scaling (720, 1280, 3)

        inputs = preprocessing(img, device, letterbox)  # (1, 3, 7xx, 1280)
        outputs = inference(inputs)["output0"]  # (1, 5, 7xx*1280)
        objs = postprocessing(outputs, inputs, img)

        for b in objs:
            x1, y1, x2, y2, conf, clss = b
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (225, 0, 255), 2)
            cv2.putText(
                img,
                str(round(conf.item(), 2)),
                (int(x1), int(y1)),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 255),
                2,
            )
        cv2.imwrite(f"{engine_path}.jpg", img)

    # video test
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
                    imgs_tensor = torch.from_numpy(imgs_numpy).float()

                    # frame = cv2.resize(
                    #     frame, (w, h), interpolation=cv2.INTER_AREA
                    # )  # scaling

                    # inputs = preprocessing(frame, imgsz, letterbox)
                    # print(inputs.shape)
                    t2 = time.time()
                    outputs = inference(imgs_torch)  # (1,5,1280*1280)
                    t3 = time.time()
                    outputs = outputs["output0"].cpu().numpy()
                    # objs = postprocessing(outputs, inputs, frame)

                    preds = outputs[0]

                    y_preds = preds > 0.6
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

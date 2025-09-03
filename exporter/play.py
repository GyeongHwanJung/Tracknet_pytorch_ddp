from ultralytics import YOLO
import cv2
import torch
import os
import numpy as np
import matplotlib.pyplot as plt
import time


def scaling(frame, input_shape):
    h, w = input_shape
    frame = cv2.resize(frame, (w,h), interpolation=cv2.INTER_AREA)
    inputs = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    inputs = cv2.cvtColor(inputs, cv2.COLOR_GRAY2BGR)
    return frame, inputs

def infer(frame, inputs, model, best=True):

    t1 = time.time()
    results = model.predict(inputs, conf=0.1, verbose=True)
    t2 = time.time()

    r = results[0].boxes
    names = results[0].names

    objs = r.data.tolist()

    if best:

        x1, y1, x2, y2, conf, label = objs[0]
        clss = names[int(label)]

        frame = cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255,0,255), 2)
        cv2.putText(frame, str(round(conf,2)), (int(x1), int(y1)), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,255), 2)
        cv2.putText(frame, f'runtime : {round((t2-t1)*1000,1)}ms', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,255), 2)
    else:
        for o in objs:
            x1, y1, x2, y2, conf, label = o
            clss = names[int(label)]

            frame = cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255,0,255), 2)
            cv2.putText(frame, str(round(conf,2)), (int(x1), int(y1)), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,255), 2)
            cv2.putText(frame, f'runtime : {round((t2-t1)*1000,1)}ms', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,255), 2)

    return frame

def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    ## useful models
    input_shape = (720,1280)        # h, w
    # det = YOLO('./runs/yolov8n-p2-reg_max_12-last.pt').to(device)
    # det = YOLO('./runs/yolov8n-p6-reg_max_4-last.pt').to(device)
    # det = YOLO('./reg_max_exp/yolov8s-p2-reg_max_12-last.pt').to(device)
    det = YOLO('./reg_max_exp/yolov8s-p6-reg_max_12-last.pt').to(device)
    
    # video = './test/front_view1_1080p_25fps.mp4'
    # video = './test/front_view2_1080p_60fps.mp4'
    # video = './test/front_view3_4k_60fps.mkv'
    # video = './test/side_view1_1080p_30fps.mp4'
    # video = './test/side_view2_1080p_60fps.mp4'
    video = './test/side_view3_720p_60fps.mp4'
    
    cap = cv2.VideoCapture(video)
    while cap.isOpened():

        ret, frame = cap.read()

        if ret:
            try:
                frame, inputs = scaling(frame, input_shape)
                frame = infer(frame, inputs, det, best=False)

            except:
                pass
            
            cv2.imshow('title', frame)
            if cv2.waitKey(20) == 27:
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
# import pandas as pd

# # num = "07"
# # df = pd.read_csv(f"./dataset/Professional/match1/labels/game{num}.csv")
# num = "01"
# df = pd.read_csv(f"./temp/match3/game{num}/Label.csv")

# # 컬럼 순서 변경 및 'visible' 컬럼의 값 1로 통일
# df = df[["frame_num", "visible", "x", "y"]]
# df["visible"] = 1

# # frame_num 컬럼의 값을 5자리로 포맷팅하여 저장
# df["frame_num"] = df["frame_num"].apply(lambda x: "{:05}".format(x))

# # 변경된 데이터프레임을 CSV 파일로 저장
# # df.to_csv(f"./dataset/Professional/match1/labels/game{num}.csv", index=False)
# df.to_csv(f"./temp/match3/game{num}.csv", index=False)


# # ------------------------------------------------------------------------------

# import os
# import shutil

# num = "0"
# folder_path = f"./dataset/Test/match1/images"

# file_list = os.listdir(folder_path)
# file_list.sort()

# counter = 0

# for file_name in file_list:
#     file_extension = os.path.splitext(file_name)[1]

#     new_file_name = f"{str(counter).zfill(5)}{file_extension}"

#     src_path = os.path.join(folder_path, file_name)
#     dst_path = os.path.join(folder_path, new_file_name)
#     shutil.move(src_path, dst_path)

#     counter += 1

# print("파일 이름 변경이 완료되었습니다.")


# # --------------------------------------------------------------------------------
# import os
# import pandas as pd

# # path = "./dataset/Professional/match3/images/game01"

# # images = sorted(os.listdir(path))
# # count = 0
# # for i in images:
# #     os.rename(path + "/" + i, f"{path}/{count:05d}.jpg")
# #     count += 1


# # num = "01"
# # csv_file_path = f"./dataset/Professional/match3/labels/game01.csv"
# csv_file_path = "./test_gt/vid/test07.csv"

# df = pd.read_csv(csv_file_path)

# # frame_num 컬럼을 정렬하여 순차적으로 채워넣기
# df["frame_num"] = range(len(df))

# # frame_num 컬럼을 5자리 숫자로 포맷팅하여 다시 저장
# df["frame_num"] = df["frame_num"].apply(lambda x: f"{x:05d}")

# df.to_csv(csv_file_path, index=False)

# print("CSV 파일 이름 변경이 완료되었습니다.")


# # csv파일 형식 변경---------------------------------------------------------------
# import pandas as pd
# import os

# # num = "14"
# # game_folder = f"./temp/game{num}"

# # df = pd.read_csv(f"{game_folder}/Label.csv")

# df = pd.read_csv("test_images&gt/vid/test07_new_infer.csv")

# df["frame_num"] = ""
# df["frame_num"] = df.index.map(lambda x: f"{x:05}")
# # df["visible"] = 1
# # df.loc[~df["x-coordinate"].isnull(), "visible"] = 1
# # df["x"] = df["x-coordinate"] / 1280
# # df["y"] = df["y-coordinate"] / 720
# df = df[["frame_num", "visible", "x", "y"]]

# # df.to_csv(f"./temp/match4/game{num}.csv", index=False)
# df.to_csv("test_images&gt/vid/test07_new_infer.csv", index=False)


# # img 이름 수정-------------------------------------------------------------------------------
# import os
# import shutil

# game_folder = f"./extracted_images"
# # os.remove(f"{game_folder}/Label.csv")
# name = sorted(os.listdir(game_folder))
# count = 0
# for i in name:
#     os.rename(f"{game_folder}/{i}", f"{game_folder}/{count:05d}.jpg")
#     count += 1


# import pandas as pd

# # 빈 DataFrame 생성
# df = pd.DataFrame(index=range(102))

# # frame_num 컬럼 추가 및 초기화
# df["frame_num"] = df.index.map(lambda x: f"{x:05}")

# # visible 컬럼 추가 및 초기화
# df["visible"] = 0

# # x와 y 컬럼 추가 및 초기화 (빈 문자열로)
# df["x"] = ""
# df["y"] = ""

# # 결과를 CSV 파일로 저장
# df.to_csv("./temp/결과파일.csv", index=False)

# print("작업이 완료되었습니다.")


# # 이미지와 label 매칭------------------------------------------------------------------------------
# import os
# import pandas as pd

# num = "05"
# folder_path = f"./dataset/Professional/match2/images/game{num}"

# csv_path = f"./dataset/Professional/match2/labels/game{num}.csv"

# image_files = [
#     int(file.split(".")[0])
#     for file in os.listdir(folder_path)
#     if file.endswith((".jpg", ".png", ".jpeg"))
# ]

# df = pd.read_csv(csv_path)

# # frame_num 컬럼이 이미지 파일명 리스트에 없는 경우 해당 row 삭제
# df = df[df["frame_num"].isin(image_files)]
# df["frame_num"] = df["frame_num"].apply(lambda x: f"{x:05}")

# os.remove(csv_path)
# df.to_csv(csv_path, index=False)

# print("작업이 완료되었습니다.")

# # gt 이름 수정------------------------------------------------------------------------------
# import os

# num = "07"
# path = f"./test_gt/test{num}/"

# img_name = sorted(os.listdir(path + "frame"))
# for i in img_name:
#     new_imgname = int(i.split(".")[0].split("_")[2])
#     os.rename(f"{path}frame/{i}", f"{path}frame/{new_imgname:05d}.jpg")

# txt_name = sorted(os.listdir(path + "gt"))
# for j in txt_name:
#     new_txtname = int(j.split(".")[0].split("_")[2])
#     os.rename(f"{path}gt/{j}", f"{path}gt/{new_txtname:05d}.txt")

# # ------------------------------------------------------------------------------
# import pandas as pd
# import os

# path = "dataset/Professional/match2/labels/game05.csv"
# df = pd.read_csv(path)

# # x와 y를 1280과 720으로 나누기
# df["x"] = df["x"] / 1920
# df["y"] = df["y"] / 1080

# # 결과를 새로운 CSV 파일로 저장
# os.remove(path)
# df.to_csv(path, index=False)

# # 이미지 3분의 1로 줄이기-------------------------------------------------------------------------------
# import os
# import shutil


# def keep_every_third_image(input_folder, output_folder):
#     # 폴더 내의 이미지 파일 목록 가져오기
#     image_files = [f for f in os.listdir(input_folder) if f.lower().endswith((".jpg"))]

#     # 3의 배수번째 이미지만 남기기
#     for i, image_file in enumerate(image_files):
#         if (i + 1) % 3 != 0:
#             # 3의 배수번째가 아닌 이미지 파일 삭제
#             file_path = os.path.join(input_folder, image_file)
#             os.remove(file_path)
#         # else:
#         # 3의 배수번째 이미지를 다른 폴더로 복사할 경우 아래 라인 사용
#         # shutil.copy(os.path.join(input_folder, image_file), output_folder)


# # 입력 폴더와 출력 폴더 설정
# input_folder = "./dataset/Professional/match2/images/game05"
# output_folder = ""

# # # 출력 폴더가 없다면 생성
# # if not os.path.exists(output_folder):
# #     os.makedirs(output_folder)

# # 이미지 유지 및 삭제 함수 호출
# keep_every_third_image(input_folder, output_folder)


# # -----------------------------------------------------------------------------
# import cv2
# import torchvision
# import numpy as np

# path = "./dataset/Professional/match1/images/game01/00000.jpg"
# path2 = "/home/robin/code/TrackNetV2-pytorch/dataset/Professional/match3/images/game04/01610.jpg"
# img = cv2.imread(path)
# # img = torchvision.io.read_image(path2)
# img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
# tf = torchvision.transforms.ToTensor()
# img = tf(img_gray)
# print(img.shape)

# # -----------------------------------------------------------------------------
# from collections import deque

# imgs = deque(maxlen=3)
# for i in range(100):
#     imgs.append(i)
#     print(imgs)
#     if len(imgs) == 3:
#         print("---processing---")

# # 이미지들을 동영상으로---------------------------------------------------------------
# import cv2
# import os

# # 이미지가 있는 디렉토리
# image_folder = "./test_gt/test07/frame"
# video_name = "./test_gt/vid/test07.mp4"

# images = [img for img in os.listdir(image_folder) if img.endswith(".jpg")]
# images.sort()  # 이미지를 순서대로 정렬

# # 동영상 설정: 첫 번째 이미지로부터 해상도 추출
# frame = cv2.imread(os.path.join(image_folder, images[0]))
# height, width, layers = frame.shape
# size = (width, height)

# # 동영상 생성
# out = cv2.VideoWriter(video_name, cv2.VideoWriter_fourcc(*"mp4v"), 30, size)

# for image in images:
#     frame = cv2.imread(os.path.join(image_folder, image))
#     out.write(frame)

# out.release()


# # 동영상을 이미지로----------------------------------------------------------------
# import cv2
# import os
# from tqdm import tqdm

# # 동영상 파일 경로
# video_path = "./inf_video/court_view.mp4"

# # 저장할 이미지의 디렉토리 생성
# image_folder = "extracted_images"
# if not os.path.exists(image_folder):
#     os.makedirs(image_folder)

# # 동영상 파일 열기
# cap = cv2.VideoCapture(video_path)
# video_len = cap.get(cv2.CAP_PROP_FRAME_COUNT)

# # 동영상이 열렸는지 확인
# if not cap.isOpened():
#     print("Error: Could not open video.")
#     exit()

# # 프레임별로 읽기
# pbar = tqdm(total=video_len)
# frame_num = 0
# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break

#     # 이미지 파일로 저장
#     image_name = f"{image_folder}/{frame_num:05d}.jpg"
#     frame = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
#     cv2.imwrite(image_name, frame)
#     frame_num += 1
#     pbar.update(1)

# # 동영상 파일 닫기
# pbar.close()
# cap.release()


# # 이미지파일 삭제----------------------------------------------------------------------
# import os

# path = "./extracted_images"

# images = os.listdir(path)

# for i in images:
#     name = i.split(".")[0]
#     if int(name) > 5251:
#         os.remove(path + "/" + i)


# # 안쓰는 이미지 제거-----------------------------------------------------------------------------
# import os
# import pandas as pd

# img_path = "./images"
# csv_path = "./labels.csv"

# imgs = sorted(os.listdir(img_path))
# df = pd.read_csv(csv_path)
# img_list = df["frame_num"].tolist()

# for name in img_list:
#     name = int(f"{name:05d}")

# for i, img in enumerate(imgs):
#     if int(img.split(".")[0]) in img_list:
#         pass
#     else:
#         # print(img, "not in csv \n")
#         os.remove(f"{img_path}/{img}")

# # 이름변경(새로 인덱싱)----------------------------------------------------------------------------------
# import os
# import pandas as pd

# img_path = "./images"
# csv_path = "./labels.csv"

# imgs = sorted(os.listdir(img_path))
# count = 0
# for i in imgs:
#     os.rename(f"{img_path}/{i}", f"{img_path}/{count:05d}.jpg")
#     count += 1

# df = pd.read_csv(csv_path)

# df["frame_num"] = df.index.map(lambda x: f"{x:05}")
# df.to_csv(csv_path, index=False)

# --------------------------------------------------------------------------------
import numpy as np
import matplotlib.pyplot as plt


def generate_binary_heatmap(w, h, cx, cy, radius):
    """
    Generates a binary heatmap.

    Parameters:
        w (int): Width of the heatmap.
        h (int): Height of the heatmap.
        cx (int): X coordinate of the center point.
        cy (int): Y coordinate of the center point.
        radius (int): Radius around the center point to mark as 1.

    Returns:
        np.ndarray: A binary heatmap with the specified center marked.
    """
    # Initialize an empty heatmap
    heatmap = np.zeros((h, w), dtype=np.float32)

    # Create a grid of coordinates
    x = np.arange(w)
    y = np.arange(h)
    xx, yy = np.meshgrid(x, y)

    # Calculate the distance from the center point to each pixel
    distances = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)

    # Mark pixels within the specified radius as 1
    heatmap[distances <= radius] = 1

    return heatmap


# Heatmap parameters
width, height = 100, 100
center_x, center_y = 50, 50
radius = 10

# Generate the heatmap
binary_heatmap = generate_binary_heatmap(width, height, center_x, center_y, radius)

# Visualize the heatmap
plt.imshow(binary_heatmap, cmap="hot", interpolation="nearest")
plt.title("Binary Heatmap Example")
plt.show()

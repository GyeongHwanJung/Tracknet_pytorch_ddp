# # csv파일 형식 변경---------------------------------------------------------------
# import pandas as pd
# import os


# game_folder = "./temp/game08"

# for i in range(1, len(os.listdir(game_folder)) + 1):
#     input_path = game_folder + f"/Clip{i:02d}/"
#     df = pd.read_csv(input_path + "Label.csv")

#     df["frame_num"] = df["file name"].apply(lambda x: x.split(".")[0])
#     df["visible"] = 0
#     df.loc[~df["x-coordinate"].isnull(), "visible"] = 1
#     df["x"] = df["x-coordinate"] / 1280
#     df["y"] = df["y-coordinate"] / 720
#     df = df[["frame_num", "visible", "x", "y"]]

#     df.to_csv(f"./temp/csvs/Clip{i:02d}.csv", index=False)

#     # os.remove(input_path + "Label.csv")
#     print(f"Clip{i} done!")

# '''
# game10 - 1,3,5,12,13
# game11 - 4,10,13,15
# '''

# # img 병합-------------------------------------------------------------------------------
# import os
# import shutil

# clips = sorted(os.listdir(game_folder))

# val = 0
# for i in clips:
#     os.remove(f"{game_folder}/{i}/Label.csv")
#     files = sorted(os.listdir(game_folder + "/" + i))
#     for j in files:
#         new_filename = f"{(int(j.split('.')[0]) + val):05d}.jpg"
#         os.rename(f"{game_folder}/{i}/{j}", f"{game_folder}/{i}/{new_filename}")
#     val += 1000

# for n in clips:
#     files = sorted(os.listdir(game_folder + "/" + n))
#     for m in files:
#         shutil.move(
#             f"{game_folder}/{n}/{m}",
#             f"{game_folder}/{m}",
#         )

# name = sorted(os.listdir(game_folder))
# count = 0
# for i in name:
#     os.rename(f"{game_folder}/{i}", f"{game_folder}/{count:05d}.jpg")
#     count += 1


# # csv 병합-------------------------------------------------------------------------------
# import pandas as pd
# import os


# # 합칠 CSV 파일들이 있는 폴더 경로
# folder_path = "./temp/csvs"

# # 빈 DataFrame 생성
# merged_df = pd.DataFrame()

# # 폴더 안의 CSV 파일들을 읽어서 하나의 DataFrame으로 합치기
# for filename in sorted(os.listdir(folder_path)):
#     if filename.endswith(".csv"):
#         file_path = os.path.join(folder_path, filename)
#         df = pd.read_csv(file_path)

#         # frame_num 업데이트: 이전 파일의 마지막 frame_num 값 + 1부터 시작
#         if not merged_df.empty:
#             last_frame_num = merged_df["frame_num"].iloc[-1]
#             df["frame_num"] = df["frame_num"] + last_frame_num + 1

#         # 현재 파일의 데이터를 합치기
#         merged_df = pd.concat([merged_df, df], ignore_index=True)

# # frame_num을 00001 형식으로 포맷팅
# merged_df["frame_num"] = merged_df["frame_num"].apply(lambda x: "{:05}".format(x))

# # 합쳐진 데이터를 CSV 파일로 저장 (index 및 index label 제거, frame_num을 문자열로 포맷팅)
# merged_df.to_csv("./temp/merged_output.csv", index=False, index_label=False)
# print("Merged CSV file saved as merged_output.csv")


# # 좌표 없는 파일 삭제--------------------------------------------------------------------------------------------
# import pandas as pd
# import os


# def find_empty_x_column_frame_num(csv_file_path):
#     data = pd.read_csv(csv_file_path)
#     empty_x_rows = data[data["x"].isnull()]
#     frame_nums = empty_x_rows["frame_num"].tolist()
#     data.dropna(subset=["x"], inplace=True)
#     data.to_csv(csv_file_path, index=False)

#     # 반환된 frame_nums 리스트의 각 요소에 ".jpg"를 추가하고 파일이 존재하면 삭제
#     for frame_num in frame_nums:
#         file_path = os.path.join(
#             f"./dataset/images/game{folder}/", f"{frame_num:05d}.jpg"
#         )
#         if os.path.exists(file_path):
#             os.remove(file_path)
#             print(f"Deleted {frame_num}.jpg from the other directory.")

#     return frame_nums


# folder = "08"
# csv_file_path = f"./dataset/csvs/game{folder}.csv"
# empty_x_frame_nums = find_empty_x_column_frame_num(csv_file_path)

# print("Frame numbers with empty 'x' column:", empty_x_frame_nums)

# df = pd.read_csv(f"./dataset/csvs/game{folder}.csv")

# # frame_num 컬럼의 값을 5자리로 포맷팅하여 저장
# df["frame_num"] = df["frame_num"].apply(lambda x: "{:05}".format(x))

# # 포맷팅된 데이터를 CSV 파일로 저장
# df.to_csv(f"dataset/csvs/game{folder}.csv", index=False)
# print("formatting done!")


# # ------------------------------------------------------------------------------
# import cv2
# import os
# import pandas as pd
# import matplotlib.pyplot as plt

# # # 이미지 경로와 어노테이션 좌표 파일의 경로
# # num = "01"
# # image_path = f"./dataset/Professional/match3/images/game{num}"
# # annotation_file = f"./dataset/Professional/match3/labels/game{num}.csv"

# image_path = f"./extracted_images"
# annotation_file = f"./Label.csv"

# # CSV 파일 읽어오기
# annotations = pd.read_csv(annotation_file)

# start_frame_num = 0


# # 이미지 로드 함수
# def load_image(image_filename):
#     image = cv2.imread(image_filename)
#     return image


# # 히트맵 생성 함수
# def create_heatmap(image, coordinates, color):
#     heatmap = image.copy()
#     for coord in coordinates:
#         x, y = int(coord[0] * image.shape[1]), int(coord[1] * image.shape[0])
#         cv2.circle(heatmap, (x, y), radius=3, color=color, thickness=-1)
#     return heatmap


# # 이미지와 히트맵 표시
# for index, row in annotations[annotations["frame_num"] >= start_frame_num].iterrows():
#     frame_num, x, y, visible = row["frame_num"], row["x"], row["y"], row["visible"]
#     image_filename = f"{image_path}/{int(frame_num):05d}.jpg"
#     if os.path.exists(image_filename):
#         print(image_filename)
#         image = load_image(image_filename)
#         annotated_coordinates = [(x, y)]  # CSV 파일에서 읽어온 좌표를 리스트로 변환
#         heatmap = create_heatmap(
#             image, annotated_coordinates, (0, 0, 255)
#         )  # 빨간색 히트맵 생성

#         # 이미지와 히트맵 표시
#         plt.figure(figsize=(54, 20), facecolor="gray")
#         plt.subplot(1, 2, 1)
#         plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
#         plt.title(f"Frame {frame_num} - Original Image")
#         plt.axis("off")

#         plt.subplot(1, 2, 2)
#         plt.imshow(cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB))
#         plt.title(f"Frame {frame_num} - Heatmap")
#         plt.axis("off")

#         plt.show()


# # ------------------------------------------------------------------------------
# import cv2
# import os
# import matplotlib.pyplot as plt

# # 이미지 경로와 어노테이션 좌표 파일의 경로
# root = "./test_images&gt/test07/"
# images = sorted(os.listdir(root + "frame"))
# gts = sorted(os.listdir(root + "gt"))


# # 이미지 로드 함수
# def load_image(image_filename):
#     image = cv2.imread(image_filename)
#     return image


# def re_con(gt, input_shape):
#     f = open(gt, "r")
#     meta = list(map(float, f.read().split()))
#     label, norm_c_x, norm_c_y, norm_w, norm_h = meta
#     label = int(label)
#     img_h, img_w = input_shape[0], input_shape[1]

#     # scale up
#     c_x = norm_c_x * img_w
#     c_y = norm_c_y * img_h
#     w = norm_w * img_w
#     h = norm_h * img_h

#     # cxcywh to xyxy
#     x1 = c_x - w / 2
#     y1 = c_y - h / 2
#     x2 = c_x + w / 2
#     y2 = c_y + h / 2

#     return [x1, y1, x2, y2, label]


# # 이미지와 히트맵 표시
# for i in images:
#     if os.path.exists(root + "frame/" + i):
#         print(i)
#         image = load_image(root + "frame/" + i)
#         txt = i.split(".")[0]
#         box = re_con(root + "gt/" + txt + ".txt", image.shape)

#         img_out = cv2.rectangle(
#             image,
#             (int(box[0]), int(box[1])),
#             (int(box[2]), int(box[3])),
#             (0, 255, 255),
#             2,
#         )

#         # 이미지와 히트맵 표시
#         plt.figure(figsize=(50, 20), facecolor="gray")

#         plt.imshow(cv2.cvtColor(img_out, cv2.COLOR_BGR2RGB))
#         plt.title(f"Frame {i} - Heatmap")
#         plt.axis("off")

#         plt.show()

# ------------------------------------------------------------------------------
# import cv2
# import os


# def create_video_from_images(image_folder, output_path, fps=30):
#     images = [img for img in os.listdir(image_folder) if img.endswith(".jpg")]
#     images.sort()  # 정렬하여 이미지 순서 보장

#     frame = cv2.imread(os.path.join(image_folder, images[0]))
#     height, width, layers = frame.shape

#     video = cv2.VideoWriter(
#         output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
#     )

#     for image in images:
#         img_path = os.path.join(image_folder, image)
#         frame = cv2.imread(img_path)
#         video.write(frame)

#     cv2.destroyAllWindows()
#     video.release()
#     print("done")


# if __name__ == "__main__":
#     image_folder = "./test_images&gt/test07/frame"
#     output_path = "./test_images&gt/vid/test07.mp4"
#     create_video_from_images(image_folder, output_path)


# # 해상도 변경----------------------------------------------------------------------
# from PIL import Image
# import os
# import tqdm


# def resize_image(input_path, output_path, new_width, new_height):
#     image = Image.open(input_path)
#     resized_image = image.resize((new_width, new_height))
#     resized_image.save(output_path)


# # new_width = 1280
# # new_height = 720

# # path = "./dataset/Professional/match2/images/game05"
# # imgs = os.listdir(path)
# # for i in imgs:
# #     resize_image(f"{path}/{i}", f"{path}/{i}", new_width, new_height)


# # ------------------------------------------------------------------------------
# import cv2


# def extract_frames(video_path, output_path, interval=2):
#     cap = cv2.VideoCapture(video_path)

#     total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#     fps = int(cap.get(cv2.CAP_PROP_FPS))

#     import os

#     os.makedirs(output_path, exist_ok=True)

#     # 프레임 추출
#     for frame_number in range(0, total_frames, interval):
#         # 프레임 읽기
#         cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
#         ret, frame = cap.read()

#         if not ret:
#             break

#         # 이미지 저장
#         image_path = os.path.join(output_path, f"{frame_number // interval:05d}.jpg")
#         cv2.imwrite(image_path, frame)

#     # 동영상 파일 닫기
#     cap.release()


# if __name__ == "__main__":
#     video_file_path = "./video/RG_2.mp4"  # 동영상 파일 경로 입력
#     output_directory = "./temp/"  # 이미지를 저장할 디렉토리 경로 입력

#     # extract_frames(video_file_path, output_directory)

#     imgs = os.listdir(output_directory)
#     for i in imgs:
#         resize_image(f"{output_directory}/{i}", f"{output_directory}/{i}", 1280, 720)


# # ------------------------------------------------------------------------------
# import pandas as pd
# import os

# # CSV 파일을 읽어옵니다. 파일 경로는 실제 파일의 위치에 맞게 수정하세요.
# root = "./dataset/Professional/match3/labels"

# file_path = os.listdir(root)

# for i in file_path:
#     data = pd.read_csv(f"{root}/{i}")
#     # "visible" 열이 0인 행을 필터링하고 개수를 세어줍니다.
#     visible_zero_count = len(data[data["visible"] == 0])
#     print(f"{i}의 Negative 개수: {visible_zero_count}")


# import random

# # 0부터 1까지의 난수를 생성하고, 그에 따라 홀수 또는 짝수를 선택합니다.
# random_number = random.random()

# if random_number < 0.5:
#     choice = "홀수"
# else:
#     choice = "짝수"

# print(f"선택된 것: {choice}")


# yolo 어노테이션을 tracknet용으로---------------------------------------------------------------------------
import pandas as pd
import os
import csv

label = f"./test_txt/"

with open(f"./Label.csv", "w", newline="") as csvfile:
    fieldnames = ["frame_num", "visible", "x", "y"]
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()

    txt_files = [file for file in os.listdir(label) if file.endswith(".txt")]
    txt_files.sort()

    for txt_file in txt_files:
        with open(label + txt_file, "r") as file:
            line = file.read()
            if line == "":
                writer.writerow(
                    {
                        "frame_num": f"{txt_file.rstrip('.txt')}",  # 파일 이름은 txt 파일의 이름으로 설정
                        "visible": "0",  # visibility는 1로 고정
                        "x": "",
                        "y": "",
                    }
                )
                continue

            # 텍스트 파일의 각 라인에서 x, y 좌표값 추출 (예시로 두 개의 숫자로 가정)
            x = float(line.strip().split(" ")[1])
            y = float(line.strip().split(" ")[2])

            writer.writerow(
                {
                    "frame_num": f"{txt_file.rstrip('.txt')}",  # 파일 이름은 txt 파일의 이름으로 설정
                    "visible": "1",  # visibility는 1로 고정
                    "x": x,
                    "y": y,
                }
            )

print("CSV 파일이 생성되었습니다.")

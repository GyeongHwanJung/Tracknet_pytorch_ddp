import os
import torch
import pandas as pd
import numpy as np
import torchvision
from torch.utils.data import Dataset
from pathlib import Path
from tqdm import tqdm
import cv2


# assert match/images exist, return path/images/xxx list
def get_match_image_list(match_path):
    base_images = os.path.join(match_path, "images")
    assert os.path.exists(base_images), base_images + " is invalid"

    image_dir_list = [f.path for f in os.scandir(base_images) if f.is_dir()]
    return image_dir_list


# return all match image list
def get_rally_image_list(rally_path):
    image_dir_list = []

    for match_name in os.listdir(rally_path):
        image_dir_list.extend(
            get_match_image_list(os.path.join(rally_path, match_name))
        )

    return image_dir_list


class LoadImagesAndLabels(Dataset):
    def __init__(self, path, imgsz=[288, 512], batch_size=1, sq=3) -> None:
        self.imgsz = imgsz
        self.path = path
        self.batch_size = batch_size
        self.sq = sq

        self.image_dir_list = []
        self.label_path_list = []
        self.df_list = []
        self.lens = []

        if isinstance(path, str):
            path = [path]
        if path[0][-1] == "/":
            self.suffix = Path(path[0]).glob("*").__next__().suffix
        else:
            self.suffix = (Path(path[0]) / "").glob("*").__next__().suffix
        for p in path:
            if p[-1] == "/":
                p = p[:-1]

            if "images" in p:  # image
                self.image_dir_list.append(p)
            elif "match" in p:  # match
                self.image_dir_list.extend(get_match_image_list(p))
            else:  # rally
                self.image_dir_list.extend(get_rally_image_list(p))

        for csv_path in self.image_dir_list:
            label_path = "{}.{}".format(csv_path.replace("images", "labels"), "csv")
            self.label_path_list.append(label_path)

            df = pd.read_csv(label_path)
            df_len = len(df.index)
            print(f"{csv_path} data len : {df_len}")
            self.lens.append(df_len - self.sq + 1)
            self.df_list.append(df)
        self._data_check()

    def __len__(self):
        return sum(self.lens)

    def __getitem__(self, index):
        rel_index = index

        for ix in range(len(self.lens)):
            if rel_index < self.lens[ix]:
                break
            else:
                rel_index -= self.lens[ix]

        w = self.imgsz[1]
        h = self.imgsz[0]
        df = self.df_list[ix]

        heatmaps = []

        for iy in range(self.sq):
            visible = df["visible"][rel_index + iy]
            x = df["x"][rel_index + iy]
            y = df["y"][rel_index + iy]
            try:
                if visible == 0:
                    heatmap = self._gen_heatmap(w, h, -1, -1)
                else:
                    heatmap = self._gen_heatmap(w, h, int(w * x), int(h * y))
            except:
                print(f"error: {self.image_dir_list[ix]} {rel_index + iy}")
                exit()
            heatmaps.append(heatmap)

        # # 수정! : 시퀀스 중 마지막 장만 사용
        # visible = df["visible"][rel_index + 2]
        # x = df["x"][rel_index + 2]
        # y = df["y"][rel_index + 2]
        # try:
        #     if visible == 0:
        #         heatmap = self._gen_heatmap(w, h, -1, -1)
        #     else:
        #         heatmap = self._gen_heatmap(w, h, int(w * x), int(h * y))
        # except:
        #     print(f"error: {self.image_dir_list[ix]} {rel_index + 2}")
        #     exit()
        # heatmaps.append(heatmap)

        heatmaps = torch.tensor(
            np.array(heatmaps), requires_grad=False, dtype=torch.float32
        )
        images = self._get_sample(self.image_dir_list[ix], rel_index)

        return images, heatmaps

    def _get_sample(self, image_dir, image_rel_index):
        images = []
        for i in range(self.sq):
            image_path = f"{image_dir}/{(image_rel_index + i):05d}{self.suffix}"

            # # 흑백!
            # img = cv2.imread(image_path)
            # img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            # tf = torchvision.transforms.ToTensor()
            # img = tf(img)
            # img = torchvision.io.read_image(
            #     image_path, torchvision.io.ImageReadMode.GRAY
            # )

            img = torchvision.io.read_image(image_path)
            img = torchvision.transforms.functional.resize(
                img, self.imgsz, antialias=True
            )
            img = img.type(torch.float32)
            img *= 1 / 255
            images.append(img)

        return torch.concatenate(images)

    def _gen_heatmap(self, w, h, cx, cy, r=2.5, mag=1):
        # V0
        # if cx <= 0 or cy <= 0:
        #     return np.zeros((h, w))
        # x, y = np.meshgrid(np.linspace(1, w, w), np.linspace(1, h, h))
        # heatmap = ((y - (cy + 1)) ** 2) + ((x - (cx + 1)) ** 2)
        # heatmap[heatmap <= r**2] = 1
        # heatmap[heatmap > r**2] = 0

        # return heatmap * mag

        # V1
        heatmap = np.zeros((h, w), dtype=np.float32)
        if cx <= 0 or cy <= 0:
            return heatmap

        # Define the square region around the center point (cx, cy)
        x_start = max(int(cx - r), 0)
        x_end = min(int(cx + r) + 1, w)
        y_start = max(int(cy - r), 0)
        y_end = min(int(cy + r) + 1, h)

        # Create a grid of coordinates within the defined region
        x = np.arange(x_start, x_end)
        y = np.arange(y_start, y_end)
        xx, yy = np.meshgrid(x, y)

        # Calculate distances from the center point within the region
        distances = ((xx - cx) ** 2 + (yy - cy) ** 2) <= r**2

        # Apply magnitude to the region where distances are within the radius
        heatmap[y_start:y_end, x_start:x_end][distances] = mag

        return heatmap

    # def _make_gaussian(size=(1920, 1080), center=(0.5, 0.5), fwhm=(5, 5)):
    #     """Make a square gaussian kernel.

    #     size:   side of the square
    #     center: central point
    #     fwhm:   Diameter

    #     source: https://stackoverflow.com/questions/7687679/how-to-generate-2d-gaussian-with-python
    #     """

    #     x = np.arange(0, size[0], 1, float)
    #     y = np.arange(0, size[1], 1, float)[:, np.newaxis]

    #     x0 = size[0] * center[0]
    #     y0 = size[1] * center[1]

    #     return np.exp(
    #         -4
    #         * np.log(2)
    #         * ((x - x0) ** 2 / fwhm[0] ** 2 + (y - y0) ** 2 / fwhm[1] ** 2)
    #     )

    def _data_check(self):
        for i, df in enumerate(self.df_list):
            img_base_path = self.image_dir_list[i]
            if df["x"].dtype == "object":
                index = check_xy(df["x"])
                print("Error check your data X")
                print(
                    f"{img_base_path.replace('images', 'lables')} index : {index}, {df['x'][index]}"
                )
                exit()
            if df["y"].dtype == "object":
                index = check_xy(df["y"])
                print("Error check your data Y")
                print(
                    f"{img_base_path.replace('images', 'lables')} index : {index}, {df['y'][index]}"
                )
                exit()


def check_xy(row):
    for i, r in tqdm(enumerate(row, total=len(row))):
        try:
            np.float64(r)
        except:
            return i


class PredictDataloader:
    def __init__(self, path: Path) -> None:
        self.video_suffix = [".mp4", ".avi"]
        self.videos_list = []

        if path.is_dir():
            print("Directory")
            self.directory(path)
        elif path.suffix in self.video_suffix:
            self.videos_list.append(path)
        else:
            print(
                f"Invalid path : {path} or Not supported file type \n Supported video file type : {', '.join(self.video_suffix)}"
            )
            exit()

    def directory(self, path: Path):
        p = path.glob("*")
        for i in p:
            if i.suffix in self.video_suffix:
                self.videos_list.append(i)
        if len(self.videos_list) == 0:
            print("No video file")
            exit()

    def __getitem__(self, index):
        video = self.videos_list[index]
        return video

    def __len__(self):
        return len(self.videos_list)

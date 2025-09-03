import yaml
import os
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from .dataloader import LoadImagesAndLabels

FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]


def yaml_load(file):
    # Single-line safe yaml loading
    with open(file, errors="ignore") as f:
        return yaml.safe_load(f)


def check_dataset(data):
    if isinstance(data, (str, Path)):
        data = yaml_load(data)  # dictionary

    path = Path(data.get("path"))  # optional 'path' default to '.'
    if not path.is_absolute():
        path = (ROOT / path).resolve()
        data["path"] = path  # download scripts

    for k in "train", "val":
        if data.get(k):  # prepend path
            if isinstance(data[k], str):
                x = (path / data[k]).resolve()
                if not x.exists() and data[k].startswith("../"):
                    x = (path / data[k][3:]).resolve()
                data[k] = str(x)
            else:
                data[k] = [str((path / x).resolve()) for x in data[k]]

    return data


def create_dataloader(
    path, imgsz=[288, 512], batch_size=1, sq=3, workers=8, shuffle=False
):
    dataset = LoadImagesAndLabels(path, imgsz, batch_size, sq)
    batch_size = min(batch_size, len(dataset))
    nd = torch.cuda.device_count()
    nw = min(
        [os.cpu_count() // max(nd, 1), batch_size if batch_size > 1 else 0, workers]
    )
    return DataLoader(
        dataset, batch_size=batch_size, num_workers=nw, shuffle=shuffle, pin_memory=True
    )


def create_distributed_dataloader(
    path,
    imgsz=[288, 512],
    batch_size=1,
    sq=3,
    world_size=1,
    rank=0,
    shuffle=True,
    num_workers=0,
):
    dataset = LoadImagesAndLabels(
        path, imgsz, batch_size, sq
    )  # Replace with your actual dataset
    sampler = DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=shuffle
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,  # Important to set shuffle to False when using DistributedSampler
        num_workers=num_workers,
        sampler=sampler,
    )

    return dataloader, sampler

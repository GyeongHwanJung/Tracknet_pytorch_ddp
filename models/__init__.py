import torch
from .tracknet import (
    TrackNetV1,
    TrackNetV2,
    TrackNetV3,
    TrackNetV4,
    TrackNetV4N,
    TrackNetV4S,
)


def get_model(name, sq=3, img_channel=3):
    if (
        name == "TrackNetV1"
        or name.lower() == "tracknetv1"
        or name == "v1"
        or name.upper() == "TRACKNETV1"
    ):
        print("Model TrackNetV1")
        return TrackNetV1(sq * img_channel, sq)
    elif (
        name == "TrackNetV2"
        or name.lower() == "tracknetv2"
        or name == "v2"
        or name.upper() == "TRACKNETV2"
    ):
        print("Model TrackNetV2")
        return TrackNetV2(sq * img_channel, sq)
    elif (
        name == "TrackNetV3"
        or name.lower() == "tracknetv3"
        or name == "v3"
        or name.upper() == "TRACKNETV3"
    ):
        print("Model TrackNetV3")
        return TrackNetV3(sq * img_channel, sq)
    elif (
        name == "TrackNetV4"
        or name.lower() == "tracknetv4"
        or name == "v4"
        or name.upper() == "TRACKNETV4"
    ):
        print("Model TrackNetV4")
        return TrackNetV4(sq * img_channel, sq)
    elif (
        name == "TrackNetV4N"
        or name.lower() == "tracknetv4N"
        or name == "v4N"
        or name.upper() == "TRACKNETV4N"
    ):
        print("Model TrackNetV4N")
        return TrackNetV4N(sq * img_channel, sq)
    elif (
        name == "TrackNetV4S"
        or name.lower() == "tracknetv4S"
        or name == "v4S"
        or name.upper() == "TRACKNETV4S"
    ):
        print("Model TrackNetV4S")
        return TrackNetV4S(sq * img_channel, sq)
    else:
        print("Model {} not found".format(name))
        print("Auto select TrackNetV1")
        return TrackNetV1()


def get_optimizer(name, model, lr):
    if name == "Adam" or name.lower() == "adam":
        print("Optimizer Adam")
        return torch.optim.Adam(model.parameters(), lr=lr)
    elif name == "SGD" or name.lower() == "sgd":
        print("Optimizer SGD")
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    elif name == "Adadelta" or name.lower() == "adadelta":
        print("Optimizer Adadelta")
        return torch.optim.Adadelta(model.parameters(), lr=lr)
    else:
        print("Optimizer {} not found".format(name))
        print("Auto select Adam")
        return torch.optim.Adam(model.parameters(), lr=lr)


def get_scheduler(name, optimizer, step_size, gamma=0.1):
    if name == "StepLR" or name.lower() == "steplr":
        print("Scheduler StepLR")
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=step_size, gamma=0.1, verbose=True
        )
    elif name == "ExponentialLR" or name.lower() == "exponentiallr":
        print("Scheduler ExponentialLR")
        return torch.optim.lr_scheduler.ExponentialLR(
            optimizer, gamma=0.9, verbose=True
        )
    elif name == "ReduceLROnPlateau" or name.lower() == "reducelronplateau":
        print("Scheduler ReduceLROnPlateau")
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", patience=5, factor=0.5, threshold=0.2, verbose=True
        )
    elif name == "cosineannealinglr" or name.lower() == "cosineannealinglr":
        print("Scheduler CosineAnnealingLR")
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=int(step_size * 3), verbose=True
        )
    else:
        print("Scheduler {} not found".format(name))
        print("Auto select StepLR")
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=step_size, gamma=0.1, verbose=True
        )

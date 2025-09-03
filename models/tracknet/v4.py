import torch
import torch.nn as nn
import torchvision.models as models


# Resnet50 백본 + Bilinear Interpolation Upsampling
class ResNet50Backbone(nn.Module):
    def __init__(self, pretrained=True, num_input_channels=9):
        super(ResNet50Backbone, self).__init__()
        # Load a pretrained ResNet-50 model
        self.resnet50 = models.resnet50(pretrained=pretrained)
        # Replace the first convolutional layer
        self.resnet50.conv1 = nn.Conv2d(
            num_input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        # Remove the last layer (fully connected layer)
        self.features = nn.Sequential(*list(self.resnet50.children())[:-2])

    def forward(self, x):
        x = self.features(x)
        return x


class Conv2DBlock(nn.Module):
    """Conv + ReLU + BN"""

    def __init__(
        self, in_dim, out_dim, kernel_size, padding="same", bias=True, **kwargs
    ):
        super(Conv2DBlock, self).__init__(**kwargs)
        self.conv = nn.Conv2d(
            in_dim, out_dim, kernel_size=kernel_size, padding=padding, bias=bias
        )
        self.bn = nn.BatchNorm2d(out_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class Triple2DConv(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(Triple2DConv, self).__init__()
        self.conv_1 = Conv2DBlock(in_dim, out_dim, (3, 3))
        self.conv_2 = Conv2DBlock(out_dim, out_dim, (3, 3))
        self.conv_3 = Conv2DBlock(out_dim, out_dim, (3, 3))

    def forward(self, x):
        x = self.conv_1(x)
        x = self.conv_2(x)
        x = self.conv_3(x)
        return x


class UpSampleBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UpSampleBlock, self).__init__()
        self.conv_1 = Conv2DBlock(in_channels, out_channels, (3, 3))
        self.conv_2 = Conv2DBlock(out_channels, out_channels, (3, 3))
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            self.conv_1,
            self.conv_2,
        )

    def forward(self, x):
        return self.upsample(x)


class TrackNetV4(nn.Module):
    def __init__(self, in_dim=9, out_dim=3):
        super(TrackNetV4, self).__init__()
        self.backbone = ResNet50Backbone(pretrained=True)
        # Assuming the output of ResNet50 backbone has 2048 channels
        # self.bottleneck = Triple2DConv(in_dim=2048, out_dim=4096)
        self.up1 = UpSampleBlock(4096, 2048)
        self.up2 = UpSampleBlock(2048, 1024)
        self.up3 = UpSampleBlock(1024, 512)
        self.up4 = UpSampleBlock(512, 256)
        self.up5 = UpSampleBlock(256, 128)
        # self.up6 = UpSampleBlock(128, 64)
        self.final_conv = nn.Conv2d(128, 3, kernel_size=1)  # Output: 3 channels
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.backbone(x)
        # x = self.bottleneck(x)
        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        x = self.up4(x)
        x = self.up5(x)
        # x = self.up6(x)
        x = self.final_conv(x)
        x = self.sigmoid(
            x
        )  # Assuming the task requires sigmoid activation (e.g., binary classification or segmentation)
        return x

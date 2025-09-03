import torch
import torch.nn as nn


class Conv(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=1,
        groups=1,
        dilation=1,
        act=True,
        af="silu",
    ):
        super(Conv, self).__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            groups=groups,
            dilation=dilation,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        if af == "silu":
            self.act = nn.SiLU(inplace=True) if act else nn.Identity()
        elif af == "relu":
            self.act = nn.ReLU(inplace=True) if act else nn.Identity()
        else:
            self.act = nn.ReLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        return self.act(self.conv(x))


class Bottleneck(nn.Module):

    def __init__(
        self, in_channels, out_channels, shortcut=True, groups=1, e=0.5, af="silu"
    ):
        super(Bottleneck, self).__init__()
        channels = int(out_channels * e)
        self.conv1 = Conv(in_channels, channels, kernel_size=3, af=af)
        self.conv2 = Conv(channels, out_channels, kernel_size=3, groups=groups, af=af)
        self.add = shortcut and in_channels == out_channels

    def forward(self, x):
        return x + self.conv2(self.conv1(x)) if self.add else self.conv2(self.conv1(x))


# n = 3 * depth
class C2F(nn.Module):
    def __init__(
        self, in_channels, out_channels, n=1, shortcut=False, groups=1, e=0.5, af="silu"
    ):
        super(C2F, self).__init__()
        self.channels = int(out_channels * e)
        self.conv1 = Conv(
            in_channels, 2 * self.channels, kernel_size=1, stride=1, padding=0, af=af
        )
        self.conv2 = Conv((2 + n) * self.channels, out_channels, 1, padding=0, af=af)
        self.m = nn.ModuleList(
            [
                Bottleneck(
                    self.channels, self.channels, shortcut, groups=groups, e=1.0, af=af
                )
                for _ in range(n)
            ]
        )

    def forward(self, x):
        y = list(self.conv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.conv2(torch.cat(y, 1))


class SPPF(nn.Module):
    def __init__(self, in_channels, out_channels, k=5, af="silu"):
        super(SPPF, self).__init__()
        channels = in_channels // 2
        self.conv1 = Conv(in_channels, channels, 1, 1, 0, af=af)
        self.conv2 = Conv(channels * 4, out_channels, 1, 1, 0, af=af)
        self.m = nn.MaxPool2d(k, 1, k // 2)

    def forward(self, x):
        x = self.conv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        return self.conv2(torch.cat((x, y1, y2, self.m(y2)), 1))


class ChannelAttention(nn.Module):

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Conv2d(channels, channels, 1, 1, 0, bias=True)
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.act(self.fc(self.pool(x)))


class SpatialAttention(nn.Module):

    def __init__(self, kernel_size=7):
        super().__init__()
        assert kernel_size in (3, 7), "kernel size must be 3 or 7"
        padding = 3 if kernel_size == 7 else 1
        self.cv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x):
        return x * self.act(
            self.cv1(
                torch.cat(
                    [torch.mean(x, 1, keepdim=True), torch.max(x, 1, keepdim=True)[0]],
                    1,
                )
            )
        )


class CBAM(nn.Module):

    def __init__(self, c1, kernel_size=7):
        super().__init__()
        self.channel_attention = ChannelAttention(c1)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        return self.spatial_attention(self.channel_attention(x))


class Concat(nn.Module):

    def __init__(self, dimension=1):
        super().__init__()
        self.d = dimension

    def forward(self, x):
        return torch.cat(x, self.d)


class TrackNetV4N(nn.Module):
    def __init__(self, in_dim=9, out_dim=3, af="silu"):
        super(TrackNetV4N, self).__init__()
        self.conv1 = Conv(in_dim, 16, 3, 2, af=af)
        self.conv2 = Conv(16, 32, 3, 2, af=af)
        self.c2f1 = C2F(32, 32, 1, True, af=af)
        self.conv3 = Conv(32, 64, 3, 2, af=af)
        self.c2f2 = C2F(64, 64, 2, True, af=af)
        self.conv4 = Conv(64, 128, 3, 2, af=af)
        self.c2f3 = C2F(128, 128, 2, True, af=af)
        self.conv5 = Conv(128, 256, 3, 2, af=af)
        self.c2f4 = C2F(256, 256, 1, True, af=af)
        self.sppf = SPPF(256, 256, af=af)
        self.upsample = nn.Upsample(scale_factor=2)
        self.concat = Concat()
        self.c2f5 = C2F(384, 128, 1, False, af=af)
        self.c2f6 = C2F(192, 64, 1, False, af=af)
        self.c2f7 = C2F(96, 32, 1, False, af=af)
        self.conv6 = Conv(32, 16, 3, 1, af=af)
        self.conv7 = nn.Conv2d(16, out_dim, (1, 1))
        self.sigmoid = nn.Sigmoid()
        # self.cbam = CBAM(c1=256)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.c2f1(x)
        x1 = self.conv3(x)
        x1 = self.c2f2(x1)
        x2 = self.conv4(x1)
        x2 = self.c2f3(x2)
        x3 = self.conv5(x2)
        x3 = self.c2f4(x3)
        x3 = self.sppf(x3)
        # cbam
        # x3 = self.cbam(x3)
        x4 = self.upsample(x3)
        x4 = self.concat((x2, x4))
        # print(f"x4 shape: {x4}")
        x5 = self.c2f5(x4)
        x5 = self.upsample(x5)
        x5 = self.concat((x1, x5))
        x6 = self.c2f6(x5)
        x6 = self.upsample(x6)
        x6 = self.concat((x, x6))
        x7 = self.c2f7(x6)
        x7 = self.upsample(x7)
        x8 = self.conv6(x7)
        x8 = self.upsample(x8)
        x9 = self.conv7(x8)
        x9 = self.sigmoid(x9)
        return x9


class TrackNetV4S(nn.Module):
    def __init__(self, in_dim=9, out_dim=3, af="silu"):
        super(TrackNetV4S, self).__init__()
        self.conv1 = Conv(in_dim, 32, 3, 2, af=af)
        self.conv2 = Conv(32, 64, 3, 2, af=af)
        self.c2f1 = C2F(64, 64, 1, True, af=af)
        self.conv3 = Conv(64, 128, 3, 2, af=af)
        self.c2f2 = C2F(128, 128, 2, True, af=af)
        self.conv4 = Conv(128, 256, 3, 2, af=af)
        self.c2f3 = C2F(256, 256, 2, True, af=af)
        self.conv5 = Conv(256, 512, 3, 2, af=af)
        self.c2f4 = C2F(512, 512, 1, True, af=af)
        self.sppf = SPPF(512, 512, af=af)

        self.upsample = nn.Upsample(scale_factor=2)
        self.concat = Concat()
        self.c2f5 = C2F(768, 384, 1, False, af=af)
        self.c2f6 = C2F(512, 128, 1, False, af=af)
        self.c2f7 = C2F(192, 64, 1, False, af=af)
        self.conv6 = Conv(64, 32, 3, 1, af=af)
        self.conv7 = nn.Conv2d(32, out_dim, (1, 1))
        self.sigmoid = nn.Sigmoid()
        self.cbam = CBAM(c1=512)
        # self.cbam2 = CBAM(c1=384)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.c2f1(x)
        # print(x.shape)
        x1 = self.conv3(x)
        x1 = self.c2f2(x1)
        # print(x1.shape)
        x2 = self.conv4(x1)
        x2 = self.c2f3(x2)
        # print(x2.shape)
        x3 = self.conv5(x2)
        x3 = self.c2f4(x3)
        x3 = self.sppf(x3)
        # print(x3.shape)
        # CBAM추가해보기
        x3 = self.cbam(x3)
        x4 = self.upsample(x3)
        print(x2.shape, x4.shape)
        x4 = self.concat((x2, x4))
        # print(x4.shape)
        x5 = self.c2f5(x4)
        # x5 = self.cbam2(x5)
        x5 = self.upsample(x5)
        x5 = self.concat((x1, x5))
        # print(x5.shape)
        x6 = self.c2f6(x5)
        x6 = self.upsample(x6)
        x6 = self.concat((x, x6))
        # print(x6.shape)
        x7 = self.c2f7(x6)
        x7 = self.upsample(x7)
        x8 = self.conv6(x7)
        x8 = self.upsample(x8)
        x9 = self.conv7(x8)
        x9 = self.sigmoid(x9)
        return x9


if __name__ == "__main__":
    device = "cpu"
    model = TrackNetV4S().to(device)
    model.forward()
    # print(f"x4 shape: {model.shape}")

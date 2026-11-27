import torch.nn as nn


class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.relu = nn.ReLU()
        self.conv1 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=1,
                    stride=stride,
                    padding=0,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, X):
        x = self.conv1(X)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = x + self.shortcut(X)
        x = self.relu(x)
        return x


class ResNet(nn.Module):
    def __init__(self, n, num_classes=100, channels=(16, 16, 32, 64)):
        super().__init__()
        stem, c1, c2, c3 = channels
        self.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=stem,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(stem)
        self.relu = nn.ReLU()
        self.in_channels = stem
        self.layer1 = self._make_layer(c1, n, 1)
        self.layer2 = self._make_layer(c2, n, 2)
        self.layer3 = self._make_layer(c3, n, 2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(c3, num_classes)

    def _make_layer(self, out_channels, blocks, stride):
        layers = []
        layers.append(
            BasicBlock(
                in_channels=self.in_channels, out_channels=out_channels, stride=stride
            )
        )
        self.in_channels = out_channels
        for _ in range(blocks - 1):
            layers.append(
                BasicBlock(
                    in_channels=self.in_channels, out_channels=out_channels, stride=1
                )
            )
        return nn.Sequential(*layers)

    def forward(self, X):
        x = self.conv1(X)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.flatten(start_dim=1)
        x = self.fc(x)
        return x

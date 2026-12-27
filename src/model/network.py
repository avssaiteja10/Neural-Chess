"""Convolutional residual policy network for chess move imitation."""

from torch import nn

from src.chess_core.encoding import INPUT_PLANES, NUM_MOVE_CLASSES


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.activation(x + self.layers(x))


class ChessPolicyNet(nn.Module):
    """Predict logits for 20,480 from/to/promotion move classes."""

    def __init__(self, input_planes: int = INPUT_PLANES, num_classes: int = NUM_MOVE_CLASSES):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv2d(input_planes, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            ResidualBlock(64),
            ResidualBlock(64),
        )
        self.policy_head = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.10),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.policy_head(self.trunk(x))

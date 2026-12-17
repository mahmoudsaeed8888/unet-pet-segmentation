"""U-Net used in the notebook and in the web app (PyTorch).

Design choices (explained in the notebook, Task 3):
  - padding='same' (3x3 conv, padding=1): sizes match, no cropping before concatenation
  - downsampling: 2x2 max pooling
  - upsampling: 2x2 transposed convolution (stride 2)
  - output: 1 channel + sigmoid (binary: pet vs background)
"""
import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """(Conv3x3 -> BatchNorm -> ReLU) x 2, padding='same'."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, base=32):
        super().__init__()
        f = [base, base * 2, base * 4, base * 8, base * 16]
        # encoder
        self.enc1 = DoubleConv(in_ch, f[0])
        self.enc2 = DoubleConv(f[0], f[1])
        self.enc3 = DoubleConv(f[1], f[2])
        self.enc4 = DoubleConv(f[2], f[3])
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        # bottleneck
        self.bottleneck = DoubleConv(f[3], f[4])
        # decoder
        self.up4 = nn.ConvTranspose2d(f[4], f[3], kernel_size=2, stride=2)
        self.dec4 = DoubleConv(f[3] * 2, f[3])
        self.up3 = nn.ConvTranspose2d(f[3], f[2], kernel_size=2, stride=2)
        self.dec3 = DoubleConv(f[2] * 2, f[2])
        self.up2 = nn.ConvTranspose2d(f[2], f[1], kernel_size=2, stride=2)
        self.dec2 = DoubleConv(f[1] * 2, f[1])
        self.up1 = nn.ConvTranspose2d(f[1], f[0], kernel_size=2, stride=2)
        self.dec1 = DoubleConv(f[0] * 2, f[0])
        # output: 1x1 conv -> 1 logit per pixel (sigmoid applied outside)
        self.out = nn.Conv2d(f[0], out_ch, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))   # skip connection
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1)  # logits

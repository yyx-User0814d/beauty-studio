import torch
import torch.nn as nn

# =========================
# 基础卷积与上采样模块
# =========================
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x): return self.block(x)

class UpBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = ConvBlock(out_channels + skip_channels, out_channels)
    def forward(self, x, skip): return self.conv(torch.cat([self.up(x), skip], dim=1))

# =========================
# MakeupNet 网络定义
# =========================
class MakeupNet(nn.Module):
    def __init__(self, num_classes=11):
        super().__init__()
        # Encoder
        self.enc1 = ConvBlock(3, 32)
        self.enc2 = ConvBlock(32, 64)
        self.enc3 = ConvBlock(64, 128)
        self.enc4 = ConvBlock(128, 256)
        self.pool = nn.MaxPool2d(2)
        
        # Bottleneck
        self.bottleneck = ConvBlock(256, 512)
        
        # Decoder
        self.dec4 = UpBlock(512, 256, 256)
        self.dec3 = UpBlock(256, 128, 128)
        self.dec2 = UpBlock(128, 64, 64)
        self.dec1 = UpBlock(64, 32, 32)
        
        # 分类头
        self.output = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x):
        # 逐层下采样 (Encoder)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        
        # 瓶颈层 (Bottleneck)
        b = self.bottleneck(self.pool(e4))
        
        # 逐层上采样与跳跃连接 (Decoder)
        d4 = self.dec4(b, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        
        return self.output(d1)

# =========================
# 模型测试
# =========================
if __name__ == "__main__":
    model = MakeupNet(num_classes=11)
    x = torch.randn(2, 3, 256, 256)
    y = model(x)
    params = sum(p.numel() for p in model.parameters())
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"Parameters: {params:,}")

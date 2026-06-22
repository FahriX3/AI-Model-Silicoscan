"""
model.py — Arsitektur U-Net untuk Segmentasi Paru-Paru
=====================================================
U-Net adalah arsitektur encoder-decoder dengan skip connections
yang sangat efektif untuk segmentasi gambar medis.

Arsitektur:
    Input (1, 256, 256)
        → Encoder (4 blok downsampling)
        → Bottleneck
        → Decoder (4 blok upsampling + skip connections)
        → Output (1, 256, 256) — mask probabilitas paru-paru
"""

import torch
import torch.nn as nn
import torchvision.models as models

try:
    from torchvision.models import ResNet34_Weights
    HAS_WEIGHTS_API = True
except ImportError:
    HAS_WEIGHTS_API = False


class DoubleConv(nn.Module):
    """
    Blok konvolusi ganda: Conv2d → BatchNorm → ReLU → Conv2d → BatchNorm → ReLU
    Digunakan di setiap level encoder dan decoder.
    """

    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


    def forward(self, x):
        return self.double_conv(x)


class UNet(nn.Module):
    """
    Arsitektur U-Net untuk binary segmentation (1 channel input → 1 channel output).

    Args:
        in_channels (int): Jumlah channel input (1 untuk grayscale).
        out_channels (int): Jumlah channel output (1 untuk binary mask).
        features (list): Jumlah fitur di setiap level encoder.
                         Default: [64, 128, 256, 512]
    """

    def __init__(self, in_channels=1, out_channels=1, features=None):
        super(UNet, self).__init__()

        if features is None:
            features = [64, 128, 256, 512]

        self.encoder_blocks = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # ==================== ENCODER (Contracting Path) ====================
        # Setiap level: DoubleConv + MaxPool
        # Level 1: 1   → 64
        # Level 2: 64  → 128
        # Level 3: 128 → 256
        # Level 4: 256 → 512
        for feature in features:
            self.encoder_blocks.append(DoubleConv(in_channels, feature))
            in_channels = feature

        # ==================== BOTTLENECK ====================
        # Level terdalam: 512 → 1024
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        # ==================== DECODER (Expanding Path) ====================
        # Setiap level: ConvTranspose2d (upsample) + DoubleConv
        # Skip connection: concatenate fitur dari encoder
        for feature in reversed(features):
            # ConvTranspose2d untuk upsample
            self.decoder_blocks.append(
                nn.ConvTranspose2d(feature * 2, feature, kernel_size=2, stride=2)
            )
            # DoubleConv setelah concatenation (feature*2 karena skip connection)
            self.decoder_blocks.append(DoubleConv(feature * 2, feature))

        # ==================== OUTPUT ====================
        # Conv 1x1 untuk menghasilkan 1 channel output
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        """
        Forward pass U-Net.

        Args:
            x: Input tensor (B, 1, H, W)

        Returns:
            Output tensor (B, 1, H, W) — logits (sebelum sigmoid)
        """
        skip_connections = []

        # ---- Encoder ----
        for encoder in self.encoder_blocks:
            x = encoder(x)
            skip_connections.append(x)  # Simpan untuk skip connection
            x = self.pool(x)

        # ---- Bottleneck ----
        x = self.bottleneck(x)

        # ---- Decoder ----
        # Balik urutan skip connections (dari level terdalam ke terluar)
        skip_connections = skip_connections[::-1]

        for idx in range(0, len(self.decoder_blocks), 2):
            # Upsample
            x = self.decoder_blocks[idx](x)

            # Ambil skip connection yang sesuai
            skip = skip_connections[idx // 2]

            # Handle jika ukuran tidak pas (bisa beda 1 pixel karena pooling)
            if x.shape != skip.shape:
                x = nn.functional.interpolate(
                    x, size=skip.shape[2:], mode="bilinear", align_corners=True
                )

            # Concatenate skip connection
            x = torch.cat((skip, x), dim=1)

            # DoubleConv
            x = self.decoder_blocks[idx + 1](x)

        # ---- Output ----
        return self.final_conv(x)


# ==================== U-NET WITH RESNET34 BACKBONE ====================
class UNetResNet34(nn.Module):
    """
    Arsitektur U-Net dengan ResNet-34 Pretrained Backbone.
    Menggunakan ImageNet pretrained weights untuk mempercepat konvergensi dan meningkatkan akurasi.
    """

    def __init__(self, out_channels=1, pretrained=True):
        super(UNetResNet34, self).__init__()

        # Load ResNet-34 backbone
        if pretrained:
            if HAS_WEIGHTS_API:
                resnet = models.resnet34(weights=ResNet34_Weights.DEFAULT)
            else:
                resnet = models.resnet34(pretrained=True)
        else:
            resnet = models.resnet34(pretrained=False)

        # Encoder - mengambil lapisan dari ResNet-34
        self.first_conv = nn.Sequential(
            resnet.conv1,  # Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
            resnet.bn1,
            resnet.relu,
        )
        self.maxpool = resnet.maxpool

        self.layer1 = resnet.layer1  # Output: (64, H/4, W/4)
        self.layer2 = resnet.layer2  # Output: (128, H/8, W/8)
        self.layer3 = resnet.layer3  # Output: (256, H/16, W/16)
        self.layer4 = resnet.layer4  # Output: (512, H/32, W/32) — Bottleneck

        # Decoder - upsampling + skip connections
        self.up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(512, 256)  # 256 (up4) + 256 (layer3)

        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(256, 128)  # 128 (up3) + 128 (layer2)

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(128, 64)   # 64 (up2) + 64 (layer1)

        self.up1 = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(128, 64)   # 64 (up1) + 64 (first_conv output)

        self.up0 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec0 = DoubleConv(32, 32)

        self.final_conv = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, x):
        """
        Forward pass.
        Args:
            x: Tensor input (B, 1, H, W)
        Returns:
            Logits (B, out_channels, H, W)
        """
        # ResNet mengharapkan 3 channel input. Kita duplikat grayscale jika inputnya 1 channel.
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)

        # ---- Encoder ----
        x_init = self.first_conv(x)      # (B, 64, H/2, W/2)
        x_mp = self.maxpool(x_init)      # (B, 64, H/4, W/4)

        x1 = self.layer1(x_mp)           # (B, 64, H/4, W/4)
        x2 = self.layer2(x1)             # (B, 128, H/8, W/8)
        x3 = self.layer3(x2)             # (B, 256, H/16, W/16)
        x4 = self.layer4(x3)             # (B, 512, H/32, W/32)

        # ---- Decoder ----
        # Level 4
        u4 = self.up4(x4)
        if u4.shape != x3.shape:
            u4 = nn.functional.interpolate(u4, size=x3.shape[2:], mode="bilinear", align_corners=True)
        c4 = torch.cat([u4, x3], dim=1)
        d4 = self.dec4(c4)

        # Level 3
        u3 = self.up3(d4)
        if u3.shape != x2.shape:
            u3 = nn.functional.interpolate(u3, size=x2.shape[2:], mode="bilinear", align_corners=True)
        c3 = torch.cat([u3, x2], dim=1)
        d3 = self.dec3(c3)

        # Level 2
        u2 = self.up2(d3)
        if u2.shape != x1.shape:
            u2 = nn.functional.interpolate(u2, size=x1.shape[2:], mode="bilinear", align_corners=True)
        c2 = torch.cat([u2, x1], dim=1)
        d2 = self.dec2(c2)

        # Level 1
        u1 = self.up1(d2)
        if u1.shape != x_init.shape:
            u1 = nn.functional.interpolate(u1, size=x_init.shape[2:], mode="bilinear", align_corners=True)
        c1 = torch.cat([u1, x_init], dim=1)
        d1 = self.dec1(c1)

        # Level 0 (Original Resolution)
        u0 = self.up0(d1)
        d0 = self.dec0(u0)

        return self.final_conv(d0)


# ==================== TEST ====================
if __name__ == "__main__":
    # Test U-Net standard
    print("--- Testing Standard U-Net ---")
    model = UNet(in_channels=1, out_channels=1)
    x = torch.randn(2, 1, 512, 512)  # Gunakan 512x512
    output = model(x)
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Parameters:   {sum(p.numel() for p in model.parameters()):,}")

    # Test U-Net ResNet-34
    print("\n--- Testing U-Net ResNet-34 ---")
    model_rn = UNetResNet34(out_channels=1, pretrained=False)
    output_rn = model_rn(x)
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {output_rn.shape}")
    print(f"Parameters:   {sum(p.numel() for p in model_rn.parameters()):,}")


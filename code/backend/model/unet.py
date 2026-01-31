"""
U-Net Architecture for Pavement Marking Segmentation
Inspired by road-extraction-from-aerial-images approach but optimized for pavement markings
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Double convolution block for U-Net"""
    
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.double_conv(x)


class DownBlock(nn.Module):
    """Downscaling block with maxpool then double conv"""
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            ConvBlock(in_channels, out_channels)
        )
    
    def forward(self, x):
        return self.maxpool_conv(x)


class UpBlock(nn.Module):
    """Upscaling block with transposed conv and skip connection"""
    
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = ConvBlock(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = ConvBlock(in_channels, out_channels)
    
    def forward(self, x1, x2):
        x1 = self.up(x1)
        
        # Handle size differences
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class AttentionGate(nn.Module):
    """Attention gate for focusing on relevant features"""
    
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        
        # Handle size differences
        if g1.size()[2:] != x1.size()[2:]:
            g1 = F.interpolate(g1, size=x1.size()[2:], mode='bilinear', align_corners=True)
        
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        
        return x * psi


class PavementUNet(nn.Module):
    """
    U-Net model for pavement marking segmentation
    
    Outputs:
    - Segmentation mask (binary: pavement marking or not)
    - Classification logits for different marking types
    """
    
    # Marking type classes
    MARKING_CLASSES = [
        'background',          # 0
        'solid_white_line',    # 1 - Edge lines
        'dashed_white_line',   # 2 - Lane separators
        'solid_yellow_line',   # 3 - Center lines
        'dashed_yellow_line',  # 4 - Passing zones
        'crosswalk',           # 5 - Zebra crossings
        'stop_line',           # 6 - Stop lines at intersections
        'arrow',               # 7 - Directional arrows
        'text_marking',        # 8 - Text on pavement (STOP, YIELD, etc.)
    ]
    
    def __init__(self, n_channels=3, n_classes=9, bilinear=True, use_attention=True):
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        self.use_attention = use_attention
        
        # Encoder
        self.inc = ConvBlock(n_channels, 64)
        self.down1 = DownBlock(64, 128)
        self.down2 = DownBlock(128, 256)
        self.down3 = DownBlock(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = DownBlock(512, 1024 // factor)
        
        # Attention gates
        if use_attention:
            self.att4 = AttentionGate(1024 // factor, 512, 256)
            self.att3 = AttentionGate(512, 256, 128)
            self.att2 = AttentionGate(256, 128, 64)
            self.att1 = AttentionGate(128, 64, 32)
        
        # Decoder
        self.up1 = UpBlock(1024, 512 // factor, bilinear)
        self.up2 = UpBlock(512, 256 // factor, bilinear)
        self.up3 = UpBlock(256, 128 // factor, bilinear)
        self.up4 = UpBlock(128, 64, bilinear)
        
        # Output heads
        self.outc = nn.Conv2d(64, n_classes, kernel_size=1)
        
        # Binary segmentation head (marking vs background)
        self.binary_out = nn.Conv2d(64, 1, kernel_size=1)
    
    def forward(self, x):
        # Encoder path
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        # Decoder path with attention
        if self.use_attention:
            x4 = self.att4(x5, x4)
            x = self.up1(x5, x4)
            
            x3 = self.att3(x, x3)
            x = self.up2(x, x3)
            
            x2 = self.att2(x, x2)
            x = self.up3(x, x2)
            
            x1 = self.att1(x, x1)
            x = self.up4(x, x1)
        else:
            x = self.up1(x5, x4)
            x = self.up2(x, x3)
            x = self.up3(x, x2)
            x = self.up4(x, x1)
        
        # Output
        segmentation = self.outc(x)
        binary_mask = self.binary_out(x)
        
        return {
            'segmentation': segmentation,
            'binary_mask': torch.sigmoid(binary_mask)
        }


class LightweightPavementNet(nn.Module):
    """
    Lightweight model for faster inference
    Uses depthwise separable convolutions
    """
    
    MARKING_CLASSES = PavementUNet.MARKING_CLASSES
    
    def __init__(self, n_channels=3, n_classes=9):
        super().__init__()
        self.n_classes = n_classes
        
        # Depthwise separable convolution block
        def depthwise_conv(in_ch, out_ch, stride=1):
            return nn.Sequential(
                nn.Conv2d(in_ch, in_ch, 3, stride, 1, groups=in_ch, bias=False),
                nn.BatchNorm2d(in_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_ch, out_ch, 1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            )
        
        # Encoder
        self.conv1 = nn.Sequential(
            nn.Conv2d(n_channels, 32, 3, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.conv2 = depthwise_conv(32, 64, stride=2)
        self.conv3 = depthwise_conv(64, 128, stride=2)
        self.conv4 = depthwise_conv(128, 256, stride=2)
        self.conv5 = depthwise_conv(256, 512, stride=2)
        
        # ASPP-style multi-scale feature extraction
        self.aspp1 = nn.Conv2d(512, 128, 1, bias=False)
        self.aspp2 = nn.Conv2d(512, 128, 3, padding=6, dilation=6, bias=False)
        self.aspp3 = nn.Conv2d(512, 128, 3, padding=12, dilation=12, bias=False)
        self.aspp4 = nn.Conv2d(512, 128, 3, padding=18, dilation=18, bias=False)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Conv2d(512, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(256, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(128, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(64, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
        )
        
        # Output heads
        self.seg_head = nn.Conv2d(32, n_classes, 1)
        self.binary_head = nn.Conv2d(32, 1, 1)
    
    def forward(self, x):
        # Encoder
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        
        # ASPP
        a1 = self.aspp1(x)
        a2 = self.aspp2(x)
        a3 = self.aspp3(x)
        a4 = self.aspp4(x)
        x = torch.cat([a1, a2, a3, a4], dim=1)
        
        # Decoder
        x = self.decoder(x)
        
        # Outputs
        segmentation = self.seg_head(x)
        binary_mask = torch.sigmoid(self.binary_head(x))
        
        return {
            'segmentation': segmentation,
            'binary_mask': binary_mask
        }


def create_model(model_type='unet', pretrained=False):
    """Factory function to create models"""
    if model_type == 'unet':
        model = PavementUNet(n_channels=3, n_classes=9)
    elif model_type == 'lightweight':
        model = LightweightPavementNet(n_channels=3, n_classes=9)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return model

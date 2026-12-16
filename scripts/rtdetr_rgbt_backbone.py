import torch
from torch import nn
from src.core import register
from src.nn.backbone.presnet import PResNet

@register
class RGBTResNet18(nn.Module):

    def __init__(self, pretrained=True):
        super().__init__()
        config = dict(depth=18, variant='d', return_idx=[0, 1, 2, 3], freeze_at=-1, freeze_norm=False, pretrained=pretrained)
        self.rgb = PResNet(**config)
        self.thermal = PResNet(**config)
        self.p2_to_p3 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.out_channels = [128, 256, 512]
        self.out_strides = [8, 16, 32]

    def forward(self, images):
        if images.ndim != 4 or images.shape[1] != 6:
            raise ValueError('Expected a batch with RGB followed by three thermal channels')
        rgb = self.rgb(images[:, :3])
        thermal = self.thermal(images[:, 3:])
        if getattr(self, 'variant_site', None) == 'thermal_p3':
            thermal[1] = self.module_adapter(thermal[1])
        fused = [(a + b) * 0.5 for a, b in zip(rgb, thermal)]
        site = getattr(self, 'variant_site', None)
        if site in ('fusion_p3', 'fusion_p4'):
            level = 1 if site == 'fusion_p3' else 2
            fused[level] = self.module_adapter(rgb[level], thermal[level])
        p2, p3, p4, p5 = fused
        return [p3 + self.p2_to_p3(p2), p4, p5]

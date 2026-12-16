import torch
import torch.nn as nn
import torch.nn.functional as F

class HaarDWT2D(nn.Module):

    def __init__(self, channels, learnable=False):
        super().__init__()
        self.channels = channels
        kernels = torch.tensor([[[1, 1], [1, 1]], [[-1, -1], [1, 1]], [[-1, 1], [-1, 1]], [[1, -1], [-1, 1]]], dtype=torch.float32).unsqueeze(1) * 0.5
        weight = kernels.repeat(channels, 1, 1, 1)
        if learnable:
            self.weight = nn.Parameter(weight)
        else:
            self.register_buffer('weight', weight)

    def forward(self, x):
        weight = self.weight.to(dtype=x.dtype, device=x.device)
        return F.conv2d(x, weight, stride=2, groups=self.channels)

class FSDDown(nn.Module):

    def __init__(self, in_channels, out_channels=None, rho_init=1.0, learnable_dwt=False, auto_pad=True):
        super().__init__()
        out_channels = out_channels or in_channels // 2
        self.in_channels = in_channels
        self.auto_pad = auto_pad
        mid_channels = 4 * in_channels
        self.dwt = HaarDWT2D(in_channels, learnable_dwt)
        self.gconv = nn.Conv2d(in_channels, mid_channels, kernel_size=2, stride=2, groups=in_channels, bias=False)
        self.spatial_proj = nn.Conv2d(mid_channels, mid_channels, kernel_size=1, bias=False)
        self.rho = nn.Parameter(torch.tensor(float(rho_init)))
        self.out_proj = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x):
        pad_h, pad_w = (x.shape[-2] % 2, x.shape[-1] % 2)
        if pad_h or pad_w:
            if not self.auto_pad:
                raise ValueError('输入高宽必须为偶数')
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='replicate')
        f_dwt = self.dwt(x)
        f_spatial = self.spatial_proj(self.gconv(x))
        attention = torch.sigmoid(F.adaptive_avg_pool2d(torch.cat([f_dwt, f_spatial], dim=1), 1))
        att_dwt, att_spatial = attention.chunk(2, dim=1)
        fused = self.rho * att_dwt * f_dwt + att_spatial * f_spatial
        output = self.out_proj(fused)
        return output

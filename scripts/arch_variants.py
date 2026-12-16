import hashlib
import torch
from torch import nn
from torch.nn import functional as F
from arch_selection import BACKBONE_MODES, DECODER_SPECS, NECK_SPECS, parse_composite_slug
from rtdetr_rgbt_backbone import RGBTResNet18
from src.zoo.rtdetr.hybrid_encoder import HybridEncoder
from src.zoo.rtdetr.rtdetr_decoder import RTDETRTransformer
from module_sources.m_01_vg_cab import CrossAttention_M
from module_sources.m_10_fsddown import FSDDown
from module_sources.m_34_diffattention import DiffAttention

def arch_spec(slug):
    b_src, n_src, d_src = parse_composite_slug(slug)
    backbone_mode = BACKBONE_MODES[b_src]
    neck_mode, neck_cfg = NECK_SPECS[n_src]
    decoder_mode, dec_cfg = DECODER_SPECS[d_src]
    cfg_overrides = {}
    for section, values in (*neck_cfg.items(), *dec_cfg.items()):
        cfg_overrides.setdefault(section, {}).update(values)
    return dict(id='AF_' + slug[3:].upper(), slug=slug, name=f'Proto ({b_src.upper()} + {n_src.upper()} + {d_src.upper()})', pillar='Proto: M1+M2+M3', site='arch', backbone_mode=backbone_mode, neck_mode=neck_mode, decoder_mode=decoder_mode, cfg_overrides=cfg_overrides, kwargs=dict(backbone_mode=backbone_mode, neck_mode=neck_mode, decoder_mode=decoder_mode, cfg_overrides=cfg_overrides), minimum_batch=1, blocked_reason=None)

def apply_arch_cfg(cfg, slug):
    spec = arch_spec(slug)
    overrides = spec.get('cfg_overrides', {})
    for section, values in overrides.items():
        if section in cfg.yaml_cfg and isinstance(cfg.yaml_cfg[section], dict):
            cfg.yaml_cfg[section].update(values)
        else:
            cfg.yaml_cfg[section] = dict(values)
    return spec

class DWOffsetAlign(nn.Module):

    def __init__(self, dim, max_shift=4.0):
        super().__init__()
        self.max_shift = float(max_shift)
        mid = max(dim // 2, 32)
        self.reduce = nn.Sequential(nn.Conv2d(dim * 2, mid, kernel_size=1, bias=False), nn.BatchNorm2d(mid), nn.SiLU(inplace=True))
        self.dw = nn.Sequential(nn.Conv2d(mid, mid, kernel_size=3, padding=1, groups=mid, bias=False), nn.BatchNorm2d(mid), nn.SiLU(inplace=True))
        self.proj = nn.Sequential(nn.Conv2d(mid, mid, kernel_size=1, bias=False), nn.BatchNorm2d(mid), nn.SiLU(inplace=True))
        self.out_offset = nn.Conv2d(mid, 4, kernel_size=3, padding=1, bias=True)
        nn.init.normal_(self.out_offset.weight, std=0.001)
        nn.init.zeros_(self.out_offset.bias)

    def forward(self, rgb, thermal):
        dtype = rgb.dtype
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            r = rgb.float()
            t = thermal.float()
            b, _, h, w = r.shape
            feat = self.proj(self.dw(self.reduce(torch.cat([r, t], dim=1))))
            delta = torch.tanh(self.out_offset(feat)) * self.max_shift
            drx, dry, dtx, dty = delta.chunk(4, dim=1)
            ys = (torch.arange(h, device=r.device, dtype=torch.float32) + 0.5) / float(h) * 2.0 - 1.0
            xs = (torch.arange(w, device=r.device, dtype=torch.float32) + 0.5) / float(w) * 2.0 - 1.0
            gy, gx = torch.meshgrid(ys, xs, indexing='ij')
            base_grid = torch.stack([gx, gy], dim=-1).unsqueeze(0).expand(b, h, w, 2)
            scale_x = 2.0 / float(w)
            scale_y = 2.0 / float(h)
            grid_r = base_grid + torch.cat([drx * scale_x, dry * scale_y], dim=1).permute(0, 2, 3, 1)
            grid_t = base_grid + torch.cat([dtx * scale_x, dty * scale_y], dim=1).permute(0, 2, 3, 1)
            r_aligned = F.grid_sample(r, grid_r, mode='bilinear', padding_mode='border', align_corners=False)
            t_aligned = F.grid_sample(t, grid_t, mode='bilinear', padding_mode='border', align_corners=False)
        return (r_aligned.to(dtype), t_aligned.to(dtype))

class GatedCrossModalFusion(nn.Module):

    def __init__(self, dim, num_heads):
        super().__init__()
        self.alpha_conv = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=True)
        nn.init.normal_(self.alpha_conv.weight, std=0.001)
        nn.init.zeros_(self.alpha_conv.bias)
        self.ca_gamma = nn.Parameter(torch.full((1, dim, 1, 1), 0.1))
        self.ca = CrossAttention_M(dim=dim, num_heads=num_heads, bias=False)

    def forward(self, rgb, thermal):
        dtype = rgb.dtype
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            r = rgb.float()
            t = thermal.float()
            alpha = torch.sigmoid(self.alpha_conv(torch.cat([r, t], dim=1)))
            fused = alpha * r + (1.0 - alpha) * t + self.ca_gamma * self.ca([r, t])
        return fused.to(dtype)

class CrossLayerWaveletP2ToP3(nn.Module):

    def __init__(self):
        super().__init__()
        self.rgb_proj = nn.Sequential(nn.Conv2d(128, 64, kernel_size=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(inplace=True))
        self.guide_gate = nn.Sequential(nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(inplace=True), nn.Conv2d(64, 64, kernel_size=1, bias=True))
        nn.init.normal_(self.guide_gate[-1].weight, std=0.001)
        nn.init.zeros_(self.guide_gate[-1].bias)
        self.gamma = nn.Parameter(torch.full((1, 64, 1, 1), 0.1))
        self.down = FSDDown(in_channels=64, out_channels=128)

    def forward(self, fused_p2, rgb_p3, ir_p2):
        dtype = fused_p2.dtype
        with torch.autocast(device_type=fused_p2.device.type, enabled=False):
            fp2, rp3, ip2 = (fused_p2.float(), rgb_p3.float(), ir_p2.float())
            rgb_up = F.interpolate(self.rgb_proj(rp3), size=ip2.shape[-2:], mode='bilinear', align_corners=False)
            gate = torch.sigmoid(self.guide_gate(torch.cat([rgb_up, ip2], dim=1)))
            p2_enh = fp2 + self.gamma * (gate * ip2)
            out = self.down(p2_enh)
        return out.to(dtype)

class ArchRGBTBackbone(RGBTResNet18):

    def forward(self, images):
        if images.ndim != 4 or images.shape[1] != 6:
            raise ValueError('Expected paired RGB/T input')
        mode = getattr(self, 'arch_backbone_mode', 'none')
        adapters = getattr(self, 'module_adapters', None) or {}
        if mode in ('paci_end', 'paci_end_p2wave'):
            rgb = self.rgb(images[:, :3])
            thermal = list(self.thermal(images[:, 3:]))
            fused, aligned_r, aligned_t = ([], [], [])
            for idx in range(4):
                r_a, t_a = adapters[f'align_{idx}'](rgb[idx], thermal[idx])
                fused.append(adapters[f'fuse_{idx}'](r_a, t_a))
                aligned_r.append(r_a)
                aligned_t.append(t_a)
            p2, p3, p4, p5 = fused
            if 'p2_down' in adapters:
                injected = adapters['p2_down'](p2, aligned_r[1], aligned_t[0])
            else:
                injected = self.p2_to_p3(p2)
            return [p3 + injected, p4, p5]
        return super().forward(images)

class ArchHybridEncoder(HybridEncoder):

    def forward(self, feats):
        proj = [self.input_proj[i](x) for i, x in enumerate(feats)]
        if self.num_encoder_layers > 0:
            for i, level in enumerate(self.use_encoder_idx):
                h, w = proj[level].shape[-2:]
                flat = proj[level].flatten(2).permute(0, 2, 1)
                if self.training or self.eval_spatial_size is None:
                    pos = self.build_2d_sincos_position_embedding(w, h, self.hidden_dim, self.pe_temperature).to(flat.device)
                else:
                    pos = getattr(self, f'pos_embed{level}', None)
                memory = self.encoder[i](flat, pos_embed=pos)
                proj[level] = memory.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()
        inner = [proj[-1]]
        for idx in range(len(self.in_channels) - 1, 0, -1):
            block = len(self.in_channels) - 1 - idx
            high = self.lateral_convs[block](inner[0])
            low = proj[idx - 1]
            inner[0] = high
            up = F.interpolate(high, scale_factor=2.0, mode='nearest')
            out = self.fpn_blocks[block](torch.cat([up, low], dim=1))
            inner.insert(0, out)
        outs = [inner[0]]
        for idx in range(len(self.in_channels) - 1):
            down = self.downsample_convs[idx](outs[-1])
            outs.append(self.pan_blocks[idx](torch.cat([down, inner[idx + 1]], dim=1)))
        return outs

class TinyAwareRTDETRTransformer(RTDETRTransformer):

    def _generate_anchors(self, spatial_shapes=None, grid_size=None, dtype=torch.float32, device='cpu'):
        if spatial_shapes is None:
            spatial_shapes = [[int(self.eval_spatial_size[0] / s), int(self.eval_spatial_size[1] / s)] for s in self.feat_strides]
        base_grid = self.tiny_grid_size if grid_size is None else grid_size
        scales = torch.exp(self.anchor_log_scale.clamp(-1.0, 1.0))
        anchors = []
        for lvl, (h, w) in enumerate(spatial_shapes):
            grid_y, grid_x = torch.meshgrid(torch.arange(end=h, dtype=dtype, device=device), torch.arange(end=w, dtype=dtype, device=device), indexing='ij')
            grid_xy = torch.stack([grid_x, grid_y], -1)
            valid_WH = torch.tensor([w, h], dtype=dtype, device=device)
            grid_xy = (grid_xy.unsqueeze(0) + 0.5) / valid_WH
            lvl_scale = scales[lvl].to(dtype=dtype, device=device).view(1, 1, 1, 2)
            wh = torch.ones_like(grid_xy) * base_grid * 2.0 ** lvl * lvl_scale
            anchors.append(torch.concat([grid_xy, wh], -1).reshape(-1, h * w, 4))
        anchors = torch.concat(anchors, 1).to(device)
        valid_mask = ((anchors > self.eps) * (anchors < 1 - self.eps)).all(-1, keepdim=True)
        anchors_safe = anchors.clamp(min=self.eps, max=1.0 - self.eps)
        anchors_logit = torch.log(anchors_safe / (1.0 - anchors_safe))
        anchors_logit = torch.where(valid_mask, anchors_logit, torch.inf)
        return (anchors_logit, valid_mask)

    def _get_decoder_input(self, memory, spatial_shapes, denoising_class=None, denoising_bbox_unact=None):
        bs, _, _ = memory.shape
        anchors, valid_mask = self._generate_anchors(spatial_shapes, device=memory.device)
        memory = valid_mask.to(memory.dtype) * memory
        output_memory = self.enc_output(memory)
        enc_outputs_class = self.enc_score_head(output_memory) + self.enc_saliency_head(output_memory)
        enc_outputs_coord_unact = self.enc_bbox_head(output_memory) + anchors
        scores = enc_outputs_class.masked_fill(~valid_mask, -10000.0).max(-1).values
        _, topk_ind = torch.topk(scores, self.num_queries, dim=1)
        reference_points_unact = enc_outputs_coord_unact.gather(dim=1, index=topk_ind.unsqueeze(-1).repeat(1, 1, enc_outputs_coord_unact.shape[-1]))
        enc_topk_bboxes = F.sigmoid(reference_points_unact)
        if denoising_bbox_unact is not None:
            reference_points_unact = torch.concat([denoising_bbox_unact, reference_points_unact], 1)
        enc_topk_logits = enc_outputs_class.gather(dim=1, index=topk_ind.unsqueeze(-1).repeat(1, 1, enc_outputs_class.shape[-1]))
        if self.learnt_init_query:
            target = self.tgt_embed.weight.unsqueeze(0).tile([bs, 1, 1])
        else:
            target = output_memory.gather(dim=1, index=topk_ind.unsqueeze(-1).repeat(1, 1, output_memory.shape[-1])).detach()
            target = target + self.query_refine(target)
        if denoising_class is not None:
            target = torch.concat([denoising_class, target], 1)
        return (target, reference_points_unact.detach(), enc_topk_bboxes, enc_topk_logits)

def _param_names(module, named_lookup):
    ids = {id(p) for p in module.parameters() if p.requires_grad}
    return tuple((name for name, p in named_lookup.items() if id(p) in ids))

def install_arch_variant(model, slug):
    from module_variants import DifferentialSelfAttention
    spec = arch_spec(slug)
    before = {id(p) for p in model.parameters()}
    b_mode = spec['backbone_mode']
    n_mode = spec['neck_mode']
    d_mode = spec['decoder_mode']
    groups_modules = {}
    seed = 53000 + int(hashlib.sha256(slug.encode()).hexdigest()[:6], 16) % 10000
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if b_mode in ('paci_end', 'paci_end_p2wave'):
            model.backbone.__class__ = ArchRGBTBackbone
            model.backbone.arch_backbone_mode = b_mode
            model.backbone.module_adapters = nn.ModuleDict()
            dims = [64, 128, 256, 512]
            heads = [4, 4, 8, 8]
            align_mods, fuse_mods = ([], [])
            for idx, (dim, nh) in enumerate(zip(dims, heads)):
                a_mod = DWOffsetAlign(dim=dim, max_shift=4.0)
                f_mod = GatedCrossModalFusion(dim=dim, num_heads=nh)
                model.backbone.module_adapters[f'align_{idx}'] = a_mod
                model.backbone.module_adapters[f'fuse_{idx}'] = f_mod
                align_mods.append(a_mod)
                fuse_mods.append(f_mod)
            groups_modules['paci_align'] = align_mods
            groups_modules['paci_fuse'] = fuse_mods
            if b_mode == 'paci_end_p2wave':
                p2_mod = CrossLayerWaveletP2ToP3()
                model.backbone.module_adapters['p2_down'] = p2_mod
                model.backbone.p2_to_p3 = nn.Identity()
                groups_modules['p2_wavelet_inject'] = p2_mod
        if n_mode == 'pure_diff2_exp075':
            model.encoder.__class__ = ArchHybridEncoder
            model.encoder.module_adapters = nn.ModuleDict()
            p5_idx = list(model.encoder.use_encoder_idx).index(2)
            for l_idx, layer in enumerate(model.encoder.encoder[p5_idx].layers):
                diff_op = DiffAttention(dim=256, num_heads=8)
                layer.self_attn = DifferentialSelfAttention(diff_op)
                groups_modules[f'aifi_diff_layer_{l_idx}'] = layer
            for c_idx, blk in enumerate(model.encoder.fpn_blocks):
                groups_modules[f'fpn_block_{c_idx}'] = blk
        if d_mode == 'tiny_query':
            model.decoder.__class__ = TinyAwareRTDETRTransformer
            sal_head = nn.Sequential(nn.Linear(256, 64), nn.SiLU(inplace=True), nn.Linear(64, 1))
            nn.init.normal_(sal_head[-1].weight, std=0.001)
            nn.init.zeros_(sal_head[-1].bias)
            q_ref = nn.Sequential(nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(inplace=True), nn.Linear(256, 256))
            nn.init.normal_(q_ref[-1].weight, std=0.001)
            nn.init.zeros_(q_ref[-1].bias)
            model.decoder.enc_saliency_head = sal_head
            model.decoder.anchor_log_scale = nn.Parameter(torch.zeros(3, 2))
            model.decoder.tiny_grid_size = 0.03
            model.decoder.query_refine = q_ref
            groups_modules['tiny_query_module'] = [sal_head, q_ref, model.decoder.anchor_log_scale]
    named = dict(model.named_parameters())
    param_groups = {}
    for gname, obj in groups_modules.items():
        if isinstance(obj, nn.Parameter):
            names = tuple((name for name, p in named.items() if id(p) == id(obj) and p.requires_grad))
        elif isinstance(obj, list):
            ids = set()
            for m in obj:
                if isinstance(m, nn.Parameter):
                    if m.requires_grad:
                        ids.add(id(m))
                else:
                    ids.update((id(p) for p in m.parameters() if p.requires_grad))
            names = tuple((name for name, p in named.items() if id(p) in ids))
        else:
            names = _param_names(obj, named)
        if not names:
            raise RuntimeError('Empty parameter group in arch variant: ' + gname)
        param_groups[gname] = names
    model._variant_param_groups = param_groups
    added = tuple((n for n, p in model.named_parameters() if id(p) not in before and p.requires_grad))
    merged = list(added)
    for names in param_groups.values():
        for n in names:
            if n not in merged:
                merged.append(n)
    model._variant_param_names = tuple(merged)
    return spec

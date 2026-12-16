import hashlib
from pathlib import Path
import torch
from torch import nn
ROOT = Path(__file__).resolve().parents[1]

class DifferentialSelfAttention(nn.Module):

    def __init__(self, op):
        super().__init__()
        self.op = op

    def forward(self, query, key, value, attn_mask=None, need_weights=False, **kwargs):
        o = self.op
        b, n, _ = query.shape
        q = o.q_proj(query).view(b, n, 2 * o.effective_heads, o.head_dim).transpose(1, 2) * o.scaling
        k = o.k_proj(key).view(b, n, 2 * o.effective_heads, o.head_dim).transpose(1, 2)
        v = o.v_proj(value).view(b, n, o.effective_heads, 2 * o.head_dim).transpose(1, 2)
        scores = q @ k.transpose(-2, -1)
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask, float('-inf')) if attn_mask.dtype == torch.bool else scores + attn_mask
        probs = o.attn_drop(scores.softmax(dim=-1)).view(b, o.effective_heads, 2, n, n)
        lam = (o.lambda_q1 * o.lambda_k1).sum().exp() - (o.lambda_q2 * o.lambda_k2).sum().exp() + o.lambda_init
        y = (probs[:, :, 0] - lam * probs[:, :, 1]) @ v
        y = o.diff_norm(y) * (1 - o.lambda_init)
        y = y.transpose(1, 2).reshape(b, n, o.dim)
        return (o.proj_drop(o.out_proj(y)), None)

def specification(slug):
    from arch_selection import is_arch_slug
    if is_arch_slug(slug):
        from arch_variants import arch_spec
        return arch_spec(slug)
    if slug == 'base':
        return dict(id='00', slug='base', site='base', kwargs={}, blocked_reason=None)
    raise ValueError('Unknown variant: ' + str(slug))

def install_variant(model, slug):
    from arch_selection import is_arch_slug
    if is_arch_slug(slug):
        from arch_variants import install_arch_variant
        return install_arch_variant(model, slug)
    if slug == 'base':
        model._variant_param_names = ()
        return specification('base')
    raise ValueError('Unknown variant: ' + str(slug))

def implementation_digest(slug):
    files = [ROOT / 'scripts/train_rtdetr_rgbt.py', ROOT / 'scripts/rtdetr_rgbt_backbone.py', ROOT / 'scripts/experiment_policy.py', ROOT / 'scripts/rtdetr_rgbt_data.py', ROOT / 'scripts/early_stop.py']
    if slug != 'base':
        spec = specification(slug)
        files += [Path(__file__), ROOT / 'scripts/arch_selection.py', ROOT / 'scripts/arch_variants.py', ROOT / 'scripts/module_sources/m_01_vg_cab.py', ROOT / 'scripts/module_sources/m_10_fsddown.py', ROOT / 'scripts/module_sources/m_34_diffattention.py']
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()

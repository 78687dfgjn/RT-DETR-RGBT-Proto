BACKBONE_MODES = {'base': 'none', 'a03': 'paci_end', 'a03w': 'paci_end_p2wave'}
NECK_SPECS = {'base': ('none', {}), 'diff2e': ('pure_diff2_exp075', {'HybridEncoder': {'expansion': 0.75, 'num_encoder_layers': 2}})}
DECODER_SPECS = {'base': ('none', {}), 'tq3': ('tiny_query', {})}

def parse_composite_slug(slug):
    parts = slug.split('_')
    if len(parts) != 4 or parts[0] != 'af':
        raise ValueError('Invalid composite arch slug: ' + str(slug))
    b_src, n_src, d_src = (parts[1], parts[2], parts[3])
    if b_src not in BACKBONE_MODES:
        raise ValueError('Invalid backbone source in composite slug: ' + b_src)
    if n_src not in NECK_SPECS:
        raise ValueError('Invalid neck source in composite slug: ' + n_src)
    if d_src not in DECODER_SPECS:
        raise ValueError('Invalid decoder source in composite slug: ' + d_src)
    return (b_src, n_src, d_src)

def is_arch_slug(slug):
    if not isinstance(slug, str):
        return False
    if slug.startswith('af_') and len(slug.split('_')) == 4:
        try:
            parse_composite_slug(slug)
            return True
        except ValueError:
            return False
    return False

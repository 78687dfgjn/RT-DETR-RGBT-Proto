import argparse
import copy
import csv
import json
import os
import random
import sys
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
ROOT = Path(__file__).resolve().parents[1]
for extra_path in (ROOT / 'vendor' / 'RT-DETR' / 'rtdetr_pytorch', ROOT, ROOT / 'vendor'):
    if str(extra_path) not in sys.path:
        sys.path.insert(0, str(extra_path))
import torch
import numpy as np
import torchvision
from torchvision import tv_tensors
from torchvision.transforms import v2
from torch.utils.data import DataLoader, Subset
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
if not hasattr(torchvision, 'datapoints'):
    torchvision.datapoints = SimpleNamespace(Image=tv_tensors.Image, Video=tv_tensors.Video, Mask=tv_tensors.Mask, BoundingBox=tv_tensors.BoundingBoxes, BoundingBoxFormat=tv_tensors.BoundingBoxFormat)
    v2.ToImageTensor = v2.ToImage
    v2.ConvertDtype = v2.ToDtype
    v2.SanitizeBoundingBox = v2.SanitizeBoundingBoxes
from src.core import YAMLConfig
from experiment_policy import atomic_json, file_digest, screen_result, verify_identity, promote_stopper
from module_variants import install_variant, implementation_digest, specification
import rtdetr_rgbt_backbone
from rtdetr_rgbt_data import RGBTPairs, collate
from early_stop import EarlyStop

def parameter_report(model, excluded):
    parameters = list(model.parameters())
    total = sum((p.numel() for p in parameters))
    excluded_count = sum((p.numel() for p in excluded))
    return dict(total=total, trainable=sum((p.numel() for p in parameters if p.requires_grad)), inference=total - excluded_count, training_only=excluded_count)

def evaluate(model, postprocess, loader, dataset, tiny, score_thr=0.05):
    if tiny:
        from cocoeval import COCOeval as Evaluator, Params
        Params.EVAL_STRANDARD = 'tiny'
    predictions = []
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        for images, targets in loader:
            sizes = torch.stack([t['orig_size'] for t in targets]).to(device)
            results = postprocess(model(images.to(device)), sizes)
            for target, result in zip(targets, results):
                for label, box, score in zip(result['labels'].tolist(), result['boxes'].tolist(), result['scores'].tolist()):
                    if score_thr > 0 and score < score_thr:
                        continue
                    x1, y1, x2, y2 = box
                    predictions.append(dict(image_id=int(target['image_id']), category_id=dataset.category_ids[label], bbox=[x1, y1, x2 - x1, y2 - y1], score=score))
    gt = COCO(dataset.annotation)
    if predictions:
        dt = gt.loadRes(predictions)
    else:
        dt = COCO()
        dt.dataset = dict(images=gt.dataset['images'], categories=gt.dataset['categories'], annotations=[])
        dt.createIndex()
    evaluator = Evaluator(gt, dt, 'bbox', ignore_uncertain=True, use_iod_for_ignore=True) if tiny else COCOeval(gt, dt, 'bbox')
    evaluator.params.catIds = dataset.category_ids
    evaluator.params.imgIds = [dataset.images[i]['id'] for i in (loader.dataset.indices if isinstance(loader.dataset, Subset) else range(len(dataset)))]
    if tiny:
        evaluator.params.maxDets = [100, 300, 1000]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    if not tiny:
        return dict(AP=float(evaluator.stats[0]), AP50=float(evaluator.stats[1]), AP75=float(evaluator.stats[2]), AP_s=float(evaluator.stats[3]), AP_m=float(evaluator.stats[4]), AP_l=float(evaluator.stats[5]))
    metrics = {}
    precision = evaluator.eval['precision']
    names = {category['id']: category['name'] for category in dataset.document['categories']}
    for i, threshold in enumerate([25, 50, 75]):
        for j, area in enumerate(evaluator.params.areaRngLbl):
            key = f'AP{threshold}' + ('' if area == 'all' else '_' + area)
            values = precision[i, :, :, j, -1]
            valid = values[values >= 0]
            metrics[key] = float(valid.mean()) if valid.size else -1.0
            for k, cid in enumerate(evaluator.params.catIds):
                values = precision[i, :, k, j, -1]
                valid = values[values >= 0]
                metrics[f'{names[cid]}/{key}'] = float(valid.mean()) if valid.size else -1.0
    return metrics

def main():
    default_cfg = str(ROOT / 'vendor' / 'RT-DETR' / 'rtdetr_pytorch' / 'configs' / 'rtdetr' / 'rtdetr_r18vd_6x_coco.yml')
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', choices=['rgbtdroneperson', 'vtuav'])
    parser.add_argument('--config', default=default_cfg)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--smoke-epochs', type=int, default=2)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--fast-v2', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--max-epochs', type=int)
    parser.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--score-thr', type=float, default=0.05)
    parser.add_argument('--eval-only', action='store_true')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--variant', default='base')
    parser.add_argument('--phase', choices=['single', 'screen', 'continue'], default='single')
    parser.add_argument('--screen-epochs', type=int, default=12)
    args = parser.parse_args()
    assert 4 % args.batch_size == 0
    fast_amp = args.fast_v2 and args.amp
    if fast_amp and torch.cuda.is_available():
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    tiny = args.dataset == 'rgbtdroneperson'
    classes = ('person', 'rider', 'crowd') if tiny else ('person',)
    root = args.work_dir
    root.mkdir(parents=True, exist_ok=True)
    data = args.data_root / args.dataset
    train, val = (RGBTPairs(data / f'{split}.json', classes, training=split == 'train', fast_v2=args.fast_v2) for split in ('train', 'val'))
    train_data, val_data = (train, val)
    if args.smoke:
        occupied = {image_id for image_id, annotations in train.annotations.items() if annotations}
        positive = [i for i, item in enumerate(train.images) if item['id'] in occupied]
        empty = [i for i, item in enumerate(train.images) if item['id'] not in occupied]
        assert positive and empty
        train_data = Subset(train, positive[:8] + empty[:8])
        val_data = Subset(val, list(range(8)))
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=not args.smoke, num_workers=4, collate_fn=collate)
    val_loader = DataLoader(val_data, batch_size=4, num_workers=4, collate_fn=collate)
    cfg = YAMLConfig(args.config, num_classes=len(classes), remap_mscoco_category=False)
    cfg.yaml_cfg['RTDETR']['backbone'] = 'RGBTResNet18'
    cfg.yaml_cfg['RTDETRPostProcessor']['num_top_queries'] = 100
    total_epochs = args.max_epochs or (40 if args.fast_v2 else 72)
    if args.fast_v2:
        cfg.yaml_cfg['RTDETR']['multi_scale'] = [576, 608, 640, 672, 704]
        cfg.yaml_cfg['ema']['decay'] = 0.999
        cfg.yaml_cfg['ema']['warmups'] = 500
        cfg.yaml_cfg['optimizer']['lr'] = 0.00015
        cfg.yaml_cfg['optimizer']['params'] = [{'params': '^(?=.*backbone)(?!.*p2_to_p3)(?=.*norm).*$', 'lr': 1e-05, 'weight_decay': 0.0}, {'params': '^(?=.*backbone)(?!.*p2_to_p3)(?!.*norm).*$', 'lr': 1e-05}, {'params': '^(?=.*(?:encoder|decoder))(?=.*(?:norm|bias)).*$', 'weight_decay': 0.0}, {'params': '^(?=.*p2_to_p3)(?=.*(?:norm|bias)).*$', 'lr': 0.0002, 'weight_decay': 0.0}, {'params': '^(?=.*p2_to_p3)(?!.*(?:norm|bias)).*$', 'lr': 0.0002}]
    from arch_selection import is_arch_slug
    if is_arch_slug(args.variant):
        from arch_variants import apply_arch_cfg
        apply_arch_cfg(cfg, args.variant)
    model = cfg.model
    initial_hash = __import__('hashlib').sha256()
    for name, value in model.state_dict().items():
        initial_hash.update(name.encode())
        initial_hash.update(value.detach().cpu().contiguous().numpy().tobytes())
    variant = install_variant(model, args.variant)
    if args.fast_v2:
        for group in cfg.yaml_cfg['optimizer']['params']:
            if '(?=.*backbone)' in group['params']:
                group['params'] = group['params'].replace('(?=.*backbone)', '(?=.*backbone)(?!.*module_adapter)')
        cfg.yaml_cfg['optimizer']['params'].append({'params': '^(?=.*backbone.module_adapter)(?=.*(?:norm|bias)).*$', 'lr': 0.00015, 'weight_decay': 0.0})
        cfg.yaml_cfg['optimizer']['params'].append({'params': '^(?=.*backbone.module_adapter)(?!.*(?:norm|bias)).*$', 'lr': 0.00015})
    count = parameter_report(model, model.decoder.denoising_class_embed.parameters())
    (root / 'parameters.json').write_text(json.dumps(count, indent=2))
    settings = dict(combination=args.variant, patience=args.patience, batch_size=args.batch_size, score_thr=args.score_thr, dataset=args.dataset, train_sha256=file_digest(data / 'train.json'), val_sha256=file_digest(data / 'val.json'), initialization_sha256=initial_hash.hexdigest(), implementation_sha256=implementation_digest(args.variant), resolved_model_sha256=__import__('hashlib').sha256(json.dumps(cfg.yaml_cfg, sort_keys=True).encode()).hexdigest(), variant_site=variant['site'], variant_kwargs=variant['kwargs'], seed=42, screen_epochs=args.screen_epochs, top_k=12, smoke=args.smoke, protocol=f'prefix{args.screen_epochs}_last_resume_patience10_v1')
    if args.fast_v2 or args.amp or args.max_epochs is not None:
        settings.update(fast_v2=args.fast_v2, max_epochs=total_epochs, amp=args.amp)
    resolved = dict(cfg.yaml_cfg, experiment=settings)
    if fast_amp and torch.cuda.is_available():
        resolved['cudnn_sdp_enabled'] = torch.backends.cuda.cudnn_sdp_enabled()
        resolved['amp_initial_scale'] = 1024.0
    (root / 'resolved_config.json').write_text(json.dumps(resolved, indent=2))
    model, criterion = (model.cuda(), cfg.criterion.cuda())
    optimizer = cfg.optimizer
    optimizer_ids = [id(p) for group in optimizer.param_groups for p in group['params']]
    if len(optimizer_ids) != len(set(optimizer_ids)):
        raise RuntimeError('Optimizer contains duplicate parameters')
    missing = [name for name, p in model.named_parameters() if p.requires_grad and id(p) not in set(optimizer_ids)]
    if missing:
        raise RuntimeError('Trainable parameters missing from optimizer: ' + str(missing))
    if hasattr(model, '_variant_param_groups'):
        audit = {}
        for member, names in model._variant_param_groups.items():
            named = dict(model.named_parameters())
            ids = {id(named[name]) for name in names}
            rates = sorted({group['lr'] for group in optimizer.param_groups if any((id(p) in ids for p in group['params']))})
            if rates != [0.00015]:
                raise RuntimeError(f'Unexpected module learning rates: {member} {rates}')
            audit[member] = dict(parameter_names=list(names), learning_rates=rates)
        atomic_json(root / 'module_audit.json', audit)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=1e-06) if args.fast_v2 else cfg.lr_scheduler
    ema = cfg.ema
    postprocessor = cfg.postprocessor.cuda()
    if args.eval_only:
        ckpt_path = args.checkpoint or root / 'best_AP50.pth'
        state = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        ema_state = state.get('ema')
        if isinstance(ema_state, dict) and 'module' in ema_state:
            ema.load_state_dict(ema_state)
            eval_model = ema.module
        else:
            model.load_state_dict(state['model'] if 'model' in state else state)
            eval_model = model
        metrics = evaluate(eval_model, postprocessor, val_loader, val, tiny, score_thr=args.score_thr)
        (root / f'eval_score_{args.score_thr:.3f}.json').write_text(json.dumps(metrics, indent=2))
        print(json.dumps(metrics), flush=True)
        return
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp, init_scale=1024.0 if fast_amp else 65536.0)
    latest = root / 'latest.pth'
    rows, start, global_step = ([], 0, 0)
    warmup_steps = 500 if args.fast_v2 and (not args.smoke) else 0
    stopper = EarlyStop(0 if args.phase == 'screen' else args.patience)
    promotion_applied = False
    if args.phase == 'continue' and (not latest.exists()):
        raise ValueError('Continuation requires the complete last checkpoint')
    if latest.exists():
        state = torch.load(latest, map_location='cpu', weights_only=False)
        verify_identity(state['experiment'], settings)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        ema.load_state_dict(state['ema'])
        if 'scaler' in state:
            scaler.load_state_dict(state['scaler'])
        start, rows = (state['epoch'], state['rows'])
        global_step = state.get('global_step', 0)
        stopper = EarlyStop(**state['early_stop'])
        promotion_applied = state.get('promotion_applied', False)
        if args.phase == 'continue':
            if start < args.screen_epochs:
                raise ValueError('Candidate has not completed the screening prefix')
            promotion_applied = promote_stopper(stopper, promotion_applied, args.patience)
        torch.set_rng_state(state['torch_rng'])
        torch.cuda.set_rng_state_all(state['cuda_rng'])
        np.random.set_state(state['numpy_rng'])
        random.setstate(state['python_rng'])
        print(f'Resumed model, optimizer, EMA and early stop at epoch {start}', flush=True)
    if args.smoke and start == 0:
        model.eval()
        with torch.no_grad():
            sample = val_data[0][0][None].cuda()
            actual = model(sample)
            for key in ('pred_boxes', 'pred_logits'):
                assert torch.isfinite(actual[key]).all()
            print('Fast-v2 finite inference check passed', flush=True)
        assert model.backbone.out_strides == [8, 16, 32]
    epochs = min(args.screen_epochs, total_epochs) if args.phase == 'screen' else args.smoke_epochs if args.smoke and args.phase == 'single' else total_epochs
    first_step = global_step
    started_at = time.time()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(start, epochs if not stopper.stopped else start):
        epoch_started = time.time()
        model.train()
        criterion.train()
        accumulation = 4 // args.batch_size
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        scheduled_lrs = [pg['lr'] for pg in optimizer.param_groups]
        for index, (images, targets) in enumerate(train_loader):
            if global_step < warmup_steps and index % accumulation == 0:
                scale = 1.0 / 3.0 + 2.0 / 3.0 * float(global_step + 1) / float(warmup_steps)
                for pg, base_lr in zip(optimizer.param_groups, scheduled_lrs):
                    pg['lr'] = base_lr * scale
            targets = [{k: v.cuda() for k, v in t.items()} for t in targets]
            with torch.cuda.amp.autocast(enabled=args.amp):
                outputs = model(images.cuda(), targets)
            with torch.cuda.amp.autocast(enabled=False):
                if args.amp:
                    outputs = {k: v.float() if torch.is_tensor(v) else [{ik: iv.float() if torch.is_tensor(iv) else iv for ik, iv in item.items()} for item in v] if isinstance(v, list) else v for k, v in outputs.items()}
                losses = criterion(outputs, targets)
            loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite loss at epoch {epoch + 1}, batch {index + 1}')
            scaled = loss / min(accumulation, len(train_loader) - index // accumulation * accumulation)
            scaler.scale(scaled).backward()
            if (index + 1) % accumulation == 0 or index + 1 == len(train_loader):
                scaler.unscale_(optimizer)
                if args.smoke:
                    parameter_map = dict(model.named_parameters())
                    for member, names in getattr(model, '_variant_param_groups', {}).items():
                        active_grads = [parameter_map[n].grad for n in names if parameter_map[n].grad is not None]
                        if not active_grads or not any((torch.count_nonzero(g).item() for g in active_grads)):
                            raise RuntimeError('Combination member received no nonzero gradient: ' + member)
                    checked = [parameter_map[name] for name in model._variant_param_names] if model._variant_param_names else [model.backbone.p2_to_p3.weight]
                    checked = [p for p in checked if p.requires_grad]
                    if args.variant != 'base':
                        active = [p.grad for p in checked if p.grad is not None]
                        if not active or not any((torch.count_nonzero(g).item() for g in active)):
                            raise RuntimeError('New module received no nonzero gradient')
                        checked = [p for p in checked if p.grad is not None]
                    if any((parameter.grad is None for parameter in checked)):
                        raise RuntimeError('Missing gradient on P2 projection')
                    finite = all((torch.isfinite(parameter.grad).all() for parameter in checked))
                    if not finite and (not fast_amp):
                        raise FloatingPointError('Non-finite gradient on P2 projection')
                previous_scale = scaler.get_scale() if fast_amp else None
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                updated = not fast_amp or scaler.get_scale() >= previous_scale
                if updated:
                    if args.smoke and (not finite):
                        raise FloatingPointError('AMP applied an update with non-finite P2 or gate gradients')
                    ema.update(model)
                    global_step += 1
            loss_sum += float(loss.detach())
        if global_step <= warmup_steps and warmup_steps > 0:
            for pg, base_lr in zip(optimizer.param_groups, scheduled_lrs):
                pg['lr'] = base_lr
        if args.smoke and fast_amp and (global_step == first_step):
            raise FloatingPointError('AMP did not complete a finite optimizer update in smoke training')
        metrics = evaluate(ema.module, postprocessor, val_loader, val, tiny, score_thr=args.score_thr)
        rows.append(dict(epoch=epoch + 1, loss=loss_sum / len(train_loader), **metrics, epoch_seconds=time.time() - epoch_started, peak_memory_mb=torch.cuda.max_memory_allocated() / 2 ** 20))
        improved = stopper.observe(metrics['AP50'], epoch + 1)
        scheduler.step()
        state = dict(epoch=epoch + 1, model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), ema=ema.state_dict(), scaler=scaler.state_dict(), global_step=global_step, rows=rows, early_stop=asdict(stopper), experiment=settings, torch_rng=torch.get_rng_state(), promotion_applied=promotion_applied, phase=args.phase, cuda_rng=torch.cuda.get_rng_state_all(), numpy_rng=np.random.get_state(), python_rng=random.getstate())
        for path in [latest] + ([root / 'best_AP50.pth'] if improved else []):
            temp = path.with_suffix('.tmp')
            torch.save(state, temp)
            os.replace(temp, path)
        if improved:
            (root / 'best_metrics.json').write_text(json.dumps(rows[-1], indent=2))
        with (root / 'results.csv.tmp').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(root / 'results.csv.tmp', root / 'results.csv')
        print(json.dumps(rows[-1]), flush=True)
        atomic_json(root / 'progress.json', dict(epoch=epoch + 1, global_step=global_step, phase=args.phase, pid=os.getpid(), timestamp=time.time(), gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), AP50=metrics['AP50']))
        if stopper.stopped:
            print(f'Early stop at epoch {epoch + 1}, best epoch {stopper.best_epoch}', flush=True)
            break
    (root / 'metrics.json').write_text(json.dumps(rows[-1], indent=2))
    paused = args.phase == 'screen' and rows[-1]['epoch'] == args.screen_epochs
    if paused:
        snapshot = root / f'screen_epoch{args.screen_epochs}.pth'
        if not snapshot.exists():
            temporary = snapshot.with_suffix('.tmp')
            shutil.copyfile(latest, temporary)
            os.replace(temporary, snapshot)
        result = screen_result(rows, count['total'] if 'total' in count else sum((p.numel() for p in model.parameters())), variant['id'], args.variant, args.screen_epochs)
        result['identity'] = settings
        atomic_json(root / 'screen_result.json', result)
    atomic_json(root / 'termination.json', dict(reason='screen_paused' if paused else 'early_stopped' if stopper.stopped else 'epoch_limit', epochs=rows[-1]['epoch'], **asdict(stopper)))
    if not paused and (not args.smoke or args.smoke_epochs == 2):
        (root / ('SMOKE_PASSED' if args.smoke else 'COMPLETED')).touch()
if __name__ == '__main__':
    main()

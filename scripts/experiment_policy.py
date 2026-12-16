import hashlib
import json
import math
import os
from pathlib import Path
SCREEN_EPOCHS = 12
TOTAL_EPOCHS = 40
TOP_K = 12

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)

def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(data)
    return digest.hexdigest()

def screen_result(rows, parameters, candidate_id, slug, epochs=SCREEN_EPOCHS):
    prefix = [row for row in rows if row['epoch'] <= epochs]
    if len(prefix) != epochs or [row['epoch'] for row in prefix] != list(range(1, epochs + 1)):
        raise ValueError('Screening requires every epoch in the fixed prefix')
    if not all((math.isfinite(row['AP50']) for row in prefix)):
        raise ValueError('Non-finite screening score')
    best = max(prefix, key=lambda row: row['AP50'])
    return dict(id=candidate_id, slug=slug, screen_score=best['AP50'], best_epoch=best['epoch'], last_epoch=epochs, parameters=parameters)

def ranked(results):
    return sorted(results, key=lambda row: (-row['screen_score'], row['parameters'], row['id']))

def guaranteed_promotions(results, unresolved, top_k=TOP_K):
    return [row['slug'] for rank, row in enumerate(ranked(results), 1) if rank + unresolved <= top_k]

def verify_identity(saved, current):
    ignored = {'batch_size'}
    a = {k: v for k, v in saved.items() if k not in ignored}
    b = {k: v for k, v in current.items() if k not in ignored}
    if a != b:
        differences = sorted((k for k in a.keys() | b.keys() if a.get(k) != b.get(k)))
        raise ValueError('Checkpoint identity mismatch: ' + ', '.join(differences))

def promote_stopper(stopper, applied, patience):
    if not applied:
        stopper.patience = patience
        stopper.waiting = 0
    return True

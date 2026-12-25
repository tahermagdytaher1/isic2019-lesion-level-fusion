"""Revision experiments for the ISIC 2019 fusion paper.

python revision.py check      -> looks at the environment, data and old code
python revision.py tune N     -> N=0,1,2 trains one recipe; validation data only
python revision.py run N      -> N=0 final model (hold-out test)
                                 N=1..5 cross-validation folds
                                 N=6,7,8 baselines on the same split
python revision.py auto N     -> N=0..2 is tune N, N=3..11 is run N-3
python revision.py summary    -> rebuilds results/summary.txt

Every split is grouped by lesion. The test set is never used for a choice.
"""
import csv, glob, hashlib, json, math, os, re, sys, time, traceback
import numpy as np

HOME = os.path.expanduser('~')
ROOT = os.environ.get('RVIT', os.path.join(HOME, 'rvit'))
DATA = os.environ.get('RVIT_DATA', os.path.join(ROOT, 'data'))
OUT = os.environ.get('RVIT_OUT', os.path.join(ROOT, 'revision_results_v2'))
WEIGHTS = os.environ.get('RVIT_WEIGHTS', os.path.join(ROOT, 'weights'))
SMOKE = os.environ.get('SMOKE') == '1'          # tiny run used for testing only
EPOCHS = int(os.environ.get('EPOCHS', '30'))
BATCH, SEED, SIZE = 32, 42, 224
# Learning rate of each network, fixed in advance
LRS = {'vit': 3e-5, 'swin': 1e-4, 'convnext_tiny': 1e-4, 'resnet50': 3e-4, 'efficientnet_b0': 3e-4}
# Three recipes, fixed in advance. The best one is chosen on validation macro F1.
# All: AdamW, weight decay 0.05, warm-up, cosine, label smoothing 0.1, drop path 0.1,
# weight averaging, stronger augmentation.
RECIPES = [dict(name='base', mix=0.0, weighted=False),
           dict(name='mixup', mix=0.2, weighted=False),
           dict(name='weighted', mix=0.0, weighted=True)]
N_PCA = 512
IB = 128                                        # images per step when predicting
CLASSES = ['MEL', 'NV', 'BCC', 'AK', 'BKL', 'DF', 'VASC', 'SCC']
BASELINES = {6: 'resnet50', 7: 'convnext_tiny', 8: 'efficientnet_b0'}
TIMM = {'vit': 'vit_base_patch16_224', 'swin': 'swin_tiny_patch4_window7_224',
        'resnet50': 'resnet50', 'convnext_tiny': 'convnext_tiny',
        'efficientnet_b0': 'efficientnet_b0'}
if SMOKE:
    BATCH, IB = 4, 8
    TIMM['vit'] = 'vit_tiny_patch16_224'


def log(*a):
    print(time.strftime('[%d %b %H:%M:%S]'), *a, flush=True)


def save_json(path, obj):
    tmp = path + '.tmp%d' % os.getpid()
    with open(tmp, 'w') as f:
        json.dump(obj, f)
    os.replace(tmp, path)


# ------------------------------------------------------------------ data
def read_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def find_tables():
    """Label file, and the metadata file that covers the most labelled images.

    Several files can have a lesion_id column (for example the ISIC 2018 list,
    which knows only 10,015 of the 25,331 images), so all of them are compared.
    """
    labels, cand = None, []
    seen = set()
    for base in (DATA, ROOT):
        for p in sorted(glob.glob(os.path.join(base, '**', '*.csv'), recursive=True)):
            if p in seen or p.startswith(OUT):
                continue
            seen.add(p)
            try:
                with open(p, newline='', encoding='utf-8-sig') as f:
                    cols = next(csv.reader(f), [])
            except Exception:
                continue
            if 'image' in cols and all(c in cols for c in CLASSES):
                n = len(read_csv(p))
                if labels is None or n > labels[1]:
                    labels = (p, n)
            if 'image' in cols and 'lesion_id' in cols:
                cand.append(p)
    if labels is None:
        return None, None, {}
    names = {q['image'] for q in read_csv(labels[0])}
    cover = {}
    for p in cand:
        cover[p] = len({q['image'] for q in read_csv(p) if (q['lesion_id'] or '').strip()} & names)
    meta = max(cover, key=cover.get) if cover else None
    return labels[0], meta, cover


def find_images():
    found = {}
    for d, _, files in os.walk(DATA):
        for f in files:
            stem, ext = os.path.splitext(f)
            if ext.lower() in ('.jpg', '.jpeg', '.png'):
                found[stem] = os.path.join(d, f)
    return found


def load_index():
    lab, meta, cover = find_tables()
    if not lab or not meta:
        sys.exit('STOP: need the ISIC 2019 ground-truth CSV (image, MEL, NV, ...) '
                 'and metadata CSV (image, lesion_id) in %s. Found labels=%s '
                 'metadata=%s' % (DATA, lab, meta))
    les = {r['image']: (r['lesion_id'] or '').strip() for r in read_csv(meta)}
    files = find_images()
    names, y, paths, groups, missing, nolesion = [], [], [], [], 0, 0
    for r in read_csv(lab):
        v = [float(r[c] or 0) for c in CLASSES]
        if max(v) < 0.5:
            continue
        n = r['image']
        p = files.get(n) or files.get(n.replace('_downsampled', ''))
        if p is None:
            missing += 1
            continue
        g = les.get(n, '')
        if not g:
            nolesion += 1
            g = 'image:' + n
        names.append(n); y.append(int(np.argmax(v))); paths.append(p); groups.append(g)
    info = dict(labels=lab, metadata=meta, images=len(names), files_missing=missing,
                without_lesion_id=nolesion)
    if nolesion > 0.15 * len(names):
        sys.exit('STOP: %d of %d images have no lesion_id, so the split would not be '
                 'lesion-level.\nLesion files found (images covered): %s\n'
                 'Put ISIC_2019_Training_Metadata.csv in %s and run again.'
                 % (nolesion, len(names), cover, DATA))
    return names, np.array(y), paths, groups, info


def _read(p):
    from PIL import Image
    with Image.open(p) as im:
        return np.asarray(im.convert('RGB').resize((SIZE, SIZE), Image.BICUBIC), np.uint8)


def load_images(paths):
    from concurrent.futures import ThreadPoolExecutor
    x = np.empty((len(paths), SIZE, SIZE, 3), np.uint8)
    t = time.time()
    with ThreadPoolExecutor(max(4, len(os.sched_getaffinity(0)))) as ex:
        for i, a in enumerate(ex.map(_read, paths, chunksize=32)):
            x[i] = a
            if i and i % 5000 == 0:
                log('read', i, 'images')
    log('all images read in %.0f s' % (time.time() - t))
    return x


def merge_duplicates(x, groups, dev):
    """Join lesions that hold near-identical images (thumbnail correlation)."""
    import torch
    import torch.nn.functional as F
    th = []
    for i in range(0, len(x), 512):
        t = torch.from_numpy(x[i:i + 512]).to(dev).permute(0, 3, 1, 2).float()
        th.append(F.interpolate(t, size=(32, 32), mode='area').flatten(1))
    th = torch.cat(th)
    th = F.normalize(th - th.mean(1, keepdim=True), dim=1)
    pairs, vals = [], []
    for i in range(0, len(th), 1024):
        s = th[i:i + 1024] @ th.T
        a, b = torch.where(s >= 0.995)
        k = (a + i) < b
        pairs.append(torch.stack([a[k] + i, b[k]], 1).cpu())
        vals.append(s[a[k], b[k]].cpu())
    pairs, vals = torch.cat(pairs).numpy(), torch.cat(vals).numpy()
    for thr in (0.995, 0.997, 0.999, 0.9999):
        parent = {g: g for g in groups}

        def root(g):
            while parent[g] != g:
                parent[g] = parent[parent[g]]
                g = parent[g]
            return g
        use = pairs[vals >= thr]
        joined = 0
        for a, b in use:
            ra, rb = root(groups[a]), root(groups[b])
            if ra != rb:
                parent[ra] = rb
                joined += 1
        new = [root(g) for g in groups]
        big = max(np.unique(new, return_counts=True)[1])
        if big <= 100:
            break
    ids = {g: i for i, g in enumerate(sorted(set(new)))}
    info = dict(threshold=thr, near_duplicate_pairs=int(len(use)), lesions_joined=joined,
                groups=len(ids), largest_group=int(big))
    return np.array([ids[g] for g in new]), info


def group_folds(y, g, k, seed):
    from sklearn.model_selection import StratifiedGroupKFold
    s = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    return [b for _, b in s.split(np.zeros(len(y)), y, g)]


def make_splits(y, g):
    """20% test. The rest gives five folds. A tuning part is cut from training."""
    test = group_folds(y, g, 5, SEED)[0]
    dev = np.setdiff1d(np.arange(len(y)), test)

    def cut(pool):
        tune = pool[group_folds(y[pool], g[pool], 10, SEED)[0]]
        return np.setdiff1d(pool, tune), tune
    tr, tu = cut(dev)
    out = {0: dict(train=tr, tune=tu, evals=test)}
    for i, f in enumerate(group_folds(y[dev], g[dev], 5, SEED + 1)):
        va = dev[f]
        tr, tu = cut(np.setdiff1d(dev, va))
        out[i + 1] = dict(train=tr, tune=tu, evals=va)
    for s in out.values():
        a, b, c = (set(g[s[k]]) for k in ('train', 'tune', 'evals'))
        assert not (a & b or a & c or b & c), 'lesion leakage'
        assert not set(g[s['train']]) & set(g[test])
        assert not set(g[s['tune']]) & set(g[test])
    return out


# ------------------------------------------------------------------ texture
def lbp_features(t):
    """Uniform LBP, 8 neighbours, radius 1, 59 bins x 3 channels = 177."""
    import torch
    lut = np.full(256, 58)
    k = 0
    for c in range(256):
        b = [(c >> i) & 1 for i in range(8)]
        if sum(b[i] != b[(i + 1) % 8] for i in range(8)) <= 2:
            lut[c] = k
            k += 1
    lut = torch.as_tensor(lut, device=t.device)
    c = t[:, :, 1:-1, 1:-1]
    code = torch.zeros_like(c, dtype=torch.long)
    H, W = t.shape[2:]
    off = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    for n, (dy, dx) in enumerate(off):
        nb = t[:, :, 1 + dy:H - 1 + dy, 1 + dx:W - 1 + dx]
        code += (nb >= c).long() << n
    u = lut[code].flatten(2)
    h = torch.zeros(*u.shape[:2], 59, device=t.device)
    h.scatter_add_(2, u, torch.ones_like(u, dtype=h.dtype))
    return (h / u.shape[2]).flatten(1)


def glcm_features(t, levels=32, distances=range(1, 15)):
    """4 properties x 4 angles x 14 distances x 3 channels = 672."""
    import torch
    q = (t.long() * levels) // 256
    B, C, H, W = q.shape
    i = torch.arange(levels, device=t.device).float()
    I, J = i[:, None], i[None, :]
    out = []
    base = (torch.arange(B * C, device=t.device) * levels * levels).view(B, C, 1, 1)
    for d in distances:
        for dy, dx in ((0, d), (d, d), (d, 0), (d, -d)):
            a = q[:, :, :H - dy, max(0, -dx):W - max(0, dx)]
            b = q[:, :, dy:, max(0, dx):W - max(0, -dx)]
            idx = (base + a * levels + b).flatten()
            m = torch.bincount(idx, minlength=B * C * levels * levels)
            m = m.view(B * C, levels, levels).float()
            m = m + m.transpose(1, 2)
            m = m / m.sum((1, 2), keepdim=True)
            con = (m * (I - J) ** 2).sum((1, 2))
            hom = (m / (1 + (I - J) ** 2)).sum((1, 2))
            ene = (m ** 2).sum((1, 2)).sqrt()
            mu = (m * I).sum((1, 2))
            var = (m * (I - mu[:, None, None]) ** 2).sum((1, 2))
            cov = (m * (I - mu[:, None, None]) * (J - mu[:, None, None])).sum((1, 2))
            cor = torch.where(var > 1e-6, cov / var.clamp_min(1e-6), torch.ones_like(var))
            out.append(torch.stack([con, cor, ene, hom], 1).view(B, C, 4))
    return torch.stack(out, 1).flatten(1)


def texture(X):
    import torch
    L, G = [], []
    for i in range(0, len(X), 64):
        t = X[i:i + 64].permute(0, 3, 1, 2)
        L.append(lbp_features(t).cpu())
        G.append(glcm_features(t).cpu())
    return torch.cat(L).numpy(), torch.cat(G).numpy()


# ------------------------------------------------------------------ backbones
def build(name, pretrained=True):
    """Pretrained backbone without its classifier, plus a new 8-class layer."""
    import torch
    import torch.nn as nn
    why = []
    body = src = None
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    try:
        import timm
        local = glob.glob(os.path.join(WEIGHTS, TIMM[name] + '*'))
        if pretrained and local:
            kw = dict(pretrained=True, pretrained_cfg_overlay=dict(file=local[0]))
            src = 'timm %s, file %s' % (TIMM[name], os.path.basename(local[0]))
        else:
            kw = dict(pretrained=pretrained)
            src = 'timm %s' % TIMM[name]
        body = timm.create_model(TIMM[name], num_classes=0, drop_path_rate=0.1, **kw)
        cfg = getattr(body, 'pretrained_cfg', None) or {}
        tag = cfg.get('tag', '')
        mean, std = cfg.get('mean', mean), cfg.get('std', std)
        src += ' weights=%s' % (tag or 'default')
        dim = body.num_features
    except Exception as e:
        why.append('timm: %r' % e)
        body = None
    if body is None:
        try:
            import torchvision.models as tv
            fn = {'vit': 'vit_b_16', 'swin': 'swin_t'}.get(name, name)
            body = getattr(tv, fn)(weights='IMAGENET1K_V1' if pretrained else None)
            src = 'torchvision %s ImageNet-1k V1' % fn
            if name == 'vit':
                dim = body.heads.head.in_features; body.heads = nn.Identity()
            elif name == 'swin':
                dim = body.head.in_features; body.head = nn.Identity()
            elif name == 'resnet50':
                dim = body.fc.in_features; body.fc = nn.Identity()
            else:
                dim = body.classifier[-1].in_features; body.classifier[-1] = nn.Identity()
        except Exception as e:
            why.append('torchvision: %r' % e)
            sys.exit('STOP: no pretrained weights for %s.\n%s\nPut the timm weight '
                     'file for %s in %s' % (name, '\n'.join(why), TIMM[name], WEIGHTS))

    class M(nn.Module):
        def __init__(s):
            super().__init__()
            s.body, s.drop, s.fc = body, nn.Dropout(0.2), nn.Linear(dim, len(CLASSES))
            s.register_buffer('mean', torch.tensor(mean).view(1, 3, 1, 1))
            s.register_buffer('std', torch.tensor(std).view(1, 3, 1, 1))

        def forward(s, x):
            f = s.body((x - s.mean) / s.std)
            return f, s.fc(s.drop(f))
    return M(), src


def augment(b):
    """Any rotation, flips, zoom 1.0-1.4, shift, colour jitter, random erasing."""
    import torch
    import torch.nn.functional as F
    n, d = len(b), b.device

    def u(lo, hi, *shape):
        return torch.rand(n, *shape, device=d) * (hi - lo) + lo
    a, z = u(-math.pi, math.pi), 1 / u(1.0, 1.4)
    fx = torch.where(u(0, 1) < .5, -1., 1.)
    fy = torch.where(u(0, 1) < .5, -1., 1.)
    th = torch.stack([torch.stack([a.cos() * fx * z, -a.sin() * fy * z, u(-.1, .1)], 1),
                      torch.stack([a.sin() * fx * z, a.cos() * fy * z, u(-.1, .1)], 1)], 1)
    b = F.grid_sample(b, F.affine_grid(th, b.shape, align_corners=False),
                      padding_mode='reflection', align_corners=False)
    b = b * u(.75, 1.25, 1, 1, 1)
    mu = b.mean((1, 2, 3), keepdim=True)
    b = (b - mu) * u(.75, 1.25, 1, 1, 1) + mu
    g = b.mean(1, keepdim=True)
    b = ((b - g) * u(.75, 1.25, 1, 1, 1) + g).clamp(0, 1)
    # erase one square (10-30% of the side) in a quarter of the images
    H = b.shape[-1]
    p = torch.arange(H, device=d).view(1, H) / H
    size, cy, cx = u(.1, .3, 1), u(0, 1, 1), u(0, 1, 1)
    hit = (((p - cy).abs() < size / 2)[:, :, None] & ((p - cx).abs() < size / 2)[:, None, :])
    hit = hit & (u(0, 1, 1, 1) < .25)
    return torch.where(hit[:, None], b.mean((2, 3), keepdim=True), b)


def to_float(X, idx):
    return X[idx].permute(0, 3, 1, 2).float() / 255


def infer(net, X, idx, flips=False):
    import torch
    net.eval()
    F_, P = [], []
    dev = X.device
    with torch.no_grad(), torch.autocast(dev.type, enabled=dev.type == 'cuda'):
        for i in range(0, len(idx), IB):
            b = to_float(X, torch.as_tensor(idx[i:i + IB], device=dev))
            views = [b, b.flip(2), b.flip(3), b.flip(2, 3)] if flips else [b]
            f = q = 0
            for v in views:
                a, o = net(v)
                f, q = f + a.float() / len(views), q + o.float().softmax(1) / len(views)
            F_.append(f.cpu()); P.append(q.cpu())
    return torch.cat(F_).numpy(), torch.cat(P).numpy()


def fit_backbone(name, X, y, sp, tag, rec):
    """Fine-tune all layers, keep the epoch with best macro-F1 on tuning data."""
    import copy
    import torch
    import torch.nn.functional as F
    from sklearn.metrics import f1_score
    path = os.path.join(OUT, 'feat_%s_%s_%s.npz' % (tag, name, rec['name']))
    key = hashlib.md5(b''.join(np.asarray(sp[p], np.int64).tobytes() + b'|' for p in
                               ('train', 'tune', 'evals')) + str((EPOCHS, BATCH, LRS[name], sorted(rec.items()))).encode()).hexdigest()
    if os.path.exists(path):
        try:
            z = np.load(path, allow_pickle=False)
            if 'key' in z.files and str(z['key']) == key:
                data = {k: z[k] for k in z.files}
                log(name, 'already done, loading', path)
                return data
            log(name, 'saved features belong to another split, training again')
        except Exception as e:
            log(name, 'saved file is damaged (%s), training again' % type(e).__name__)
            os.remove(path)
    torch.manual_seed(SEED)
    dev = X.device
    net, src = build(name, pretrained=not SMOKE)
    net.to(dev)
    log(name, 'from', src, 'recipe', rec['name'])
    ema = copy.deepcopy(net).eval()
    lr = LRS[name]
    decay = [p for p in net.parameters() if p.ndim > 1]
    plain = [p for p in net.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=0.05),
                             dict(params=plain, weight_decay=0.0)], lr=lr)
    tr = torch.as_tensor(sp['train'], device=dev)
    yt = torch.as_tensor(y, device=dev)
    steps = len(tr) // BATCH
    total, warm = max(1, steps * EPOCHS), max(1, min(steps * 2, steps * EPOCHS // 5))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: (t + 1) / warm if t < warm else
                                            .5 * (1 + math.cos(math.pi * (t - warm) / max(1, total - warm))))
    cw = None
    if rec['weighted']:
        c = np.bincount(y[sp['train']], minlength=8)
        cw = np.sqrt(c.sum() / np.maximum(c, 1))
        cw = torch.tensor(cw / (cw * c).sum() * c.sum(), dtype=torch.float32, device=dev)
    done = 0
    amp = dev.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    best, state, hist = -1, None, []
    for ep in range(EPOCHS):
        net.train()
        t, tot, ok = time.time(), 0., 0
        perm = tr[torch.randperm(len(tr), device=dev)]
        for s in range(steps):
            i = perm[s * BATCH:(s + 1) * BATCH]
            b, t1, t2, lam = augment(to_float(X, i)), yt[i], yt[i], 1.0
            if rec['mix']:
                lam = float(np.random.default_rng(done + SEED).beta(rec['mix'], rec['mix']))
                j = torch.randperm(len(b), device=dev)
                b, t2 = lam * b + (1 - lam) * b[j], t1[j]
            with torch.autocast(dev.type, enabled=amp):
                _, o = net(b)
                loss = sum(k * F.cross_entropy(o, q, weight=cw, label_smoothing=0.1)
                           for k, q in ((lam, t1), (1 - lam, t2)) if k > 0)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()
            done += 1
            with torch.no_grad():
                m = min(0.999, done / (done + 10))
                for e, v in zip(ema.state_dict().values(), net.state_dict().values()):
                    if e.dtype.is_floating_point:
                        e.lerp_(v.detach(), 1 - m)
                    else:
                        e.copy_(v)
            tot += float(loss.detach()); ok += int((o.argmax(1) == yt[i]).sum())
        _, p = infer(ema, X, sp['tune'])
        pr = p.argmax(1)
        f1 = f1_score(y[sp['tune']], pr, average='macro', labels=range(8), zero_division=0)
        ac = float((pr == y[sp['tune']]).mean())
        hist.append([ep + 1, tot / max(1, steps), ok / max(1, steps * BATCH), ac, f1])
        if f1 > best:
            best = f1
            state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
        dt = time.time() - t
        log('%s epoch %d/%d loss %.4f train acc %.4f tune acc %.4f tune F1 %.4f '
            '(%.0f s, about %.1f h left for this network)' % (
                name, ep + 1, EPOCHS, *hist[-1][1:], dt, dt * (EPOCHS - ep - 1) / 3600))
    net.load_state_dict(state)
    r = dict(source=np.array(src), history=np.array(hist), key=np.array(key),
             recipe=np.array(rec['name']))
    for part in ('train', 'tune', 'evals'):
        f, p = infer(net, X, sp[part], flips=True)
        r[part + '_p'] = p.astype(np.float32)
        if name in ('vit', 'swin'):
            r[part + '_f'] = f.astype(np.float16)
    r['params'] = np.array(sum(q.numel() for q in net.body.parameters()))
    r['latency'] = np.array(latency(net, X))
    tmp = path[:-4] + '.tmp%d.npz' % os.getpid()
    np.savez(tmp, **r)
    os.replace(tmp, path)
    del net, ema, opt
    if amp:
        torch.cuda.empty_cache()
    return r


def latency(fn, X, n=60):
    """Median time in ms for one image."""
    import torch
    ts = []
    with torch.no_grad():
        for i in range(5 if SMOKE else n):
            b = to_float(X, torch.tensor([i % len(X)], device=X.device))
            if X.is_cuda:
                torch.cuda.synchronize()
            t = time.time(); fn(b)
            if X.is_cuda:
                torch.cuda.synchronize()
            ts.append((time.time() - t) * 1000)
    return float(np.median(ts[len(ts) // 5:]))


# ------------------------------------------------------------------ classifiers
def fit_nn(a, ya, b, yb, dev):
    """One hidden layer (512), dropout 0.3. Epoch chosen on tuning data."""
    import torch
    import torch.nn as nn
    from sklearn.metrics import f1_score
    torch.manual_seed(SEED)
    m = nn.Sequential(nn.Linear(a.shape[1], 512), nn.ReLU(), nn.Dropout(0.3),
                      nn.Linear(512, 8)).to(dev)
    A = torch.as_tensor(a, dtype=torch.float32, device=dev)
    B = torch.as_tensor(b, dtype=torch.float32, device=dev)
    Y = torch.as_tensor(ya, device=dev)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    best, st = -1, None
    for _ in range(3 if SMOKE else 40):
        m.train()
        for i in torch.randperm(len(A), device=dev).split(256):
            opt.zero_grad()
            nn.functional.cross_entropy(m(A[i]), Y[i]).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            f = f1_score(yb, m(B).argmax(1).cpu().numpy(), average='macro',
                         labels=range(8), zero_division=0)
        if f > best:
            best, st = f, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(st)
    m.eval()

    def predict(c):
        with torch.no_grad():
            c = torch.as_tensor(c, dtype=torch.float32, device=dev)
            return torch.cat([m(q).softmax(1) for q in c.split(4096)]).cpu().numpy()
    return predict


def full_proba(model):
    def f(c):
        p = np.zeros((len(c), 8), np.float32)
        p[:, model.classes_] = model.predict_proba(c)
        return p
    return f


def fit_rf(a, ya, b, yb, dev):
    from sklearn.ensemble import RandomForestClassifier
    m = RandomForestClassifier(n_estimators=20 if SMOKE else 500, random_state=SEED,
                               n_jobs=len(os.sched_getaffinity(0)))
    return full_proba(m.fit(a, ya))


def fit_gb(a, ya, b, yb, dev):
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(max_iter=5 if SMOKE else 150, learning_rate=0.1,
                                       max_leaf_nodes=31, early_stopping=False,
                                       random_state=SEED)
    return full_proba(m.fit(a, ya))


def tune_weights(ps, y):
    """Search weights in steps of 0.05 for the best macro-F1 on tuning data."""
    from sklearn.metrics import f1_score
    best = (-1, 0, None)
    for i in range(21):
        for j in range(21 - i):
            w = np.array([i, j, 20 - i - j]) / 20
            p = sum(a * b for a, b in zip(w, ps))
            f = f1_score(y, p.argmax(1), average='macro', labels=range(8), zero_division=0)
            key = (round(f, 6), -float(((w - 1 / 3) ** 2).sum()))
            if key > best[:2]:
                best = (*key, w)
    return best[2]


class Prep:
    """Standardize (training statistics only), then optional PCA."""

    def __init__(s, a, pca):
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA
        s.sc = StandardScaler().fit(a)
        s.pca = None
        if pca:
            k = min(N_PCA, a.shape[1], a.shape[0] - 1)
            s.pca = PCA(k, svd_solver='randomized', random_state=SEED).fit(s.sc.transform(a))
            s.var = float(s.pca.explained_variance_ratio_.sum())

    def __call__(s, a):
        a = s.sc.transform(a)
        return (s.pca.transform(a) if s.pca is not None else a).astype(np.float32)


def experiments(blocks, y, sp, dev):
    """blocks: name -> dict(train, tune, evals). Returns probabilities per row."""
    ytr, ytu, yev = (y[sp[k]] for k in ('train', 'tune', 'evals'))
    probs, extra = {}, {}

    def cat(names, part):
        return np.concatenate([blocks[n][part] for n in names], 1).astype(np.float32)

    def setup(names, pca):
        q = Prep(cat(names, 'train'), pca)
        return q, q(cat(names, 'train')), q(cat(names, 'tune')), q(cat(names, 'evals'))

    def nn_row(key, names, pca=False):
        t = time.time()
        _, a, b, c = setup(names, pca)
        probs[key] = fit_nn(a, ytr, b, ytu, dev)(c)
        log('  %s done (%.0f s)' % (key, time.time() - t))
    VS, TX = ['vit', 'swin'], ['lbp', 'glcm']
    nn_row('A1 ViT', ['vit'])
    nn_row('A2 Swin', ['swin'])
    nn_row('A3 ViT+Swin', VS)
    nn_row('A4 ViT+Swin+LBP', VS + ['lbp'])
    nn_row('A5 ViT+Swin+GLCM', VS + ['glcm'])
    nn_row('A6 ViT+Swin+LBP+GLCM', VS + TX)
    nn_row('T1 LBP', ['lbp'])
    nn_row('T2 GLCM', ['glcm'])
    nn_row('T3 LBP+GLCM', TX)
    nn_row('L1 ViT+LBP+GLCM', ['vit'] + TX)
    nn_row('L2 Swin+LBP+GLCM', ['swin'] + TX)

    def ensemble(names, pca, keys):
        q, a, b, c = setup(names, pca)
        fs, tu, ev = [], [], []
        for nm, fit in (('RF', fit_rf), ('GB', fit_gb), ('NN', fit_nn)):
            t = time.time()
            f = fit(a, ytr, b, ytu, dev)
            fs.append(f); tu.append(f(b)); ev.append(f(c))
            log('  %s on %s done (%.0f s)' % (nm, '+'.join(names), time.time() - t))
        w = tune_weights(tu, ytu)
        if keys.get('members'):
            for k, p in zip(keys['members'], ev):
                probs[k] = p
        if keys.get('equal'):
            probs[keys['equal']] = sum(ev) / 3
        probs[keys['weighted']] = sum(i * p for i, p in zip(w, ev))
        return q, fs, w
    q, fs, w = ensemble(VS + TX, True, dict(
        members=['A8 A6+PCA, RF', 'A9 A6+PCA, GB', 'A7 A6+PCA, NN'],
        equal='A10 A6+PCA, equal voting', weighted='A11 A6+PCA, weighted voting (proposed)'))
    extra['weights_RF_GB_NN'] = [float(v) for v in w]
    extra['pca_components'] = int(q.pca.n_components_)
    extra['pca_variance'] = q.var
    _, _, w2 = ensemble(VS, True, dict(weighted='E1 ViT+Swin+PCA, weighted voting (no texture)'))
    extra['weights_no_texture'] = [float(v) for v in w2]

    # importance of each feature block for the complete ensemble
    from sklearn.metrics import f1_score
    names = VS + TX
    full = [blocks[n]['evals'].astype(np.float32) for n in names]

    def score(parts):
        z = q(np.concatenate(parts, 1))
        p = sum(i * f(z) for i, f in zip(w, fs)).argmax(1)
        return (float((p == yev).mean()),
                f1_score(yev, p, average='macro', labels=range(8), zero_division=0))
    ref = score(full)
    rng = np.random.default_rng(SEED)
    imp = {}
    for i, n in enumerate(names + ['lbp+glcm']):
        d = []
        for _ in range(2 if SMOKE else 10):
            perm = rng.permutation(len(yev))
            pick = [2, 3] if n == 'lbp+glcm' else [i]
            s = score([v[perm] if j in pick else v for j, v in enumerate(full)])
            d.append([ref[0] - s[0], ref[1] - s[1]])
        d = np.array(d)
        imp[n] = [float(v) for v in (*d.mean(0), *d.std(0, ddof=1))]
    extra['permutation_importance'] = imp
    return probs, extra


# ------------------------------------------------------------------ metrics
def metrics(y, p):
    from sklearn.metrics import confusion_matrix
    pr = p.argmax(1) if p.ndim == 2 else p
    C = confusion_matrix(y, pr, labels=range(8)).astype(float)
    return from_cm(C)


def from_cm(C):
    n, t, q, d = C.sum(), C.sum(1), C.sum(0), np.diag(C)
    rec = d / np.maximum(t, 1)
    pre = d / np.maximum(q, 1)
    f1 = 2 * d / np.maximum(t + q, 1)
    sp = (n - t - q + d) / np.maximum(n - t, 1)
    den = math.sqrt(max((n * n - (q ** 2).sum()) * (n * n - (t ** 2).sum()), 1e-9))
    return dict(acc=d.sum() / n, bacc=rec.mean(), prec=pre.mean(), f1=f1.mean(),
                mcc=(d.sum() * n - (t * q).sum()) / den, spec=sp.mean(),
                recall=rec, precision=pre, f1c=f1, specc=sp)


def bootstrap(y, p, n=2000):
    pr = p.argmax(1)
    rng = np.random.default_rng(SEED)
    code = y * 8 + pr
    r = []
    for _ in range(100 if SMOKE else n):
        C = np.bincount(code[rng.integers(0, len(y), len(y))], minlength=64)
        m = from_cm(C.reshape(8, 8).astype(float))
        r.append([m[k] for k in ('acc', 'bacc', 'prec', 'f1', 'mcc')])
    return np.percentile(r, [2.5, 97.5], axis=0)


def mcnemar(y, a, b):
    """Exact two-sided McNemar test."""
    from scipy.stats import binomtest
    x, z = a.argmax(1) == y, b.argmax(1) == y
    n1, n2 = int((x & ~z).sum()), int((~x & z).sum())
    return n1, n2, (binomtest(n1, n1 + n2, .5).pvalue if n1 + n2 else 1.0)


# ------------------------------------------------------------------ run
def prepare(k):
    import torch
    os.makedirs(OUT, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if dev.type == 'cpu' and not SMOKE:
        sys.exit('STOP: this job has no GPU')
    log('run', k, 'device', torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu',
        'cpus', len(os.sched_getaffinity(0)))
    names, y, paths, groups, info = load_index()
    log(info)
    x = load_images(paths)
    g, dup = merge_duplicates(x, groups, dev)
    log('duplicates', dup)
    S = make_splits(y, g)
    X = torch.from_numpy(x).to(dev)
    counts = {str(i): {p: np.bincount(y[S[i][p]], minlength=8).tolist()
                       for p in ('train', 'tune', 'evals')} for i in S}
    save_json(os.path.join(OUT, 'split.json'), dict(info=info, duplicates=dup, counts=counts))
    with open(os.path.join(OUT, 'split_final.csv.tmp%d' % k), 'w') as f:
        f.write('image,class,group,part\n')
        for part in ('train', 'tune', 'evals'):
            nm = {'evals': 'test', 'tune': 'validation'}.get(part, part)
            for i in S[0][part]:
                f.write('%s,%s,%d,%s\n' % (names[i], CLASSES[y[i]], g[i], nm))
    os.replace(f.name, os.path.join(OUT, 'split_final.csv'))

    return names, y, X, S, dev


def tune(k):
    """Train ViT and Swin with one recipe. Only validation scores are shown."""
    names, y, X, S, dev = prepare(20 + k)
    from sklearn.metrics import f1_score
    rec, res = RECIPES[k], {}
    for b in ('vit', 'swin'):
        r = fit_backbone(b, X, y, S[0], 'final', rec)
        t = y[S[0]['tune']]
        p = r['tune_p'].argmax(1)
        res[b] = dict(f1=float(f1_score(t, p, average='macro', labels=range(8), zero_division=0)),
                      acc=float((p == t).mean()),
                      train_acc=float((r['train_p'].argmax(1) == y[S[0]['train']]).mean()))
        log('RECIPE %s %s validation macro F1 %.4f accuracy %.4f (training accuracy %.4f)' % (
            rec['name'], b, res[b]['f1'], res[b]['acc'], res[b]['train_acc']))
    save_json(os.path.join(OUT, 'tune_%d.json' % k), res)


def chosen():
    """Best recipe of each network, by macro F1 on validation data."""
    t = {}
    for k in range(len(RECIPES)):
        p = os.path.join(OUT, 'tune_%d.json' % k)
        if not os.path.exists(p):
            sys.exit('STOP: %s is missing. Run the three tuning jobs first (0, 1, 2).' % p)
        t[k] = json.load(open(p))
    best = {b: max(t, key=lambda k: t[k][b]['f1']) for b in ('vit', 'swin')}
    return {b: RECIPES[k] for b, k in best.items()}, t


def run(k):
    import torch
    os.makedirs(OUT, exist_ok=True)
    recs, _ = chosen()
    log('recipes chosen on validation data:', {b: v['name'] for b, v in recs.items()})
    names, y, X, S, dev = prepare(k)
    if k in BASELINES:
        r = fit_backbone(BASELINES[k], X, y, S[0], 'final', recs['swin'])
        np.savez(os.path.join(OUT, 'probs_%d.npz' % k), y=y[S[0]['evals']],
                 **{'B %s' % BASELINES[k]: r['evals_p']})
        save_json(os.path.join(OUT, 'extra_%d.json' % k), dict(backbones={
            BASELINES[k]: dict(source=str(r['source']), params=int(r['params']),
                               latency_ms=float(r['latency']))}))
        return summary()

    sp = S[k]
    tag = 'final' if k == 0 else 'fold%d' % k
    R = {b: fit_backbone(b, X, y, sp, tag, recs[b]) for b in ('vit', 'swin')}
    tpath = os.path.join(OUT, 'texture.npz')
    if os.path.exists(tpath):
        z = np.load(tpath); L, G = z['L'], z['G']
    else:
        log('texture features')
        L, G = texture(X)
        tmp = tpath + '.tmp%d.npz' % k
        np.savez(tmp, L=L.astype(np.float32), G=G.astype(np.float32))
        os.replace(tmp, tpath)
    assert L.shape[1] == 177 and G.shape[1] == 672
    blocks = {b: {p: R[b][p + '_f'] for p in ('train', 'tune', 'evals')} for b in R}
    blocks['lbp'] = {p: L[sp[p]] for p in ('train', 'tune', 'evals')}
    blocks['glcm'] = {p: G[sp[p]] for p in ('train', 'tune', 'evals')}
    probs, extra = experiments(blocks, y, sp, dev)
    for b, nm in (('vit', 'B ViT-B/16 (softmax head)'), ('swin', 'B Swin-T (softmax head)')):
        probs[nm] = R[b]['evals_p']
    extra['backbones'] = {b: dict(source=str(R[b]['source']), params=int(R[b]['params']),
                                  latency_ms=float(R[b]['latency'])) for b in R}
    # accuracy of the two networks on training and tuning data (Reviewer 1, point 5)
    extra['fit'] = {b: {p: float((R[b][p + '_p'].argmax(1) == y[sp[p]]).mean())
                        for p in ('train', 'tune', 'evals')} for b in R}
    extra['history'] = {b: R[b]['history'].round(5).tolist() for b in R}

    def tex(b):
        t = (b * 255).to(torch.uint8)
        lbp_features(t); glcm_features(t)
    extra['texture_latency_ms'] = latency(tex, X)
    save_json(os.path.join(OUT, 'extra_%d.json' % k), extra)
    tmp = os.path.join(OUT, 'probs_%d.tmp.npz' % k)
    np.savez(tmp, y=y[sp['evals']], **probs)
    os.replace(tmp, os.path.join(OUT, 'probs_%d.npz' % k))
    free_space(k, recs)
    summary()


def free_space(k, recs):
    """Delete feature files that are no longer needed (the home quota is small)."""
    gone = []
    if k == 0:
        keep = {'feat_final_%s_%s.npz' % (b, recs[b]['name']) for b in ('vit', 'swin')}
        gone = [p for p in glob.glob(os.path.join(OUT, 'feat_final_*.npz'))
                if os.path.basename(p) not in keep]
    else:
        gone = glob.glob(os.path.join(OUT, 'feat_fold%d_*.npz' % k))
    for p in gone:
        os.remove(p)
    if gone:
        log('deleted %d feature files that are no longer needed' % len(gone))


# ------------------------------------------------------------------ summary
def summary():
    P, E = {}, {}
    for k in range(9):
        f = os.path.join(OUT, 'probs_%d.npz' % k)
        e = os.path.join(OUT, 'extra_%d.json' % k)
        if os.path.exists(f) and os.path.exists(e):
            z = np.load(f)
            P[k] = {n: z[n] for n in z.files}
            E[k] = json.load(open(e))
    o = []
    w = o.append
    w('SUMMARY  %s' % time.strftime('%Y-%m-%d %H:%M') + ('  *** SMOKE TEST, NOT RESULTS ***' if SMOKE else ''))
    w('finished runs: %s  (0 final, 1-5 folds, 6-8 baselines)' % sorted(P))
    s = json.load(open(os.path.join(OUT, 'split.json')))
    w('\n== Q1 DATA AND SPLIT (grouped by lesion)')
    w(json.dumps(s['info'])); w(json.dumps(s['duplicates']))
    c = s['counts']['0']
    w('%-6s %8s %11s %6s' % ('class', 'train', 'validation', 'test'))
    for i, n in enumerate(CLASSES):
        w('%-6s %8d %11d %6d' % (n, c['train'][i], c['tune'][i], c['evals'][i]))
    w('%-6s %8d %11d %6d' % ('total', sum(c['train']), sum(c['tune']), sum(c['evals'])))
    key = 'A11 A6+PCA, weighted voting (proposed)'

    def table(k, rows):
        y = P[k]['y']
        w('%-48s %6s %6s %6s %6s %7s' % ('configuration', 'acc', 'bacc', 'prec', 'F1', 'MCC'))
        for n in rows:
            m = metrics(y, P[k][n])
            w('%-48s %6.2f %6.2f %6.2f %6.2f %7.4f' % (
                n, *(100 * m[q] for q in ('acc', 'bacc', 'prec', 'f1')), m['mcc']))
    order = lambda d: sorted((n for n in d if n != 'y'), key=lambda n: (
        'ATLEB'.index(n[0]), int(re.sub(r'\D', '', n.split()[0]) or 0), n))
    if 0 in P:
        y = P[0]['y']
        w('\n== Q3 ABLATION ON THE HOLD-OUT TEST SET (A1-A7, T, L use the same NN classifier)')
        table(0, order(P[0]))
        for k in (6, 7, 8):
            if k in P:
                table(k, order(P[k]))
        ci = bootstrap(y, P[0][key])
        m = metrics(y, P[0][key])
        w('\nproposed, 95%% bootstrap CI: ' % () + '  '.join(
            '%s %.4f [%.4f, %.4f]' % (n, m[n], ci[0, i], ci[1, i])
            for i, n in enumerate(('acc', 'bacc', 'prec', 'f1', 'mcc'))))
        w('macro specificity %.4f' % m['spec'])
        w('\n== PER CLASS, PROPOSED')
        w('%-6s %9s %11s %11s %7s' % ('class', 'precision', 'sensitivity', 'specificity', 'F1'))
        for i, n in enumerate(CLASSES):
            w('%-6s %9.2f %11.2f %11.2f %7.2f' % (n, *(100 * m[q][i] for q in ('precision', 'recall', 'specc', 'f1c'))))
        w('\n== PER-CLASS RECALL, WITH AND WITHOUT TEXTURE')
        w('%-48s ' % '' + ' '.join('%6s' % n for n in CLASSES))
        for n in ('A3 ViT+Swin', 'A6 ViT+Swin+LBP+GLCM', 'E1 ViT+Swin+PCA, weighted voting (no texture)', key):
            w('%-48s ' % n + ' '.join('%6.2f' % (100 * v) for v in metrics(y, P[0][n])['recall']))
        w('\n== McNEMAR TESTS (only first right / only second right / p)')
        for a, b in (('A2 Swin', 'A3 ViT+Swin'), ('A3 ViT+Swin', 'A6 ViT+Swin+LBP+GLCM'),
                     ('A6 ViT+Swin+LBP+GLCM', 'A7 A6+PCA, NN'), ('A7 A6+PCA, NN', key),
                     ('A10 A6+PCA, equal voting', key), ('E1 ViT+Swin+PCA, weighted voting (no texture)', key)):
            w('%-46s vs %-46s %4d / %4d / p=%.4g' % (a, b, *mcnemar(y, P[0][a], P[0][b])))
        from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score
        w('\n== CONFUSION MATRIX, PROPOSED (rows true, columns predicted)')
        for n, r in zip(CLASSES, confusion_matrix(y, P[0][key].argmax(1), labels=range(8))):
            w('%-5s' % n + ' '.join('%5d' % v for v in r))
        w('\n== Q4 ONE-VS-REST AUC, PROPOSED')
        auc, roc = [], {}
        for i, n in enumerate(CLASSES):
            t = (y == i).astype(int)
            if 0 < t.sum() < len(t):
                auc.append(roc_auc_score(t, P[0][key][:, i]))
                fpr, tpr, _ = roc_curve(t, P[0][key][:, i])
                grid = np.concatenate([np.linspace(0, .05, 26), np.linspace(.06, 1, 48)])
                roc[n] = dict(auc=round(auc[-1], 4), fpr=grid.round(4).tolist(),
                              tpr=np.interp(grid, fpr, tpr).round(4).tolist())
                w('%-6s %.4f' % (n, auc[-1]))
        w('macro  %.4f' % np.mean(auc))
        save_json(os.path.join(OUT, 'roc.json'), roc)
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            f, a = plt.subplots(figsize=(6, 5))
            for n, r in roc.items():
                a.plot(r['fpr'], r['tpr'], lw=1.5, label='%s (AUC = %.4f)' % (n, r['auc']))
            a.plot([0, 1], [0, 1], '--', color='#999', lw=1)
            a.set_xlabel('False positive rate (1 - specificity)')
            a.set_ylabel('True positive rate (sensitivity)')
            a.legend(loc='lower right', fontsize=8, frameon=False)
            f.tight_layout(); f.savefig(os.path.join(OUT, 'roc.png'), dpi=300); plt.close(f)
        except Exception as e:
            w('(no ROC picture: %r)' % e)
        x = E[0]
        w('\n== Q5 SETTINGS THAT WERE USED')
        recs, tt = chosen()
        w('recipe selection on validation data (macro F1, accuracy, training accuracy):')
        for i, q in tt.items():
            w('  %-9s ' % RECIPES[i]['name'] + '   '.join('%s %.4f %.4f %.4f' % (
                b, q[b]['f1'], q[b]['acc'], q[b]['train_acc']) for b in ('vit', 'swin')))
        w('chosen: %s' % {b: v['name'] for b, v in recs.items()})
        w('AdamW, weight decay 0.05, learning rates %s, 2 warm-up epochs then cosine, batch %d, %d epochs, '
          'label smoothing 0.1, drop path 0.1, dropout 0.2, weight averaging 0.999, 4-flip averaging at '
          'prediction, all layers fine-tuned, seed %d' % (LRS, BATCH, EPOCHS, SEED))
        for b, v in x['backbones'].items():
            w('%-5s %s, %.1f M parameters, %.1f ms/image' % (b, v['source'], v['params'] / 1e6, v['latency_ms']))
        for k in (6, 7, 8):
            for b, v in (E[k]['backbones'] if k in E else {}).items():
                w('%-5s %s, %.1f M parameters, %.1f ms/image' % (b, v['source'], v['params'] / 1e6, v['latency_ms']))
        w('LBP: uniform, 8 neighbours, radius 1, 59 bins x RGB = 177. GLCM: 32 levels, distances 1-14, '
          'angles 0/45/90/135, 4 properties, RGB = 672. Texture %.1f ms/image' % x['texture_latency_ms'])
        w('PCA: %d components keep %.2f%% of the variance (fitted on training data)' % (x['pca_components'], 100 * x['pca_variance']))
        w('RF: 500 trees. GB: histogram gradient boosting, 150 iterations, lr 0.1, 31 leaves. '
          'NN: 512 ReLU units, dropout 0.3, Adam 1e-3, up to 40 epochs')
        w('voting weights RF/GB/NN: %s (without texture: %s)' % (x['weights_RF_GB_NN'], x['weights_no_texture']))
        w('\n== R1.5 ACCURACY OF THE NETWORKS (train / validation / test)')
        for b, v in x['fit'].items():
            w('%-5s %.4f / %.4f / %.4f' % (b, v['train'], v['tune'], v['evals']))
        w('\n== R2.5 BLOCK PERMUTATION IMPORTANCE, PROPOSED (drop in accuracy, drop in macro F1, SDs), points')
        for b, v in x['permutation_importance'].items():
            w('%-9s %6.2f %6.2f   (%.2f, %.2f)' % (b, *(100 * q for q in v)))
    F = [k for k in range(1, 6) if k in P]
    if F:
        w('\n== Q2 CROSS-VALIDATION, %d of 5 folds (mean +/- SD)' % len(F))
        for n in order(P[F[0]]):
            a = np.array([[metrics(P[k]['y'], P[k][n])[q] for q in ('acc', 'bacc', 'f1', 'mcc')] for k in F])
            sd = a.std(0, ddof=1) if len(F) > 1 else a[0] * 0
            w('%-48s acc %.2f+/-%.2f  bacc %.2f+/-%.2f  F1 %.2f+/-%.2f  MCC %.4f+/-%.4f' % (
                n, *(v for i in range(3) for v in (100 * a[:, i].mean(), 100 * sd[i])), a[:, 3].mean(), sd[3]))
    if len(F) < 5 or any(k not in P for k in (0, 6, 7, 8)):
        w('\nNOT COMPLETE: missing runs %s' % [k for k in range(9) if k not in P])
    txt = '\n'.join(o) + '\n'
    tmp = os.path.join(OUT, 'summary.tmp%d' % os.getpid())
    with open(tmp, 'w') as f:
        f.write(txt)
    os.replace(tmp, os.path.join(OUT, 'summary.txt'))
    log('wrote', os.path.join(OUT, 'summary.txt'))


# ------------------------------------------------------------------ check
def check():
    print('=== ENVIRONMENT')
    print('python', sys.version.split()[0], 'cpus', len(os.sched_getaffinity(0)))
    for n in ('torch', 'torchvision', 'timm', 'sklearn', 'scipy', 'numpy', 'PIL', 'matplotlib'):
        try:
            print('%-12s %s' % (n, getattr(__import__(n), '__version__', 'ok')))
        except Exception as e:
            print('%-12s MISSING (%s)' % (n, type(e).__name__))
    try:
        import torch
        if torch.cuda.is_available():
            print('GPU', torch.cuda.get_device_name(0),
                  '%.1f GB' % (torch.cuda.get_device_properties(0).total_memory / 1e9))
        else:
            print('GPU NOT AVAILABLE')
    except Exception as e:
        print('torch problem', e)
    try:
        mem = [l for l in open('/proc/meminfo') if 'MemTotal' in l][0].split()[1]
        print('node memory %.0f GB' % (int(mem) / 1e6), '| SLURM_MEM_PER_NODE', os.environ.get('SLURM_MEM_PER_NODE'))
        t = os.path.join(ROOT, 'write_test.tmp')
        with open(t, 'wb') as f:
            for _ in range(15):
                f.write(b'0' * 100_000_000)
            f.flush(); os.fsync(f.fileno())
        print('disk: 1.5 GB can be written, OK (weights and results need about 1.3 GB)')
    except Exception as e:
        print('disk or memory test FAILED:', e)
    finally:
        try:
            os.remove(os.path.join(ROOT, 'write_test.tmp'))
        except OSError:
            pass
    print('\n=== DATA in', DATA)
    try:
        names, y, paths, groups, info = load_index()
        print(info)
        print('images per class', dict(zip(CLASSES, np.bincount(y, minlength=8).tolist())))
        print('distinct lesions', len(set(groups)), '| example file', paths[0])
        _read(paths[0]); print('image reading OK')
    except SystemExit as e:
        print(e)
    except Exception:
        traceback.print_exc()
    print('\n=== PRETRAINED WEIGHTS')
    for n in TIMM:
        try:
            _, src = build(n)
            print('OK  ', n, '|', src)
        except SystemExit as e:
            print('FAIL', n, '|', e)
        except Exception as e:
            print('FAIL', n, '|', repr(e))
    print('\n=== OLD CODE in', ROOT, '(lines that show the settings of the submitted paper)')
    pat = re.compile(r'lesion_id|train_test_split|KFold|GroupShuffle|PCA\(|RandomForest|'
                     r'GradientBoost|XGB|graycomatrix|greycomatrix|local_binary_pattern|'
                     r'VotingClassifier|create_model|vit_b|swin_|requires_grad', re.I)
    shown = 0
    for d, sub, files in os.walk(ROOT):
        sub[:] = [q for q in sub if q not in ('.git', '__pycache__', 'site-packages', 'data')]
        for f in sorted(files):
            p = os.path.join(d, f)
            if f == 'revision.py' or not f.endswith(('.py', '.ipynb')):
                continue
            try:
                L = open(p, errors='ignore').read().splitlines()
            except OSError:
                continue
            hits = [(i + 1, l.strip()[:150]) for i, l in enumerate(L) if pat.search(l)]
            if hits:
                print('--', os.path.relpath(p, ROOT))
                for i, l in hits[:12]:
                    print('   %d: %s' % (i, l)); shown += 1
            if shown > 150:
                print('... (list cut)'); return
    if not shown:
        print('none found')


if __name__ == '__main__':
    a = sys.argv[1:] or ['check']
    if a[0] == 'check':
        check()
    elif a[0] == 'run':
        run(int(a[1]))
    elif a[0] == 'tune':
        tune(int(a[1]))
    elif a[0] == 'auto':
        n = int(a[1])
        tune(n) if n < 3 else run(n - 3)
    elif a[0] == 'summary':
        summary()
    else:
        sys.exit(__doc__)

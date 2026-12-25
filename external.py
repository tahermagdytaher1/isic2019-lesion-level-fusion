"""External validation of the final model on datasets that are not part of ISIC 2019.

python external.py check    -> finds the external datasets, maps their labels, no GPU needed
python external.py run      -> trains the final model again (same split, recipes and seed as
                               run 0) and evaluates it on the ISIC test set and on every
                               external dataset that was found; writes summary_external.txt
python external.py summary  -> rebuilds summary_external.txt from probs_ext.npz

The network weights of run 0 were not stored, so the final model is trained again with the
same lesion-level split, recipes and seed. The ISIC 2019 test set is evaluated in the same
run, so the external results and the ISIC results come from the same model.

Datasets are looked for under ~/rvit/external (or $RVIT_EXT):
  derm7pt/      the release_v0 folder of Derm7pt (meta/meta.csv and images/); only the
                dermoscopic image of each case is used
  pad_ufes_20/  PAD-UFES-20 (metadata.csv and the imgs_part_* folders); clinical
                smartphone photographs, not dermoscopic images
  any other folder with a labels.csv file (columns: image,label, where label is one of
                MEL NV BCC AK BKL DF VASC SCC) and the images next to it

External images that are near-identical to an ISIC 2019 image (thumbnail correlation of at
least 0.997, the threshold used for the split) are reported and left out of the evaluation.
Nothing from the external datasets is used for training or for any choice.
revision.py is only imported, never changed.
"""
import csv, json, os, sys, time
import numpy as np
import revision as R

TAG = 'ext'
EXT = os.environ.get('RVIT_EXT', os.path.join(R.ROOT, 'external'))
BASE = [b for b in ('convnext_tiny', 'efficientnet_b0', 'resnet50')
        if os.environ.get('EXT_BASELINES', '1') == '1']
DUP = 0.997
KEY = 'A11 A6+PCA, weighted voting (proposed)'

# Derm7pt diagnosis -> ISIC 2019 class. Cases that have no ISIC 2019 class are left out.
DERM7PT = {
    'basal cell carcinoma': 'BCC',
    'blue nevus': 'NV', 'clark nevus': 'NV', 'combined nevus': 'NV', 'congenital nevus': 'NV',
    'dermal nevus': 'NV', 'recurrent nevus': 'NV', 'reed or spitz nevus': 'NV',
    'melanoma': 'MEL', 'melanoma (in situ)': 'MEL', 'melanoma (less than 0.76 mm)': 'MEL',
    'melanoma (0.76 to 1.5 mm)': 'MEL', 'melanoma (more than 1.5 mm)': 'MEL',
    'seborrheic keratosis': 'BKL',
    'dermatofibroma': 'DF',
    'vascular lesion': 'VASC',
    # left out: lentigo (simplex lentigo is not the solar lentigo of the ISIC BKL class),
    # melanosis, miscellaneous, melanoma metastasis
}
PAD = {'MEL': 'MEL', 'NEV': 'NV', 'BCC': 'BCC', 'ACK': 'AK', 'SEK': 'BKL', 'SCC': 'SCC'}


def files_under(d):
    out = {}
    for r, _, fs in os.walk(d):
        for f in fs:
            if os.path.splitext(f)[1].lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'):
                out.setdefault(f.lower(), os.path.join(r, f))
    return out


def rows(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def find(d, name):
    for r, _, fs in os.walk(d):
        if name in fs:
            return os.path.join(r, name)
    return None


def load_derm7pt(d):
    meta = find(d, 'meta.csv')
    if not meta:
        return None, 'meta.csv not found'
    files = files_under(os.path.dirname(os.path.dirname(meta)))
    out, skipped, missing = [], {}, 0
    for r in rows(meta):
        dx = (r.get('diagnosis') or '').strip().lower()
        c = DERM7PT.get(dx)
        if c is None:
            skipped[dx] = skipped.get(dx, 0) + 1
            continue
        rel = (r.get('derm') or '').strip()
        p = os.path.join(os.path.dirname(os.path.dirname(meta)), 'images', rel)
        if not os.path.exists(p):
            p = files.get(os.path.basename(rel).lower())
        if not p:
            missing += 1
            continue
        out.append((p, c, 'case:%s' % r.get('case_num', rel)))
    return out, dict(left_out=skipped, files_missing=missing,
                     note='dermoscopic image of each case only')


def load_pad(d):
    meta = find(d, 'metadata.csv')
    if not meta:
        return None, 'metadata.csv not found'
    files = files_under(d)
    out, skipped, missing = [], {}, 0
    for r in rows(meta):
        c = PAD.get((r.get('diagnostic') or '').strip().upper())
        if c is None:
            skipped[r.get('diagnostic')] = skipped.get(r.get('diagnostic'), 0) + 1
            continue
        p = files.get((r.get('img_id') or '').strip().lower())
        if not p:
            missing += 1
            continue
        out.append((p, c, 'lesion:%s' % r.get('lesion_id', '')))
    return out, dict(left_out=skipped, files_missing=missing,
                     note='clinical smartphone photographs, not dermoscopic')


def load_generic(d):
    lab = os.path.join(d, 'labels.csv')
    files = files_under(d)
    out, skipped, missing = [], {}, 0
    for r in rows(lab):
        c = (r.get('label') or '').strip().upper()
        if c not in R.CLASSES:
            skipped[c] = skipped.get(c, 0) + 1
            continue
        n = (r.get('image') or '').strip()
        p = files.get(n.lower()) or next((files[k] for k in files if os.path.splitext(k)[0] == n.lower()), None)
        if not p:
            missing += 1
            continue
        out.append((p, c, 'image:' + n))
    return out, dict(left_out=skipped, files_missing=missing)


def datasets():
    found = {}
    if not os.path.isdir(EXT):
        return found
    for name in sorted(os.listdir(EXT)):
        d = os.path.join(EXT, name)
        if not os.path.isdir(d):
            continue
        low = name.lower().replace('-', '_')
        if os.path.exists(os.path.join(d, 'labels.csv')):
            items, info = load_generic(d)
        elif 'derm7pt' in low or 'release_v0' in low:
            items, info = load_derm7pt(d)
        elif 'pad' in low:
            items, info = load_pad(d)
        else:
            continue
        if not items:
            R.log('external dataset %s: nothing usable (%s)' % (name, info))
            continue
        found[name] = (items, info)
    return found


def check():
    ds = datasets()
    if not ds:
        sys.exit('STOP: no external dataset found in %s. See the top of external.py.' % EXT)
    for name, (items, info) in ds.items():
        cnt = {c: sum(1 for _, k, _ in items if k == c) for c in R.CLASSES}
        print('%s: %d images  %s' % (name, len(items), {c: n for c, n in cnt.items() if n}))
        print('   %s' % info)
    print('ok')


def thumbs(x, dev):
    import torch
    import torch.nn.functional as F
    th = []
    for i in range(0, len(x), 512):
        t = torch.from_numpy(x[i:i + 512]).to(dev).permute(0, 3, 1, 2).float()
        th.append(F.interpolate(t, size=(32, 32), mode='area').flatten(1))
    th = torch.cat(th)
    return F.normalize(th - th.mean(1, keepdim=True), dim=1)


def run():
    import torch
    recs, _ = R.chosen()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if dev.type == 'cpu' and not R.SMOKE:
        sys.exit('STOP: this job has no GPU')
    ds = datasets()
    if not ds:
        sys.exit('STOP: no external dataset found in %s' % EXT)
    R.log('external run, device', torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu',
          'recipes', {b: v['name'] for b, v in recs.items()}, 'datasets', list(ds), 'baselines', BASE)
    names, y, paths, groups, info = R.load_index()
    x = R.load_images(paths)
    g, dup = R.merge_duplicates(x, groups, dev)
    S = R.make_splits(y, g)[0]                    # the split of run 0
    ext_x, ext_y, ext_ds, ext_info = [], [], [], {}
    for k, (name, (items, inf)) in enumerate(ds.items()):
        xe = R.load_images([p for p, _, _ in items])
        ext_x.append(xe); ext_y += [R.CLASSES.index(c) for _, c, _ in items]; ext_ds += [k] * len(items)
        ext_info[name] = dict(info=inf, images=len(items))
    xe = np.concatenate(ext_x); ye = np.array(ext_y); de = np.array(ext_ds)
    # near-identical images shared with ISIC 2019
    a, b = thumbs(x, dev), thumbs(xe, dev)
    best = torch.cat([(b[i:i + 512] @ a.T).max(1).values for i in range(0, len(b), 512)]).cpu().numpy()
    dupl = best >= DUP
    for k, name in enumerate(ds):
        ext_info[name]['near_identical_to_isic'] = int(dupl[de == k].sum())
    R.log('external images near-identical to ISIC 2019:', {n: ext_info[n]['near_identical_to_isic'] for n in ds})
    del a, b
    n0 = len(x)
    X = torch.from_numpy(np.concatenate([x, xe])).to(dev)
    del x
    yall = np.concatenate([y, ye])
    eidx = np.arange(n0, n0 + len(xe))
    sp = dict(train=S['train'], tune=S['tune'], evals=np.concatenate([S['evals'], eidx]))
    B = {b: R.fit_backbone(b, X, yall, sp, TAG, recs[b]) for b in ('vit', 'swin')}
    tpath = os.path.join(R.OUT, 'texture.npz')
    if os.path.exists(tpath):
        z = np.load(tpath); L, G = z['L'], z['G']
        assert len(L) == n0
        Le, Ge = R.texture(X[n0:])
        L, G = np.concatenate([L, Le]), np.concatenate([G, Ge])
    else:
        L, G = R.texture(X)
    blocks = {b: {p: B[b][p + '_f'] for p in sp} for b in B}
    blocks['lbp'] = {p: L[sp[p]] for p in sp}
    blocks['glcm'] = {p: G[sp[p]] for p in sp}
    probs, extra = R.experiments(blocks, yall, sp, dev)
    for b, nm in (('vit', 'B ViT-B/16 (softmax head)'), ('swin', 'B Swin-T (softmax head)')):
        probs[nm] = B[b]['evals_p']
    for b in BASE:
        r = R.fit_backbone(b, X, yall, sp, TAG, recs['swin'])
        probs['B %s' % b] = r['evals_p']
    extra.pop('permutation_importance', None)     # computed on ISIC test + external together
    extra['external'] = ext_info
    extra['fit'] = {b: {p: float((B[b][p + '_p'].argmax(1) == yall[sp[p]]).mean()) for p in sp} for b in B}
    R.save_json(os.path.join(R.OUT, 'extra_ext.json'), extra)
    nt = len(S['evals'])
    part = np.concatenate([np.full(nt, -1), de])       # -1: ISIC test, k: external dataset k
    tmp = os.path.join(R.OUT, 'probs_ext.tmp.npz')
    np.savez(tmp, y=yall[sp['evals']], part=part, dup=np.concatenate([np.zeros(nt, bool), dupl]),
             names=np.array(['ISIC 2019 test'] + list(ds)), **probs)
    os.replace(tmp, os.path.join(R.OUT, 'probs_ext.npz'))
    for f in os.listdir(R.OUT):                   # the home quota is small
        if f.startswith('feat_%s_' % TAG):
            os.remove(os.path.join(R.OUT, f))
    summary()


def scores(y, p, present, restrict):
    from sklearn.metrics import roc_auc_score, matthews_corrcoef
    q = p.copy()
    if restrict:
        q[:, [c for c in range(8) if c not in present]] = -1
    pr = q.argmax(1)
    rec = {c: float((pr[y == c] == c).mean()) for c in present}
    f1 = {c: 2 * ((pr == c) & (y == c)).sum() / max((y == c).sum() + (pr == c).sum(), 1) for c in present}
    auc = [roc_auc_score((y == c).astype(int), p[:, c]) for c in present if 0 < (y == c).sum() < len(y)]
    return dict(acc=float((pr == y).mean()), bacc=float(np.mean(list(rec.values()))),
                f1=float(np.mean(list(f1.values()))), mcc=float(matthews_corrcoef(y, pr)),
                auc=float(np.mean(auc)) if auc else float('nan'), recall=rec)


def boot(y, p, present, restrict, n=1000):
    rng = np.random.default_rng(R.SEED)
    r = []
    for _ in range(100 if R.SMOKE else n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < len(present):
            continue
        s = scores(y[i], p[i], present, restrict)
        r.append([s['acc'], s['bacc'], s['f1']])
    return np.percentile(r, [2.5, 97.5], axis=0)


def summary():
    f = os.path.join(R.OUT, 'probs_ext.npz')
    if not os.path.exists(f):
        sys.exit('STOP: probs_ext.npz not found, run "python external.py run" first')
    Z = dict(np.load(f)); E = json.load(open(os.path.join(R.OUT, 'extra_ext.json')))
    y, part, dup, dsn = Z['y'], Z['part'], Z['dup'], list(Z['names'])
    rows_ = [n for n in Z if n not in ('y', 'part', 'dup', 'names')]
    order = ['A11', 'A10', 'E1', 'A7', 'A3', 'A2', 'A1', 'A6', 'B Swin', 'B ViT', 'B convnext', 'B efficientnet', 'B resnet']
    rows_.sort(key=lambda n: next((i for i, o in enumerate(order) if n.startswith(o)), 99))
    rows_ = [n for n in rows_ if any(n.startswith(o) for o in order)]
    o = []; w = o.append
    w('EXTERNAL VALIDATION  %s' % time.strftime('%Y-%m-%d %H:%M') + ('  *** SMOKE TEST, NOT RESULTS ***' if R.SMOKE else ''))
    w('voting weights RF/GB/NN of the retrained final model: %s' % E['weights_RF_GB_NN'])
    w('backbone accuracy train/validation/(ISIC test + external): %s' % E['fit'])
    old = os.path.join(R.OUT, 'probs_0.npz')
    if os.path.exists(old):
        P0 = dict(np.load(old))
        if KEY in P0:
            m = R.metrics(P0['y'], P0[KEY])
            w('original run 0 on the ISIC test set: acc %.2f  BACC %.2f  F1 %.2f' % (100 * m['acc'], 100 * m['bacc'], 100 * m['f1']))
    for k, name in enumerate(dsn):
        sel = (part == k - 1) & ~dup
        yy = y[sel]
        present = [c for c in range(8) if (yy == c).sum() > 0]
        w('\n' + '=' * 100)
        w('%s: %d images used' % (name, sel.sum()) + ('' if k == 0 else '  (%d near-identical to ISIC 2019 left out)' % int(((part == k - 1) & dup).sum())))
        if k:
            w('details: %s' % E['external'][name])
        w('classes: ' + '  '.join('%s %d' % (R.CLASSES[c], (yy == c).sum()) for c in present))
        for restrict in ((False,) if k == 0 else (False, True)):
            w('\n-- decision %s' % ('over all 8 classes' if not restrict else 'restricted to the classes present in this dataset'))
            w('%-48s %7s %7s %7s %7s %7s   %s' % ('model', 'acc', 'BACC', 'F1', 'MCC', 'AUC', 'recall ' + ' '.join('%5s' % R.CLASSES[c] for c in present)))
            for n in rows_:
                s = scores(yy, Z[n][sel], present, restrict)
                w('%-48s %7.2f %7.2f %7.2f %7.3f %7.3f   %s' % (n[:48], 100 * s['acc'], 100 * s['bacc'], 100 * s['f1'], s['mcc'], s['auc'],
                                                          '       ' + ' '.join('%5.1f' % (100 * s['recall'][c]) for c in present)))
            ci = boot(yy, Z[KEY][sel], present, restrict)
            w('proposed, 95%% bootstrap CI: acc %.2f-%.2f  BACC %.2f-%.2f  F1 %.2f-%.2f' % tuple(100 * ci.T.flatten()))
            pk = Z[KEY][sel]
            for n in rows_:
                if n.startswith('B ') or n.startswith('A10') or n.startswith('E1'):
                    q = Z[n][sel].copy(); p2 = pk.copy()
                    if restrict:
                        for a_ in (q, p2):
                            a_[:, [c for c in range(8) if c not in present]] = -1
                    n1, n2, pv = R.mcnemar(yy, p2, q)
                    w('   McNemar proposed vs %-40s only proposed right %4d, only other right %4d, p = %.3g' % (n, n1, n2, pv))
    txt = '\n'.join(o) + '\n'
    tmp = os.path.join(R.OUT, 'summary_external.tmp')
    with open(tmp, 'w') as fh:
        fh.write(txt)
    os.replace(tmp, os.path.join(R.OUT, 'summary_external.txt'))
    print(txt)


if __name__ == '__main__':
    a = sys.argv[1:] or ['run']
    {'check': check, 'run': run, 'summary': summary}.get(a[0], lambda: sys.exit(__doc__))()

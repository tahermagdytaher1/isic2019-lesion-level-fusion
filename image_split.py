"""Extra experiment: the same pipeline with a RANDOM split BY IMAGE.

python image_split.py run      -> trains and evaluates, writes summary_image.txt
python image_split.py summary  -> rebuilds summary_image.txt

Images of the same lesion can land in both training and test. This shows how much
an image-level split inflates the results compared with the lesion-level split
of revision.py (run 0). Same sizes (20% test, 10% of the rest for tuning), same
recipes (chosen earlier on validation data), same texture, PCA and classifiers.
revision.py is only imported, never changed.
"""
import json, os, sys, time
import numpy as np
import revision as R

TAG = 'imgsplit'
KEY = 'A11 A6+PCA, weighted voting (proposed)'


def image_split(y):
    n = np.arange(len(y))                      # every image is its own group
    test = R.group_folds(y, n, 5, R.SEED)[0]
    dev = np.setdiff1d(n, test)
    tune = dev[R.group_folds(y[dev], n[dev], 10, R.SEED)[0]]
    return dict(train=np.setdiff1d(dev, tune), tune=tune, evals=test)


def run():
    import torch
    recs, _ = R.chosen()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if dev.type == 'cpu' and not R.SMOKE:
        sys.exit('STOP: this job has no GPU')
    R.log('image split run, device', torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu',
          'recipes', {b: v['name'] for b, v in recs.items()})
    names, y, paths, groups, info = R.load_index()
    x = R.load_images(paths)
    g, dup = R.merge_duplicates(x, groups, dev)   # lesion groups, only to measure the overlap
    sp = image_split(y)
    tr, te = set(g[sp['train']]) | set(g[sp['tune']]), g[sp['evals']]
    seen = np.array([v in tr for v in te])
    leak = dict(test_images=int(len(te)), test_images_whose_lesion_is_in_training=int(seen.sum()),
                share=float(seen.mean()), test_lesions=int(len(set(te))),
                counts={p: np.bincount(y[sp[p]], minlength=8).tolist() for p in sp})
    R.log('overlap', leak)
    X = torch.from_numpy(x).to(dev)
    B = {b: R.fit_backbone(b, X, y, sp, TAG, recs[b]) for b in ('vit', 'swin')}
    tpath = os.path.join(R.OUT, 'texture.npz')
    if os.path.exists(tpath):
        z = np.load(tpath); L, G = z['L'], z['G']
    else:
        L, G = R.texture(X)
    blocks = {b: {p: B[b][p + '_f'] for p in sp} for b in B}
    blocks['lbp'] = {p: L[sp[p]] for p in sp}
    blocks['glcm'] = {p: G[sp[p]] for p in sp}
    probs, extra = R.experiments(blocks, y, sp, dev)
    for b, nm in (('vit', 'B ViT-B/16 (softmax head)'), ('swin', 'B Swin-T (softmax head)')):
        probs[nm] = B[b]['evals_p']
    extra['overlap'] = leak
    extra['fit'] = {b: {p: float((B[b][p + '_p'].argmax(1) == y[sp[p]]).mean()) for p in sp} for b in B}
    R.save_json(os.path.join(R.OUT, 'extra_img.json'), extra)
    tmp = os.path.join(R.OUT, 'probs_img.tmp.npz')
    np.savez(tmp, y=y[sp['evals']], **probs)
    os.replace(tmp, os.path.join(R.OUT, 'probs_img.npz'))
    for b in B:                                   # the home quota is small
        p = os.path.join(R.OUT, 'feat_%s_%s_%s.npz' % (TAG, b, recs[b]['name']))
        if os.path.exists(p):
            os.remove(p)
    summary()


def summary():
    from sklearn.metrics import roc_auc_score
    f = os.path.join(R.OUT, 'probs_img.npz')
    if not os.path.exists(f):
        sys.exit('STOP: probs_img.npz not found, run "python image_split.py run" first')
    I = dict(np.load(f)); E = json.load(open(os.path.join(R.OUT, 'extra_img.json')))
    L = dict(np.load(os.path.join(R.OUT, 'probs_0.npz'))) if os.path.exists(
        os.path.join(R.OUT, 'probs_0.npz')) else None
    o = []; w = o.append
    w('IMAGE-LEVEL SPLIT vs LESION-LEVEL SPLIT  %s' % time.strftime('%Y-%m-%d %H:%M') +
      ('  *** SMOKE TEST, NOT RESULTS ***' if R.SMOKE else ''))
    v = E['overlap']
    w('\n== OVERLAP IN THE IMAGE-LEVEL SPLIT')
    w('%d of %d test images (%.1f%%) have another image of the same lesion in training or validation'
      % (v['test_images_whose_lesion_is_in_training'], v['test_images'], 100 * v['share']))
    w('%-6s %8s %11s %6s' % ('class', 'train', 'validation', 'test'))
    for i, n in enumerate(R.CLASSES):
        w('%-6s %8d %11d %6d' % (n, v['counts']['train'][i], v['counts']['tune'][i], v['counts']['evals'][i]))

    def auc(y, p):
        return np.mean([roc_auc_score((y == i).astype(int), p[:, i]) for i in range(8) if 0 < (y == i).sum() < len(y)])
    w('\n== SAME ROWS, BOTH SPLITS (test set of each split)')
    w('%-48s %21s   %21s   %s' % ('', 'lesion split', 'image split', 'difference (image - lesion)'))
    w('%-48s %6s %6s %7s   %6s %6s %7s   %6s %6s %7s' % ('configuration', 'acc', 'F1', 'MCC', 'acc', 'F1', 'MCC', 'acc', 'F1', 'MCC'))
    rows = [n for n in I if n != 'y']
    rows.sort(key=lambda n: ('ATLEB'.index(n[0]), int(''.join(c for c in n.split()[0] if c.isdigit()) or 0), n))
    for n in rows:
        b = R.metrics(I['y'], I[n])
        a = R.metrics(L['y'], L[n]) if L is not None and n in L else None
        if a:
            w('%-48s %6.2f %6.2f %7.4f   %6.2f %6.2f %7.4f   %+6.2f %+6.2f %+7.4f' % (
                n, 100 * a['acc'], 100 * a['f1'], a['mcc'], 100 * b['acc'], 100 * b['f1'], b['mcc'],
                100 * (b['acc'] - a['acc']), 100 * (b['f1'] - a['f1']), b['mcc'] - a['mcc']))
        else:
            w('%-48s %21s   %6.2f %6.2f %7.4f' % (n, '-', 100 * b['acc'], 100 * b['f1'], b['mcc']))
    m = R.metrics(I['y'], I[KEY]); ci = R.bootstrap(I['y'], I[KEY])
    w('\nproposed, image split, 95% bootstrap CI: ' + '  '.join(
        '%s %.4f [%.4f, %.4f]' % (n, m[n], ci[0, i], ci[1, i]) for i, n in enumerate(('acc', 'bacc', 'prec', 'f1', 'mcc'))))
    w('macro AUC  image split %.4f' % auc(I['y'], I[KEY]) + ('   lesion split %.4f' % auc(L['y'], L[KEY]) if L is not None else ''))
    w('\n== PER-CLASS RECALL OF THE PROPOSED MODEL')
    w('%-14s ' % '' + ' '.join('%6s' % n for n in R.CLASSES))
    if L is not None:
        w('%-14s ' % 'lesion split' + ' '.join('%6.2f' % (100 * q) for q in R.metrics(L['y'], L[KEY])['recall']))
    w('%-14s ' % 'image split' + ' '.join('%6.2f' % (100 * q) for q in m['recall']))
    w('\n== NETWORK ACCURACY, IMAGE SPLIT (train / validation / test)')
    for b, q in E['fit'].items():
        w('%-5s %.4f / %.4f / %.4f' % (b, q['train'], q['tune'], q['evals']))
    w('voting weights RF/GB/NN: %s (without texture: %s)' % (E['weights_RF_GB_NN'], E['weights_no_texture']))
    w('\n== BLOCK PERMUTATION IMPORTANCE, IMAGE SPLIT (drop in accuracy, drop in macro F1), points')
    for b, q in E['permutation_importance'].items():
        w('%-9s %6.2f %6.2f' % (b, 100 * q[0], 100 * q[1]))
    txt = '\n'.join(o) + '\n'
    tmp = os.path.join(R.OUT, 'summary_image.tmp')
    with open(tmp, 'w') as fh:
        fh.write(txt)
    os.replace(tmp, os.path.join(R.OUT, 'summary_image.txt'))
    R.log('wrote', os.path.join(R.OUT, 'summary_image.txt'))


if __name__ == '__main__':
    a = sys.argv[1:] or ['run']
    if a[0] == 'run':
        run()
    elif a[0] == 'summary':
        summary()
    else:
        sys.exit(__doc__)

"""Writes the lesion-level split used in the paper to splits/split_lesion_level.csv.

python export_split.py

Columns:
  image         ISIC 2019 image name
  class         ground-truth class (MEL, NV, BCC, AK, BKL, DF, VASC, SCC)
  lesion_id     lesion_id from the ISIC 2019 metadata ("image:<name>" when it is missing)
  group         lesion group after near-duplicate images were merged; no group is shared
                between subsets
  holdout_part  train / validation / test of the main experiment (run 0)
  cv_fold       1-5: the fold in which the image is the evaluation set during
                cross-validation (runs 1-5); empty for hold-out test images

The split is computed with the same functions as revision.py, which is only imported.
"""
import os
import numpy as np
import revision as R


def main():
    import torch
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    names, y, paths, groups, info = R.load_index()
    x = R.load_images(paths)
    g, dup = R.merge_duplicates(x, groups, dev)
    S = R.make_splits(y, g)
    part = np.empty(len(y), dtype=object)
    for p, nm in (('train', 'train'), ('tune', 'validation'), ('evals', 'test')):
        part[S[0][p]] = nm
    fold = np.zeros(len(y), int)
    for k in range(1, 6):
        fold[S[k]['evals']] = k
    assert (part != None).all() and ((fold > 0) == (part != 'test')).all()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'splits')
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, 'split_lesion_level.csv')
    with open(path + '.tmp', 'w') as f:
        f.write('image,class,lesion_id,group,holdout_part,cv_fold\n')
        for i in range(len(y)):
            f.write('%s,%s,%s,%d,%s,%s\n' % (names[i], R.CLASSES[y[i]], groups[i], g[i], part[i],
                                             fold[i] if fold[i] else ''))
    os.replace(path + '.tmp', path)
    print('wrote', path, '|', {nm: int((part == nm).sum()) for nm in ('train', 'validation', 'test')},
          '| near-duplicates', dup)


if __name__ == '__main__':
    main()

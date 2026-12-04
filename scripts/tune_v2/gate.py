import sys, cv2, numpy as np, pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, '.')
import src.diagnose as D
from src.utils import image_files, read_rgb
from src.pipeline import DocRestorer
from scripts.report_experiments import scores, FIXED
ROOT = Path('data/tune/osr_synth')
orig_plan = D.auto_plan
def make(mode, k):
    def plan(img, thresholds=D.AUTO_THRESHOLDS):
        p = orig_plan(img, thresholds)
        if p['blur'] == 'gaussian':
            es = p['scores']['edge_sharpness']
            if mode == 'none': p['sharpen'] = None
            elif mode == 'interp':
                p['sharpen'] = dict(p['sharpen'], sigma=float(np.interp(es, [.021, .028, .035], [2.5, 1.5, 1.0])), balance=k if p['denoise'] != 'bilateral' else p['sharpen']['balance'])
        return p
    return plan
V = {'fixed1.5': None, 'none': make('none', 0)}
import src.pipeline as P
def job(a):
    name, p = a; cv2.setNumThreads(1)
    img, gt = read_rgb(p), read_rgb(ROOT/'clean'/p.name)
    rows = []
    for v, f in V.items():
        P.auto_plan = f or orig_plan
        out = DocRestorer('auto', max_size=None, modules=FIXED).restore(img)
        rows.append(dict(set=name, image=p.name, es=out['metadata']['auto']['scores']['edge_sharpness'], variant=v, blur=out['metadata']['auto']['blur'], **scores(out['image'], gt)))
    return rows
names = ['gaussian_blur_light', 'gaussian_blur', 'gaussian_blur_heavy', 'defocus_blur_light', 'defocus_blur', 'clean', 'jpeg']
jobs = [(n, p) for n in names for p in image_files(ROOT/f'{n}/input')[::2]]
with ProcessPoolExecutor(15) as pool: rows = [r for rr in pool.map(job, jobs) for r in rr]
df = pd.DataFrame(rows)


df.to_csv(sys.argv[1], index=False)
w = df.pivot_table(index=['set', 'image'], columns='variant', values=['ssim', 'es', 'blur'], aggfunc='first').reset_index()
w.columns = ['_'.join(c).strip('_') for c in w.columns]
for gate in [.025, .028, .030, .031, .032, .033, .035, .058]:
    use_wiener = (w['blur_fixed1.5'] == 'gaussian') & (w['es_fixed1.5'] < gate)
    ssim = np.where(use_wiener | (w['blur_fixed1.5'] != 'gaussian'), w['ssim_fixed1.5'], w['ssim_none'])
    print(gate, pd.Series(ssim).groupby(w['set']).mean().round(3).to_dict(), 'mean', round(pd.Series(ssim).groupby(w['set']).mean().mean(), 4))

import sys, cv2, numpy as np, pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, '.')
import src.diagnose as D
from src.utils import image_files, read_rgb
from src.pipeline import DocRestorer
from scripts.report_experiments import scores, FIXED
ROOT = Path('data/tune/osr_synth')
VARIANTS = {'auto v2': ('auto', {}, {}), 'auto K.2': ('auto', {'WIENER_NOISY_BALANCE': .2}, {}), 'classical v2': ('classical', {}, {})}
_OLD = {
  'auto K.05 +light': ('auto', {}, {}),
  'auto K.02': ('auto', {'WIENER_NOISY_BALANCE': .02}, {}),
  'auto K.1': ('auto', {'WIENER_NOISY_BALANCE': .1}, {}),
  'auto no light': ('auto', {'LIGHT_SHARPEN': None}, {}),
  'classical': ('classical', {}, {}),
  'classical -sharpen': ('classical', {}, {'deblur': False}),
}
def job(a):
    name, p = a; cv2.setNumThreads(1)
    img, gt = read_rgb(p), read_rgb(ROOT/'clean'/p.name)
    rows = [dict(set=name, image=p.name, variant='input', **scores(img, gt))]
    defaults = {k: getattr(D, k) for k in ['WIENER_NOISY_BALANCE', 'LIGHT_SHARPEN']}
    for v, (mode, patch, mods) in VARIANTS.items():
        for k, val in {**defaults, **patch}.items(): setattr(D, k, val)
        out = DocRestorer(mode, max_size=None, modules={**FIXED, **mods}).restore(img)['image']
        rows.append(dict(set=name, image=p.name, variant=v, **scores(out, gt)))
    return rows
names = ['gaussian_blur_heavy','defocus_blur_light','defocus_blur_heavy','motion_blur_heavy','salt_pepper_light','jpeg_heavy','gaussian_noise_light','gaussian_noise','gaussian_noise_heavy','combined','gaussian_blur','defocus_blur','motion_blur','gaussian_blur_light','motion_blur_light','jpeg','salt_pepper','shadow_synthetic']
jobs = [(n, p) for n in names for p in image_files(ROOT/f'{n}/input')[::3]] + [('clean', p) for p in image_files(ROOT/'clean')[::3]]
with ProcessPoolExecutor(15) as pool: rows = [r for rr in pool.map(job, jobs, chunksize=1) for r in rr]
df = pd.DataFrame(rows); df.to_csv(sys.argv[1], index=False)
pd.set_option('display.width', 250)
t = df.groupby(['set','variant'])[['psnr_star','ssim']].mean().round(3)
print(t.unstack(1)['ssim'].to_string()); print(t.unstack(1)['psnr_star'].round(2).to_string())

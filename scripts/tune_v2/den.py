import sys, cv2, numpy as np, pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, '.')
from src.utils import image_files, read_rgb
from src.diagnose import _analysis_gray, noise_sigma
from src.classical.denoise import bilateral_filter
from src.metrics import psnr, ssim
from scripts.report_experiments import edge_f1
ROOT = Path('data/tune/osr_synth')
def job(a):
    name, p = a; cv2.setNumThreads(1)
    img, gt = read_rgb(p), read_rgb(ROOT/'clean'/p.name)
    s = 1.45*noise_sigma(_analysis_gray(img))
    rows = []
    def add(method, k, out): rows.append(dict(set=name, image=p.name, method=method, k=k, sigma_cal=s, psnr=psnr(out, gt), ssim=ssim(out, gt), f1=edge_f1(out, gt)))
    add('none', 0, img)
    add('bilateral_v1', 0, bilateral_filter(img))
    for d in [5, 9]:
        for k in [1.5, 2.5, 3.5, 5]:
            add(f'bilateral_d{d}', k, bilateral_filter(img, d, max(5., k*s), d/2+.5))
    for k in [.6, .8, 1.0, 1.3]:
        add('nlm', k, cv2.fastNlMeansDenoisingColored(img, None, max(1., k*s), max(1., k*s), 7, 21))
    return rows
names = ['gaussian_noise_light', 'combined', 'gaussian_noise', 'gaussian_noise_heavy', 'jpeg_heavy']
jobs = [(n, p) for n in names for p in image_files(ROOT/f'{n}/input')[::3]]
with ProcessPoolExecutor(15) as pool: rows = [r for rr in pool.map(job, jobs, chunksize=2) for r in rr]
df = pd.DataFrame(rows); df.to_csv(sys.argv[1], index=False)
pd.set_option('display.width', 200)
print(df.groupby(['set', 'method', 'k'])[['psnr', 'ssim', 'f1']].mean().round(3).unstack(0).to_string())

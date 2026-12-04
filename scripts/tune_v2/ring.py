import sys, json, cv2, numpy as np, pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, '.')
from src.utils import image_files, read_rgb
from src.diagnose import _analysis_gray
ROOT = Path('data/tune/osr_synth')
def prof(gray, tile=256):
    g = gray.astype(np.float32) - gray.mean(); h, w = g.shape
    window = np.outer(np.hanning(tile), np.hanning(tile))
    spectra = [np.log(np.abs(np.fft.fft2(g[y:y+tile, x:x+tile]*window))**2 + 1e-3) for y in range(0, h-tile+1, tile//2) for x in range(0, w-tile+1, tile//2)]
    c = np.fft.fftshift(np.real(np.fft.ifft2(np.mean(spectra, 0))))
    dy, dx = np.mgrid[:tile, :tile] - tile/2; r = np.hypot(dy, dx)
    bins = r.astype(int).ravel(); p = np.bincount(bins, c.ravel())/np.bincount(bins)
    return p[:40]
def job(a):
    n, path = a; cv2.setNumThreads(1)
    p = prof(_analysis_gray(read_rgb(path)))
    seg = p[3:30]; i = int(np.argmin(seg)); m = i+3
    # depth: min vs mean of neighbours at +-3 px
    nb = np.r_[p[max(3, m-4):max(3, m-1)], p[m+2:m+5]]
    depth = float((nb.mean() - p[m]) / (np.abs(seg).mean() + 1e-9))
    neg = float(-p[m] / (np.abs(seg).mean()+1e-9))
    return dict(set=n, ring=m, depth=depth, neg=neg, pmin=float(p[m]))
names = ['gaussian_blur_light','gaussian_blur','gaussian_blur_heavy','defocus_blur_light','defocus_blur','defocus_blur_heavy','clean','motion_blur','jpeg']
jobs = [(n, p) for n in names for p in image_files(ROOT/(n if n=='clean' else f'{n}/input'))[::2]]
with ProcessPoolExecutor(15) as pool: rows = list(pool.map(job, jobs, chunksize=4))
df = pd.DataFrame(rows)
q = lambda x: f'{x.quantile(.1):.2f}/{x.median():.2f}/{x.quantile(.9):.2f}'
print(df.groupby('set')[['ring','depth','neg','pmin']].agg(q).to_string())

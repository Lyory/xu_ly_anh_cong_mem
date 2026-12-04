import sys, json, cv2, numpy as np, pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, '.')
from src.utils import image_files, read_rgb
from src.diagnose import _analysis_gray, noise_sigma, impulse_percent, edge_sharpness
ROOT = Path('data/tune/osr_synth')

def cep(gray, noise_var=0., tile=256):
    g = gray.astype(np.float32) - gray.mean(); h, w = g.shape
    window = np.outer(np.hanning(tile), np.hanning(tile)); wn = (window**2).sum()
    specs = []
    for y in range(0, h-tile+1, tile//2):
        for x in range(0, w-tile+1, tile//2):
            P = np.abs(np.fft.fft2(g[y:y+tile, x:x+tile]*window))**2
            specs.append(np.log(np.maximum(P - noise_var*wn, 1e-3*(1+noise_var*wn)) ))
    c = np.fft.fftshift(np.real(np.fft.ifft2(np.mean(specs, 0))))
    dy, dx = np.mgrid[:tile, :tile] - tile/2; r = np.hypot(dy, dx); valid = (r >= 3) & (r < 30)
    y, x = np.unravel_index(np.argmin(np.where(valid, c, np.inf)), c.shape)
    ring = valid & (np.abs(r - r[y, x]) < .75)
    spot = (c[ring].mean() - c[y, x]) / (c[ring].std() + 1e-9)
    bins = r.astype(int).ravel(); prof = np.bincount(bins, c.ravel())/np.bincount(bins)
    return spot, int(np.argmin(prof[3:30]))+3, float(r[y, x])

def job(a):
    name, p = a; cv2.setNumThreads(1)
    g = _analysis_gray(read_rgb(p)); s = noise_sigma(g); sc = 1.45*s
    row = dict(set=name, image=p.name, sigma=s)
    for k in [.8, 1.2]:
        d = cv2.fastNlMeansDenoising(g, None, h=max(3., k*sc), templateWindowSize=7, searchWindowSize=21) if sc > 3 else g
        row[f'es_nlm{k}'] = edge_sharpness(d)
    for f in [0., 1., 1.5]:
        sp, ring, L = cep(g, (f*sc)**2)
        row[f'spot_n{f}'] = sp; row[f'ring_n{f}'] = ring
    return row
names = ['clean','gaussian_noise_light','gaussian_noise','gaussian_noise_heavy','gaussian_blur','defocus_blur','motion_blur','gaussian_blur_light','defocus_blur_light','motion_blur_light','combined','salt_pepper','jpeg','jpeg_heavy','shadow_synthetic']
jobs = [(n, p) for n in names for p in image_files(ROOT / (n if n == 'clean' else f'{n}/input'))[::2]]
with ProcessPoolExecutor(14) as pool: rows = list(pool.map(job, jobs, chunksize=4))
df = pd.DataFrame(rows)
kinds = json.loads((ROOT/'combined/manifest.json').read_text())['blur_kind']
df['set'] = [f'combined/{kinds[i]}' if s == 'combined' else s for s, i in zip(df.set, df.image)]
df.to_csv(sys.argv[1], index=False)
pd.set_option('display.width', 200)
q = lambda x: f'{x.quantile(.1):.3f}/{x.median():.3f}/{x.quantile(.9):.3f}'
print(df.groupby('set')[[c for c in df.columns if c not in ('set','image')]].agg(q).to_string())

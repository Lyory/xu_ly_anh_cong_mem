"""Biến thể hình học trên DocUNet tài liệu 1–32 (nửa dùng để chọn thiết kế)."""
import sys, json, cv2, numpy as np, torch
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, '.')
import src.classical.scan as S
from src.classical.dewarp_classic import text_line_curvature
from src.utils import image_files, read_rgb, write_rgb
OUT = Path('outputs/geom_tune')
_orig = S._predict_uvdoc

def predict_full(image, mask, dewarper):
    return dewarper(image)[0]

def predict_bbox(image, mask, dewarper, margin=.05):
    x, y, w, h = cv2.boundingRect(mask)
    sx, sy = image.shape[1]/mask.shape[1], image.shape[0]/mask.shape[0]
    x0, y0 = max(0, round((x-margin*w)*sx)), max(0, round((y-margin*h)*sy))
    x1, y1 = min(image.shape[1], round((x+w+margin*w)*sx)), min(image.shape[0], round((y+h+margin*h)*sy))
    return dewarper(image[y0:y1, x0:x1])[0]

VARIANTS = {'G0_v1': (_orig, False), 'G1_bbox': (predict_bbox, False), 'G1_full': (predict_full, False),
            'G2_full_fallback': (predict_full, True), 'G2_bbox_fallback': (predict_bbox, True)}
_state = {}
def job(a):
    variant, path = a
    torch.set_num_threads(1); cv2.setNumThreads(1)
    if 'dw' not in _state:
        from src.pipeline import _scan_dewarper
        _state['dw'] = _scan_dewarper('cpu')
    dw = _state['dw']
    predict, fallback = VARIANTS[variant]
    S._predict_uvdoc = predict
    img = read_rgb(path)
    page, geo = S.rectify_paper(img, dw)
    info = {'paper': page is not None, 'uvdoc': bool(geo) and (geo.get('text_dewarper') == 'uvdoc' or geo.get('form_dewarper') == 'uvdoc')}
    if page is None:
        page = img
        if fallback:
            before = text_line_curvature(img)
            cand = dw(img)[0]; after = text_line_curvature(cand)
            if before['text_pairs'] >= S.MIN_TEXT_PAIRS and after['curvature_px'] <= S.CURVATURE_GAIN*before['curvature_px'] and after['ink_fraction'] >= S.INK_RETENTION*before['ink_fraction']:
                page, info['uvdoc'] = cand, True
    name = path.stem.replace(' copy', '')
    write_rgb(OUT/variant/f'{name}.png', page)
    return variant, name, info
files = [p for p in image_files(Path('data/test/warp_docunet/input')) if int(p.stem.split('_')[0]) <= 32]
variants = sys.argv[1:] or list(VARIANTS)
with ProcessPoolExecutor(8) as pool: res = list(pool.map(job, [(v, p) for v in variants for p in files]))
log = {}
for v, n, info in res: log.setdefault(v, {})[n] = info
for v in variants:
    (OUT/v/'log.json').write_text(json.dumps(log[v], indent=1))
    print(v, 'paper', sum(i['paper'] for i in log[v].values()), 'uvdoc', sum(i['uvdoc'] for i in log[v].values()), '/', len(log[v]))

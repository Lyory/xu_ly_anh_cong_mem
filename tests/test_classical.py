import cv2
import numpy as np
import pytest
from src.classical.edge_detection import METHODS as EDGE_METHODS, detect_edges
from src.classical.denoise import METHODS as FILTER_METHODS, denoise
from src.classical.deskew import rotate, estimate_skew, deskew
from src.classical.detect_document import detect_document, rectify_document
from src.classical.deblur import deblur
from src.classical.frequency import motion_psf, fft_spectrum, estimate_motion_psf
from src.classical.shadow_removal import remove_shadow
from src.data.degradations import add_warp, add_shadow, add_blur, add_noise_jpeg
from src.utils import identity_grid, sample_grid
from src.metrics import image_metrics, local_distortion
from src.pipeline import DocRestorer


@pytest.fixture
def page():
    image = np.full((320, 256, 3), 255, np.uint8)
    for y in range(40, 290, 25):
        cv2.putText(image, 'Document text 123', (12, y), cv2.FONT_HERSHEY_SIMPLEX, .52, (0, 0, 0), 1, cv2.LINE_AA)
    return image


def test_backward_map_restores_coordinates():
    # Smooth coordinate ramp avoids conflating resampling blur with map direction.
    grid = identity_grid(128, 160)
    image = np.stack([(grid[..., 0]+1)*100, (grid[..., 1]+1)*100, np.full((128, 160), 100)], -1).astype(np.uint8)
    warped, bmap = add_warp(image, np.random.default_rng(12))
    recovered = sample_grid(warped, bmap)
    error = np.abs(recovered[8:-8, 8:-8].astype(float)-image[8:-8, 8:-8]).mean()
    assert error < 1.2
    assert np.abs(warped.astype(float)-image).mean() > error * 2


def test_degradation_reproducibility(page):
    for function in (add_shadow, add_blur, add_noise_jpeg):
        assert np.array_equal(function(page, np.random.default_rng(42)), function(page, np.random.default_rng(42)))
    warped, bmap = add_warp(page, np.random.default_rng(42), strength=0, perspective=False)
    assert np.array_equal(warped, page)
    np.testing.assert_allclose(bmap, identity_grid(*page.shape[:2]), atol=1e-6)


@pytest.mark.parametrize('method', EDGE_METHODS)
def test_edge_operators(page, method):
    edges = detect_edges(page, method)
    assert edges.dtype == np.uint8 and edges.shape == page.shape[:2]
    assert np.any(edges) and not np.all(edges)


@pytest.mark.parametrize('method', FILTER_METHODS)
def test_denoisers_constant_image(method):
    image = np.full((32, 48, 3), 128, np.uint8)
    output = denoise(image, method)
    assert output.shape == image.shape and np.isfinite(output).all()
    assert np.abs(output.astype(float)-image).max() <= 1


def test_median_salt_pepper(page):
    rng = np.random.default_rng(1)
    mask = rng.random(page.shape[:2])
    noisy = page.copy()
    noisy[mask < .03] = 0
    noisy[mask > .97] = 255
    # Use flat paper regions: median may erase tiny strokes, so evaluate background.
    flat = page[..., 0] == 255
    restored = denoise(noisy, 'median')
    assert np.mean((restored[flat].astype(float)-255)**2) < np.mean((noisy[flat].astype(float)-255)**2)


@pytest.mark.parametrize('method', ['hough', 'projection', 'min_area_rect'])
def test_deskew_sign(page, method):
    tilted = rotate(page, 5)
    correction = estimate_skew(tilted, method)
    assert abs(correction+5) < 2, (method, correction)
    restored, _ = deskew(tilted, method)
    assert abs(estimate_skew(restored, method)) < 2


def test_document_detection_and_rectification():
    image = np.full((360, 320, 3), 45, np.uint8)
    corners = np.int32([[35, 25], [290, 45], [280, 330], [20, 320]])
    cv2.fillConvexPoly(image, corners, (245, 245, 245))
    detected = detect_document(image)
    assert detected is not None
    assert np.linalg.norm(detected-corners, axis=1).mean() < 5
    output, matrix = rectify_document(image, detected)
    assert output.mean() > 225 and matrix.shape == (3, 3)
    assert detect_document(np.full_like(image, 255)) is None


@pytest.mark.parametrize('method', ['unsharp', 'wiener', 'richardson_lucy'])
def test_deconvolution_finite(page, method):
    output = deblur(page, method)
    assert output.shape == page.shape and output.dtype == np.uint8


@pytest.mark.parametrize('levels', [0, 1, 2])
def test_frequency_shadow_removal_keeps_paper_color(page, levels):
    paper = (page.astype(np.float32) * np.array([.9, .85, .8])).astype(np.uint8)  # giấy ngả vàng
    ramp = np.clip(np.linspace(.3, 1.6, page.shape[1], dtype=np.float32), .45, 1)[None, :, None]  # bóng ở nửa trái
    output = remove_shadow((paper * ramp).astype(np.uint8), 'frequency', levels=levels)
    assert output.shape == page.shape and output.dtype == np.uint8
    background = page[..., 0] == 255
    left, right = output[:, :60][background[:, :60]], output[:, -60:][background[:, -60:]]
    np.testing.assert_allclose(left.mean(0), right.mean(0), atol=12)  # hết bóng
    np.testing.assert_allclose(right.mean(0), paper[0, 0], atol=12)  # giữ màu giấy, không ép về 255


def test_metrics_identity_and_map_units(page):
    metrics = image_metrics(page, page)
    assert metrics['psnr'] == float('inf') and metrics['rmse'] == 0
    assert image_metrics(np.zeros_like(page), np.full_like(page, 10))['rmse'] == pytest.approx(10)
    assert metrics['ssim'] == pytest.approx(1)
    assert metrics['ms_ssim'] == pytest.approx(1)
    base = identity_grid(*page.shape[:2])
    shifted = base.copy()
    shifted[..., 0] += 2/(page.shape[1]-1)
    assert local_distortion(shifted, base) == pytest.approx(1, abs=1e-4)
    with pytest.raises(ValueError):
        image_metrics(page, page[:100])


def test_pipeline_stages_and_unknown_mode(page):
    result = DocRestorer(modules={'perspective': False, 'deskew': False}, max_size=None).restore(page)
    stages = list(result['intermediates'])
    assert stages.index('denoise') < stages.index('deblur')
    assert result['image'].shape == page.shape
    assert 'scores' not in result['metadata']  # diagnose() chỉ chạy khi adaptive=True
    with pytest.raises(ValueError, match='Unknown mode'):
        DocRestorer(mode='dl')


def test_frequency_finite(page):
    assert np.isfinite(fft_spectrum(page)).all()
    assert motion_psf(7, 30).sum() == pytest.approx(1)
    psf, metadata = estimate_motion_psf(page)
    assert psf.sum() == pytest.approx(1) and metadata['heuristic']



def _varied_page():
    """Trang 400×300 nền xám 200 (như ảnh chụp), mỗi dòng một nội dung: tránh trang lặp y hệt từng dòng,
    loại nội dung tuần hoàn mà cepstrum có thể nhầm thành vệt rung."""
    rng = np.random.default_rng(7)
    page = np.full((400, 300, 3), 200, np.uint8)
    rows = 20 + np.cumsum(rng.integers(20, 28, 16))
    for i, y in enumerate(int(y) for y in rows[rows < 390]):
        words = ' '.join(''.join(rng.choice(list('abcdefghkmnoprstuvy'), rng.integers(2, 7))) for _ in range(4))
        cv2.putText(page, words, (8 + 5 * (i % 4), y), cv2.FONT_HERSHEY_SIMPLEX, .45 + .05 * (i % 3), (20, 20, 20), 1, cv2.LINE_AA)
    return page


def test_auto_plan_detects_noise_impulse_and_blur():
    from src.diagnose import auto_plan
    rng = np.random.default_rng(0)
    page = _varied_page()
    clean = auto_plan(page)
    assert clean['denoise'] is None and not clean['blurry']
    noisy = np.clip(page + rng.normal(0, 15, page.shape), 0, 255).astype(np.uint8)
    assert auto_plan(noisy)['denoise'] == 'bilateral'
    impulse = page.copy()
    mask = rng.random(page.shape[:2])
    impulse[mask < .015], impulse[mask > .985] = 0, 255  # muối trên giấy 200 chỉ lệch 55 mức, không được đếm
    assert auto_plan(impulse)['denoise'] == 'median'
    blurred = auto_plan(cv2.GaussianBlur(page, (7, 7), 1.5))
    assert blurred['blur'] in ('gaussian', 'defocus')
    strong = auto_plan(cv2.GaussianBlur(page, (15, 15), 2.5))
    assert strong['blur'] in ('gaussian', 'defocus') and strong['sharpen']['method'] == 'wiener'
    assert clean['sharpen'] is None  # v2: không làm nét khi không phát hiện mờ
    from src.classical.frequency import motion_psf
    motion = auto_plan(cv2.filter2D(page, -1, motion_psf(11, 30)))
    assert motion['blur'] == 'motion' and abs(motion['sharpen']['length'] - 11) <= 1.5


def test_cepstrum_estimates_defocus_radius():
    from src.classical.deblur import disk_psf
    from src.diagnose import cepstrum_minimum
    rng = np.random.default_rng(3)
    texture = cv2.GaussianBlur(rng.uniform(0, 255, (512, 512)).astype(np.float32), (0, 0), .7)
    for radius in (3, 4, 6):
        blurred = cv2.filter2D(texture, -1, disk_psf(radius))
        assert abs((cepstrum_minimum(np.clip(blurred, 0, 255).astype(np.uint8)) + 1) / 2 - radius) <= .5


def test_document_detection_ignores_frames_printed_on_page():
    page = np.full((400, 300, 3), 235, np.uint8)  # trang chiếm hết khung, có khung hình in bên trong
    cv2.rectangle(page, (30, 210), (270, 380), (40, 40, 40), 3)
    cv2.rectangle(page, (60, 240), (240, 350), (90, 90, 90), -1)
    assert detect_document(page) is None


def test_auto_mode_records_decisions(page):
    page = np.where(page == 255, 200, page).astype(np.uint8)
    noisy = np.clip(page + np.random.default_rng(1).normal(0, 15, page.shape), 0, 255).astype(np.uint8)
    result = DocRestorer('auto', max_size=None).restore(noisy)
    stages = list(result['intermediates'])
    assert result['metadata']['auto']['denoise'] == 'bilateral'
    assert stages.index('denoise') < stages.index('shadow') and 'scan_style' in stages

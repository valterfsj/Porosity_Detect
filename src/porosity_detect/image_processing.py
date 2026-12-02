lazy import cv2
lazy import numpy as np

def load_img(img_path: str) -> np.ndarray:
    return cv2.imread(img_path)

def show_img(img: np.ndarray) -> None:
    cv2.namedWindow("Image", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Image", 1600, 1200)
    cv2.imshow("Image", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def gray_img(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def blur_img(img: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(img, (13, 13), 0)

def compute_sobel(img: np.ndarray) -> np.ndarray:
    sobelx = cv2.Sobel(img, cv2.CV_32F, dx=1, dy=0, ksize=5)
    sobely = cv2.Sobel(img, cv2.CV_32F, dx=0, dy=1, ksize=5)
    sobelxy = cv2.magnitude(sobelx, sobely)
    return cv2.normalize(sobelxy, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

def find_metal_roi(blurred: np.ndarray, erode_px: int = 15) -> np.ndarray:
    """Segment the metal sample from the dark background and mask out the scale bar."""
    h, w = blurred.shape[:2]
    otsu_t, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg_thresh = max(20, int(otsu_t * 0.45))
    _, fg = cv2.threshold(blurred, fg_thresh, 255, cv2.THRESH_BINARY)
    fg[int(h * 0.90):, int(w * 0.85):] = 0

    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi = np.zeros_like(fg)
    if not contours:
        return roi

    largest = max(contours, key=cv2.contourArea)
    cv2.drawContours(roi, [largest], -1, 255, cv2.FILLED)
    if erode_px > 0:
        kernel = np.ones((erode_px, erode_px), np.uint8)
        roi = cv2.erode(roi, kernel)
    return roi

def normalize_illumination(blurred: np.ndarray, roi: np.ndarray) -> np.ndarray:
    """Flatten uneven lighting across the metal ROI using a 2D quadratic surface."""
    ys, xs = np.where(roi > 0)
    if len(ys) == 0:
        return blurred

    h, w = blurred.shape[:2]
    step = max(1, len(ys) // 5000)
    ys_s = ys[::step] / h
    xs_s = xs[::step] / w
    vals = blurred[ys[::step], xs[::step]].astype(np.float32)

    # Fit only to the brighter metal pixels so large pores do not bias the surface
    keep = vals >= np.percentile(vals, 40)
    xs_k, ys_k, vals_k = xs_s[keep], ys_s[keep], vals[keep]
    design = np.column_stack([
        np.ones_like(xs_k), xs_k, ys_k, xs_k ** 2, ys_k ** 2, xs_k * ys_k
    ])
    coeffs, _, _, _ = np.linalg.lstsq(design, vals_k, rcond=None)

    gy, gx = np.mgrid[0:h, 0:w]
    gx_n, gy_n = gx / w, gy / h
    illum = (
        coeffs[0]
        + coeffs[1] * gx_n
        + coeffs[2] * gy_n
        + coeffs[3] * (gx_n ** 2)
        + coeffs[4] * (gy_n ** 2)
        + coeffs[5] * gx_n * gy_n
    )
    illum = np.clip(illum, 10.0, 255.0)
    return np.clip((blurred.astype(np.float32) / illum) * 180.0, 0, 255).astype(np.uint8)

def threshold_pores(blurred: np.ndarray, darkness_ratio: float = 0.58) -> np.ndarray:
    """Create a binary mask of dark pore regions relative to local metal illumination."""
    roi = find_metal_roi(blurred)
    rel = normalize_illumination(blurred, roi)
    cutoff = int(180 * darkness_ratio)

    mask = np.where((rel < cutoff) & (roi > 0), 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask

def find_contours(img: np.ndarray, min_area: float = 500) -> list:
    """Find internal contours above min_area, excluding those touching the image border."""
    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = img.shape[:2]
    filtered = []
    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        touches_border = x <= 1 or y <= 1 or (x + cw) >= w - 1 or (y + ch) >= h - 1
        if not touches_border and cv2.contourArea(c) >= min_area:
            filtered.append(c)
    return filtered

def draw_contours(img: np.ndarray, contours: list) -> np.ndarray:
    return cv2.drawContours(img.copy(), contours, -1, (0, 255, 0), 2)


if __name__ == "__main__":
    img = load_img("Data/01_RAW/120.jpg")
    gray = gray_img(img)
    blurred = blur_img(gray)
    mask = threshold_pores(blurred)
    contours = find_contours(mask, min_area=500)
    for c in contours:
        print(cv2.contourArea(c))
    result = draw_contours(img, contours)
    show_img(result)
    
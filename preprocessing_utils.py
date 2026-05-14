import cv2
import numpy as np


def crop_and_enhance_array(img_rgb, image_size=260):
    """
    Crop retinal foreground and apply contrast enhancement.
    Returns an RGB uint8 array of shape (image_size, image_size, 3).
    """
    if img_rgb is None or img_rgb.size == 0:
        return None

    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    coords = cv2.findNonZero(thresh)

    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        pad = 5
        x = max(0, x - pad)
        y = max(0, y - pad)
        w = min(img_rgb.shape[1] - x, w + 2 * pad)
        h = min(img_rgb.shape[0] - y, h + 2 * pad)
        img_rgb = img_rgb[y:y + h, x:x + w]

    img_rgb = cv2.resize(img_rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    l_enhanced = clahe.apply(l_channel)
    lab_enhanced = cv2.merge([l_enhanced, a_channel, b_channel])
    img_enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)

    gaussian = cv2.GaussianBlur(img_enhanced, (0, 0), sigmaX=10)
    img_final = cv2.addWeighted(img_enhanced, 4, gaussian, -4, 128)
    img_final = np.clip(img_final, 0, 255).astype(np.uint8)
    return img_final


def crop_and_enhance_file(image_path, output_path, image_size=260):
    """
    Load image from disk, apply crop/enhancement, and save output.
    """
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        return False

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_final = crop_and_enhance_array(img_rgb, image_size=image_size)
    if img_final is None:
        return False

    output_img = cv2.cvtColor(img_final, cv2.COLOR_RGB2BGR)
    return bool(cv2.imwrite(output_path, output_img))

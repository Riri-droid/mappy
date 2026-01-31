"""
Image processing utilities for pavement marking detection
"""

import cv2
import numpy as np
from PIL import Image
import base64
from io import BytesIO
from typing import Tuple, Optional, Union
import os


def load_image(source: Union[str, bytes, np.ndarray]) -> np.ndarray:
    """
    Load image from various sources
    
    Args:
        source: File path, bytes, or numpy array
    
    Returns:
        Image as numpy array (BGR format)
    """
    if isinstance(source, np.ndarray):
        return source
    
    if isinstance(source, bytes):
        # Decode from bytes
        nparr = np.frombuffer(source, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        return img
    
    if isinstance(source, str):
        if source.startswith('data:image'):
            # Base64 encoded image
            encoded = source.split(',')[1]
            decoded = base64.b64decode(encoded)
            nparr = np.frombuffer(decoded, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            return img
        else:
            # File path
            if not os.path.exists(source):
                raise FileNotFoundError(f"Image not found: {source}")
            return cv2.imread(source)
    
    raise ValueError(f"Unsupported source type: {type(source)}")


def image_to_base64(image: np.ndarray, format: str = 'png') -> str:
    """
    Convert image to base64 string
    
    Args:
        image: Image as numpy array (BGR format)
        format: Output format (png, jpg, etc.)
    
    Returns:
        Base64 encoded string with data URI prefix
    """
    # Convert BGR to RGB for PIL
    if len(image.shape) == 3 and image.shape[2] == 3:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        image_rgb = image
    
    # Convert to PIL Image
    pil_image = Image.fromarray(image_rgb)
    
    # Save to bytes
    buffer = BytesIO()
    pil_image.save(buffer, format=format.upper())
    buffer.seek(0)
    
    # Encode to base64
    encoded = base64.b64encode(buffer.getvalue()).decode('utf-8')
    
    return f"data:image/{format};base64,{encoded}"


def mask_to_base64(mask: np.ndarray, format: str = 'png') -> str:
    """Convert binary mask to base64 string"""
    # Ensure mask is uint8
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)
    
    # Convert to PIL Image
    pil_image = Image.fromarray(mask)
    
    # Save to bytes
    buffer = BytesIO()
    pil_image.save(buffer, format=format.upper())
    buffer.seek(0)
    
    # Encode to base64
    encoded = base64.b64encode(buffer.getvalue()).decode('utf-8')
    
    return f"data:image/{format};base64,{encoded}"


def resize_image(image: np.ndarray, target_size: Tuple[int, int],
                 maintain_aspect: bool = True) -> Tuple[np.ndarray, float]:
    """
    Resize image to target size
    
    Args:
        image: Input image
        target_size: Target (width, height)
        maintain_aspect: Whether to maintain aspect ratio
    
    Returns:
        Resized image and scale factor
    """
    h, w = image.shape[:2]
    target_w, target_h = target_size
    
    if maintain_aspect:
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
    else:
        new_w, new_h = target_w, target_h
        scale = new_w / w
    
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    return resized, scale


def pad_to_size(image: np.ndarray, target_size: Tuple[int, int],
                pad_value: int = 0) -> np.ndarray:
    """Pad image to target size"""
    h, w = image.shape[:2]
    target_w, target_h = target_size
    
    pad_top = (target_h - h) // 2
    pad_bottom = target_h - h - pad_top
    pad_left = (target_w - w) // 2
    pad_right = target_w - w - pad_left
    
    if len(image.shape) == 3:
        padded = np.pad(image, 
                       ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
                       mode='constant', constant_values=pad_value)
    else:
        padded = np.pad(image,
                       ((pad_top, pad_bottom), (pad_left, pad_right)),
                       mode='constant', constant_values=pad_value)
    
    return padded


def enhance_contrast(image: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Enhance image contrast using CLAHE"""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)
    
    enhanced = cv2.merge([l_enhanced, a, b])
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    
    return enhanced


def denoise_image(image: np.ndarray, strength: int = 10) -> np.ndarray:
    """Remove noise from image"""
    return cv2.fastNlMeansDenoisingColored(image, None, strength, strength, 7, 21)


def sharpen_image(image: np.ndarray, amount: float = 1.0) -> np.ndarray:
    """Sharpen image"""
    kernel = np.array([[-1, -1, -1],
                       [-1, 9 + amount, -1],
                       [-1, -1, -1]]) / (1 + amount)
    
    return cv2.filter2D(image, -1, kernel)


def extract_white_regions(image: np.ndarray, 
                          brightness_thresh: int = 200,
                          saturation_thresh: int = 30) -> np.ndarray:
    """Extract white/bright regions from image"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # White: high value, low saturation
    lower = np.array([0, 0, brightness_thresh])
    upper = np.array([180, saturation_thresh, 255])
    
    mask = cv2.inRange(hsv, lower, upper)
    
    return mask


def extract_yellow_regions(image: np.ndarray) -> np.ndarray:
    """Extract yellow regions from image (for center lines)"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Yellow color range
    lower = np.array([15, 80, 150])
    upper = np.array([35, 255, 255])
    
    mask = cv2.inRange(hsv, lower, upper)
    
    return mask


def overlay_mask(image: np.ndarray, mask: np.ndarray, 
                 color: Tuple[int, int, int] = (0, 255, 0),
                 alpha: float = 0.5) -> np.ndarray:
    """Overlay colored mask on image"""
    overlay = image.copy()
    
    # Create colored mask
    colored_mask = np.zeros_like(image)
    colored_mask[mask > 0] = color
    
    # Blend
    mask_region = mask > 0
    overlay[mask_region] = cv2.addWeighted(
        image[mask_region], 1 - alpha,
        colored_mask[mask_region], alpha, 0
    )
    
    return overlay


def draw_detections(image: np.ndarray, detections: dict,
                    show_labels: bool = True) -> np.ndarray:
    """Draw detection results on image"""
    result = image.copy()
    
    # Color mapping
    colors = {
        'solid_white_line': (255, 255, 255),
        'dashed_white_line': (200, 200, 200),
        'solid_yellow_line': (0, 255, 255),
        'dashed_yellow_line': (0, 200, 200),
        'crosswalk': (255, 0, 255),
        'stop_line': (0, 0, 255),
        'arrow': (255, 0, 0),
        'text_marking': (0, 255, 0),
    }
    
    if 'markings' in detections:
        for marking in detections['markings']:
            marking_type = marking.get('type_name', 'unknown')
            color = colors.get(marking_type.lower().replace(' ', '_'), (0, 255, 0))
            
            if 'bbox' in marking:
                x, y, w, h = marking['bbox']
                cv2.rectangle(result, (x, y), (x + w, y + h), color, 2)
                
                if show_labels:
                    cv2.putText(result, marking_type, (x, y - 5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
            if 'contour' in marking:
                contour = np.array(marking['contour'], dtype=np.int32)
                cv2.drawContours(result, [contour], -1, color, 2)
    
    return result


def create_comparison_image(original: np.ndarray, 
                           processed: np.ndarray) -> np.ndarray:
    """Create side-by-side comparison image"""
    h1, w1 = original.shape[:2]
    h2, w2 = processed.shape[:2]
    
    # Resize to same height
    if h1 != h2:
        scale = h1 / h2
        processed = cv2.resize(processed, (int(w2 * scale), h1))
        w2 = processed.shape[1]
    
    # Create comparison image
    comparison = np.zeros((h1, w1 + w2 + 10, 3), dtype=np.uint8)
    comparison[:, :w1] = original
    comparison[:, w1 + 10:] = processed
    
    # Add separator line
    comparison[:, w1:w1 + 10] = (255, 255, 255)
    
    return comparison

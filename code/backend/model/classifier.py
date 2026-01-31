"""
Pavement Marking Classifier
Classifies detected marking segments into specific types
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from enum import IntEnum


class MarkingType(IntEnum):
    """Enumeration of pavement marking types"""
    BACKGROUND = 0
    SOLID_WHITE_LINE = 1
    DASHED_WHITE_LINE = 2
    SOLID_YELLOW_LINE = 3
    DASHED_YELLOW_LINE = 4
    CROSSWALK = 5
    STOP_LINE = 6
    ARROW = 7
    TEXT_MARKING = 8


class MarkingClassifier:
    """
    Classifier for pavement marking types
    Uses shape analysis and pattern recognition
    """
    
    def __init__(self):
        self.templates = {}
        self._load_arrow_templates()
    
    def _load_arrow_templates(self):
        """Create template images for arrow matching"""
        # Straight arrow template
        arrow_up = np.zeros((100, 60), dtype=np.uint8)
        pts = np.array([
            [30, 0],   # Top point
            [0, 40],   # Left
            [20, 40],  # Inner left
            [20, 100], # Bottom left
            [40, 100], # Bottom right
            [40, 40],  # Inner right
            [60, 40],  # Right
        ], dtype=np.int32)
        cv2.fillPoly(arrow_up, [pts], 255)
        
        self.templates['arrow_up'] = arrow_up
        self.templates['arrow_down'] = cv2.rotate(arrow_up, cv2.ROTATE_180)
        self.templates['arrow_left'] = cv2.rotate(arrow_up, cv2.ROTATE_90_COUNTERCLOCKWISE)
        self.templates['arrow_right'] = cv2.rotate(arrow_up, cv2.ROTATE_90_CLOCKWISE)
    
    def classify_contour(self, contour: np.ndarray, image: np.ndarray, 
                        color_info: Dict = None) -> Tuple[MarkingType, float]:
        """
        Classify a contour into a marking type
        
        Args:
            contour: OpenCV contour
            image: Original image for context
            color_info: Pre-computed color information
        
        Returns:
            Tuple of (MarkingType, confidence)
        """
        # Get contour properties
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = float(w) / h if h > 0 else 0
        
        # Calculate shape metrics
        circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
        
        # Fit ellipse if possible
        if len(contour) >= 5:
            ellipse = cv2.fitEllipse(contour)
            (_, (ma, MA), angle) = ellipse
            elongation = ma / MA if MA > 0 else 0
        else:
            elongation = min(aspect_ratio, 1/aspect_ratio) if aspect_ratio > 0 else 0
            angle = 0
        
        # Convex hull analysis
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = float(area) / hull_area if hull_area > 0 else 0
        
        # Color analysis
        if color_info is None:
            color_info = self._analyze_color(contour, image)
        
        # Classification logic
        confidence = 0.5  # Base confidence
        
        # Check for yellow color (center lines)
        if color_info.get('is_yellow', False):
            if aspect_ratio > 5 or aspect_ratio < 0.2:  # Long and thin
                if self._is_continuous(contour, image):
                    return MarkingType.SOLID_YELLOW_LINE, 0.85
                else:
                    return MarkingType.DASHED_YELLOW_LINE, 0.80
            else:
                return MarkingType.SOLID_YELLOW_LINE, 0.6
        
        # Check for line-like shapes (high aspect ratio)
        if aspect_ratio > 4 or aspect_ratio < 0.25:
            if self._is_continuous(contour, image):
                return MarkingType.SOLID_WHITE_LINE, 0.85
            else:
                return MarkingType.DASHED_WHITE_LINE, 0.75
        
        # Check for crosswalk patterns
        if self._is_crosswalk_pattern(contour, image):
            return MarkingType.CROSSWALK, 0.90
        
        # Check for stop line (wide, short)
        if aspect_ratio > 3 and h < 30:
            return MarkingType.STOP_LINE, 0.80
        
        # Check for arrow shape
        if self._is_arrow_shape(contour, image):
            return MarkingType.ARROW, 0.75
        
        # Check for text-like shape
        if self._is_text_like(contour, image):
            return MarkingType.TEXT_MARKING, 0.60
        
        # Default to solid line
        return MarkingType.SOLID_WHITE_LINE, 0.5
    
    def _analyze_color(self, contour: np.ndarray, image: np.ndarray) -> Dict:
        """Analyze the color of a contour region"""
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, -1)
        
        # Convert to HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Get mean color in region
        mean_color = cv2.mean(hsv, mask=mask)
        
        # Check if yellow (H: 15-35, S: 80-255, V: 150-255)
        is_yellow = (15 <= mean_color[0] <= 35 and 
                     mean_color[1] > 80 and 
                     mean_color[2] > 150)
        
        # Check if white (low saturation, high value)
        is_white = mean_color[1] < 30 and mean_color[2] > 200
        
        return {
            'hsv_mean': mean_color[:3],
            'is_yellow': is_yellow,
            'is_white': is_white
        }
    
    def _is_continuous(self, contour: np.ndarray, image: np.ndarray) -> bool:
        """Check if a line contour is continuous (solid) or broken (dashed)"""
        x, y, w, h = cv2.boundingRect(contour)
        
        # Small segments are likely parts of dashed lines
        if max(w, h) < 100:
            return False
        
        # Check for gaps along the line
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, -1)
        
        # Sample along the longer dimension
        if w > h:
            samples = [mask[y + h//2, x + i * w // 10] for i in range(1, 10)]
        else:
            samples = [mask[y + i * h // 10, x + w//2] for i in range(1, 10)]
        
        # If any sample is 0 (gap), it's not continuous
        return all(s > 0 for s in samples)
    
    def _is_crosswalk_pattern(self, contour: np.ndarray, image: np.ndarray) -> bool:
        """Check if contour is part of a crosswalk pattern"""
        x, y, w, h = cv2.boundingRect(contour)
        
        # Crosswalk stripes are typically rectangular
        if not (0.3 < float(w) / h < 3.0 or 0.3 < float(h) / w < 3.0):
            return False
        
        # Check for nearby similar rectangles
        roi_x = max(0, x - 100)
        roi_y = max(0, y - 100)
        roi_w = min(w + 200, image.shape[1] - roi_x)
        roi_h = min(h + 200, image.shape[0] - roi_y)
        
        roi = image[roi_y:roi_y+roi_h, roi_x:roi_x+roi_w]
        
        if roi.size == 0:
            return False
        
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Count rectangular shapes
        rect_count = 0
        for c in contours:
            cx, cy, cw, ch = cv2.boundingRect(c)
            # Similar aspect ratio
            if abs(float(cw)/ch - float(w)/h) < 0.5:
                rect_count += 1
        
        return rect_count >= 3
    
    def _is_arrow_shape(self, contour: np.ndarray, image: np.ndarray) -> bool:
        """Check if contour looks like an arrow"""
        # Get contour properties
        area = cv2.contourArea(contour)
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        
        if hull_area == 0:
            return False
        
        solidity = float(area) / hull_area
        
        # Arrows typically have moderate solidity (not solid, not too hollow)
        if not (0.5 < solidity < 0.85):
            return False
        
        # Check for triangular head using convexity defects
        hull_indices = cv2.convexHull(contour, returnPoints=False)
        
        if len(hull_indices) >= 4:
            defects = cv2.convexityDefects(contour, hull_indices)
            if defects is not None and len(defects) >= 2:
                return True
        
        # Template matching as backup
        x, y, w, h = cv2.boundingRect(contour)
        if w < 20 or h < 20:
            return False
        
        mask = np.zeros((h, w), dtype=np.uint8)
        shifted_contour = contour - np.array([x, y])
        cv2.drawContours(mask, [shifted_contour], -1, 255, -1)
        
        for template_name, template in self.templates.items():
            if 'arrow' in template_name:
                # Resize template to match
                resized_template = cv2.resize(template, (w, h))
                
                # Compare shapes
                match = cv2.matchShapes(mask, resized_template, cv2.CONTOURS_MATCH_I2, 0)
                if match < 0.3:
                    return True
        
        return False
    
    def _is_text_like(self, contour: np.ndarray, image: np.ndarray) -> bool:
        """Check if contour looks like text"""
        # Text typically has complex shapes with many holes
        x, y, w, h = cv2.boundingRect(contour)
        
        # Text is usually not too elongated
        if w / h > 10 or h / w > 10:
            return False
        
        # Check for internal holes (text often has them)
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, -1)
        
        roi = mask[y:y+h, x:x+w]
        if roi.size == 0:
            return False
        
        # Count number of connected components
        num_labels, _ = cv2.connectedComponents(255 - roi)
        
        # Text often has multiple holes (like 'O', 'A', 'B', etc.)
        return num_labels > 2


class PatternMatcher:
    """
    Pattern matching for common pavement marking patterns
    """
    
    @staticmethod
    def find_dashed_line_sequence(contours: List[np.ndarray], 
                                   tolerance: float = 20) -> List[List[int]]:
        """
        Find sequences of contours that form dashed lines
        
        Args:
            contours: List of OpenCV contours
            tolerance: Maximum deviation from line for grouping
        
        Returns:
            List of lists, each containing indices of contours forming a dashed line
        """
        # Get centroids and properties
        centers = []
        for i, contour in enumerate(contours):
            M = cv2.moments(contour)
            if M['m00'] > 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
                x, y, w, h = cv2.boundingRect(contour)
                centers.append({
                    'idx': i,
                    'center': (cx, cy),
                    'bbox': (x, y, w, h),
                    'aspect': float(w) / h if h > 0 else 0
                })
        
        if len(centers) < 3:
            return []
        
        # Find aligned groups
        sequences = []
        used = set()
        
        for i, c1 in enumerate(centers):
            if i in used:
                continue
            
            sequence = [c1['idx']]
            used.add(i)
            
            for j, c2 in enumerate(centers):
                if j in used:
                    continue
                
                # Check alignment (similar x or y coordinate)
                x_diff = abs(c1['center'][0] - c2['center'][0])
                y_diff = abs(c1['center'][1] - c2['center'][1])
                
                # Similar aspect ratio (both are line segments)
                aspect_similar = abs(c1['aspect'] - c2['aspect']) < 1.0
                
                if aspect_similar:
                    if x_diff < tolerance:  # Vertically aligned
                        sequence.append(c2['idx'])
                        used.add(j)
                    elif y_diff < tolerance:  # Horizontally aligned
                        sequence.append(c2['idx'])
                        used.add(j)
            
            if len(sequence) >= 3:
                sequences.append(sequence)
        
        return sequences
    
    @staticmethod
    def find_crosswalk_groups(contours: List[np.ndarray],
                              min_stripes: int = 3) -> List[Dict]:
        """
        Find groups of contours that form crosswalks
        
        Returns:
            List of dicts with crosswalk information
        """
        # Get bounding boxes and centers
        boxes = []
        for i, contour in enumerate(contours):
            x, y, w, h = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            
            # Filter for stripe-like shapes
            if area < 200:
                continue
            
            aspect = float(w) / h if h > 0 else 0
            if not (aspect > 2 or aspect < 0.5):  # Elongated shapes
                continue
            
            boxes.append({
                'idx': i,
                'box': (x, y, w, h),
                'center': (x + w // 2, y + h // 2),
                'area': area,
                'horizontal': aspect > 1
            })
        
        # Group parallel stripes
        crosswalks = []
        used = set()
        
        for i, b1 in enumerate(boxes):
            if i in used:
                continue
            
            group = [b1]
            used.add(i)
            
            for j, b2 in enumerate(boxes):
                if j in used:
                    continue
                
                # Same orientation
                if b1['horizontal'] != b2['horizontal']:
                    continue
                
                # Check spacing
                if b1['horizontal']:
                    # For horizontal stripes, check y-spacing
                    spacing = abs(b1['center'][1] - b2['center'][1])
                    aligned = abs(b1['center'][0] - b2['center'][0]) < 100
                else:
                    # For vertical stripes, check x-spacing
                    spacing = abs(b1['center'][0] - b2['center'][0])
                    aligned = abs(b1['center'][1] - b2['center'][1]) < 100
                
                # Regular spacing (10-60 pixels) and aligned
                if 10 < spacing < 60 and aligned:
                    group.append(b2)
                    used.add(j)
            
            if len(group) >= min_stripes:
                # Calculate overall bounding box
                all_x = [b['box'][0] for b in group]
                all_y = [b['box'][1] for b in group]
                all_x2 = [b['box'][0] + b['box'][2] for b in group]
                all_y2 = [b['box'][1] + b['box'][3] for b in group]
                
                crosswalks.append({
                    'indices': [b['idx'] for b in group],
                    'bbox': (min(all_x), min(all_y), 
                            max(all_x2) - min(all_x), max(all_y2) - min(all_y)),
                    'stripe_count': len(group),
                    'orientation': 'horizontal' if b1['horizontal'] else 'vertical'
                })
        
        return crosswalks

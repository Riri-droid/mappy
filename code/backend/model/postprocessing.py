"""
Post-processing utilities for pavement marking detection
Includes morphological operations, line fitting, and result refinement
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
from scipy import ndimage
from scipy.ndimage import label, find_objects


class PostProcessor:
    """Post-processing pipeline for detection results"""
    
    def __init__(self):
        self.min_line_length = 20
        self.min_area = 50
    
    def process(self, binary_mask: np.ndarray, class_mask: np.ndarray, 
                original_image: np.ndarray) -> Dict:
        """
        Full post-processing pipeline
        
        Args:
            binary_mask: Binary mask of all detections
            class_mask: Class label mask
            original_image: Original input image
        
        Returns:
            Refined detection results
        """
        # Step 1: Clean up masks
        binary_clean = self.clean_mask(binary_mask)
        class_clean = self.clean_class_mask(class_mask, binary_clean)
        
        # Step 2: Extract and refine line segments
        lines = self.extract_lines(binary_clean)
        
        # Step 3: Detect specific patterns
        crosswalks = self.detect_crosswalk_pattern(binary_clean, original_image)
        arrows = self.detect_arrows(binary_clean, original_image)
        
        # Step 4: Group and classify markings
        markings = self.group_markings(binary_clean, class_clean, lines, crosswalks, arrows)
        
        # Step 5: Generate vector representation
        vectors = self.vectorize_markings(markings)
        
        return {
            'binary_mask': binary_clean,
            'class_mask': class_clean,
            'lines': lines,
            'markings': markings,
            'vectors': vectors
        }
    
    def clean_mask(self, mask: np.ndarray) -> np.ndarray:
        """Clean binary mask using morphological operations"""
        # Remove noise
        kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small)
        
        # Fill small gaps
        kernel_medium = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel_medium)
        
        # Remove small objects
        cleaned = self.remove_small_objects(cleaned, self.min_area)
        
        return cleaned
    
    def clean_class_mask(self, class_mask: np.ndarray, binary_mask: np.ndarray) -> np.ndarray:
        """Clean class mask to match binary mask"""
        # Zero out classes where binary mask is zero
        cleaned = class_mask.copy()
        cleaned[binary_mask == 0] = 0
        return cleaned
    
    def remove_small_objects(self, mask: np.ndarray, min_size: int) -> np.ndarray:
        """Remove connected components smaller than min_size"""
        # Label connected components
        labeled, num_features = label(mask)
        
        # Find object slices
        objects = find_objects(labeled)
        
        # Create output mask
        output = np.zeros_like(mask)
        
        for i, obj_slice in enumerate(objects):
            if obj_slice is None:
                continue
            
            component = labeled[obj_slice] == (i + 1)
            if np.sum(component) >= min_size:
                output[obj_slice][component] = 255
        
        return output
    
    def extract_lines(self, mask: np.ndarray) -> List[Dict]:
        """Extract line segments from mask using Hough transform"""
        # Edge detection
        edges = cv2.Canny(mask, 50, 150, apertureSize=3)
        
        # Probabilistic Hough Line Transform
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=50,
            minLineLength=self.min_line_length,
            maxLineGap=10
        )
        
        if lines is None:
            return []
        
        line_objects = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            
            # Calculate line properties
            length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
            angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
            
            line_objects.append({
                'start': (int(x1), int(y1)),
                'end': (int(x2), int(y2)),
                'length': float(length),
                'angle': float(angle),
                'is_horizontal': abs(angle) < 20 or abs(angle) > 160,
                'is_vertical': 70 < abs(angle) < 110
            })
        
        return line_objects
    
    def detect_crosswalk_pattern(self, mask: np.ndarray, image: np.ndarray) -> List[Dict]:
        """Detect crosswalk zebra patterns"""
        crosswalks = []
        
        # Look for parallel horizontal stripes
        h, w = mask.shape
        
        # Find horizontal strips
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 5))
        horizontal_mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, horizontal_kernel)
        
        # Find contours
        contours, _ = cv2.findContours(horizontal_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter for stripe-like contours
        stripes = []
        for contour in contours:
            x, y, cw, ch = cv2.boundingRect(contour)
            aspect_ratio = float(cw) / ch if ch > 0 else 0
            
            if aspect_ratio > 3 and cw > 30:  # Horizontal stripe
                stripes.append({
                    'bbox': (x, y, cw, ch),
                    'center_y': y + ch // 2,
                    'center_x': x + cw // 2
                })
        
        # Group stripes into crosswalks
        if len(stripes) >= 3:
            stripes.sort(key=lambda s: s['center_y'])
            
            # Find groups with regular spacing
            for i in range(len(stripes) - 2):
                group = [stripes[i]]
                for j in range(i + 1, len(stripes)):
                    last_y = group[-1]['center_y']
                    curr_y = stripes[j]['center_y']
                    spacing = curr_y - last_y
                    
                    # Check for similar x position and regular spacing
                    if 10 < spacing < 50:
                        x_diff = abs(stripes[j]['center_x'] - group[0]['center_x'])
                        if x_diff < 100:  # Aligned horizontally
                            group.append(stripes[j])
                
                if len(group) >= 3:
                    # Found a crosswalk
                    min_x = min(s['bbox'][0] for s in group)
                    min_y = min(s['bbox'][1] for s in group)
                    max_x = max(s['bbox'][0] + s['bbox'][2] for s in group)
                    max_y = max(s['bbox'][1] + s['bbox'][3] for s in group)
                    
                    crosswalks.append({
                        'bbox': (min_x, min_y, max_x - min_x, max_y - min_y),
                        'num_stripes': len(group),
                        'type': 'zebra'
                    })
        
        return crosswalks
    
    def detect_arrows(self, mask: np.ndarray, image: np.ndarray) -> List[Dict]:
        """Detect directional arrows"""
        arrows = []
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            if area < 500 or area > 50000:
                continue
            
            # Get shape features
            perimeter = cv2.arcLength(contour, True)
            circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
            
            # Arrows have low circularity (not round)
            if 0.2 < circularity < 0.6:
                # Check for arrow-like shape using convexity
                hull = cv2.convexHull(contour)
                hull_area = cv2.contourArea(hull)
                solidity = float(area) / hull_area if hull_area > 0 else 0
                
                if 0.5 < solidity < 0.85:  # Arrows have moderate solidity
                    x, y, w, h = cv2.boundingRect(contour)
                    
                    # Determine arrow direction
                    direction = self._determine_arrow_direction(contour)
                    
                    arrows.append({
                        'bbox': (x, y, w, h),
                        'center': (x + w // 2, y + h // 2),
                        'direction': direction,
                        'area': area
                    })
        
        return arrows
    
    def _determine_arrow_direction(self, contour: np.ndarray) -> str:
        """Determine the direction an arrow is pointing"""
        # Find the centroid
        M = cv2.moments(contour)
        if M['m00'] == 0:
            return 'unknown'
        
        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])
        
        # Find the point furthest from centroid
        max_dist = 0
        furthest_point = None
        
        for point in contour:
            px, py = point[0]
            dist = np.sqrt((px - cx) ** 2 + (py - cy) ** 2)
            if dist > max_dist:
                max_dist = dist
                furthest_point = (px, py)
        
        if furthest_point is None:
            return 'unknown'
        
        # Determine direction based on angle
        dx = furthest_point[0] - cx
        dy = furthest_point[1] - cy
        angle = np.arctan2(dy, dx) * 180 / np.pi
        
        if -45 <= angle < 45:
            return 'right'
        elif 45 <= angle < 135:
            return 'down'
        elif -135 <= angle < -45:
            return 'up'
        else:
            return 'left'
    
    def group_markings(self, binary_mask: np.ndarray, class_mask: np.ndarray,
                       lines: List[Dict], crosswalks: List[Dict], 
                       arrows: List[Dict]) -> List[Dict]:
        """Group and organize all detected markings"""
        markings = []
        
        # Add lines
        for i, line in enumerate(lines):
            markings.append({
                'id': f'line_{i}',
                'type': 'line',
                'subtype': 'horizontal' if line['is_horizontal'] else 
                          ('vertical' if line['is_vertical'] else 'diagonal'),
                'geometry': line,
                'confidence': 0.8
            })
        
        # Add crosswalks
        for i, crosswalk in enumerate(crosswalks):
            markings.append({
                'id': f'crosswalk_{i}',
                'type': 'crosswalk',
                'subtype': crosswalk['type'],
                'geometry': crosswalk,
                'confidence': 0.9
            })
        
        # Add arrows
        for i, arrow in enumerate(arrows):
            markings.append({
                'id': f'arrow_{i}',
                'type': 'arrow',
                'subtype': arrow['direction'],
                'geometry': arrow,
                'confidence': 0.7
            })
        
        return markings
    
    def vectorize_markings(self, markings: List[Dict]) -> Dict:
        """Convert markings to vector/GeoJSON-like format"""
        features = []
        
        for marking in markings:
            if marking['type'] == 'line':
                geom = marking['geometry']
                feature = {
                    'type': 'Feature',
                    'properties': {
                        'id': marking['id'],
                        'marking_type': marking['type'],
                        'subtype': marking['subtype'],
                        'length': geom['length'],
                        'angle': geom['angle']
                    },
                    'geometry': {
                        'type': 'LineString',
                        'coordinates': [
                            list(geom['start']),
                            list(geom['end'])
                        ]
                    }
                }
            elif marking['type'] in ['crosswalk', 'arrow']:
                geom = marking['geometry']
                bbox = geom['bbox']
                feature = {
                    'type': 'Feature',
                    'properties': {
                        'id': marking['id'],
                        'marking_type': marking['type'],
                        'subtype': marking['subtype']
                    },
                    'geometry': {
                        'type': 'Polygon',
                        'coordinates': [[
                            [bbox[0], bbox[1]],
                            [bbox[0] + bbox[2], bbox[1]],
                            [bbox[0] + bbox[2], bbox[1] + bbox[3]],
                            [bbox[0], bbox[1] + bbox[3]],
                            [bbox[0], bbox[1]]
                        ]]
                    }
                }
            else:
                continue
            
            features.append(feature)
        
        return {
            'type': 'FeatureCollection',
            'features': features
        }


class LineConnector:
    """Connect broken line segments into continuous lines"""
    
    def __init__(self, max_gap: float = 30, angle_threshold: float = 15):
        self.max_gap = max_gap
        self.angle_threshold = angle_threshold
    
    def connect_lines(self, lines: List[Dict]) -> List[Dict]:
        """Connect nearby line segments with similar angles"""
        if len(lines) < 2:
            return lines
        
        # Sort lines by angle
        lines_by_angle = {}
        for line in lines:
            angle_bucket = int(line['angle'] / 10) * 10
            if angle_bucket not in lines_by_angle:
                lines_by_angle[angle_bucket] = []
            lines_by_angle[angle_bucket].append(line)
        
        connected = []
        used = set()
        
        for bucket, bucket_lines in lines_by_angle.items():
            for i, line1 in enumerate(bucket_lines):
                if id(line1) in used:
                    continue
                
                # Find lines to connect
                group = [line1]
                used.add(id(line1))
                
                for j, line2 in enumerate(bucket_lines):
                    if id(line2) in used:
                        continue
                    
                    if self._should_connect(line1, line2):
                        group.append(line2)
                        used.add(id(line2))
                
                # Merge group into single line
                if len(group) > 1:
                    merged = self._merge_lines(group)
                    connected.append(merged)
                else:
                    connected.append(line1)
        
        return connected
    
    def _should_connect(self, line1: Dict, line2: Dict) -> bool:
        """Check if two lines should be connected"""
        # Check angle similarity
        angle_diff = abs(line1['angle'] - line2['angle'])
        if angle_diff > self.angle_threshold:
            return False
        
        # Check endpoint distance
        endpoints1 = [line1['start'], line1['end']]
        endpoints2 = [line2['start'], line2['end']]
        
        for p1 in endpoints1:
            for p2 in endpoints2:
                dist = np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
                if dist < self.max_gap:
                    return True
        
        return False
    
    def _merge_lines(self, lines: List[Dict]) -> Dict:
        """Merge multiple lines into one"""
        # Find the two most distant endpoints
        all_points = []
        for line in lines:
            all_points.extend([line['start'], line['end']])
        
        max_dist = 0
        best_pair = (all_points[0], all_points[1])
        
        for i, p1 in enumerate(all_points):
            for p2 in all_points[i+1:]:
                dist = np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
                if dist > max_dist:
                    max_dist = dist
                    best_pair = (p1, p2)
        
        # Create merged line
        x1, y1 = best_pair[0]
        x2, y2 = best_pair[1]
        
        return {
            'start': (int(x1), int(y1)),
            'end': (int(x2), int(y2)),
            'length': float(max_dist),
            'angle': float(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi),
            'is_horizontal': abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi) < 20,
            'is_vertical': 70 < abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi) < 110,
            'merged_count': len(lines)
        }

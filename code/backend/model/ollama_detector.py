"""
Pure Ollama-based Pavement Marking Detector
Uses LLaVA vision model for ALL detection - no OpenCV pattern matching
Optimized for satellite/aerial road imagery
"""

import cv2
import numpy as np
import base64
import requests
from typing import Dict, List, Tuple, Optional


class OllamaPavementDetector:
    """
    Pure AI detector - uses Ollama LLaVA for everything:
    1. First identifies road areas (dark asphalt with lane markings)
    2. Then scans road in grid to find and classify all markings
    """
    
    OLLAMA_URL = "http://localhost:11434/api/generate"
    MODEL = "llava"
    
    # Grid cell size for scanning
    ROAD_CELL_SIZE = 120   # For road detection
    MARKING_CELL_SIZE = 60  # For marking classification (smaller = more detail)
    
    # Colors for visualization (BGR)
    COLORS = {
        'crosswalk': (255, 0, 255),     # Magenta
        'lane_line': (0, 255, 0),       # Green  
        'stop_line': (0, 0, 255),       # Red
        'yellow_line': (0, 200, 255),   # Orange
        'dashed_line': (255, 255, 0),   # Cyan
        'arrow': (255, 128, 0),         # Blue-ish
        'road': (100, 100, 100),        # Gray (for road areas)
    }
    
    def __init__(self):
        self.enabled = self._check_ollama()
        print(f"Ollama Pavement Detector initialized (enabled: {self.enabled})")
    
    def _check_ollama(self) -> bool:
        """Check if Ollama is running with LLaVA model"""
        try:
            resp = requests.get("http://localhost:11434/api/tags", timeout=5)
            if resp.ok:
                models = [m['name'] for m in resp.json().get('models', [])]
                has_llava = any('llava' in m.lower() for m in models)
                if has_llava:
                    print("  LLaVA model found!")
                return has_llava
        except Exception as e:
            print(f"  Ollama check failed: {e}")
        return False
    
    def _to_base64(self, image: np.ndarray) -> str:
        """Convert image to base64 for Ollama"""
        _, buffer = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return base64.b64encode(buffer).decode('utf-8')
    
    def _ask_ollama(self, image: np.ndarray, prompt: str, timeout: int = 30) -> str:
        """Send image to Ollama and get response"""
        if not self.enabled:
            return "error"
        
        try:
            response = requests.post(
                self.OLLAMA_URL,
                json={
                    "model": self.MODEL,
                    "prompt": prompt,
                    "images": [self._to_base64(image)],
                    "stream": False,
                    "options": {
                        "temperature": 0.1,
                        "num_predict": 50
                    }
                },
                timeout=timeout
            )
            if response.ok:
                return response.json().get('response', '').strip().lower()
        except Exception as e:
            print(f"    Ollama error: {e}")
        
        return "error"
    
    def detect(self, image: np.ndarray, use_dl: bool = True) -> Dict:
        """
        Main detection - pure Ollama approach:
        1. Identify road regions in the entire image
        2. Scan road areas in small grid cells
        3. Classify each cell with AI for specific marking types
        """
        h, w = image.shape[:2]
        print(f"[Ollama Detector] Processing {w}x{h} image...")
        
        # Step 1: Find road areas using Ollama (scan entire image)
        print("[Ollama] Step 1: Scanning entire image for road areas...")
        road_cells = self._find_all_road_cells(image)
        print(f"[Ollama] Found {len(road_cells)} road cells")
        
        if not road_cells:
            print("[Ollama] No road found in image!")
            return self._empty_result(image, h, w)
        
        # Step 2: Classify each road cell for pavement markings
        print("[Ollama] Step 2: Scanning road cells for pavement markings...")
        detections = self._classify_all_markings(image, road_cells)
        print(f"[Ollama] Found {len(detections)} pavement markings")
        
        # Step 3: Merge adjacent detections of same type
        detections = self._merge_detections(detections)
        print(f"[Ollama] After merging: {len(detections)} marking regions")
        
        # Create overlay
        overlay = self._create_overlay(image, detections, road_cells)
        
        # Stats
        stats = self._calculate_stats(detections)
        
        return {
            'binary_mask': np.zeros((h, w), dtype=np.uint8),
            'class_mask': np.zeros((h, w), dtype=np.uint8),
            'colored_overlay': overlay,
            'detections': detections,
            'statistics': stats,
            'original_size': (int(w), int(h))
        }
    
    def _find_all_road_cells(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Scan entire image in grid cells and identify which ones contain road.
        Uses smarter heuristics + AI confirmation.
        """
        h, w = image.shape[:2]
        road_cells = []
        
        cells_to_check = []
        
        # Build grid of cells to check
        for y in range(0, h, self.ROAD_CELL_SIZE):
            for x in range(0, w, self.ROAD_CELL_SIZE):
                x2 = min(x + self.ROAD_CELL_SIZE, w)
                y2 = min(y + self.ROAD_CELL_SIZE, h)
                
                # Skip tiny edge cells
                if x2 - x < 60 or y2 - y < 60:
                    continue
                    
                cells_to_check.append((x, y, x2, y2))
        
        print(f"  Checking {len(cells_to_check)} cells for roads...")
        
        for i, (x1, y1, x2, y2) in enumerate(cells_to_check):
            cell = image[y1:y2, x1:x2]
            
            # Pre-filter with color analysis
            if not self._could_be_road(cell):
                continue
            
            # Ask Ollama to confirm this is a road
            prompt = """This is a satellite/aerial view looking straight down.
Is this section showing a ROAD (paved street/asphalt where vehicles drive)?
Roads appear as gray/dark strips with possible white/yellow lines or markings.
Answer ONLY: YES or NO"""
            
            response = self._ask_ollama(cell, prompt, timeout=25)
            
            if 'yes' in response:
                road_cells.append((x1, y1, x2, y2))
            
            # Progress
            if (i + 1) % 10 == 0:
                print(f"  Checked {i+1}/{len(cells_to_check)} cells, found {len(road_cells)} roads...")
        
        return road_cells
    
    def _could_be_road(self, cell: np.ndarray) -> bool:
        """
        Quick heuristic check if a cell could potentially be road.
        Roads are typically gray with some variation (lane lines).
        Reject cells that are too green (trees), too bright (buildings), etc.
        """
        hsv = cv2.cvtColor(cell, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
        
        # Check for too much green (vegetation)
        green_mask = (hsv[:,:,0] > 35) & (hsv[:,:,0] < 85) & (hsv[:,:,1] > 40)
        green_ratio = np.sum(green_mask) / green_mask.size
        if green_ratio > 0.5:  # More than 50% green = vegetation, skip
            return False
        
        # Roads are typically gray (low saturation)
        low_saturation = hsv[:,:,1] < 60
        gray_ratio = np.sum(low_saturation) / low_saturation.size
        
        # Roads should have some gray area
        if gray_ratio < 0.2:  # Less than 20% gray = probably not road
            return False
        
        # Check mean brightness - roads are typically mid-gray
        mean_gray = np.mean(gray)
        if mean_gray < 40 or mean_gray > 200:  # Too dark or too bright
            return False
        
        # Check for texture variation (roads have lane lines)
        std_gray = np.std(gray)
        if std_gray < 10:  # Too uniform = might be flat roof
            return False
        
        return True
    
    def _classify_all_markings(self, image: np.ndarray, road_cells: List[Tuple]) -> List[Dict]:
        """
        For each road cell, subdivide into smaller cells and classify markings.
        """
        h, w = image.shape[:2]
        detections = []
        
        # Build list of small cells to scan within road areas
        scan_cells = []
        for (rx1, ry1, rx2, ry2) in road_cells:
            for y in range(ry1, ry2, self.MARKING_CELL_SIZE):
                for x in range(rx1, rx2, self.MARKING_CELL_SIZE):
                    x2 = min(x + self.MARKING_CELL_SIZE, rx2)
                    y2 = min(y + self.MARKING_CELL_SIZE, ry2)
                    if x2 - x >= 40 and y2 - y >= 40:
                        scan_cells.append((x, y, x2, y2))
        
        # Remove duplicates (cells might overlap from adjacent road cells)
        scan_cells = list(set(scan_cells))
        print(f"  Scanning {len(scan_cells)} cells for markings...")
        
        for i, (x1, y1, x2, y2) in enumerate(scan_cells):
            cell = image[y1:y2, x1:x2]
            
            # Check if cell has bright pixels (potential markings)
            gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
            bright_pixels = np.sum(gray > 170)
            bright_ratio = bright_pixels / gray.size
            
            # Skip cells with no bright areas
            if bright_ratio < 0.01:
                continue
            
            # Skip cells that are mostly bright (not road)
            if np.mean(gray) > 180:
                continue
            
            # Ask Ollama to classify the marking
            prompt = """This is a small section of road from a satellite/aerial view.
What pavement marking do you see painted on the road surface?

Answer with ONE word only:
- CROSSWALK (zebra stripes, white bars for pedestrians)
- LANE (solid white edge line or lane divider)
- DASHED (broken/dashed lane line)
- STOP (thick white stop line)
- YELLOW (yellow center line)
- ARROW (turn arrow painted on road)
- NONE (just road surface, no marking)

One word:"""
            
            response = self._ask_ollama(cell, prompt, timeout=25)
            
            marking_type = None
            
            # Parse response
            if 'crosswalk' in response or 'zebra' in response or 'pedestrian' in response:
                marking_type = 'crosswalk'
            elif 'dashed' in response or 'broken' in response or 'dotted' in response:
                marking_type = 'dashed_line'
            elif 'lane' in response or 'solid' in response or 'edge' in response or 'white' in response:
                marking_type = 'lane_line'
            elif 'stop' in response:
                marking_type = 'stop_line'
            elif 'yellow' in response:
                marking_type = 'yellow_line'
            elif 'arrow' in response:
                marking_type = 'arrow'
            
            if marking_type:
                detections.append({
                    'type': marking_type,
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'confidence': 0.85,
                    'image_width': int(w),
                    'image_height': int(h)
                })
                print(f"    Found {marking_type} at ({x1},{y1})")
            
            # Progress
            if (i + 1) % 15 == 0:
                print(f"  Scanned {i+1}/{len(scan_cells)} cells...")
        
        return detections
    
    def _merge_detections(self, detections: List[Dict]) -> List[Dict]:
        """Merge adjacent detections of the same type into larger regions."""
        if not detections:
            return []
        
        # Group by type
        by_type = {}
        for det in detections:
            t = det['type']
            if t not in by_type:
                by_type[t] = []
            by_type[t].append(det)
        
        merged = []
        
        for marking_type, dets in by_type.items():
            # Sort by position
            dets.sort(key=lambda d: (d['bbox'][1], d['bbox'][0]))
            
            # Merge overlapping/adjacent boxes
            groups = []
            for det in dets:
                x1, y1, x2, y2 = det['bbox']
                
                # Find group to merge with
                merged_with = None
                for g in groups:
                    gx1, gy1, gx2, gy2 = g['bbox']
                    
                    # Check if adjacent or overlapping
                    margin = self.MARKING_CELL_SIZE
                    if (x1 <= gx2 + margin and x2 >= gx1 - margin and
                        y1 <= gy2 + margin and y2 >= gy1 - margin):
                        # Merge
                        g['bbox'] = [
                            min(gx1, x1),
                            min(gy1, y1),
                            max(gx2, x2),
                            max(gy2, y2)
                        ]
                        merged_with = g
                        break
                
                if not merged_with:
                    groups.append({
                        'type': marking_type,
                        'bbox': [x1, y1, x2, y2],
                        'confidence': 0.85,
                        'image_width': det['image_width'],
                        'image_height': det['image_height']
                    })
            
            merged.extend(groups)
        
        return merged
    
    def _create_overlay(self, image: np.ndarray, detections: List[Dict], road_cells: List[Tuple] = None) -> np.ndarray:
        """Create visualization with detected markings."""
        overlay = image.copy()
        
        # Optionally show road areas (light tint)
        if road_cells:
            for (x1, y1, x2, y2) in road_cells:
                # Very light gray tint on road areas
                sub = overlay.copy()
                cv2.rectangle(sub, (x1, y1), (x2, y2), (80, 80, 80), -1)
                overlay = cv2.addWeighted(overlay, 0.95, sub, 0.05, 0)
        
        # Draw detections
        for det in detections:
            bbox = det.get('bbox', [])
            if len(bbox) != 4:
                continue
            
            x1, y1, x2, y2 = bbox
            marking_type = det.get('type', 'lane_line')
            color = self.COLORS.get(marking_type, (0, 255, 0))
            
            # Semi-transparent fill
            sub = overlay.copy()
            cv2.rectangle(sub, (x1, y1), (x2, y2), color, -1)
            overlay = cv2.addWeighted(overlay, 0.5, sub, 0.5, 0)
            
            # Border
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 3)
            
            # Label
            label = marking_type.replace('_', ' ').upper()
            font_scale = 0.5
            thickness = 2
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            
            # Background for text
            cv2.rectangle(overlay, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            cv2.putText(overlay, label, (x1 + 2, y1 - 4), 
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)
        
        return overlay
    
    def _calculate_stats(self, detections: List[Dict]) -> Dict:
        """Calculate statistics."""
        stats = {
            'total_markings': len(detections),
            'solid_lines': 0,
            'dashed_lines': 0,
            'crosswalks': 0,
            'stop_lines': 0,
            'yellow_lines': 0,
            'arrows': 0
        }
        
        for det in detections:
            t = det['type']
            if t == 'lane_line':
                stats['solid_lines'] += 1
            elif t == 'dashed_line':
                stats['dashed_lines'] += 1
            elif t == 'crosswalk':
                stats['crosswalks'] += 1
            elif t == 'stop_line':
                stats['stop_lines'] += 1
            elif t == 'yellow_line':
                stats['yellow_lines'] += 1
            elif t == 'arrow':
                stats['arrows'] += 1
        
        return stats
    
    def _empty_result(self, image: np.ndarray, h: int, w: int) -> Dict:
        """Return empty result when no road found."""
        return {
            'binary_mask': np.zeros((h, w), dtype=np.uint8),
            'class_mask': np.zeros((h, w), dtype=np.uint8),
            'colored_overlay': image.copy(),
            'detections': [],
            'statistics': {
                'total_markings': 0, 'solid_lines': 0, 'dashed_lines': 0,
                'crosswalks': 0, 'stop_lines': 0, 'yellow_lines': 0, 'arrows': 0
            },
            'original_size': (int(w), int(h))
        }


# For compatibility with old imports
PavementMarkingDetector = OllamaPavementDetector

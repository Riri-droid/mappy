"""
Ollama-based classifier for pavement markings
Uses LLaVA vision model to classify detected regions
"""

import cv2
import numpy as np
import base64
import requests
from typing import Dict, List, Optional, Tuple
import json


class OllamaMarkingClassifier:
    """
    Uses Ollama's LLaVA vision model to classify image patches
    and filter out false positives (buildings, rooftops, etc.)
    """
    
    OLLAMA_URL = "http://localhost:11434/api/generate"
    MODEL = "llava"
    
    # Classification categories
    CATEGORIES = {
        'crosswalk': 'crosswalk or pedestrian crossing stripes',
        'lane_line': 'lane line or road lane marking',
        'stop_line': 'stop line on road',
        'yellow_line': 'yellow center line or edge line',
        'not_marking': 'building, rooftop, sidewalk, or non-road object'
    }
    
    def __init__(self):
        self.enabled = self._check_ollama()
        if self.enabled:
            print("Ollama LLaVA classifier initialized")
        else:
            print("Warning: Ollama not available, using CV-only detection")
    
    def _check_ollama(self) -> bool:
        """Check if Ollama is running and LLaVA is available"""
        try:
            resp = requests.get("http://localhost:11434/api/tags", timeout=2)
            if resp.ok:
                models = [m['name'] for m in resp.json().get('models', [])]
                return any('llava' in m for m in models)
        except:
            pass
        return False
    
    def _image_to_base64(self, image: np.ndarray) -> str:
        """Convert OpenCV image to base64"""
        _, buffer = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return base64.b64encode(buffer).decode('utf-8')
    
    def classify_patch(self, image_patch: np.ndarray) -> Dict:
        """
        Classify a single image patch using LLaVA.
        Returns classification result with confidence.
        """
        if not self.enabled:
            return {'type': 'unknown', 'is_road_marking': True, 'confidence': 0.5}
        
        print(f"  [Ollama] Classifying patch {image_patch.shape}...")
        
        # Convert to base64
        img_b64 = self._image_to_base64(image_patch)
        
        prompt = """Look at this aerial/satellite image patch. 
Is this a road pavement marking (like crosswalk, lane line, stop line) or something else (building rooftop, sidewalk, non-road)?

Answer with ONLY one of these exact words:
- crosswalk (if it shows zebra crossing stripes)
- lane_line (if it shows white or yellow lane markings on road)
- stop_line (if it shows a stop line)
- building (if it's a building rooftop or structure)
- other (if it's something else, not a road marking)

Just say the single word, nothing else."""
        
        try:
            response = requests.post(
                self.OLLAMA_URL,
                json={
                    "model": self.MODEL,
                    "prompt": prompt,
                    "images": [img_b64],
                    "stream": False,
                    "options": {
                        "temperature": 0.1,  # Low temperature for consistent results
                        "num_predict": 20    # Short response
                    }
                },
                timeout=30
            )
            
            if response.ok:
                result = response.json().get('response', '').strip().lower()
                
                # Parse the response
                is_marking = True
                marking_type = 'unknown'
                confidence = 0.8
                
                if 'crosswalk' in result or 'zebra' in result:
                    marking_type = 'crosswalk'
                    confidence = 0.9
                elif 'lane' in result or 'line' in result:
                    if 'stop' in result:
                        marking_type = 'stop_line'
                    else:
                        marking_type = 'lane_line'
                    confidence = 0.85
                elif 'building' in result or 'roof' in result:
                    marking_type = 'building'
                    is_marking = False
                    confidence = 0.9
                elif 'other' in result or 'sidewalk' in result:
                    marking_type = 'other'
                    is_marking = False
                    confidence = 0.7
                
                print(f"  [Ollama] Result: {marking_type} (is_marking: {is_marking})")
                
                return {
                    'type': marking_type,
                    'is_road_marking': is_marking,
                    'confidence': confidence,
                    'raw_response': result
                }
        except Exception as e:
            print(f"Ollama classification error: {e}")
        
        return {'type': 'unknown', 'is_road_marking': True, 'confidence': 0.5}
    
    def classify_detections(self, image: np.ndarray, detections: List[Dict], 
                           min_size: int = 30) -> List[Dict]:
        """
        Classify all detections using LLaVA and filter out false positives.
        Only classifies larger detections to save API calls.
        """
        if not self.enabled:
            print("[Ollama] Not enabled, skipping classification")
            return detections
        
        print(f"[Ollama] Classifying {len(detections)} detections...")
        
        filtered = []
        h, w = image.shape[:2]
        
        for det in detections:
            bbox = det.get('bbox', [])
            if len(bbox) != 4:
                filtered.append(det)
                continue
            
            x1, y1, x2, y2 = bbox
            patch_w = x2 - x1
            patch_h = y2 - y1
            
            # Only classify patches that are large enough
            if patch_w < min_size or patch_h < min_size:
                # Keep small detections as-is (likely line segments)
                filtered.append(det)
                continue
            
            # Extract patch with some margin
            margin = 10
            px1 = max(0, x1 - margin)
            py1 = max(0, y1 - margin)
            px2 = min(w, x2 + margin)
            py2 = min(h, y2 + margin)
            
            patch = image[py1:py2, px1:px2]
            
            if patch.size == 0:
                filtered.append(det)
                continue
            
            # Classify with LLaVA
            result = self.classify_patch(patch)
            
            if result['is_road_marking']:
                # Update type based on LLaVA classification
                if result['type'] != 'unknown':
                    det['type'] = result['type']
                    det['ai_confidence'] = result['confidence']
                filtered.append(det)
            else:
                # Filter out - it's a building or non-marking
                print(f"Filtered out: {result['type']} at {bbox}")
        
        return filtered
    
    def verify_region_is_road(self, image: np.ndarray) -> Tuple[bool, float]:
        """
        Verify if the entire image region contains a road.
        Useful for pre-filtering before detection.
        """
        if not self.enabled:
            return True, 0.5
        
        img_b64 = self._image_to_base64(image)
        
        prompt = """Look at this aerial/satellite image.
Does this image show a road or street? Answer YES or NO."""
        
        try:
            response = requests.post(
                self.OLLAMA_URL,
                json={
                    "model": self.MODEL,
                    "prompt": prompt,
                    "images": [img_b64],
                    "stream": False,
                    "options": {"temperature": 0.1, "num_predict": 10}
                },
                timeout=30
            )
            
            if response.ok:
                result = response.json().get('response', '').strip().lower()
                if 'yes' in result:
                    return True, 0.9
                elif 'no' in result:
                    return False, 0.9
        except:
            pass
        
        return True, 0.5


# Singleton instance
_classifier = None

def get_classifier() -> OllamaMarkingClassifier:
    global _classifier
    if _classifier is None:
        _classifier = OllamaMarkingClassifier()
    return _classifier

"""
MAPPY - Pavement Marking Detection API Server
Flask-based REST API for detecting pavement markings from satellite/aerial imagery
Using Pure Ollama AI Detection
"""

import os
import sys
import json
import base64
import requests as http_requests
from io import BytesIO
from datetime import datetime

from flask import Flask, request, jsonify, send_from_directory, Response
from flask_cors import CORS
import cv2
import numpy as np
from PIL import Image

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Use the new pure Ollama detector
from model.ollama_detector import OllamaPavementDetector as PavementMarkingDetector

# Initialize Flask app
app = Flask(__name__, 
           static_folder='../frontend',
           static_url_path='')
CORS(app)

# Initialize detector
print("Initializing Pure Ollama Pavement Detector...")
detector = PavementMarkingDetector()
print("Detector ready!")


def decode_base64_image(data_uri: str) -> np.ndarray:
    """Decode a base64 image data URI to OpenCV image"""
    # Handle data URI format
    if ',' in data_uri:
        header, data = data_uri.split(',', 1)
    else:
        data = data_uri
    
    # Decode base64
    image_bytes = base64.b64decode(data)
    
    # Convert to numpy array
    nparr = np.frombuffer(image_bytes, np.uint8)
    
    # Decode image
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    return image


def encode_image_base64(image: np.ndarray, format: str = 'png') -> str:
    """Encode OpenCV image to base64 data URI"""
    # Encode to bytes
    if format == 'png':
        _, buffer = cv2.imencode('.png', image)
    else:
        _, buffer = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    
    # Encode to base64
    b64 = base64.b64encode(buffer).decode('utf-8')
    
    return f"data:image/{format};base64,{b64}"


@app.route('/')
def index():
    """Serve the main frontend page"""
    return send_from_directory(app.static_folder, 'index.html')


@app.route('/css/<path:filename>')
def serve_css(filename):
    """Serve CSS files"""
    return send_from_directory(os.path.join(app.static_folder, 'css'), filename)


@app.route('/js/<path:filename>')
def serve_js(filename):
    """Serve JavaScript files"""
    return send_from_directory(os.path.join(app.static_folder, 'js'), filename)


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'detector_ready': True
    })


@app.route('/api/detect', methods=['POST'])
def detect_markings():
    """
    Main detection endpoint
    Accepts base64 encoded image from map capture
    Returns detection results with visualizations
    """
    try:
        data = request.json
        
        if not data or 'image' not in data:
            return jsonify({'error': 'No image provided'}), 400
        
        # Decode image
        image = decode_base64_image(data['image'])
        
        if image is None:
            return jsonify({'error': 'Failed to decode image'}), 400
        
        # Get bounds if provided
        bounds = data.get('bounds', None)
        use_dl = data.get('use_dl', True)  # Default to True for Ollama AI
        
        print(f"Detection request - use_dl: {use_dl}, image size: {image.shape}")
        
        # Run detection
        results = detector.detect(image, use_dl=use_dl)
        
        # Prepare response
        response = {
            'success': True,
            'timestamp': datetime.now().isoformat(),
            'image_size': {
                'width': results['original_size'][0],
                'height': results['original_size'][1]
            },
            'bounds': bounds,
            'detections': results['detections'],
            'summary': {
                'total_markings': results['statistics']['total_markings'],
                'solid_lines': results['statistics']['solid_lines'],
                'dashed_lines': results['statistics']['dashed_lines'],
                'crosswalks': results['statistics']['crosswalks'],
                'stop_lines': results['statistics']['stop_lines'],
                'yellow_lines': results['statistics']['yellow_lines']
            },
            'overlay_image': encode_image_base64(results['colored_overlay']),
            'mask_image': encode_image_base64(results['binary_mask'])
        }
        
        return jsonify(response)
        
    except Exception as e:
        print(f"Detection error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'error': str(e),
            'success': False
        }), 500


@app.route('/api/detect-url', methods=['POST'])
def detect_from_url():
    """
    Detect markings from a tile URL
    Downloads the tile and processes it
    """
    try:
        data = request.json
        
        if not data or 'url' not in data:
            return jsonify({'error': 'No URL provided'}), 400
        
        import requests
        
        # Download image
        response = requests.get(data['url'], timeout=10)
        if response.status_code != 200:
            return jsonify({'error': 'Failed to download image'}), 400
        
        # Convert to OpenCV image
        nparr = np.frombuffer(response.content, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return jsonify({'error': 'Failed to decode image'}), 400
        
        # Run detection
        results = detector.detect(image, use_dl=False)
        
        # Prepare response
        response_data = {
            'success': True,
            'detections': results['detections'],
            'summary': results['statistics'],
            'overlay_image': encode_image_base64(results['colored_overlay'])
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        print(f"Detection error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/tile/<int:z>/<int:x>/<int:y>')
def proxy_tile(z, x, y):
    """
    Proxy satellite tiles to bypass CORS issues
    Uses Google Satellite imagery
    """
    # Google Satellite tile URL
    tile_url = f'https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}'
    
    try:
        response = http_requests.get(tile_url, timeout=10, headers={
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        
        if response.status_code == 200:
            return Response(
                response.content,
                mimetype='image/png',
                headers={
                    'Cache-Control': 'public, max-age=86400',
                    'Access-Control-Allow-Origin': '*'
                }
            )
        else:
            return Response(status=response.status_code)
            
    except Exception as e:
        print(f"Tile proxy error: {e}")
        return Response(status=500)


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("  MAPPY - Pavement Marking Detection System")
    print("=" * 60)
    print("  Starting server on http://localhost:5000")
    print("  Open your browser and navigate to the URL above")
    print("=" * 60 + "\n")
    
    app.run(host='0.0.0.0', port=5000, debug=True)

/**
 * MAPPY - Pavement Marking Detection
 * Locked area with direct tile fetching
 */

// Fixed detection area - Intersection with crosswalks (Los Angeles downtown)
const DETECTION_AREA = {
    center: { lat: 34.0485, lng: -118.2518 },
    zoom: 19,
    // Lock to specific bounds (about 500m x 500m area)
    bounds: {
        north: 34.0510,
        south: 34.0460,
        east: -118.2480,
        west: -118.2560
    }
};

const TILE_SIZE = 256;
const API_URL = window.location.origin;

// State
let map;
let detectionOverlay = null;
let detectionMarkers = [];

// Initialize
document.addEventListener('DOMContentLoaded', function() {
    initMap();
    initEventListeners();
});

function initMap() {
    // Create bounds for the locked area
    var bounds = L.latLngBounds(
        [DETECTION_AREA.bounds.south, DETECTION_AREA.bounds.west],
        [DETECTION_AREA.bounds.north, DETECTION_AREA.bounds.east]
    );
    
    // Create map locked to bounds
    map = L.map('map', {
        center: [DETECTION_AREA.center.lat, DETECTION_AREA.center.lng],
        zoom: DETECTION_AREA.zoom,
        maxZoom: 20,
        minZoom: 18,
        maxBounds: bounds,
        maxBoundsViscosity: 1.0  // Prevent any panning outside bounds
    });

    // Google Satellite tiles (via our proxy)
    L.tileLayer(API_URL + '/api/tile/{z}/{x}/{y}', {
        maxZoom: 21,
        attribution: '© Satellite Imagery'
    }).addTo(map);

    // Update zoom display
    map.on('zoomend', function() {
        document.getElementById('zoomInfo').textContent = 'Zoom: ' + map.getZoom();
    });
    
    // Show locked area info
    document.getElementById('zoomInfo').textContent = 'Zoom: ' + DETECTION_AREA.zoom + ' (Locked Area)';
}

// Get current visible map bounds for detection
function getVisibleBounds() {
    var bounds = map.getBounds();
    return {
        north: bounds.getNorth(),
        south: bounds.getSouth(),
        east: bounds.getEast(),
        west: bounds.getWest()
    };
}

function initEventListeners() {
    document.getElementById('detectBtn').addEventListener('click', runDetection);
    document.getElementById('clearBtn').addEventListener('click', clearDetections);
}

// Convert lat/lng to tile coordinates
function latLngToTile(lat, lng, zoom) {
    var x = Math.floor((lng + 180) / 360 * Math.pow(2, zoom));
    var latRad = lat * Math.PI / 180;
    var y = Math.floor((1 - Math.log(Math.tan(latRad) + 1 / Math.cos(latRad)) / Math.PI) / 2 * Math.pow(2, zoom));
    return { x: x, y: y };
}

// Convert tile to lat/lng
function tileToLatLng(x, y, zoom) {
    var n = Math.pow(2, zoom);
    var lng = x / n * 360 - 180;
    var latRad = Math.atan(Math.sinh(Math.PI * (1 - 2 * y / n)));
    var lat = latRad * 180 / Math.PI;
    return { lat: lat, lng: lng };
}

// Fetch tiles and stitch them into a canvas
function fetchAndStitchTiles(bounds, zoom) {
    return new Promise(function(resolve, reject) {
        var nwTile = latLngToTile(bounds.north, bounds.west, zoom);
        var seTile = latLngToTile(bounds.south, bounds.east, zoom);
        
        var tilesX = seTile.x - nwTile.x + 1;
        var tilesY = seTile.y - nwTile.y + 1;
        
        console.log('Fetching ' + tilesX + 'x' + tilesY + ' tiles at zoom ' + zoom);
        
        var canvas = document.createElement('canvas');
        canvas.width = tilesX * TILE_SIZE;
        canvas.height = tilesY * TILE_SIZE;
        var ctx = canvas.getContext('2d');
        
        var loaded = 0;
        var total = tilesX * tilesY;
        var errors = 0;
        
        for (var ty = 0; ty < tilesY; ty++) {
            for (var tx = 0; tx < tilesX; tx++) {
                (function(tileX, tileY, drawX, drawY) {
                    var img = new Image();
                    img.crossOrigin = 'anonymous';
                    
                    img.onload = function() {
                        ctx.drawImage(img, drawX * TILE_SIZE, drawY * TILE_SIZE);
                        loaded++;
                        updateLoadingText('Loading tiles: ' + loaded + '/' + total);
                        if (loaded + errors >= total) {
                            finishStitching();
                        }
                    };
                    
                    img.onerror = function() {
                        console.warn('Failed to load tile:', tileX, tileY);
                        ctx.fillStyle = '#333';
                        ctx.fillRect(drawX * TILE_SIZE, drawY * TILE_SIZE, TILE_SIZE, TILE_SIZE);
                        errors++;
                        if (loaded + errors >= total) {
                            finishStitching();
                        }
                    };
                    
                    // Use our backend proxy
                    img.src = API_URL + '/api/tile/' + zoom + '/' + tileX + '/' + tileY;
                    
                })(nwTile.x + tx, nwTile.y + ty, tx, ty);
            }
        }
        
        function finishStitching() {
            // Calculate crop coordinates
            var nwCorner = tileToLatLng(nwTile.x, nwTile.y, zoom);
            var seCorner = tileToLatLng(seTile.x + 1, seTile.y + 1, zoom);
            
            var totalLatRange = nwCorner.lat - seCorner.lat;
            var totalLngRange = seCorner.lng - nwCorner.lng;
            
            var pixelLeft = ((bounds.west - nwCorner.lng) / totalLngRange) * canvas.width;
            var pixelTop = ((nwCorner.lat - bounds.north) / totalLatRange) * canvas.height;
            var pixelRight = ((bounds.east - nwCorner.lng) / totalLngRange) * canvas.width;
            var pixelBottom = ((nwCorner.lat - bounds.south) / totalLatRange) * canvas.height;
            
            var cropWidth = Math.max(10, pixelRight - pixelLeft);
            var cropHeight = Math.max(10, pixelBottom - pixelTop);
            
            var croppedCanvas = document.createElement('canvas');
            croppedCanvas.width = Math.round(cropWidth);
            croppedCanvas.height = Math.round(cropHeight);
            var cropCtx = croppedCanvas.getContext('2d');
            
            cropCtx.drawImage(canvas, 
                pixelLeft, pixelTop, cropWidth, cropHeight,
                0, 0, cropWidth, cropHeight
            );
            
            resolve(croppedCanvas.toDataURL('image/png'));
        }
    });
}

function runDetection() {
    showLoading('Initializing detection...');
    updateStatus('processing', 'Processing...');
    
    // Use the full visible map area for detection
    var bounds = getVisibleBounds();
    var zoom = map.getZoom();
    
    console.log('Detecting in bounds:', bounds);
    
    // Fetch and stitch tiles
    updateLoadingText('Fetching satellite tiles...');
    
    fetchAndStitchTiles(bounds, zoom)
        .then(function(imageData) {
            console.log('Image captured, sending to AI...');
            updateLoadingText('Analyzing pavement markings with AI...');
            
            return fetch(API_URL + '/api/detect', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    image: imageData,
                    bounds: bounds,
                    use_dl: true  // Enable Ollama AI classification
                })
            });
        })
        .then(function(response) {
            if (!response.ok) {
                return response.json().then(function(err) {
                    throw new Error(err.error || 'Detection failed');
                });
            }
            return response.json();
        })
        .then(function(results) {
            console.log('Detection results:', results);
            updateLoadingText('Rendering results...');
            displayResults(results);
            hideLoading();
            
            var total = results.summary ? results.summary.total_markings : 0;
            updateStatus('success', 'Found ' + total + ' pavement markings!');
        })
        .catch(function(error) {
            console.error('Detection error:', error);
            hideLoading();
            updateStatus('error', 'Error: ' + error.message);
        });
}

function displayResults(results) {
    clearDetections();
    
    // Use current visible bounds
    var bounds = getVisibleBounds();
    
    // Show the overlay image - this has all the detections rendered on it
    if (results.overlay_image) {
        var overlayBounds = [
            [bounds.south, bounds.west],
            [bounds.north, bounds.east]
        ];
        
        detectionOverlay = L.imageOverlay(results.overlay_image, overlayBounds, {
            opacity: 0.85
        }).addTo(map);
    }
    
    // Note: We don't draw individual boxes anymore - the overlay shows everything cleanly
    
    // Update stats
    if (results.summary) {
        document.getElementById('totalMarkings').textContent = results.summary.total_markings || 0;
        document.getElementById('solidLines').textContent = results.summary.solid_lines || 0;
        document.getElementById('dashedLines').textContent = results.summary.dashed_lines || 0;
        document.getElementById('crosswalks').textContent = results.summary.crosswalks || 0;
        document.getElementById('statsPanel').style.display = 'block';
    }
    
    // Update detections list
    updateDetectionsList(results.detections);
}

function getColorForType(type) {
    var colors = {
        'solid_line': '#00FF00',
        'dashed_line': '#FFFF00',
        'crosswalk': '#FF00FF',
        'stop_line': '#FF0000',
        'arrow': '#00FFFF',
        'yellow_line': '#FFC800',
        'text': '#FFA500'
    };
    return colors[type] || '#FFFFFF';
}

function updateDetectionsList(detections) {
    var list = document.getElementById('detectionsList');
    if (!list) return;
    
    list.innerHTML = '';
    
    if (!detections || detections.length === 0) {
        list.innerHTML = '<div class="detection-item">No markings detected</div>';
        return;
    }
    
    // Group by type
    var grouped = {};
    detections.forEach(function(d) {
        var type = d.type || 'unknown';
        if (!grouped[type]) grouped[type] = [];
        grouped[type].push(d);
    });
    
    Object.keys(grouped).forEach(function(type) {
        var items = grouped[type];
        var color = getColorForType(type);
        var typeName = type.replace(/_/g, ' ').replace(/\b\w/g, function(l) { return l.toUpperCase(); });
        
        var item = document.createElement('div');
        item.className = 'detection-item';
        item.innerHTML = '<div class="detection-type"><span style="color: ' + color + '; font-size: 1.2em;">●</span> <span>' + typeName + '</span></div><span class="detection-badge" style="background: ' + color + '30; color: ' + color + '; padding: 2px 8px; border-radius: 10px; font-weight: bold;">' + items.length + '</span>';
        list.appendChild(item);
    });
    
    document.getElementById('detectionsPanel').style.display = 'block';
}

function clearDetections() {
    if (detectionOverlay) {
        map.removeLayer(detectionOverlay);
        detectionOverlay = null;
    }
    
    detectionMarkers.forEach(function(marker) {
        map.removeLayer(marker);
    });
    detectionMarkers = [];
    
    document.getElementById('statsPanel').style.display = 'none';
    document.getElementById('detectionsPanel').style.display = 'none';
    updateStatus('ready', 'Ready - Click "Detect Markings"');
}

function updateStatus(type, message) {
    var statusBox = document.getElementById('statusBox');
    var statusText = document.getElementById('statusText');
    
    if (statusBox && statusText) {
        statusBox.className = 'status ' + type;
        statusText.textContent = message;
        
        var icons = { 'ready': '✅', 'processing': '⏳', 'success': '✅', 'error': '❌' };
        var iconEl = statusBox.querySelector('.status-icon');
        if (iconEl) iconEl.textContent = icons[type] || '✅';
    }
}

function showLoading(message) {
    var overlay = document.getElementById('loadingOverlay');
    var text = document.getElementById('loadingText');
    if (text) text.textContent = message || 'Processing...';
    if (overlay) overlay.style.display = 'flex';
}

function updateLoadingText(message) {
    var text = document.getElementById('loadingText');
    if (text) text.textContent = message;
}

function hideLoading() {
    var overlay = document.getElementById('loadingOverlay');
    if (overlay) overlay.style.display = 'none';
}

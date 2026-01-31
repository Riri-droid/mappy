"""
Sample Image Generator for MAPPY
Generates synthetic aerial road images with various pavement markings
for testing and demonstration purposes
"""

import cv2
import numpy as np
import os
from pathlib import Path


def create_asphalt_texture(width, height):
    """Create realistic asphalt texture background"""
    # Base gray color
    base = np.full((height, width, 3), (70, 70, 70), dtype=np.uint8)
    
    # Add noise for texture
    noise = np.random.randint(-15, 15, (height, width, 3), dtype=np.int16)
    textured = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    # Add some darker patches (oil stains, repairs)
    for _ in range(5):
        cx = np.random.randint(50, width - 50)
        cy = np.random.randint(50, height - 50)
        radius = np.random.randint(20, 60)
        cv2.circle(textured, (cx, cy), radius, (50, 50, 50), -1)
    
    # Blur for realism
    textured = cv2.GaussianBlur(textured, (5, 5), 0)
    
    return textured


def draw_solid_line(image, start, end, color=(255, 255, 255), thickness=8):
    """Draw a solid pavement line"""
    cv2.line(image, start, end, color, thickness)
    return image


def draw_dashed_line(image, start, end, color=(255, 255, 255), 
                     thickness=6, dash_length=40, gap_length=30):
    """Draw a dashed pavement line"""
    x1, y1 = start
    x2, y2 = end
    
    # Calculate line length and direction
    length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
    dx = (x2 - x1) / length
    dy = (y2 - y1) / length
    
    # Draw dashes
    current_pos = 0
    while current_pos < length:
        dash_end = min(current_pos + dash_length, length)
        
        start_point = (int(x1 + current_pos * dx), int(y1 + current_pos * dy))
        end_point = (int(x1 + dash_end * dx), int(y1 + dash_end * dy))
        
        cv2.line(image, start_point, end_point, color, thickness)
        
        current_pos += dash_length + gap_length
    
    return image


def draw_crosswalk(image, x, y, width, stripe_count=8, stripe_width=25, gap=15):
    """Draw a zebra crossing crosswalk"""
    for i in range(stripe_count):
        stripe_x = x + i * (stripe_width + gap)
        cv2.rectangle(image, 
                     (stripe_x, y), 
                     (stripe_x + stripe_width, y + width),
                     (255, 255, 255), -1)
    return image


def draw_stop_line(image, x1, x2, y, thickness=12):
    """Draw a stop line"""
    cv2.line(image, (x1, y), (x2, y), (255, 255, 255), thickness)
    return image


def draw_arrow(image, center, direction='up', size=60):
    """Draw a directional arrow"""
    cx, cy = center
    
    if direction == 'up':
        points = np.array([
            [cx, cy - size],           # Top point
            [cx - size//2, cy],        # Left
            [cx - size//4, cy],        # Inner left
            [cx - size//4, cy + size], # Bottom left
            [cx + size//4, cy + size], # Bottom right
            [cx + size//4, cy],        # Inner right
            [cx + size//2, cy],        # Right
        ], dtype=np.int32)
    elif direction == 'down':
        points = np.array([
            [cx, cy + size],           # Bottom point
            [cx - size//2, cy],        # Left
            [cx - size//4, cy],        # Inner left
            [cx - size//4, cy - size], # Top left
            [cx + size//4, cy - size], # Top right
            [cx + size//4, cy],        # Inner right
            [cx + size//2, cy],        # Right
        ], dtype=np.int32)
    elif direction == 'left':
        points = np.array([
            [cx - size, cy],           # Left point
            [cx, cy - size//2],        # Top
            [cx, cy - size//4],        # Inner top
            [cx + size, cy - size//4], # Right top
            [cx + size, cy + size//4], # Right bottom
            [cx, cy + size//4],        # Inner bottom
            [cx, cy + size//2],        # Bottom
        ], dtype=np.int32)
    else:  # right
        points = np.array([
            [cx + size, cy],           # Right point
            [cx, cy - size//2],        # Top
            [cx, cy - size//4],        # Inner top
            [cx - size, cy - size//4], # Left top
            [cx - size, cy + size//4], # Left bottom
            [cx, cy + size//4],        # Inner bottom
            [cx, cy + size//2],        # Bottom
        ], dtype=np.int32)
    
    cv2.fillPoly(image, [points], (255, 255, 255))
    return image


def draw_turn_arrow(image, center, direction='left', size=50):
    """Draw a turn arrow (L-shaped)"""
    cx, cy = center
    
    # Draw shaft
    shaft_start = (cx, cy + size)
    shaft_mid = (cx, cy)
    
    if direction == 'left':
        shaft_end = (cx - size//2, cy)
        arrow_points = np.array([
            [cx - size, cy],
            [cx - size//2, cy - size//3],
            [cx - size//2, cy + size//3],
        ], dtype=np.int32)
    else:
        shaft_end = (cx + size//2, cy)
        arrow_points = np.array([
            [cx + size, cy],
            [cx + size//2, cy - size//3],
            [cx + size//2, cy + size//3],
        ], dtype=np.int32)
    
    cv2.line(image, shaft_start, shaft_mid, (255, 255, 255), 10)
    cv2.line(image, shaft_mid, shaft_end, (255, 255, 255), 10)
    cv2.fillPoly(image, [arrow_points], (255, 255, 255))
    
    return image


def generate_intersection_scene(width=1000, height=800):
    """Generate a 4-way intersection scene"""
    image = create_asphalt_texture(width, height)
    
    # Road dimensions
    road_width = 300
    lane_width = road_width // 3
    
    # Center of intersection
    cx, cy = width // 2, height // 2
    
    # Draw road surface (slightly different color)
    road_color = (65, 65, 65)
    # Horizontal road
    cv2.rectangle(image, (0, cy - road_width//2), (width, cy + road_width//2), road_color, -1)
    # Vertical road
    cv2.rectangle(image, (cx - road_width//2, 0), (cx + road_width//2, height), road_color, -1)
    
    # Edge lines (solid white) - horizontal road
    draw_solid_line(image, (0, cy - road_width//2 + 10), (cx - road_width//2, cy - road_width//2 + 10))
    draw_solid_line(image, (cx + road_width//2, cy - road_width//2 + 10), (width, cy - road_width//2 + 10))
    draw_solid_line(image, (0, cy + road_width//2 - 10), (cx - road_width//2, cy + road_width//2 - 10))
    draw_solid_line(image, (cx + road_width//2, cy + road_width//2 - 10), (width, cy + road_width//2 - 10))
    
    # Edge lines - vertical road
    draw_solid_line(image, (cx - road_width//2 + 10, 0), (cx - road_width//2 + 10, cy - road_width//2))
    draw_solid_line(image, (cx - road_width//2 + 10, cy + road_width//2), (cx - road_width//2 + 10, height))
    draw_solid_line(image, (cx + road_width//2 - 10, 0), (cx + road_width//2 - 10, cy - road_width//2))
    draw_solid_line(image, (cx + road_width//2 - 10, cy + road_width//2), (cx + road_width//2 - 10, height))
    
    # Center lines (dashed yellow)
    yellow = (0, 200, 255)
    draw_dashed_line(image, (0, cy), (cx - road_width//2 - 20, cy), yellow, 6)
    draw_dashed_line(image, (cx + road_width//2 + 20, cy), (width, cy), yellow, 6)
    draw_dashed_line(image, (cx, 0), (cx, cy - road_width//2 - 20), yellow, 6)
    draw_dashed_line(image, (cx, cy + road_width//2 + 20), (cx, height), yellow, 6)
    
    # Crosswalks
    draw_crosswalk(image, cx - road_width//2 - 80, cy - road_width//2 + 20, road_width - 40)  # Left
    draw_crosswalk(image, cx + road_width//2 + 10, cy - road_width//2 + 20, road_width - 40)  # Right
    
    # Stop lines
    draw_stop_line(image, cx - road_width//2 + 10, cx - lane_width, cy - road_width//2 - 30)
    draw_stop_line(image, cx + lane_width, cx + road_width//2 - 10, cy + road_width//2 + 30)
    
    # Arrows
    draw_arrow(image, (cx - lane_width - lane_width//2, cy - road_width//2 - 100), 'up')
    draw_turn_arrow(image, (cx - lane_width//2, cy - road_width//2 - 100), 'left')
    draw_arrow(image, (cx + lane_width//2, cy + road_width//2 + 100), 'down')
    draw_turn_arrow(image, (cx + lane_width + lane_width//2, cy + road_width//2 + 100), 'right')
    
    return image


def generate_highway_scene(width=1000, height=600):
    """Generate a highway scene with multiple lanes"""
    image = create_asphalt_texture(width, height)
    
    # Road takes full width
    road_margin = 40
    lane_count = 4
    lane_width = (height - 2 * road_margin) // lane_count
    
    # Edge lines (solid white)
    draw_solid_line(image, (0, road_margin), (width, road_margin), thickness=10)
    draw_solid_line(image, (0, height - road_margin), (width, height - road_margin), thickness=10)
    
    # Center divider (double yellow)
    yellow = (0, 200, 255)
    center_y = height // 2
    draw_solid_line(image, (0, center_y - 8), (width, center_y - 8), yellow, 6)
    draw_solid_line(image, (0, center_y + 8), (width, center_y + 8), yellow, 6)
    
    # Lane dividers (dashed white)
    lane_y = road_margin + lane_width
    draw_dashed_line(image, (0, lane_y), (width, lane_y), thickness=5)
    
    lane_y = height - road_margin - lane_width
    draw_dashed_line(image, (0, lane_y), (width, lane_y), thickness=5)
    
    # Add some arrows
    arrow_positions = [(200, height//4), (500, height//4), (800, height//4)]
    for pos in arrow_positions:
        draw_arrow(image, pos, 'up', size=50)
    
    arrow_positions = [(300, 3*height//4), (600, 3*height//4)]
    for pos in arrow_positions:
        draw_arrow(image, pos, 'down', size=50)
    
    return image


def generate_parking_lot_scene(width=800, height=800):
    """Generate a parking lot scene with marking lines"""
    image = create_asphalt_texture(width, height)
    
    # Parking spot dimensions
    spot_width = 80
    spot_depth = 160
    
    # Draw parking spots - row 1
    start_x = 50
    start_y = 100
    for i in range(7):
        x = start_x + i * spot_width
        # Vertical lines
        cv2.line(image, (x, start_y), (x, start_y + spot_depth), (255, 255, 255), 4)
    # Close last spot
    cv2.line(image, (start_x + 7 * spot_width, start_y), 
             (start_x + 7 * spot_width, start_y + spot_depth), (255, 255, 255), 4)
    # Horizontal line
    cv2.line(image, (start_x, start_y + spot_depth), 
             (start_x + 7 * spot_width, start_y + spot_depth), (255, 255, 255), 4)
    
    # Draw parking spots - row 2
    start_y = 500
    for i in range(7):
        x = start_x + i * spot_width
        cv2.line(image, (x, start_y), (x, start_y + spot_depth), (255, 255, 255), 4)
    cv2.line(image, (start_x + 7 * spot_width, start_y), 
             (start_x + 7 * spot_width, start_y + spot_depth), (255, 255, 255), 4)
    cv2.line(image, (start_x, start_y), (start_x + 7 * spot_width, start_y), (255, 255, 255), 4)
    
    # Handicap spot marking (crosshatch)
    hx, hy = start_x + spot_width//2, start_y + spot_depth//2
    for i in range(-3, 4):
        cv2.line(image, (hx - 30 + i*10, hy - 50), (hx - 30 + i*10, hy + 50), (0, 200, 255), 3)
    
    # Fire lane (red curb zone text)
    cv2.putText(image, "NO PARKING", (300, 400), cv2.FONT_HERSHEY_SIMPLEX, 
                1.5, (255, 255, 255), 3)
    
    # Direction arrows
    draw_arrow(image, (400, 350), 'up', size=40)
    
    return image


def save_samples(output_dir):
    """Generate and save all sample images"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    samples = [
        ('intersection.png', generate_intersection_scene()),
        ('highway.png', generate_highway_scene()),
        ('parking_lot.png', generate_parking_lot_scene()),
    ]
    
    for filename, image in samples:
        filepath = output_path / filename
        cv2.imwrite(str(filepath), image)
        print(f"Saved: {filepath}")
    
    print(f"\nGenerated {len(samples)} sample images in {output_path}")


if __name__ == '__main__':
    # Get the samples directory
    script_dir = Path(__file__).parent
    samples_dir = script_dir / 'samples'
    
    save_samples(samples_dir)

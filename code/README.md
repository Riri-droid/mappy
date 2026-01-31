# MAPPY - Pavement Marking Detection System

An AI-powered system for detecting and classifying pavement markings from aerial/satellite imagery.

## Features

- **Pavement Line Detection**: Detects solid white lines, dashed lane separators, crosswalks, arrows, and more
- **Deep Learning Model**: U-Net based segmentation with classification head
- **Interactive Frontend**: Web-based visualization with marked pavement data
- **Multiple Marking Types**: 
  - Solid white lines (edge lines)
  - Dashed lane separators
  - Crosswalks (zebra crossings)
  - Stop lines
  - Directional arrows
  - Yellow center lines

## Project Structure

```
MAPPY/
├── backend/
│   ├── app.py                 # Flask API server
│   ├── model/
│   │   ├── detector.py        # Main detection engine
│   │   ├── unet.py            # U-Net segmentation model
│   │   ├── classifier.py      # Marking type classifier
│   │   └── postprocessing.py  # Post-processing utilities
│   └── utils/
│       ├── image_utils.py     # Image processing utilities
│       └── geo_utils.py       # Geospatial utilities
├── frontend/
│   ├── index.html             # Main web interface
│   ├── css/
│   │   └── styles.css         # Styling
│   └── js/
│       ├── app.js             # Main application logic
│       ├── map.js             # Map visualization
│       └── detection.js       # Detection result handling
├── data/
│   └── samples/               # Sample aerial images
├── models/
│   └── pretrained/            # Pretrained model weights
├── requirements.txt           # Python dependencies
└── README.md
```

## Installation

### Backend Setup

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### Running the Application

```bash
# Start the backend server
cd backend
python app.py

# The frontend will be served at http://localhost:5000
```

## Usage

1. Open http://localhost:5000 in your browser
2. Upload an aerial/satellite image or use a sample image
3. Click "Detect Markings" to run the AI detection
4. View the detected pavement markings overlaid on the image
5. See classification breakdown and statistics

## Model Architecture

The system uses a U-Net based architecture for semantic segmentation:

- **Encoder**: ResNet-style encoder with skip connections
- **Decoder**: Transposed convolutions with concatenated skip features
- **Classification Head**: Parallel branch for marking type classification
- **Post-processing**: Morphological operations and connected component analysis

## Sample Output

The system generates:
- Segmentation mask highlighting all pavement markings
- Color-coded overlay showing different marking types
- JSON data with coordinates and classifications
- Statistics on detected marking types

## Technologies

- **Backend**: Python, Flask, PyTorch, OpenCV
- **Frontend**: HTML5, CSS3, JavaScript, Leaflet.js
- **AI/ML**: U-Net, ResNet, Semantic Segmentation

## License

MIT License

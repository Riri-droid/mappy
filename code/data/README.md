# MAPPY Data Directory

This directory contains data files for the MAPPY pavement marking detection system.

## Subdirectories

- `samples/` - Sample aerial/satellite images for testing
- `uploads/` - Uploaded images from users (created automatically)

## Generating Samples

Run the sample generator script:

```bash
python generate_samples.py
```

This will create synthetic road images with various pavement markings:
- `intersection.png` - 4-way intersection with crosswalks, arrows, and stop lines
- `highway.png` - Highway scene with multiple lanes
- `parking_lot.png` - Parking lot with parking lines and markings

## Using Real Images

For best results, use actual aerial or satellite imagery of roads.
Recommended sources:
- Google Maps satellite view
- OpenStreetMap aerial imagery
- Drone footage
- Municipal GIS data

Place images in the `samples/` directory and they will appear in the application's sample selection.

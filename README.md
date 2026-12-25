# Drone Landing Zone Suitability — Computer Vision Demonstration

## What it does
- Lets you select a land image or recorded video using a file picker.
- Runs a small pretrained YOLO model to detect some recognizable objects.
- Generates multiple candidate windows and ranks them using edge density and a rough blue/cyan color filter.
- Shows a green provisional candidate box or a red no-candidate status.
- Saves annotated image/video output under `outputs/`.

## Setup in VS Code
1. Open this folder in VS Code.
2. Open Terminal > New Terminal.
3. Create and activate a virtual environment (recommended):
   - Windows: `python -m venv .venv`
   - PowerShell: `.venv\Scripts\Activate.ps1`
4. Install packages: `python -m pip install -r requirements.txt`
5. Run: `python main.py`
6. Select an image or video when the file picker opens.
7. The first run may download `yolov8n.pt`; internet access is needed for that initial download.

## Input formats
Images: JPG, JPEG, PNG, BMP
Videos: MP4, AVI, MOV, MKV, WMV, M4V

## Output
Annotated files are saved in the `outputs` folder.

## Important limitations
This is an educational visual-assessment prototype, not a certified landing safety system. A green box only means that a region passed simple image heuristics and did not overlap a detected object from the selected hazard list. YOLO can miss objects, and the blue/cyan filter is not true water segmentation. The program does not reliably assess slope, ground strength, wires, hidden hazards, or physical clearance. Do not use it to authorize a real drone landing.

For a stronger research project, create labeled landing-zone data, use semantic segmentation for terrain categories, and evaluate false-safe and false-unsafe rates on a separate test set.

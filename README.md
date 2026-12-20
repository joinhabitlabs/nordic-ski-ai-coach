# Nordic Ski AI Coach — Version 0.2

A local Streamlit prototype for exploring Nordic skiing movement in both skate and classic technique, with multiple personal clips and reference clips grouped by camera perspective.

## What it does

- Separate Skate and Classic workflows.
- Upload multiple personal and reference videos in each technique tab.
- Assign a perspective label to every clip (side, front, rear, 3/4, or mixed).
- Extract estimated body pose landmarks using MediaPipe Pose.
- Display a 2D joint overlay and a body-relative 3D pose visualization.
- Compare time-normalized joint-angle and body-position proxy curves against reference clips with the same technique and view label.
- Export movement-difference measurements to CSV.

## Run locally

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit, usually http://localhost:8501.

## Recording recommendations

- Film the whole skier, including feet, skis, and poles if possible.
- Use steady footage, bright light, and avoid occlusion.
- Match technique, terrain, approximate speed, and camera perspective between personal and reference clips.
- Label each uploaded clip with its actual camera view. "Other / mixed" clips are only compared with other clips carrying the same label.

## Important limitations

This is a research prototype, not a validated coaching or biomechanical measurement system.

- MediaPipe `pose_world_landmarks` are estimated body-relative 3D landmarks. A single ordinary video does **not** provide accurate absolute 3D position in the ski environment.
- Different camera views are analyzed independently. The app does not fuse multiple views into 3D; doing that correctly requires synchronized, calibrated cameras and multi-view reconstruction.
- Camera angle labels are user-entered, not automatically classified.
- Clips are normalized by overall duration, not yet segmented into individual stride cycles or phase-aligned with dynamic time warping.
- Skis, poles, snow contact, forces, speed, and edge angles are not reliably measured.
- Difference values are similarity cues, not a ranking of technique quality. A larger difference is not automatically worse.

## Next engineering milestones

1. Detect ski and pole equipment and estimate pole plant / ski orientation.
2. Segment repeated skate and classic stride cycles and compare equivalent phases.
3. Add synchronized multi-camera calibration and triangulated 3D reconstruction.
4. Build a coach-reviewed reference library tagged by technique, terrain, speed, and skier level.
5. Validate technique-specific metrics with Nordic coaches and instrumented data before issuing prescriptive feedback.

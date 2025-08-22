# Basketball Analysis Project Structure Overview

This document provides a comprehensive overview of the basketball analysis project structure, starting from the main entry point and detailing how each component contributes to the overall functionality.

## Project Architecture Flow

```mermaid
graph TD
    A[main.py - Entry Point] --> B[Video Input Processing]
    A --> C[Object Tracking]
    A --> D[Keypoint Detection]
    A --> E[Team Assignment]
    A --> F[Ball Acquisition Detection]
    A --> G[Pass and Interception Detection]
    A --> H[Tactical View Conversion]
    A --> I[Speed and Distance Calculation]
    A --> J[Visualization and Output]

    B --> B1[utils.video_utils.read_video]
    C --> C1[trackers.PlayerTracker]
    C --> C2[trackers.BallTracker]
    D --> D1[court_keypoint_detector.CourtKeypointDetector]
    E --> E1[team_assigner.TeamAssigner]
    F --> F1[ball_aquisition.BallAquisitionDetector]
    G --> G1[pass_and_interception_detector.PassAndInterceptionDetector]
    H --> H1[tactical_view_converter.TacticalViewConverter]
    I --> I1[speed_and_distance_calculator.SpeedAndDistanceCalculator]
    J --> J1[drawers.*]

    C1 --> C11[YOLO Player Detection]
    C1 --> C12[sv.ByteTrack Tracking]
    C2 --> C21[YOLO Ball Detection]
    C2 --> C22[Ball Position Interpolation]
    D1 --> D11[YOLO Keypoint Detection]
    E1 --> E11[CLIP Model for Jersey Classification]
    H1 --> H11[Homography Transformation]
```

## Main Entry Point (main.py)

The [`main.py`](main.py) file serves as the central orchestrator of the basketball analysis pipeline. It follows these steps:

1. **Argument Parsing**: Processes command-line arguments for input video, output video path, and stub directory
2. **Video Loading**: Uses [`utils.video_utils.read_video`](utils/video_utils.py) to load all frames from the input video
3. **Object Tracking Initialization**: Creates instances of:
   - [`PlayerTracker`](trackers/player_tracker.py)
   - [`BallTracker`](trackers/ball_tracker.py)
   - [`CourtKeypointDetector`](court_keypoint_detector/court_keypoint_detector.py)
4. **Detection and Tracking Execution**: Runs the detectors to get tracking information for players and ball, plus court keypoints
5. **Data Processing Pipeline**: Executes several analysis steps in sequence:
   - Ball track refinement (removal of wrong detections and interpolation)
   - Team assignment for players
   - Ball acquisition detection (determining which player has the ball)
   - Pass and interception detection
   - Tactical view conversion
   - Speed and distance calculation
6. **Visualization**: Uses various drawer classes to annotate the video frames with analysis results
7. **Output**: Saves the annotated video using [`utils.video_utils.save_video`](utils/video_utils.py)

## Core Modules

### 1. Trackers

Located in the [`trackers/`](trackers/) directory, these modules handle object detection and tracking:

- [`PlayerTracker`](trackers/player_tracker.py): Uses YOLO for player detection and ByteTrack for maintaining consistent player identities across frames
- [`BallTracker`](trackers/ball_tracker.py): Uses YOLO for ball detection with specialized filtering and interpolation to ensure smooth ball tracking

### 2. Detectors

Located in specialized directories, these modules detect specific elements in the video:

- [`CourtKeypointDetector`](court_keypoint_detector/court_keypoint_detector.py): Uses YOLO to detect key points on the basketball court for perspective transformation
- [`BallAquisitionDetector`](ball_aquisition/ball_aquisition_detector.py): Determines which player has possession of the ball by analyzing bounding box relationships
- [`PassAndInterceptionDetector`](pass_and_interception_detector/pass_and_interception_detector.py): Detects passes between teammates and interceptions by opposing teams based on ball possession changes

### 3. Analysis Modules

These modules perform higher-level analysis of the tracked objects:

- [`TeamAssigner`](team_assigner/team_assigner.py): Uses a CLIP model to classify players into teams based on their jersey colors
- [`SpeedAndDistanceCalculator`](speed_and_distance_calculator/speed_and_distance_calculator.py): Calculates player speeds and distances covered using tactical view coordinates

### 4. Transformation Modules

- [`TacticalViewConverter`](tactical_view_converter/tactical_view_converter.py): Transforms player positions from video frame coordinates to a standardized tactical view using homography
  - [`Homography`](tactical_view_converter/homography.py): Helper class for perspective transformation calculations

### 5. Visualization (Drawers)

Located in the [`drawers/`](drawers/) directory, these modules handle annotating the video frames with analysis results:

- [`PlayerTracksDrawer`](drawers/player_tracks_drawer.py): Draws ellipses around players and triangles to indicate ball possession
- [`BallTracksDrawer`](drawers/ball_tracks_drawer.py): Draws indicators for ball positions
- [`CourtKeypointDrawer`](drawers/court_key_points_drawer.py): Visualizes detected court keypoints
- [`TeamBallControlDrawer`](drawers/team_ball_control_drawer.py): Shows team ball control statistics
- [`FrameNumberDrawer`](drawers/frame_number_drawer.py): Displays frame numbers on video
- [`PassInterceptionDrawer`](drawers/pass_and_interceptions_drawer.py): Visualizes passes and interceptions
- [`TacticalViewDrawer`](drawers/tactical_view_drawer.py): Draws the tactical view representation
- [`SpeedAndDistanceDrawer`](drawers/speed_and_distance_drawer.py): Displays player speed and distance metrics

### 6. Utilities

Located in the [`utils/`](utils/) directory, these modules provide helper functions:

- [`video_utils.py`](utils/video_utils.py): Functions for reading video files into frames and saving annotated frames back to video files
- [`bbox_utils.py`](utils/bbox_utils.py): Helper functions for bounding box calculations including centers, widths, and distances
- [`stubs_utils.py`](utils/stubs_utils.py): Functions for caching and retrieving results from stub files to avoid reprocessing

## Data Flow

The project follows a sequential data processing pipeline:

1. **Input**: Video file is loaded into memory as a sequence of frames
2. **Detection**: Players, ball, and court keypoints are detected in each frame
3. **Tracking**: Consistent identities are maintained for players and ball across frames
4. **Analysis**: 
   - Players are assigned to teams based on jersey colors
   - Ball possession is determined for each frame
   - Passes and interceptions are detected based on possession changes
   - Player positions are transformed to tactical view coordinates
   - Speed and distance metrics are calculated
5. **Visualization**: All analysis results are drawn on the video frames
6. **Output**: Annotated video is saved to file

## Configuration

The [`configs/`](configs/) directory contains configuration settings:
- [`configs.py`](configs/configs.py): Defines paths for models, stubs, and output files

## Models and Resources

- **models/**: Contains trained YOLO models for player detection, ball detection, and court keypoint detection
- **images/**: Contains reference images of basketball courts
- **input_videos/**: Sample input videos for testing
- **training_notebooks/**: Jupyter notebooks used for training the detection models

## Caching Mechanism

To improve performance and avoid reprocessing, the project uses a stub-based caching mechanism:
- Results from expensive operations (tracking, team assignment, etc.) are saved to stub files
- On subsequent runs, these stubs are loaded if they exist and match the input video length
- This significantly reduces processing time for repeated analysis of the same video
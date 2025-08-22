"""
Configuration file for the basketball analysis application.
"""

# Default stubs path
STUBS_DEFAULT_PATH = 'stubs'

# Model configurations
# For backward compatibility, we maintain the original variables
PLAYER_DETECTOR_PATH = 'models/player_detector.pt'
BALL_DETECTOR_PATH = 'models/ball_detector_model.pt'
COURT_KEYPOINT_DETECTOR_PATH = 'models/court_keypoint_detector.pt'

# Model types (new configuration options)
PLAYER_DETECTOR_TYPE = 'yolo'
BALL_DETECTOR_TYPE = 'yolo'
COURT_KEYPOINT_DETECTOR_TYPE = 'yolo'

# Output video path
OUTPUT_VIDEO_PATH = 'output_videos/output_video.avi'
"""
YOLO implementation of the PlayerDetector interface.
This module contains the YOLOPlayerTracker class which implements player detection using YOLO models.
"""

from ultralytics import YOLO
import torch
import supervision as sv
import sys 
sys.path.append('../')
from utils import read_stub, save_stub
from models.base import PlayerDetector


class YOLOPlayerTracker(PlayerDetector):
    """
    A class that handles player detection and tracking using YOLO and ByteTrack.
    This implementation follows the PlayerDetector interface.
    """
    
    def __init__(self, model_path, device=None, use_half=None, batch_size=20):
        """
        Initialize the YOLOPlayerTracker with YOLO model and ByteTrack tracker.
        
        Args:
            model_path (str): Path to the YOLO model weights.
            device (str | torch.device, optional): e.g. "cuda:0" or "cpu". Defaults to auto.
            use_half (bool, optional): Use half precision on CUDA. Defaults to auto.
            batch_size (int, optional): Batch size for batched prediction.
        """
        self.device = device if device is not None else ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.use_half = use_half if use_half is not None else ("cuda" in str(self.device))
        self.batch_size = batch_size
        self.model = YOLO(model_path)
        self.tracker = sv.ByteTrack()

    def detect_frames(self, frames):
        """
        Detect players in a sequence of frames using batch processing.
        
        Args:
            frames (list): List of video frames to process.
            
        Returns:
            list: YOLO detection results for each frame.
        """
        batch_size = self.batch_size
        detections = []
        for i in range(0, len(frames), batch_size):
            detections_batch = self.model.predict(
                frames[i:i+batch_size],
                conf=0.5,
                device=self.device,
                half=self.use_half,
                verbose=False,
            )
            detections += detections_batch
        return detections

    def get_object_tracks(self, frames, read_from_stub=False, stub_path=None):
        """
        Get player tracking results for a sequence of frames with optional caching.
        
        Args:
            frames (list): List of video frames to process.
            read_from_stub (bool): Whether to attempt reading cached results.
            stub_path (str): Path to the cache file.
            
        Returns:
            list: List of dictionaries containing player tracking information for each frame,
                where each dictionary maps player IDs to their bounding box coordinates.
        """
        tracks = read_stub(read_from_stub, stub_path)
        if tracks is not None:
            if len(tracks) == len(frames):
                return tracks

        detections = self.detect_frames(frames)

        tracks = []

        for frame_num, detection in enumerate(detections):
            cls_names = detection.names
            cls_names_inv = {v: k for k, v in cls_names.items()}

            # Convert to supervision Detection format
            detection_supervision = sv.Detections.from_ultralytics(detection)

            # Track Objects
            detection_with_tracks = self.tracker.update_with_detections(detection_supervision)

            tracks.append({})

            for frame_detection in detection_with_tracks:
                bbox = frame_detection[0].tolist()
                cls_id = frame_detection[3]
                track_id = frame_detection[4]

                if cls_id == cls_names_inv['Player']:
                    tracks[frame_num][track_id] = {"bbox": bbox}
        
        save_stub(stub_path, tracks)
        return tracks
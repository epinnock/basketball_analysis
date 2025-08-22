"""
YOLO implementation of the CourtKeypointDetectorInterface.
This module contains the YOLOCourtKeypointDetector class which implements court keypoint detection using YOLO models.
"""

from ultralytics import YOLO
import torch
import supervision as sv
import sys 
sys.path.append('../')
from utils import read_stub, save_stub
from models.base import CourtKeypointDetectorInterface


class YOLOCourtKeypointDetector(CourtKeypointDetectorInterface):
    """
    The YOLOCourtKeypointDetector class uses a YOLO model to detect court keypoints in image frames. 
    It also provides functionality to draw these detected keypoints on the frames.
    This implementation follows the CourtKeypointDetectorInterface.
    """
    
    def __init__(self, model_path, device=None, use_half=None, batch_size=20):
        """
        Initialize the YOLOCourtKeypointDetector with YOLO model.
        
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
    
    def detect_frames(self, frames):
        """
        Detect objects in a sequence of frames using batch processing.
        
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

    def get_court_keypoints(self, frames, read_from_stub=False, stub_path=None):
        """
        Detect court keypoints for a batch of frames using the YOLO model. If requested, 
        attempts to read previously detected keypoints from a stub file before running the model.
        
        Args:
            frames (list of numpy.ndarray): A list of frames (images) on which to detect keypoints.
            read_from_stub (bool, optional): Indicates whether to read keypoints from a stub file 
                instead of running the detection model. Defaults to False.
            stub_path (str, optional): The file path for the stub file. If None, a default path may be used. 
                Defaults to None.
                
        Returns:
            list: A list of detected keypoints for each input frame.
        """
        court_keypoints = read_stub(read_from_stub, stub_path)
        if court_keypoints is not None:
            if len(court_keypoints) == len(frames):
                return court_keypoints
        
        batch_size = self.batch_size
        court_keypoints = []
        for i in range(0, len(frames), batch_size):
            detections_batch = self.model.predict(
                frames[i:i+batch_size],
                conf=0.5,
                device=self.device,
                half=self.use_half,
                verbose=False,
            )
            for detection in detections_batch:
                court_keypoints.append(detection.keypoints)

        save_stub(stub_path, court_keypoints)
        
        return court_keypoints
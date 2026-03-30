from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from datetime import datetime


class BoundingBox(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int


class DetectionResult(BaseModel):
    cls:        str
    class_id:   int
    confidence: float
    bbox:       List[int]


class TimelineItem(BaseModel):
    time:     float
    time_str: str
    objects:  List[str]
    count:    int


class DetectionSession(BaseModel):
    session_id:   str
    filename:     str
    type:         str          # "image" | "video"
    model:        str
    confidence:   float
    iou:          float
    created_at:   str
    result_url:   Optional[str]
    detections:   Optional[List[Dict[str, Any]]]
    timeline:     Optional[List[TimelineItem]]
    summary:      Optional[str]
    stats:        Optional[Dict[str, Any]]

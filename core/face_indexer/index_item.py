from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
from datetime import datetime
from data.models.face_index_item import FaceIndexItem

@dataclass
class FaceIndexItemDC:
    face_id: str
    image_path: str
    node_id: Optional[str] = None
    person_id: Optional[str] = None
    embedding_idx: Optional[int] = None
    det_score: Optional[float] = None
    age: Optional[int] = None
    gender: Optional[str] = None
    bbox: Optional[List[float]] = None
    index_session_id: Optional[int] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'face_id': self.face_id,
            'image_path': self.image_path,
            'node_id': self.node_id,
            'person_id': self.person_id,
            'embedding_idx': self.embedding_idx,
            'det_score': self.det_score,
            'age': self.age,
            'gender': self.gender,
            'bbox': self.bbox,
            'index_session_id': self.index_session_id,
            'created_at': self.created_at
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'FaceIndexItemDC':
        return cls(
            face_id=data['face_id'],
            image_path=data['image_path'],
            node_id=data.get('node_id'),
            person_id=data.get('person_id'),
            embedding_idx=data.get('embedding_idx'),
            det_score=data.get('det_score'),
            age=data.get('age'),
            gender=data.get('gender'),
            bbox=data.get('bbox'),
            created_at=data.get('created_at', datetime.now().isoformat()),
            index_session_id=data.get('index_session_id'),
        )
    
    def to_model(self) -> FaceIndexItem:
        bbox_data = {}
        if self.bbox and len(self.bbox) >= 4:
            bbox_data = {
                'bbox_x': self.bbox[0],
                'bbox_y': self.bbox[1],
                'bbox_width': self.bbox[2],
                'bbox_height': self.bbox[3],
            }
        
        return FaceIndexItem(
            face_id=self.face_id,
            image_path=self.image_path,
            node_id=self.node_id,
            person_id=self.person_id,
            embedding_idx=self.embedding_idx,
            det_score=self.det_score,
            age=self.age,
            gender=self.gender,
            **bbox_data
        )
    

    @classmethod
    def from_model(cls, model: FaceIndexItem) -> 'FaceIndexItemDC':
        bbox = None
        if model.bbox_x is not None and model.bbox_y is not None:
            bbox = [
                model.bbox_x or 0.0,
                model.bbox_y or 0.0,
                model.bbox_width or 0.0,
                model.bbox_height or 0.0
            ]
        
        return FaceIndexItemDC(
            face_id=model.face_id,
            image_path=model.image_path,
            node_id=model.node_id,
            person_id=model.person_id,
            embedding_idx=model.embedding_idx,
            det_score=model.det_score,
            age=model.age,
            gender=model.gender,
            bbox=bbox
        )
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
from datetime import datetime
from data.models.object_index_item import ObjectIndexItem

@dataclass
class ObjectIndexItemDC:
    object_id: str
    image_path: str
    node_id: Optional[str] = None
    class_name: Optional[str] = None
    class_id: Optional[int] = None
    confidence: Optional[float] = None
    bbox: Optional[List[float]] = None
    embedding_idx: Optional[int] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    index_session_id: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            'object_id': self.object_id,
            'image_path': self.image_path,
            'node_id': self.node_id,
            'class_name': self.class_name,
            'class_id': self.class_id,
            'confidence': self.confidence,
            'bbox': self.bbox,
            'embedding_idx': self.embedding_idx,
            'created_at': self.created_at,
            'index_session_id': self.index_session_id,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ObjectIndexItemDC':
        return cls(
            object_id=data['object_id'],
            image_path=data['image_path'],
            node_id=data.get('node_id'),
            class_name=data.get('class_name'),
            class_id=data.get('class_id'),
            confidence=data.get('confidence'),
            bbox=data.get('bbox'),
            embedding_idx=data.get('embedding_idx'),
            created_at=data.get('created_at', datetime.now().isoformat()),
            index_session_id=data.get('index_session_id'),
        )

    def to_model(self) -> ObjectIndexItem:
        bbox_data = {}
        if self.bbox and len(self.bbox) >= 4:
            bbox_data = {
                'bbox_x': self.bbox[0],
                'bbox_y': self.bbox[1],
                'bbox_width': self.bbox[2],
                'bbox_height': self.bbox[3],
            }
        
        return ObjectIndexItem(
            object_id=self.object_id,
            image_path=self.image_path,
            node_id=self.node_id,
            class_name=self.class_name,
            class_id=self.class_id,
            confidence=self.confidence,
            embedding_idx=self.embedding_idx,
            **bbox_data
        )
    
    @classmethod
    def from_model(cls, model: ObjectIndexItem) -> 'ObjectIndexItemDC':
        bbox = None
        if model.bbox_x is not None and model.bbox_y is not None:
            bbox = [
                model.bbox_x or 0.0,
                model.bbox_y or 0.0,
                model.bbox_width or 0.0,
                model.bbox_height or 0.0
            ]
        
        return ObjectIndexItemDC(
            object_id=model.object_id,
            image_path=model.image_path,
            node_id=model.node_id,
            class_name=model.class_name,
            class_id=model.class_id,
            confidence=model.confidence,
            bbox=bbox,
            embedding_idx=model.embedding_idx
        )
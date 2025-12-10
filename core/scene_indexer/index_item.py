from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
from datetime import datetime
from data.models.scene_index_item import SceneIndexItem

@dataclass
class SceneIndexItemDC:
    scene_id: str
    image_path: str
    node_id: Optional[str] = None
    scene_label: Optional[str] = None
    confidence: Optional[float] = None
    embedding_idx: Optional[int] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    index_session_id: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            'scene_id': self.scene_id,
            'image_path': self.image_path,
            'node_id': self.node_id,
            'scene_label': self.scene_label,
            'confidence': self.confidence,
            'embedding_idx': self.embedding_idx,
            'created_at': self.created_at,
            'index_session_id': self.index_session_id,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SceneIndexItemDC':
        return cls(
            scene_id=data['scene_id'],
            image_path=data['image_path'],
            node_id=data.get('node_id'),
            scene_label=data.get('scene_label'),
            confidence=data.get('confidence'),
            embedding_idx=data.get('embedding_idx'),
            created_at=data.get('created_at', datetime.now().isoformat())
        )

    def to_model(self) -> SceneIndexItem:
        return SceneIndexItem(
            scene_id=self.scene_id,
            image_path=self.image_path,
            node_id=self.node_id,
            scene_label=self.scene_label,
            confidence=self.confidence,
            embedding_idx=self.embedding_idx
        )

    @classmethod
    def from_model(cls, model: SceneIndexItem) -> 'SceneIndexItemDC':
        return SceneIndexItemDC(
            scene_id=model.scene_id,
            image_path=model.image_path,
            node_id=model.node_id,
            scene_label=model.scene_label,
            confidence=model.confidence,
            embedding_idx=model.embedding_idx
        )
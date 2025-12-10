from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
from datetime import datetime

@dataclass
class MetaDataIndexItem:
    metadata_id: str
    image_path: str
    node_id: Optional[str] = None
    datetime: Optional[Dict[str, Any]] = None
    location: Optional[Dict[str, Any]] = None
    device: Optional[Dict[str, Any]] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'metadata_id': self.metadata_id,
            'image_path': self.image_path,
            'node_id': self.node_id,
            'datetime': self.datetime,
            'location': self.location,
            'device': self.device,
            'created_at': self.created_at
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'MetaDataIndexItem':
        return cls(
            metadata_id=data['metadata_id'],
            image_path=data['image_path'],
            node_id=data.get('node_id'),
            datetime=data.get('datetime'),
            location=data.get('location'),
            device=data.get('device'),
            created_at=data.get('created_at', datetime.now().isoformat())
        )
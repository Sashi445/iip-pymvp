from data.models.base_model import BaseModel
from peewee import CharField, IntegerField, FloatField, DateTimeField, ForeignKeyField
from datetime import datetime
from data.models.index_session import IndexSession

class FaceIndexItem(BaseModel):
    face_id = CharField(unique=True, index=True)
    image_path = CharField(index=True)
    node_id = CharField(null=True)
    person_id = CharField(null=True, index=True)
    embedding_idx = IntegerField(null=True)
    det_score = FloatField(null=True)
    age = IntegerField(null=True)
    gender = CharField(null=True, max_length=1)
    bbox_x = FloatField(null=True)
    bbox_y = FloatField(null=True)
    bbox_width = FloatField(null=True)
    bbox_height = FloatField(null=True)
    
    class Meta:
        table_name = 'face_index_items'


    # face_id: str
    # image_path: str
    # node_id: Optional[str] = None
    # person_id: Optional[str] = None
    # embedding_idx: Optional[int] = None
    # det_score: Optional[float] = None
    # age: Optional[int] = None
    # gender: Optional[str] = None
    # bbox: Optional[List[float]] = None
    # created_at: str = field(default_factory=lambda: datetime.now().isoformat())
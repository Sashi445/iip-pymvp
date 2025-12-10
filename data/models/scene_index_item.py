from data.models.base_model import BaseModel
from peewee import CharField, ForeignKeyField, IntegerField, FloatField, DateTimeField
from data.models.index_session import IndexSession

class SceneIndexItem(BaseModel):
    scene_id = CharField(unique=True, index=True)
    image_path = CharField(index=True)
    node_id = CharField(null=True)
    scene_label = CharField(null=True)
    confidence = FloatField(null=True)
    embedding_idx = IntegerField(null=True)
    
    class Meta:
        table_name = 'scene_index_items'
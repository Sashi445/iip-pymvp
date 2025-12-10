from data.models.base_model import BaseModel
from peewee import CharField, IntegerField, FloatField, DateTimeField, ForeignKeyField
from datetime import datetime
from data.models.index_session import IndexSession

class ObjectIndexItem(BaseModel):
    object_id = CharField(unique=True, index=True)
    image_path = CharField(index=True)
    node_id = CharField(null=True)
    class_name = CharField(null=True)
    class_id = IntegerField(null=True)
    confidence = FloatField(null=True)
    bbox_x = FloatField(null=True)
    bbox_y = FloatField(null=True)
    bbox_width = FloatField(null=True)
    bbox_height = FloatField(null=True)
    embedding_idx = IntegerField(null=True)
    
    class Meta:
        table_name = 'object_index_items'
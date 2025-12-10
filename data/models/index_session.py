from data.models.base_model import BaseModel
from peewee import CharField, IntegerField
from datetime import datetime
from uuid import uuid4

class IndexSession(BaseModel):
    session_id = CharField(unique=True, index=True, default=lambda: str(uuid4()))
    session_name = CharField(default="Index Session")
    folder_path = CharField(default="")
    status = CharField(default="Not Started")
    num_images = IntegerField(default=0)
    indexed_images = IntegerField(default=0)
    
    class Meta:
        table_name = 'index_sessions'
    
    @property
    def progress_percentage(self):
        """Calculate progress percentage"""
        if self.num_images == 0:
            return 0
        return int((self.indexed_images / self.num_images) * 100)
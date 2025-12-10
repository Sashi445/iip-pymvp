from peewee import AutoField, Model, IntegerField, DateTimeField
from datetime import datetime
from data.database import db

class BaseModel(Model):
    id = AutoField(primary_key=True)
    created_at = DateTimeField(default=datetime.now)
    updated_at = DateTimeField(default=datetime.now)

    class Meta:
        database = db
from data.models.base_model import BaseModel
from peewee import CharField, DateTimeField, ForeignKeyField
from data.models.face_index_item import FaceIndexItem
from data.models.scene_index_item import SceneIndexItem
from data.models.object_index_item import ObjectIndexItem
from data.models.index_session import IndexSession

class KnowledgeGraphNode(BaseModel):
    node_id = CharField(primary_key=True, unique=True, index=True)
    image_path = CharField(unique=True, index=True)
    session = ForeignKeyField(IndexSession, backref='nodes', null=True)

    class Meta:
        table_name = 'knowledge_graph_nodes'



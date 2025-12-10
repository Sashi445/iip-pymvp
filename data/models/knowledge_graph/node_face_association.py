from data.models.base_model import BaseModel
from peewee import CharField, DateTimeField, FloatField, ForeignKeyField
from data.models.knowledge_graph.node import KnowledgeGraphNode
from data.models.face_index_item import FaceIndexItem

class NodeFaceAssociation(BaseModel):
    node_id = ForeignKeyField(KnowledgeGraphNode, backref='faces', on_delete='CASCADE')
    face_id = ForeignKeyField(FaceIndexItem, backref='nodes', on_delete='CASCADE')
    similarity_score = FloatField(default=0.0)

    class Meta:
        table_name = 'node_face_associations'
        indexes = (
            (('node_id', 'face_id'), True),
        )


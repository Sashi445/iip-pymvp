from data.models.base_model import BaseModel
from peewee import FloatField, ForeignKeyField
from data.models.knowledge_graph.node import KnowledgeGraphNode
from data.models.object_index_item import ObjectIndexItem

class NodeObjectAssociation(BaseModel):
    node_id = ForeignKeyField(KnowledgeGraphNode, backref='objects', on_delete='CASCADE')
    object_id = ForeignKeyField(ObjectIndexItem, backref='nodes', on_delete='CASCADE')
    similarity_score = FloatField(default=0.0)

    class Meta:
        table_name = 'node_object_associations'
        indexes = (
            (('node_id', 'object_id'), True),
        )
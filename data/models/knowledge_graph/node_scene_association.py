from data.models.base_model import BaseModel
from peewee import FloatField, ForeignKeyField
from data.models.knowledge_graph.node import KnowledgeGraphNode
from data.models.scene_index_item import SceneIndexItem

class NodeSceneAssociation(BaseModel):
    node_id = ForeignKeyField(KnowledgeGraphNode, backref='scenes', on_delete='CASCADE')
    scene_id = ForeignKeyField(SceneIndexItem, backref='nodes', on_delete='CASCADE')
    similarity_score = FloatField(default=0.0)

    class Meta:
        table_name = 'node_scene_associations'
        indexes = (
            (('node_id', 'scene_id'), True),
        )
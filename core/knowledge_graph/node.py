from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
import json
from datetime import datetime
from uuid import uuid4
from core.face_indexer.index_item import FaceIndexItemDC
from core.scene_indexer.index_item import SceneIndexItemDC 
from core.object_indexer.index_item import ObjectIndexItemDC
from core.metadata_indexer.index_item import MetaDataIndexItem
from core.face_indexer.embedding_store import FaceEmbeddingStoreFAISS
from core.scene_indexer.embedding_store import SceneEmbeddingStoreFAISS
from core.object_indexer.embedding_store import ObjectEmbeddingStoreFAISS
from data.models.knowledge_graph.node_face_association import NodeFaceAssociation
from data.models.knowledge_graph.node_scene_association import NodeSceneAssociation
from data.models.knowledge_graph.node_object_association import NodeObjectAssociation
from data.models.knowledge_graph.node import KnowledgeGraphNode

from data.models.face_index_item import FaceIndexItem
from data.models.scene_index_item import SceneIndexItem
from data.models.object_index_item import ObjectIndexItem

@dataclass
class KnowledgeGraphNodeDC:
    image_path: str
    node_id: Optional[str] = None
    faces: List[FaceIndexItemDC] = field(default_factory=list)
    scenes: List[SceneIndexItemDC] = field(default_factory=list)
    objects: List[ObjectIndexItemDC] = field(default_factory=list)
    metadata: Optional[MetaDataIndexItem] = None
    neighbours: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())

    
    def __post_init__(self):
        if self.node_id is None:
            import os
            self.node_id = str(uuid4())
    
    def add_face(self, face_data: FaceIndexItemDC):
        self.faces.append(face_data)
        self.updated_at = datetime.now().isoformat()
    
    def add_scene(self, scene_data: SceneIndexItemDC):
        self.scenes.append(scene_data)
        self.updated_at = datetime.now().isoformat()
    
    def add_object(self, object_data: ObjectIndexItem):
        self.objects.append(object_data)
        self.updated_at = datetime.now().isoformat()
    
    def set_metadata(self, metadata: MetaDataIndexItem):
        self.metadata = metadata
        self.updated_at = datetime.now().isoformat()
    
    def is_neighbour(self, neighbour: 'KnowledgeGraphNodeDC') -> bool:
        if neighbour.node_id in self.neighbours:
            return True
        return False

    def get_face_similarity_score(
        self,
        node: 'KnowledgeGraphNodeDC',
        store: 'FaceEmbeddingStoreFAISS'
    ) -> float:
        face_score = 0.0
        for face in self.faces:
            for other_face in node.faces:
                face_score += store.get_similarity_score(face, other_face)
        return face_score
    
    def get_scene_similarity_score(
        self,
        node: 'KnowledgeGraphNodeDC',
        store: 'SceneEmbeddingStoreFAISS'
    ) -> float:
        scene_score = 0.0
        for scene in self.scenes:
            for other_scene in node.scenes:
                scene_score += store.get_similarity_score(scene, other_scene)
        return scene_score
    
    def get_object_similarity_score(
        self,
        node: 'KnowledgeGraphNodeDC',
        store: 'ObjectEmbeddingStoreFAISS'
    ) -> float:
        object_score = 0.0
        for object in self.objects:
            for other_object in node.objects:
                object_score += store.get_similarity_score(object, other_object)
        return object_score
    
    def get_similarity_score(
        self, 
        node: 'KnowledgeGraphNodeDC',
        face_store: 'FaceEmbeddingStoreFAISS',
        scene_store: 'SceneEmbeddingStoreFAISS',
        object_store: 'ObjectEmbeddingStoreFAISS'
    ) -> float:
        if self.node_id == node.node_id:
            return [0.0, 0.0, 0.0]

        face_score = 0.0
        scene_score = 0.0
        object_score = 0.0

        for face in self.faces:
            for other_face in node.faces:
                face_score += face_store.get_similarity_score(face, other_face)

        for scene in self.scenes:
            for other_scene in node.scenes:
                scene_score += scene_store.get_similarity_score(scene, other_scene)

        for object in self.objects:
            for other_object in node.objects:
                object_score += object_store.get_similarity_score(object, other_object)

        return [face_score, scene_score, object_score]

        # for face in self.faces:
        #     for other_face in node.faces:
        #         temp = face_store.get_similarity_score(face, other_face)
        #         print(temp)
        #         face_score += temp

        # for scene in self.scenes:
        #     for other_scene in node.scenes:
        #         scene_score += scene_store.get_similarity_score(scene, other_scene)

        # for object in self.objects:
        #     for other_object in node.objects:
        #         temp = object_store.get_similarity_score(object, other_object)
        #         print(temp)
        #         object_score += temp

                
        # if face_score + scene_score + object_score == 0:
        #     return {
        #         'score': 0.0,
        #         'face_score': face_score,
        #         'scene_score': scene_score,
        #         'object_score': object_score
        #     }
        
        # FACE_WEIGHT = 0.3
        # SCENE_WEIGHT = 0.3
        # OBJECT_WEIGHT = 0.4

        # score = face_score + scene_score + object_score / 3

        # if score > 0:
        #     print("FOUND")

        # return {
        #     'score': score,
        #     'face_score': face_score,
        #     'scene_score': scene_score,
        #     'object_score': object_score
        # }

        return score

    def add_neighbour(
        self, 
        neighbour: 'KnowledgeGraphNodeDC',
        score: float,
        threshold: float
    ):
        if neighbour.node_id not in self.neighbours:
            if score >= threshold:
                self.neighbours.append(neighbour.node_id)


    def get_neighbour_ids(self) -> List[str]:
        return [neighbour.node_id for neighbour in self.neighbours]
    
    def to_dict(self, include_neighbours: bool = False) -> Dict[str, Any]:
        data = {
            'node_id': self.node_id,
            'image_path': self.image_path,
            'faces': self.faces,
            'scenes': self.scenes,
            'objects': self.objects,
            'metadata': self.metadata,
            'created_at': self.created_at,
            'updated_at': self.updated_at
        }
        
        if include_neighbours:
            data['neighbours'] = [neighbour.node_id for neighbour in self.neighbours]
        
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'KnowledgeGraphNodeDC':
        node = cls(
            image_path=data['image_path'],
            node_id=data.get('node_id')
        )
        
        node.faces = data.get('faces', [])
        node.scenes = data.get('scenes', [])
        node.objects = data.get('objects', [])
        node.metadata = data.get('metadata')
        node.created_at = data.get('created_at', datetime.now().isoformat())
        node.updated_at = data.get('updated_at', datetime.now().isoformat())
        
        return node
    
    def to_model(self, session_id: str = None) -> 'KnowledgeGraphNode':
        from data.models.index_session import IndexSession
        
        session = None
        if session_id:
            try:
                session = IndexSession.get(IndexSession.session_id == session_id)
            except IndexSession.DoesNotExist:
                pass
        
        knowledge_graph_node = KnowledgeGraphNode(
            image_path=self.image_path,
            node_id=self.node_id,
            session=session
        )

        for face in self.faces:
            node_face_association = NodeFaceAssociation(
                node_id=knowledge_graph_node.node_id,
                face_id=face.face_id,
                similarity_score=face.det_score
            )
            node_face_association.save()

        for scene in self.scenes:
            node_scene_association = NodeSceneAssociation(
                node_id=knowledge_graph_node.node_id,
                scene_id=scene.scene_id,
                similarity_score=scene.confidence
            )
            node_scene_association.save()
        
        for object in self.objects:
            try:
                # Save the object to database first (get_or_create to handle duplicates)
                from data.models.object_index_item import ObjectIndexItem
                object_model, created = ObjectIndexItem.get_or_create(
                    object_id=object.object_id,
                    defaults={
                        'image_path': object.image_path,
                        'node_id': object.node_id,
                        'class_name': object.class_name,
                        'class_id': object.class_id,
                        'confidence': object.confidence,
                        'bbox_x': object.bbox[0] if object.bbox and len(object.bbox) >= 1 else None,
                        'bbox_y': object.bbox[1] if object.bbox and len(object.bbox) >= 2 else None,
                        'bbox_width': object.bbox[2] if object.bbox and len(object.bbox) >= 3 else None,
                        'bbox_height': object.bbox[3] if object.bbox and len(object.bbox) >= 4 else None,
                        'embedding_idx': object.embedding_idx
                    }
                )
                # Update fields if object already existed
                if not created:
                    object_model.image_path = object.image_path
                    object_model.node_id = object.node_id
                    object_model.class_name = object.class_name
                    object_model.class_id = object.class_id
                    object_model.confidence = object.confidence
                    if object.bbox and len(object.bbox) >= 4:
                        object_model.bbox_x = object.bbox[0]
                        object_model.bbox_y = object.bbox[1]
                        object_model.bbox_width = object.bbox[2]
                        object_model.bbox_height = object.bbox[3]
                    object_model.embedding_idx = object.embedding_idx
                    object_model.save()
                
                # Now create the association using the model instance
                node_object_association, _ = NodeObjectAssociation.get_or_create(
                    node_id=knowledge_graph_node.node_id,
                    object_id=object_model,  # Use model instance instead of string
                    defaults={'similarity_score': object.confidence or 0.0}
                )
                if node_object_association.similarity_score != (object.confidence or 0.0):
                    node_object_association.similarity_score = object.confidence or 0.0
                    node_object_association.save()
            except Exception as e:
                print(f"Warning: Failed to save object {object.object_id} or create association: {e}")
                import traceback
                traceback.print_exc()
                continue

        knowledge_graph_node.save()

        return knowledge_graph_node

    @classmethod
    def from_model(self, model: 'KnowledgeGraphNode') -> 'KnowledgeGraphNodeDC':
        # Get association IDs with error handling
        # Access foreign key IDs directly to avoid resolving missing foreign keys
        face_ids = []
        try:
            face_models = list(NodeFaceAssociation.select().where(NodeFaceAssociation.node_id == model.node_id))
            for face_model in face_models:
                try:
                    # Try to get the ID directly from the foreign key field
                    # Peewee stores FK as fieldname_id for the ID
                    face_id_val = getattr(face_model, 'face_id_id', None)
                    if face_id_val is None:
                        # Fallback: try to access the foreign key object
                        try:
                            face_id_obj = face_model.face_id
                            face_id_val = face_id_obj.face_id if hasattr(face_id_obj, 'face_id') else str(face_id_obj)
                        except Exception:
                            # Foreign key doesn't exist, skip this association
                            continue
                    face_ids.append(str(face_id_val))
                except Exception as e:
                    print(f"Warning: Error getting face_id from association: {e}")
                    continue
        except Exception as e:
            print(f"Warning: Error loading face associations for node {model.node_id}: {e}")
            face_ids = []
        
        scene_ids = []
        try:
            scene_models = list(NodeSceneAssociation.select().where(NodeSceneAssociation.node_id == model.node_id))
            for scene_model in scene_models:
                try:
                    # Try to get the ID directly from the foreign key field
                    scene_id_val = getattr(scene_model, 'scene_id_id', None)
                    if scene_id_val is None:
                        # Fallback: try to access the foreign key object
                        try:
                            scene_id_obj = scene_model.scene_id
                            scene_id_val = scene_id_obj.scene_id if hasattr(scene_id_obj, 'scene_id') else str(scene_id_obj)
                        except Exception:
                            # Foreign key doesn't exist, skip this association
                            continue
                    scene_ids.append(str(scene_id_val))
                except Exception as e:
                    print(f"Warning: Error getting scene_id from association: {e}")
                    continue
        except Exception as e:
            print(f"Warning: Error loading scene associations for node {model.node_id}: {e}")
            scene_ids = []
        
        object_ids = []
        try:
            object_models = list(NodeObjectAssociation.select().where(NodeObjectAssociation.node_id == model.node_id))
            for object_model in object_models:
                try:
                    # Try to get the ID directly from the foreign key field
                    object_id_val = getattr(object_model, 'object_id_id', None)
                    if object_id_val is None:
                        # Fallback: try to access the foreign key object
                        try:
                            object_id_obj = object_model.object_id
                            object_id_val = object_id_obj.object_id if hasattr(object_id_obj, 'object_id') else str(object_id_obj)
                        except Exception:
                            # Foreign key doesn't exist, skip this association
                            continue
                    object_ids.append(str(object_id_val))
                except Exception as e:
                    print(f"Warning: Error getting object_id from association: {e}")
                    continue
        except Exception as e:
            print(f"Warning: Error loading object associations for node {model.node_id}: {e}")
            object_ids = []

        # Load items with error handling for missing items
        faces = []
        if face_ids:
            try:
                face_models = list(FaceIndexItem.select().where(FaceIndexItem.face_id.in_(face_ids)))
                for face_model in face_models:
                    try:
                        faces.append(FaceIndexItemDC.from_model(face_model))
                    except Exception as e:
                        print(f"Warning: Error converting face {face_model.face_id}: {e}")
                        continue
            except Exception as e:
                print(f"Warning: Error loading faces for node {model.node_id}: {e}")
                faces = []
        
        # Fallback: if no faces found via associations, try querying directly by node_id or image_path
        if not faces:
            try:
                direct_face_models = list(FaceIndexItem.select().where(
                    (FaceIndexItem.node_id == model.node_id) | (FaceIndexItem.image_path == model.image_path)
                ))
                for face_model in direct_face_models:
                    try:
                        face_dc = FaceIndexItemDC.from_model(face_model)
                        # Avoid duplicates
                        if not any(f.face_id == face_dc.face_id for f in faces):
                            faces.append(face_dc)
                    except Exception as e:
                        print(f"Warning: Error converting direct face {face_model.face_id}: {e}")
                        continue
            except Exception as e:
                print(f"Warning: Error loading faces directly for node {model.node_id}: {e}")
        
        scenes = []
        if scene_ids:
            try:
                scene_models = list(SceneIndexItem.select().where(SceneIndexItem.scene_id.in_(scene_ids)))
                for scene_model in scene_models:
                    try:
                        scenes.append(SceneIndexItemDC.from_model(scene_model))
                    except Exception as e:
                        print(f"Warning: Error converting scene {scene_model.scene_id}: {e}")
                        continue
            except Exception as e:
                print(f"Warning: Error loading scenes for node {model.node_id}: {e}")
                scenes = []
        
        # Fallback: if no scenes found via associations, try querying directly by node_id or image_path
        if not scenes:
            try:
                direct_scene_models = list(SceneIndexItem.select().where(
                    (SceneIndexItem.node_id == model.node_id) | (SceneIndexItem.image_path == model.image_path)
                ))
                for scene_model in direct_scene_models:
                    try:
                        scene_dc = SceneIndexItemDC.from_model(scene_model)
                        # Avoid duplicates
                        if not any(s.scene_id == scene_dc.scene_id for s in scenes):
                            scenes.append(scene_dc)
                    except Exception as e:
                        print(f"Warning: Error converting direct scene {scene_model.scene_id}: {e}")
                        continue
            except Exception as e:
                print(f"Warning: Error loading scenes directly for node {model.node_id}: {e}")
        
        objects = []
        if object_ids:
            try:
                object_models = list(ObjectIndexItem.select().where(ObjectIndexItem.object_id.in_(object_ids)))
                for object_model in object_models:
                    try:
                        obj_dc = ObjectIndexItemDC.from_model(object_model)
                        objects.append(obj_dc)
                    except Exception as e:
                        print(f"Warning: Error converting object {object_model.object_id}: {e}")
                        continue
            except Exception as e:
                print(f"Warning: Error loading objects for node {model.node_id}: {e}")
                objects = []
        
        # Fallback: if no objects found via associations, try querying directly by node_id or image_path
        if not objects:
            try:
                # Try by node_id first
                direct_object_models = list(ObjectIndexItem.select().where(
                    (ObjectIndexItem.node_id == model.node_id) | (ObjectIndexItem.image_path == model.image_path)
                ))
                for object_model in direct_object_models:
                    try:
                        obj_dc = ObjectIndexItemDC.from_model(object_model)
                        # Avoid duplicates
                        if not any(obj.object_id == obj_dc.object_id for obj in objects):
                            objects.append(obj_dc)
                    except Exception as e:
                        print(f"Warning: Error converting direct object {object_model.object_id}: {e}")
                        continue
            except Exception as e:
                print(f"Warning: Error loading objects directly for node {model.node_id}: {e}")


        return KnowledgeGraphNodeDC(
            image_path=model.image_path,
            node_id=model.node_id,
            faces=faces,
            scenes=scenes,
            objects=objects,
            created_at=model.created_at,
            updated_at=model.updated_at,
        )
    
    def get_summary(self) -> Dict[str, Any]:
        return {
            'node_id': self.node_id,
            'image_path': self.image_path,
            'num_faces': len(self.faces),
            'num_scenes': len(self.scenes),
            'num_objects': len(self.objects),
            'has_metadata': self.metadata is not None,
            'num_neighbours': len(self.neighbours),
            'created_at': self.created_at,
            'updated_at': self.updated_at
        }
    
    def __repr__(self) -> str:
        return (f"KnowledgeGraphNode(node_id='{self.node_id}', "
                f"image_path='{self.image_path}', "
                f"faces={len(self.faces)}, "
                f"scenes={len(self.scenes)}, "
                f"objects={len(self.objects)}, "
                f"neighbours={len(self.neighbours)})")
    
    def __eq__(self, other) -> bool:
        if not isinstance(other, KnowledgeGraphNodeDC):
            return False
        return self.node_id == other.node_id
    
    def __hash__(self) -> int:
        return hash(self.node_id)
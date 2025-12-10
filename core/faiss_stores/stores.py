"""
Centralized embedding store instances.
Stores are initialized lazily after the database is ready.
"""

from typing import Optional, Tuple
from core.face_indexer.embedding_store import FaceEmbeddingStoreFAISS
from core.scene_indexer.embedding_store import SceneEmbeddingStoreFAISS
from core.object_indexer.embedding_store import ObjectEmbeddingStoreFAISS

face_store: Optional[FaceEmbeddingStoreFAISS] = None
scene_store: Optional[SceneEmbeddingStoreFAISS] = None
object_store: Optional[ObjectEmbeddingStoreFAISS] = None


def init_stores() -> Tuple[FaceEmbeddingStoreFAISS, SceneEmbeddingStoreFAISS, ObjectEmbeddingStoreFAISS]:
    """Initialize embedding stores lazily."""
    global face_store, scene_store, object_store

    if face_store is None:
        face_store = FaceEmbeddingStoreFAISS(store_path=".indexes/face_embedding_store")
    if scene_store is None:
        scene_store = SceneEmbeddingStoreFAISS(store_path=".indexes/scene_embedding_store")
    if object_store is None:
        object_store = ObjectEmbeddingStoreFAISS(store_path=".indexes/object_embedding_store")

    return face_store, scene_store, object_store


def get_stores() -> Tuple[FaceEmbeddingStoreFAISS, SceneEmbeddingStoreFAISS, ObjectEmbeddingStoreFAISS]:
    """Return initialized stores (init if needed)."""
    return init_stores()


__all__ = ['face_store', 'scene_store', 'object_store', 'get_stores', 'init_stores']
from typing import List, Any
from core.face_indexer.embedding_store import FaceEmbeddingStoreFAISS
from core.scene_indexer.embedding_store import SceneEmbeddingStoreFAISS
from core.object_indexer.embedding_store import ObjectEmbeddingStoreFAISS
from data.models.index_session import IndexSession
from core.knowledge_graph.node import KnowledgeGraphNodeDC
from core.knowledge_graph.network import KnowledgeGraph
from data.models.face_index_item import FaceIndexItem
from data.models.scene_index_item import SceneIndexItem
from data.models.knowledge_graph.node import KnowledgeGraphNode
from uuid import uuid4
import gc
import os
import networkx as nx
from data.database import get_database

db = get_database()


def get_image_paths(folder_path: str) -> List[str]:
    image_paths = []
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp')):
                image_paths.append(os.path.join(root, file))
    return image_paths

def index_images(
    image_paths: List[str],
    face_store: FaceEmbeddingStoreFAISS = None,
    scene_store: SceneEmbeddingStoreFAISS = None,
    object_store: ObjectEmbeddingStoreFAISS = None,
    index_session: IndexSession = None,
    face_knowledge_graph: KnowledgeGraph = None,
    scene_knowledge_graph: KnowledgeGraph = None,
    object_knowledge_graph: KnowledgeGraph = None,
    min_confidence: float = 0.7,
    similarity_threshold: float = 0.6,
    scene_min_confidence: float = 0.7,
    scene_top_k: int = 5
):
    for idx, image_path in enumerate(image_paths):
        try:
            print(f"  Processing image {idx+1}/{len(image_paths)}: {os.path.basename(image_path)}")
            
            # Generate node_id first so we can pass it to indexers
            node_id = str(uuid4())
            
            # Process each indexer separately to isolate errors
            face_items = []
            try:
                face_items = face_store.add_faces_from_image(
                    image_path, 
                    min_confidence=min_confidence,
                    similarity_threshold=similarity_threshold,
                    node_id=node_id
                )
                print(f"    ✓ Faces: {len(face_items)}")
            except Exception as e:
                print(f"    ✗ Face indexing failed: {e}")
            
            scene_items = []
            try:
                scene_items = scene_store.add_scenes_from_image(
                    image_path, 
                    node_id=node_id,
                    min_confidence=scene_min_confidence,
                    top_k=scene_top_k
                )
                print(f"    ✓ Scenes: {len(scene_items)}")
            except Exception as e:
                print(f"    ✗ Scene indexing failed: {e}")
            
            object_items = []
            # Skip object detection if it's causing issues - make it optional
            # Uncomment the try block below to enable object detection
            try:
                print(f"    → Starting object detection...", flush=True)
                object_items = object_store.add_objects_from_image(
                    image_path, 
                    node_id=node_id,
                    min_confidence=0.25,  # Reuse face min_confidence for objects
                    top_k=3  # Default top_k for objects
                )
                print(f"    ✓ Objects: {len(object_items)}", flush=True)
            except KeyboardInterrupt:
                raise  # Re-raise keyboard interrupt
            except Exception as e:
                print(f"    ✗ Object indexing failed: {e}", flush=True)
                import traceback
                print("=" * 60, flush=True)
                print("FULL TRACEBACK:", flush=True)
                traceback.print_exc()
                print("=" * 60, flush=True)
                print(f"    → Continuing without object detection for this image", flush=True)
                # Continue processing even if object indexing fails
                object_items = []

            # Create nodes
            face_node = KnowledgeGraphNodeDC(
                image_path=image_path,
                node_id=node_id,
                faces=face_items,
                scenes=[],
                objects=[]
            )

            scene_node = KnowledgeGraphNodeDC(
                image_path=image_path,
                node_id=node_id,
                faces=[],
                scenes=scene_items,
                objects=[]
            )

            object_node = KnowledgeGraphNodeDC(
                image_path=image_path,
                node_id=node_id,
                faces=[],
                scenes=[],
                objects=object_items
            )

            face_knowledge_graph.add_node(face_node)
            scene_knowledge_graph.add_node(scene_node)
            object_knowledge_graph.add_node(object_node)

            # Save nodes to DB (linked to session)
            try:
                session_id = index_session.session_id if index_session else None
                # Save face node (this will also save associations)
                face_node.to_model(session_id=session_id)
                # Also save scene node to ensure it's in the database
                scene_node.to_model(session_id=session_id)
                # Also save object node to ensure it's in the database
                object_node.to_model(session_id=session_id)
                print(f"    ✓ Nodes saved to DB (session: {session_id})")
            
            except Exception as e:
                print(f"    ✗ Failed to save nodes: {e}")
                import traceback
                traceback.print_exc()
            finally:
                with db.atomic():
                    # Use get_or_create to handle existing nodes
                    knowledge_graph_node, created = KnowledgeGraphNode.get_or_create(
                        image_path=image_path,
                        defaults={
                            'node_id': node_id,
                            'session': index_session
                        }
                    )
                    # If node already existed, update node_id and session if needed
                    if not created:
                        if knowledge_graph_node.node_id != node_id:
                            knowledge_graph_node.node_id = node_id
                        if knowledge_graph_node.session != index_session:
                            knowledge_graph_node.session = index_session
                        knowledge_graph_node.save()


            del face_items, scene_items
            gc.collect()
            
        except Exception as e:
            import traceback
            print(f"  ✗ Error processing {image_path}:")
            print(f"     {traceback.format_exc()}")
            continue
    
    # Save all stores to database
    try:
        print("Saving face store...")
        face_store.save(session_id=index_session.id if index_session else None)

        print("Saving scene store...")
        scene_store.save(session_id=index_session.id if index_session else None)

        print("Saving object store...")
        object_store.save(session_id=index_session.id if index_session else None)

    except Exception as e:
        print(f"Failed to save store: {e}")
        import traceback
        traceback.print_exc()
    
    return face_knowledge_graph, scene_knowledge_graph, None

def build_network(
    knowledge_graph: KnowledgeGraph = None,
    store: Any = None,
    node_type: str = None,
    threshold: float = 0.5
):
    """
    Build network by computing similarity between all pairs of nodes using NetworkX.
    
    Args:
        knowledge_graph: KnowledgeGraph instance with nodes
        store: Embedding store (face_store, scene_store, or object_store)
        node_type: Type of similarity to compute ('face', 'scene', 'object')
        threshold: Minimum similarity score to create an edge
    """
    if not knowledge_graph or len(knowledge_graph.nodes) == 0:
        print("  No nodes to build network from")
        return knowledge_graph
    
    # Get NetworkX graph for efficient operations
    nx_graph = knowledge_graph.get_networkx_graph()
    node_items = list(knowledge_graph.nodes.items())
    num_nodes = len(node_items)
    
    print(f"  Building network for {num_nodes} nodes (type: {node_type})...")
    
    edges_created = 0
    for i in range(num_nodes):
        node_id_i, node_i = node_items[i]
        for j in range(i + 1, num_nodes):
            node_id_j, node_j = node_items[j]
            
            try:
                if node_type == 'face':
                    similarity_score = node_i.get_face_similarity_score(node_j, store)
                elif node_type == 'scene':
                    similarity_score = node_i.get_scene_similarity_score(node_j, store)
                elif node_type == 'object':
                    similarity_score = node_i.get_object_similarity_score(node_j, store)
                else:
                    raise ValueError(f"Invalid node type: {node_type}")
                
                if similarity_score > threshold:
                    knowledge_graph.add_edge(node_id_i, node_id_j, similarity_score)
                    edges_created += 1
            except Exception as e:
                # Skip this pair if similarity computation fails
                print(f"    Warning: Could not compute similarity between {node_id_i} and {node_id_j}: {e}")
                continue
    
    # Get network statistics using NetworkX
    num_edges = nx_graph.number_of_edges()
    num_connected_components = nx.number_connected_components(nx_graph)
    
    print(f"  ✓ Network built: {edges_created} edges created (threshold: {threshold})")
    print(f"    Network stats: {num_edges} total edges, {num_connected_components} connected components")
    
    return knowledge_graph



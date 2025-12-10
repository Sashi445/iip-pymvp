import faiss
import numpy as np
import json
import os
import cv2
from datetime import datetime
from collections import defaultdict
from typing import Optional, List, Dict, Any
from core.face_indexer.index_item import FaceIndexItemDC
from data.models.face_index_item import FaceIndexItem
from data.database import db
import torch
from insightface.app import FaceAnalysis

class FaceEmbeddingStoreFAISS:
    def __init__(self, store_path="face_embedding_store", embedding_dim=512, use_gpu=False):
        self.store_path = store_path
        self.embedding_dim = embedding_dim
        self.use_gpu = use_gpu
        
        self.index = faiss.IndexFlatL2(embedding_dim)
        
        if use_gpu and faiss.get_num_gpus() > 0:
            try:
                res = faiss.StandardGpuResources()
                self.index = faiss.index_cpu_to_gpu(res, 0, self.index)
                self.gpu_available = True
            except Exception as e:
                self.gpu_available = False
        else:
            self.gpu_available = False
        
        self.faces: Dict[str, FaceIndexItemDC] = {}
        self.by_person: Dict[str, List[str]] = defaultdict(list)
        self.by_image: Dict[str, List[str]] = defaultdict(list)
        self.by_node: Dict[str, List[str]] = defaultdict(list)
        
        os.makedirs(store_path, exist_ok=True)
        
        self.index_file = os.path.join(store_path, "faiss_index.bin")
        self.faces_file = os.path.join(store_path, "faces.json")
        self.load()

        self.init_face_detection()
    
    def init_face_detection(self):
        device = "mps" if torch.backends.mps.is_available() else "cpu"

        import platform
        if platform.system() == 'Darwin':  # Mac
            providers = ['CoreMLExecutionProvider', 'CPUExecutionProvider']
        elif torch.cuda.is_available():  # PC with NVIDIA GPU
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        else:  # CPU only
            providers = ['CPUExecutionProvider']
        
        self.face_app = FaceAnalysis(
            name='buffalo_l',
            providers=providers
        )
        self.face_app.prepare(ctx_id=0, det_size=(640, 640))

    def load_face_app(self, face_app_path: str):
        self.face_app = face_app_path
    
    def add_face(self, face_item: FaceIndexItemDC, embedding: np.ndarray):
        embedding = np.array(embedding, dtype=np.float32).flatten()
        
        if len(embedding) != self.embedding_dim:
            raise ValueError(f"Embedding dimension mismatch: expected {self.embedding_dim}, got {len(embedding)}")
        
        embedding_idx = self.index.ntotal
        self.index.add(embedding.reshape(1, -1))
        
        face_item.embedding_idx = embedding_idx
        self.faces[face_item.face_id] = face_item
        
        if face_item.person_id:
            self.by_person[face_item.person_id].append(face_item.face_id)
        if face_item.image_path:
            self.by_image[face_item.image_path].append(face_item.face_id)
        if face_item.node_id:
            self.by_node[face_item.node_id].append(face_item.face_id)
        
        return face_item.face_id
    
    def add_faces_from_image(self, image_path, min_confidence=0.7, 
                            auto_create_person=True, similarity_threshold=0.6, node_id=None):
        img = cv2.imread(image_path)
        if img is None:
            return []
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        faces = self.face_app.get(img_rgb)
        
        face_ids = []
        face_items = []
        for face in faces:
            if face.det_score < min_confidence:
                continue
            
            person_id = None
            if auto_create_person and self.index.ntotal > 0:
                person_id = self.find_matching_person(face.embedding, threshold=similarity_threshold)
            
            if person_id is None and auto_create_person:
                person_id = self._generate_person_id()
            
            face_id = f"face_{len(self.faces):06d}"
            face_item = FaceIndexItemDC(
                face_id=face_id,
                image_path=image_path,
                node_id=node_id,
                person_id=person_id,
                det_score=float(face.det_score),
                age=int(face.age) if hasattr(face, 'age') and face.age is not None else None,
                gender='M' if (hasattr(face, 'gender') and face.gender == 1) else 'F' if hasattr(face, 'gender') else None,
                bbox=face.bbox.tolist() if hasattr(face.bbox, 'tolist') else list(face.bbox)
            )
            
            self.add_face(face_item, face.embedding)
            face_ids.append(face_id)
            face_items.append(face_item)
        
        return face_items
    
    def find_matching_person(self, embedding, threshold=0.6, top_k=1):
        if self.index.ntotal == 0:
            return None
        
        embedding = np.array(embedding, dtype=np.float32).flatten().reshape(1, -1)
        
        search_k = min(max(top_k * 3, 10), self.index.ntotal)
        distances, indices = self.index.search(embedding, search_k)
        
        similarities = 1 - (distances[0] ** 2 / 2)
        
        matches = []
        for idx, sim in zip(indices[0], similarities):
            if sim >= threshold:
                face_item = next((f for f in self.faces.values() if f.embedding_idx == idx), None)
                if face_item and face_item.person_id:
                    matches.append({
                        'person_id': face_item.person_id,
                        'similarity': float(sim),
                        'face_id': face_item.face_id
                    })
                    if len(matches) >= top_k:
                        break
        
        if len(matches) == 0:
            return None if top_k == 1 else []
        
        if top_k == 1:
            return matches[0]['person_id']
        else:
            return matches
    
    def search_similar_faces(self, embedding, threshold=0.6, top_k=10):
        if self.index.ntotal == 0:
            return []
        
        embedding = np.array(embedding, dtype=np.float32).flatten().reshape(1, -1)
        
        search_k = min(top_k * 3, self.index.ntotal)
        distances, indices = self.index.search(embedding, search_k)
        
        similarities = 1 - (distances[0] ** 2 / 2)
        
        results = []
        for idx, sim in zip(indices[0], similarities):
            if sim >= threshold and len(results) < top_k:
                face_item = next((f for f in self.faces.values() if f.embedding_idx == idx), None)
                if face_item:
                    result = face_item.to_dict()
                    result['similarity'] = float(sim)
                    results.append(result)
        
        return results
    
    def get_face(self, face_id: str) -> Optional[FaceIndexItemDC]:
        return self.faces.get(face_id)
    
    def get_faces_by_person(self, person_id: str) -> List[FaceIndexItemDC]:
        face_ids = self.by_person.get(person_id, [])
        return [self.faces[fid] for fid in face_ids if fid in self.faces]
    
    def get_faces_by_image(self, image_path: str) -> List[FaceIndexItemDC]:
        face_ids = self.by_image.get(image_path, [])
        return [self.faces[fid] for fid in face_ids if fid in self.faces]
    
    def get_faces_by_node(self, node_id: str) -> List[FaceIndexItemDC]:
        face_ids = self.by_node.get(node_id, [])
        return [self.faces[fid] for fid in face_ids if fid in self.faces]
    
    def get_all_persons(self) -> List[str]:
        return list(self.by_person.keys())
    
    def get_statistics(self):
        total_faces = self.index.ntotal
        total_persons = len(self.by_person)
        
        faces_per_person = [len(face_ids) for face_ids in self.by_person.values()]
        
        return {
            'total_faces': total_faces,
            'total_persons': total_persons,
            'avg_faces_per_person': float(np.mean(faces_per_person)) if faces_per_person else 0,
            'max_faces_per_person': max(faces_per_person) if faces_per_person else 0,
            'min_faces_per_person': min(faces_per_person) if faces_per_person else 0,
            'using_gpu': self.gpu_available
        }
    
    def filter_by_min_score(self, min_score=0.7):
        face_ids_to_remove = []
        for face_id, face_item in self.faces.items():
            if face_item.det_score is None or face_item.det_score < min_score:
                face_ids_to_remove.append(face_id)
        
        if len(face_ids_to_remove) == 0:
            return 0
        
        return self._remove_faces(face_ids_to_remove)
    
    def _remove_faces(self, face_ids_to_remove):
        indices_to_remove = set()
        for face_id in face_ids_to_remove:
            face_item = self.faces.get(face_id)
            if face_item and face_item.embedding_idx is not None:
                indices_to_remove.add(face_item.embedding_idx)
        
        if len(indices_to_remove) == 0:
            return 0
        
        if self.gpu_available:
            cpu_index = faiss.index_gpu_to_cpu(self.index)
            embeddings_list = []
            for i in range(cpu_index.ntotal):
                if i not in indices_to_remove:
                    embedding = cpu_index.reconstruct(i)
                    embeddings_list.append(embedding)
        else:
            embeddings_list = []
            for i in range(self.index.ntotal):
                if i not in indices_to_remove:
                    embedding = self.index.reconstruct(i)
                    embeddings_list.append(embedding)
        
        new_faces = {}
        new_by_person = defaultdict(list)
        new_by_image = defaultdict(list)
        new_by_node = defaultdict(list)
        
        new_idx = 0
        for face_id, face_item in self.faces.items():
            if face_id not in face_ids_to_remove:
                face_item.embedding_idx = new_idx
                new_faces[face_id] = face_item
                
                if face_item.person_id:
                    new_by_person[face_item.person_id].append(face_id)
                if face_item.image_path:
                    new_by_image[face_item.image_path].append(face_id)
                if face_item.node_id:
                    new_by_node[face_item.node_id].append(face_id)
                
                new_idx += 1
        
        new_index = faiss.IndexFlatL2(self.embedding_dim)
        if len(embeddings_list) > 0:
            embeddings_array = np.array(embeddings_list, dtype=np.float32)
            new_index.add(embeddings_array)
        
        if self.gpu_available and faiss.get_num_gpus() > 0:
            try:
                res = faiss.StandardGpuResources()
                self.index = faiss.index_cpu_to_gpu(res, 0, new_index)
            except Exception:
                self.index = new_index
                self.gpu_available = False
        else:
            self.index = new_index
        
        self.faces = new_faces
        self.by_person = new_by_person
        self.by_image = new_by_image
        self.by_node = new_by_node
        
        return len(face_ids_to_remove)
    
    def _generate_person_id(self):
        existing_ids = set(self.by_person.keys())
        counter = len(existing_ids)
        
        while f"person_{counter:04d}" in existing_ids:
            counter += 1
        
        return f"person_{counter:04d}"
    
    def get_embedding(self, embedding_idx: int) -> Optional[np.ndarray]:
        if embedding_idx >= self.index.ntotal:
            return None
        
        if self.gpu_available:
            cpu_index = faiss.index_gpu_to_cpu(self.index)
            return cpu_index.reconstruct(embedding_idx)
        else:
            return self.index.reconstruct(embedding_idx)
    
    def save(self, session_id: str = None):
        # Save FAISS index
        if self.index.ntotal > 0:
            if self.gpu_available:
                cpu_index = faiss.index_gpu_to_cpu(self.index)
                faiss.write_index(cpu_index, self.index_file)
            else:
                faiss.write_index(self.index, self.index_file)
        
        # Save faces to SQLite with upsert logic
        with db.atomic():
            for face_id, face_dc in self.faces.items():
                # Check if face exists
                existing = FaceIndexItem.select().where(
                    FaceIndexItem.face_id == face_id
                ).first()
                
                if existing:
                    # Update existing
                    existing.image_path = face_dc.image_path
                    existing.node_id = face_dc.node_id
                    existing.person_id = face_dc.person_id
                    existing.embedding_idx = face_dc.embedding_idx
                    existing.det_score = face_dc.det_score
                    existing.age = face_dc.age
                    existing.gender = face_dc.gender
                    
                    if face_dc.bbox and len(face_dc.bbox) >= 4:
                        existing.bbox_x = face_dc.bbox[0]
                        existing.bbox_y = face_dc.bbox[1]
                        existing.bbox_width = face_dc.bbox[2]
                        existing.bbox_height = face_dc.bbox[3]
                    
                    existing.save()
                else:
                    # Insert new (need to handle None bbox)
                    face_model = face_dc.to_model() if face_dc.bbox else self._create_face_model_safe(face_dc)
                    face_model.save()
        
        print(f"✓ Saved {len(self.faces)} faces to database")

    def _create_face_model_safe(self, face_dc):
        """Safely create FaceIndexItem handling None bbox"""
        bbox_data = {}
        if face_dc.bbox and len(face_dc.bbox) >= 4:
            bbox_data = {
                'bbox_x': face_dc.bbox[0],
                'bbox_y': face_dc.bbox[1],
                'bbox_width': face_dc.bbox[2],
                'bbox_height': face_dc.bbox[3],
            }
        
        return FaceIndexItem(
            face_id=face_dc.face_id,
            image_path=face_dc.image_path,
            node_id=face_dc.node_id,
            person_id=face_dc.person_id,
            embedding_idx=face_dc.embedding_idx,
            det_score=face_dc.det_score,
            age=face_dc.age,
            gender=face_dc.gender,
            **bbox_data
        )

    
    def load(self):
        # Load FAISS index
        if os.path.exists(self.index_file):
            cpu_index = faiss.read_index(self.index_file)
            
            if self.use_gpu and faiss.get_num_gpus() > 0:
                try:
                    res = faiss.StandardGpuResources()
                    self.index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
                    self.gpu_available = True
                except Exception as e:
                    self.index = cpu_index
                    self.gpu_available = False
            else:
                self.index = cpu_index
                self.gpu_available = False
        
        # Clear and rebuild dictionaries
        self.faces = {}
        self.by_person = defaultdict(list)
        self.by_image = defaultdict(list)
        self.by_node = defaultdict(list)
        
        # Load all faces from database
        all_faces = FaceIndexItem.select()
        for face_model in all_faces:
            face_dc = FaceIndexItemDC.from_model(face_model)
            
            # Add to main dictionary
            self.faces[face_dc.face_id] = face_dc 
            
            # Rebuild lookup dictionaries
            if face_dc.person_id:
                self.by_person[face_dc.person_id].append(face_dc.face_id)
            if face_dc.image_path:
                self.by_image[face_dc.image_path].append(face_dc.face_id)
            if face_dc.node_id:
                self.by_node[face_dc.node_id].append(face_dc.face_id)
        
        print(f"✓ Loaded {len(self.faces)} faces from database")
        
        # if os.path.exists(self.faces_file):
        #     with open(self.faces_file, 'r') as f:
        #         data = json.load(f)
            
        #     self.faces = {
        #         fid: FaceIndexItemDC.from_dict(face_data)
        #         for fid, face_data in data.get('faces', {}).items()
        #     }
        #     self.by_person = defaultdict(list, data.get('by_person', {}))
        #     self.by_image = defaultdict(list, data.get('by_image', {}))
        #     self.by_node = defaultdict(list, data.get('by_node', {}))

    def get_similarity_score(self, a: 'FaceIndexItemDC', b: 'FaceIndexItemDC') -> float:
            a_embedding = self.get_embedding(a.embedding_idx)
            b_embedding = self.get_embedding(b.embedding_idx)

            if a_embedding is None or b_embedding is None:
                return 0.0

            a_embedding = a_embedding.flatten() 
            b_embedding = b_embedding.flatten()

            return np.dot(a_embedding, b_embedding) / (np.linalg.norm(a_embedding) * np.linalg.norm(b_embedding))
import faiss
import numpy as np
import json
import os
import cv2
from datetime import datetime
from collections import defaultdict
from typing import Optional, List, Dict, Any
from core.scene_indexer.index_item import SceneIndexItemDC
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from data.database import db

class SceneEmbeddingStoreFAISS:

    def __init__(self, store_path="scene_embedding_store", embedding_dim=2048, use_gpu=False):
        import torch
        import torchvision.models as models
        import torchvision.transforms as transforms
        
        self.store_path = store_path
        self.embedding_dim = embedding_dim
        self.use_gpu = use_gpu
        
        # Initialize FAISS index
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
        
        # Detect device
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        
        # Initialize Places365 ResNet50 model
        print("Loading Places365 scene classification model...")
        
        try:
            # Create ResNet50 with 365 output classes (for Places365)
            model = models.resnet50(num_classes=365)
            
            # Download and load Places365 pre-trained weights
            checkpoint_url = 'http://places2.csail.mit.edu/models_places365/resnet50_places365.pth.tar'
            checkpoint = torch.hub.load_state_dict_from_url(
                checkpoint_url,
                model_dir=store_path,
                map_location=self.device,
                progress=True
            )
            
            # Remove 'module.' prefix from keys (if present)
            state_dict = {k.replace('module.', ''): v for k, v in checkpoint['state_dict'].items()}
            model.load_state_dict(state_dict)
            
            self.places365_model = model.to(self.device)
            self.places365_model.eval()
            
            print(f"✓ Places365 model loaded on {self.device}")
            
        except Exception as e:
            print(f"Warning: Failed to load Places365 model: {e}")
            print("Using ImageNet ResNet50 as fallback")
            from torchvision.models import ResNet50_Weights
            self.places365_model = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
            self.places365_model = self.places365_model.to(self.device)
            self.places365_model.eval()
        
        # Image preprocessing
        self.places365_preprocess = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        # Load class labels
        self.places365_labels = self._load_places365_labels()
        
        # Data structures
        self.scenes: Dict[str, SceneIndexItemDC] = {}
        self.by_label: Dict[str, List[str]] = defaultdict(list)
        self.by_image: Dict[str, List[str]] = defaultdict(list)
        self.by_node: Dict[str, List[str]] = defaultdict(list)
        
        # Create directory
        os.makedirs(store_path, exist_ok=True)
        
        # File paths
        self.index_file = os.path.join(store_path, "faiss_index.bin")
        self.scenes_file = os.path.join(store_path, "scenes.json")
        
        # Load existing data
        self.load()

    def add_scene(self, scene_item: SceneIndexItemDC, embedding: np.ndarray):
        embedding = np.array(embedding, dtype=np.float32).flatten()
        
        if len(embedding) != self.embedding_dim:
            raise ValueError(f"Embedding dimension mismatch: expected {self.embedding_dim}, got {len(embedding)}")
        
        embedding_idx = self.index.ntotal
        self.index.add(embedding.reshape(1, -1))
        
        scene_item.embedding_idx = embedding_idx
        self.scenes[scene_item.scene_id] = scene_item
        
        if scene_item.scene_label:
            self.by_label[scene_item.scene_label].append(scene_item.scene_id)
        if scene_item.image_path:
            self.by_image[scene_item.image_path].append(scene_item.scene_id)
        if scene_item.node_id:
            self.by_node[scene_item.node_id].append(scene_item.scene_id)
        
        return scene_item.scene_id
    
    def _load_places365_labels(self):
        """
        Load Places365 scene category labels from file.
        Falls back to downloading if not present, then to generic labels.
        """
        import os
        
        # Try to load from local file first
        labels_file = os.path.join(self.store_path, "places365_labels.txt")
        
        if os.path.exists(labels_file):
            try:
                with open(labels_file, 'r') as f:
                    labels = [line.strip() for line in f.readlines()]
                print(f"✓ Loaded {len(labels)} Places365 labels from file")
                return labels
            except Exception as e:
                print(f"Warning: Failed to load labels file: {e}")
        
        # Try to download official labels
        try:
            import urllib.request
            
            print("Downloading Places365 category labels...")
            url = "https://raw.githubusercontent.com/csailvision/places365/master/categories_places365.txt"
            
            with urllib.request.urlopen(url, timeout=10) as response:
                content = response.read().decode('utf-8')
                labels = [line.split()[0].strip('/').replace('/', '_') for line in content.strip().split('\n')]
            
            # Save for future use
            with open(labels_file, 'w') as f:
                f.write('\n'.join(labels))
            
            print(f"✓ Downloaded and saved {len(labels)} Places365 labels")
            return labels
            
        except Exception as e:
            print(f"Warning: Could not download Places365 labels: {e}")
        
        # Fallback to generic labels
        print("Using generic scene labels")
        return [f"scene_{i:03d}" for i in range(365)]
    
    def add_scenes_from_image(self, image_path, top_k=5, min_confidence=0.1, node_id=None):
        from PIL import Image
        import torch
        
        img = cv2.imread(image_path)
        if img is None:
            return []
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        
        image_tensor = self.places365_preprocess(img_pil).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            x = self.places365_model.conv1(image_tensor)
            x = self.places365_model.bn1(x)
            x = self.places365_model.relu(x)
            x = self.places365_model.maxpool(x)
            x = self.places365_model.layer1(x)
            x = self.places365_model.layer2(x)
            x = self.places365_model.layer3(x)
            x = self.places365_model.layer4(x)
            x = self.places365_model.avgpool(x)
            embedding = x.view(x.size(0), -1).cpu().numpy().flatten()
            
            outputs = self.places365_model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
        
        top_probs, top_indices = probabilities[0].topk(top_k)
        
        scene_ids = []
        scene_items = []
        for prob, scene_idx in zip(top_probs.cpu().numpy(), top_indices.cpu().numpy()):
            if prob < min_confidence:
                continue
            
            scene_id = f"scene_{len(self.scenes):06d}"
            scene_item = SceneIndexItemDC(
                scene_id=scene_id,
                image_path=image_path,
                node_id=node_id,
                scene_label=self.places365_labels[scene_idx],
                confidence=float(prob)
            )
            
            self.add_scene(scene_item, embedding)
            scene_items.append(scene_item)
            scene_ids.append(scene_id)
        
        return scene_items
    
    def search_similar_scenes(self, embedding, threshold=0.7, top_k=10):
        if self.index.ntotal == 0:
            return []
        
        embedding = np.array(embedding, dtype=np.float32).flatten().reshape(1, -1)
        
        search_k = min(top_k * 3, self.index.ntotal)
        distances, indices = self.index.search(embedding, search_k)
        
        similarities = 1 - (distances[0] ** 2 / 2)
        
        results = []
        for idx, sim in zip(indices[0], similarities):
            if sim >= threshold and len(results) < top_k:
                scene_item = next((s for s in self.scenes.values() if s.embedding_idx == idx), None)
                if scene_item:
                    result = scene_item.to_dict()
                    result['similarity'] = float(sim)
                    results.append(result)
        
        return results
    
    def get_scene(self, scene_id: str) -> Optional[SceneIndexItemDC]:
        return self.scenes.get(scene_id)
    
    def get_scenes_by_label(self, label: str) -> List[SceneIndexItemDC]:
        scene_ids = self.by_label.get(label, [])
        return [self.scenes[sid] for sid in scene_ids if sid in self.scenes]
    
    def get_scenes_by_image(self, image_path: str) -> List[SceneIndexItemDC]:
        scene_ids = self.by_image.get(image_path, [])
        return [self.scenes[sid] for sid in scene_ids if sid in self.scenes]
    
    def get_scenes_by_node(self, node_id: str) -> List[SceneIndexItemDC]:
        scene_ids = self.by_node.get(node_id, [])
        return [self.scenes[sid] for sid in scene_ids if sid in self.scenes]
    
    def get_statistics(self):
        total_images = self.index.ntotal
        unique_scenes = len(self.by_label)
        
        scene_counts = {label: len(scene_ids) for label, scene_ids in self.by_label.items()}
        
        return {
            'total_scenes': total_images,
            'unique_scene_labels': unique_scenes,
            'top_scenes': dict(sorted(scene_counts.items(), key=lambda x: x[1], reverse=True)[:10]),
            'using_gpu': self.gpu_available
        }
    
    def filter_by_min_confidence(self, min_confidence=0.1):
        scene_ids_to_remove = []
        for scene_id, scene_item in self.scenes.items():
            if scene_item.confidence is None or scene_item.confidence < min_confidence:
                scene_ids_to_remove.append(scene_id)
        
        if len(scene_ids_to_remove) == 0:
            return 0
        
        return self._remove_scenes(scene_ids_to_remove)
    
    def _remove_scenes(self, scene_ids_to_remove):
        indices_to_remove = set()
        for scene_id in scene_ids_to_remove:
            scene_item = self.scenes.get(scene_id)
            if scene_item and scene_item.embedding_idx is not None:
                indices_to_remove.add(scene_item.embedding_idx)
        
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
        
        new_scenes = {}
        new_by_label = defaultdict(list)
        new_by_image = defaultdict(list)
        new_by_node = defaultdict(list)
        
        new_idx = 0
        for scene_id, scene_item in self.scenes.items():
            if scene_id not in scene_ids_to_remove:
                scene_item.embedding_idx = new_idx
                new_scenes[scene_id] = scene_item
                
                if scene_item.scene_label:
                    new_by_label[scene_item.scene_label].append(scene_id)
                if scene_item.image_path:
                    new_by_image[scene_item.image_path].append(scene_id)
                if scene_item.node_id:
                    new_by_node[scene_item.node_id].append(scene_id)
                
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
        
        self.scenes = new_scenes
        self.by_label = new_by_label
        self.by_image = new_by_image
        self.by_node = new_by_node
        
        return len(scene_ids_to_remove)
    
    def get_embedding(self, embedding_idx: int) -> Optional[np.ndarray]:
        if embedding_idx >= self.index.ntotal:
            return None
        
        if self.gpu_available:
            cpu_index = faiss.index_gpu_to_cpu(self.index)
            return cpu_index.reconstruct(embedding_idx)
        else:
            return self.index.reconstruct(embedding_idx)
    
    def get_similarity_score(self, a: 'SceneIndexItemDC', b: 'SceneIndexItemDC') -> float:
        a_embedding = self.get_embedding(a.embedding_idx)
        b_embedding = self.get_embedding(b.embedding_idx)

        if a_embedding is None or b_embedding is None:
            return 0.0
        
        a_embedding = a_embedding.flatten()
        b_embedding = b_embedding.flatten()

        return np.dot(a_embedding, b_embedding) / (np.linalg.norm(a_embedding) * np.linalg.norm(b_embedding))
            
    
    def save(self, session_id: str = None):
        """Save scenes to FAISS and SQLite"""
        from data.models.scene_index_item import SceneIndexItem
        
        # Save FAISS index
        if self.index.ntotal > 0:
            if self.gpu_available:
                cpu_index = faiss.index_gpu_to_cpu(self.index)
                faiss.write_index(cpu_index, self.index_file)
            else:
                faiss.write_index(self.index, self.index_file)
        
        # Save scenes to SQLite
        with db.atomic():
            for scene_id, scene_dc in self.scenes.items():
                existing = SceneIndexItem.select().where(
                    SceneIndexItem.scene_id == scene_id
                ).first()
                
                if existing:
                    existing.image_path = scene_dc.image_path
                    existing.node_id = scene_dc.node_id
                    existing.scene_label = scene_dc.scene_label
                    existing.confidence = scene_dc.confidence
                    existing.embedding_idx = scene_dc.embedding_idx
                    existing.save()
                else:
                    SceneIndexItem.create(
                        scene_id=scene_id,
                        image_path=scene_dc.image_path,
                        node_id=scene_dc.node_id,
                        scene_label=scene_dc.scene_label,
                        confidence=scene_dc.confidence,
                        embedding_idx=scene_dc.embedding_idx
                    )
        
        print(f"✓ Saved {len(self.scenes)} scenes to database")


    def get_scene_labels(self):
        return list(self.by_label.keys())
    
    def load(self):
        """Load scenes from FAISS and SQLite"""
        from data.models.scene_index_item import SceneIndexItem
        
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
        
        # Load scenes from SQLite
        self.scenes = {}
        self.by_label = defaultdict(list)
        self.by_image = defaultdict(list)
        self.by_node = defaultdict(list)
        
        all_scenes = SceneIndexItem.select()
        for scene_model in all_scenes:
            scene_dc = SceneIndexItemDC(
                scene_id=scene_model.scene_id,
                image_path=scene_model.image_path,
                node_id=scene_model.node_id,
                scene_label=scene_model.scene_label,
                confidence=scene_model.confidence,
                embedding_idx=scene_model.embedding_idx
            )
            
            self.scenes[scene_dc.scene_id] = scene_dc
            
            if scene_dc.scene_label:
                self.by_label[scene_dc.scene_label].append(scene_dc.scene_id)
            if scene_dc.image_path:
                self.by_image[scene_dc.image_path].append(scene_dc.scene_id)
            if scene_dc.node_id:
                self.by_node[scene_dc.node_id].append(scene_dc.scene_id)
        
        print(f"✓ Loaded {len(self.scenes)} scenes from database")

    def get_places365_labels(self):
        labels_path = 'places365_labels.txt'
        if os.path.exists(labels_path):
            with open(labels_path) as f:
                labels = [line.strip().split(' ')[0][3:] for line in f.readlines()]
            return labels
        else:
            import urllib.request
            LABELS_URL = 'https://raw.githubusercontent.com/CSAILVision/places365/master/categories_places365.txt'
            urllib.request.urlretrieve(LABELS_URL, labels_path)
            with open(labels_path) as f:
                labels = [line.strip().split(' ')[0][3:] for line in f.readlines()]
            return labels
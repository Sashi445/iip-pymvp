import faiss
import numpy as np
import json
import os
import cv2
from datetime import datetime
from collections import defaultdict
from typing import Optional, List, Dict, Any, Tuple
from core.object_indexer.index_item import ObjectIndexItemDC
from data.models.object_index_item import ObjectIndexItem
import torch
from ultralytics import YOLO
from transformers import CLIPModel, CLIPProcessor
import torchvision.transforms as transforms
from data.database import db


class ObjectEmbeddingStoreFAISS:
    def __init__(self, store_path="object_embedding_store", embedding_dim=512, use_gpu=False):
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
        
        # Initialize YOLO model
        import torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"      Object store: Using device: {self.device}", flush=True)
        
        try:
            print(f"      → Loading YOLO model...", flush=True)
            # Force YOLO to use CPU to avoid MPS issues on Mac
            self.yolo_model = YOLO('yolov8n.pt')  # Using nano model for speed
            # Set device explicitly to CPU
            if hasattr(self.yolo_model, 'to'):
                try:
                    self.yolo_model.to('cpu')
                except:
                    pass
            print(f"      ✓ YOLO model loaded", flush=True)
        except Exception as e:
            print(f"      ERROR: Failed to load YOLO model: {e}", flush=True)
            import traceback
            traceback.print_exc()
            raise
        
        # Initialize CLIP model (lazy loading - will load on first use)
        print(f"      → CLIP model will be loaded on first use", flush=True)
        self.clip_model = None
        self.clip_processor = None
        
        self.objects: Dict[str, ObjectIndexItemDC] = {}
        self.by_class: Dict[str, List[str]] = defaultdict(list)
        self.by_image: Dict[str, List[str]] = defaultdict(list)
        self.by_node: Dict[str, List[str]] = defaultdict(list)
        
        os.makedirs(store_path, exist_ok=True)
        
        self.index_file = os.path.join(store_path, "faiss_index.bin")
        self.objects_file = os.path.join(store_path, "objects.json")
        self.load()
    
    def _ensure_clip_loaded(self):
        """
        Lazy-load CLIP model only when first needed.
        This prevents blocking the app startup with a 605MB download.
        """
        if self.clip_model is not None:
            return
        
        print("      Loading CLIP model (one-time download ~605MB, please wait)...", flush=True)
        
        try:
            from transformers import CLIPModel, CLIPProcessor
            
            print("      → Downloading CLIP model...", flush=True)
            self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
            self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            
            print("      → Moving CLIP model to device...", flush=True)
            self.clip_model = self.clip_model.to(self.device)
            self.clip_model.eval()
            
            print("      ✓ CLIP model loaded and ready", flush=True)
        except Exception as e:
            print(f"      CRITICAL: Failed to load CLIP model: {e}", flush=True)
            import traceback
            traceback.print_exc()
            raise

    
    def add_object(self, object_item: ObjectIndexItemDC, embedding: np.ndarray):
        embedding = np.array(embedding, dtype=np.float32).flatten()
        
        if len(embedding) != self.embedding_dim:
            raise ValueError(f"Embedding dimension mismatch: expected {self.embedding_dim}, got {len(embedding)}")
        
        embedding_idx = self.index.ntotal
        self.index.add(embedding.reshape(1, -1))
        
        object_item.embedding_idx = embedding_idx
        self.objects[object_item.object_id] = object_item
        
        if object_item.class_name:
            self.by_class[object_item.class_name].append(object_item.object_id)
        if object_item.image_path:
            self.by_image[object_item.image_path].append(object_item.object_id)
        if object_item.node_id:
            self.by_node[object_item.node_id].append(object_item.object_id)
        
        return object_item.object_id
    
    def init_yolo_model(self):
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.yolo_model = YOLO("yolo8n.pt").to(self.device)
    
    def init_clip_model(self):
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_model.to(self.device)
        self.clip_model.eval()
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        # Note: CLIPProcessor doesn't need to be moved to device - it's just for preprocessing
    
    
    def _load_image_rgb(self, image_path: str) -> Optional[np.ndarray]:
        try:
            img = cv2.imread(image_path)
            if img is None:
                print(f"      Warning: Could not read image {image_path}")
                return None
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        except Exception as e:
            print(f"      ERROR: Failed to read/convert image {image_path}: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _resize_for_yolo(self, img_rgb: np.ndarray, max_dim: int = 1280) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        h, w = img_rgb.shape[:2]
        original_shape = (h, w)
        scale_factor = 1.0
        if max(h, w) > max_dim:
            if h > w:
                new_h = max_dim
                new_w = int(w * (max_dim / h))
            else:
                new_w = max_dim
                new_h = int(h * (max_dim / w))
            scale_factor = max_dim / max(h, w)
            img_rgb = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        return img_rgb, scale_factor, original_shape

    def _run_yolo(self, img_rgb: np.ndarray, min_confidence: float):
        import gc
        gc.collect()
        return self.yolo_model(img_rgb, conf=min_confidence, verbose=False)

    def _collect_detections(self, results, scale_factor: float, original_shape: Tuple[int, int]) -> List[Dict[str, Any]]:
        detected = []
        if len(results) == 0:
            return detected
        for result in results:
            try:
                if not hasattr(result, 'boxes') or result.boxes is None:
                    continue
                for box in result.boxes:
                    class_id = int(box.cls.item())
                    class_name = self.yolo_model.names[class_id]
                    confidence = float(box.conf.item())
                    bbox = box.xyxy[0].tolist()
                    x1, y1, x2, y2 = [int(coord) for coord in bbox]
                    if scale_factor < 1.0:
                        x1 = int(x1 / scale_factor)
                        y1 = int(y1 / scale_factor)
                        x2 = int(x2 / scale_factor)
                        y2 = int(y2 / scale_factor)
                    orig_h, orig_w = original_shape
                    x1 = max(0, min(x1, orig_w - 1))
                    y1 = max(0, min(y1, orig_h - 1))
                    x2 = max(0, min(x2, orig_w))
                    y2 = max(0, min(y2, orig_h))
                    if x2 > x1 and y2 > y1:
                        detected.append({
                            'class_id': class_id,
                            'class_name': class_name,
                            'confidence': confidence,
                            'bbox': [x1, y1, x2, y2],
                            'crop_coords': (x1, y1, x2, y2)
                        })
            except Exception as e:
                print(f"      Warning: Failed to process result: {e}")
                import traceback
                traceback.print_exc()
                continue
        return detected

    def _extract_clip_embedding(self, image_array: np.ndarray) -> Optional[np.ndarray]:
        from PIL import Image
        import torch
        try:
            self._ensure_clip_loaded()
            cropped_pil = Image.fromarray(image_array)
            inputs = self.clip_processor(images=cropped_pil, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                emb = self.clip_model.get_image_features(**inputs)
                emb = emb / emb.norm(dim=-1, keepdim=True)
                return emb.cpu().numpy().flatten()
        except Exception as e:
            print(f"      Warning: Failed to extract CLIP embedding: {e}")
            import traceback
            traceback.print_exc()
            return None

    def add_objects_from_image(self, image_path, top_k=10, min_confidence=0.25, node_id=None):
        """
        Detect objects in an image using YOLO, extract embeddings using CLIP, and add to store.
        Returns a list of ObjectIndexItemDC objects that were added.
        """
        try:
            img_rgb = self._load_image_rgb(image_path)
            if img_rgb is None:
                return []

            img_rgb, scale_factor, original_shape = self._resize_for_yolo(img_rgb)
            try:
                results = self._run_yolo(img_rgb, min_confidence)
            except Exception as e:
                print(f"      ERROR: YOLO detection failed: {type(e).__name__}: {e}")
                import traceback
                traceback.print_exc()
                return []

            detections = self._collect_detections(results, scale_factor, original_shape)
            if not detections:
                return []

            # Sort by confidence and keep top_k
            detections.sort(key=lambda x: x['confidence'], reverse=True)
            detections = detections[:top_k]

            object_items = []
            # Use original image for crops
            orig_img = cv2.imread(image_path)
            if orig_img is None:
                print(f"      Warning: Could not reload original image for cropping")
                return []
            orig_img_rgb = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
            h, w = orig_img_rgb.shape[:2]

            for det in detections:
                x1, y1, x2, y2 = det['crop_coords']
                x1 = max(0, min(x1, w - 1))
                y1 = max(0, min(y1, h - 1))
                x2 = max(x1 + 1, min(x2, w))
                y2 = max(y1 + 1, min(y2, h))
                if x2 <= x1 or y2 <= y1:
                    continue

                crop = orig_img_rgb[y1:y2, x1:x2]
                if crop.size == 0 or crop.shape[0] < 1 or crop.shape[1] < 1:
                    continue

                emb = self._extract_clip_embedding(crop)
                if emb is None:
                    continue

                try:
                    object_id = f"obj_{len(self.objects):06d}"
                    object_item = ObjectIndexItemDC(
                        object_id=object_id,
                        image_path=image_path,
                        node_id=node_id,
                        class_name=det['class_name'],
                        class_id=det['class_id'],
                        confidence=det['confidence'],
                        bbox=det['bbox']
                    )
                    self.add_object(object_item, emb)
                    object_items.append(object_item)
                except Exception as e:
                    print(f"      ERROR: Failed to add object {det.get('class_name', 'unknown')}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue

            return object_items
        except KeyboardInterrupt:
            print(f"      INTERRUPTED: User cancelled")
            raise
        except SystemExit:
            print(f"      SYSTEM EXIT: Application exiting")
            raise
        except Exception as e:
            print(f"      CRITICAL UNHANDLED ERROR in add_objects_from_image: {type(e).__name__}: {e}")
            print("=" * 80)
            print("FULL TRACEBACK:")
            import traceback, sys
            traceback.print_exc()
            print("=" * 80)
            sys.stdout.flush()
            return []
    
    def search_similar_objects(self, embedding, threshold=0.7, top_k=10):
        if self.index.ntotal == 0:
            return []
        
        embedding = np.array(embedding, dtype=np.float32).flatten().reshape(1, -1)
        
        search_k = min(top_k * 3, self.index.ntotal)
        distances, indices = self.index.search(embedding, search_k)
        
        similarities = 1 - (distances[0] ** 2 / 2)
        
        results = []
        for idx, sim in zip(indices[0], similarities):
            if sim >= threshold and len(results) < top_k:
                object_item = next((o for o in self.objects.values() if o.embedding_idx == idx), None)
                if object_item:
                    result = object_item.to_dict()
                    result['similarity'] = float(sim)
                    results.append(result)
        
        return results
    
    def get_object(self, object_id: str) -> Optional[ObjectIndexItemDC]:
        return self.objects.get(object_id)
    
    def get_objects_by_class(self, class_name: str) -> List[ObjectIndexItem]:
        object_ids = self.by_class.get(class_name, [])
        return [self.objects[oid] for oid in object_ids if oid in self.objects]
    
    def get_objects_by_image(self, image_path: str) -> List[ObjectIndexItem]:
        object_ids = self.by_image.get(image_path, [])
        return [self.objects[oid] for oid in object_ids if oid in self.objects]
    
    def get_objects_by_node(self, node_id: str) -> List[ObjectIndexItem]:
        object_ids = self.by_node.get(node_id, [])
        return [self.objects[oid] for oid in object_ids if oid in self.objects]
    
    def search_images_by_object(self, class_name, min_confidence=0.25):
        objects = self.get_objects_by_class(class_name)
        
        image_paths = {}
        for obj in objects:
            if obj.confidence and obj.confidence >= min_confidence:
                img_path = obj.image_path
                if img_path:
                    if img_path not in image_paths:
                        image_paths[img_path] = []
                    image_paths[img_path].append(obj)
        
        return image_paths
    
    def get_statistics(self):
        total_objects = self.index.ntotal
        unique_classes = len(self.by_class)
        
        class_counts = {label: len(object_ids) for label, object_ids in self.by_class.items()}
        
        return {
            'total_objects': total_objects,
            'unique_object_classes': unique_classes,
            'top_object_classes': dict(sorted(class_counts.items(), key=lambda x: x[1], reverse=True)[:20]),
            'using_gpu': self.gpu_available
        }
    
    def filter_by_min_confidence(self, min_confidence=0.25):
        object_ids_to_remove = []
        for object_id, object_item in self.objects.items():
            if object_item.confidence is None or object_item.confidence < min_confidence:
                object_ids_to_remove.append(object_id)
        
        if len(object_ids_to_remove) == 0:
            return 0
        
        return self._remove_objects(object_ids_to_remove)
    
    def _remove_objects(self, object_ids_to_remove):
        indices_to_remove = set()
        for object_id in object_ids_to_remove:
            object_item = self.objects.get(object_id)
            if object_item and object_item.embedding_idx is not None:
                indices_to_remove.add(object_item.embedding_idx)
        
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
        
        new_objects = {}
        new_by_class = defaultdict(list)
        new_by_image = defaultdict(list)
        new_by_node = defaultdict(list)
        
        new_idx = 0
        for object_id, object_item in self.objects.items():
            if object_id not in object_ids_to_remove:
                object_item.embedding_idx = new_idx
                new_objects[object_id] = object_item
                
                if object_item.class_name:
                    new_by_class[object_item.class_name].append(object_id)
                if object_item.image_path:
                    new_by_image[object_item.image_path].append(object_id)
                if object_item.node_id:
                    new_by_node[object_item.node_id].append(object_id)
                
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
        
        self.objects = new_objects
        self.by_class = new_by_class
        self.by_image = new_by_image
        self.by_node = new_by_node
        
        return len(object_ids_to_remove)
    
    def get_embedding(self, embedding_idx: int) -> Optional[np.ndarray]:
        if embedding_idx >= self.index.ntotal:
            return None
        
        if self.gpu_available:
            cpu_index = faiss.index_gpu_to_cpu(self.index)
            return cpu_index.reconstruct(embedding_idx)
        else:
            return self.index.reconstruct(embedding_idx)
    
    def get_similarity_score(self, a: 'ObjectIndexItem', b: 'ObjectIndexItem') -> float:
        a_embedding = self.get_embedding(a.embedding_idx)
        b_embedding = self.get_embedding(b.embedding_idx)

        if a_embedding is None or b_embedding is None:
            return 0.0
        
        a_embedding = a_embedding.flatten()
        b_embedding = b_embedding.flatten()

        return np.dot(a_embedding, b_embedding) / (np.linalg.norm(a_embedding) * np.linalg.norm(b_embedding))
            
    def save(self, session_id: str = None):
        """Save objects to FAISS and SQLite"""
        from data.models.object_index_item import ObjectIndexItem as ObjectIndexItemModel
        
        # Save FAISS index
        if self.index.ntotal > 0:
            if self.gpu_available:
                cpu_index = faiss.index_gpu_to_cpu(self.index)
                faiss.write_index(cpu_index, self.index_file)
            else:
                faiss.write_index(self.index, self.index_file)
        
        # Save objects to SQLite
        with db.atomic():
            for obj_id, obj_dc in self.objects.items():
                existing = ObjectIndexItemModel.select().where(
                    ObjectIndexItemModel.object_id == obj_id
                ).first()
                
                if existing:
                    existing.image_path = obj_dc.image_path
                    existing.node_id = obj_dc.node_id
                    existing.class_name = obj_dc.class_name
                    existing.class_id = obj_dc.class_id
                    existing.confidence = obj_dc.confidence
                    existing.embedding_idx = obj_dc.embedding_idx
                    
                    if obj_dc.bbox and len(obj_dc.bbox) >= 4:
                        existing.bbox_x = obj_dc.bbox[0]
                        existing.bbox_y = obj_dc.bbox[1]
                        existing.bbox_width = obj_dc.bbox[2]
                        existing.bbox_height = obj_dc.bbox[3]
                    
                    existing.save()
                else:
                    bbox_data = {}
                    if obj_dc.bbox and len(obj_dc.bbox) >= 4:
                        bbox_data = {
                            'bbox_x': obj_dc.bbox[0],
                            'bbox_y': obj_dc.bbox[1],
                            'bbox_width': obj_dc.bbox[2],
                            'bbox_height': obj_dc.bbox[3],
                        }
                    
                    ObjectIndexItemModel.create(
                        object_id=obj_id,
                        image_path=obj_dc.image_path,
                        node_id=obj_dc.node_id,
                        class_name=obj_dc.class_name,
                        class_id=obj_dc.class_id,
                        confidence=obj_dc.confidence,
                        embedding_idx=obj_dc.embedding_idx,
                        **bbox_data
                    )
        
        print(f"✓ Saved {len(self.objects)} objects to database")
    
    def load(self):
        """Load objects from FAISS and SQLite"""
        from data.models.object_index_item import ObjectIndexItem as ObjectIndexItemModel
        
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
        
        # Load objects from SQLite
        self.objects = {}
        self.by_class = defaultdict(list)
        self.by_image = defaultdict(list)
        self.by_node = defaultdict(list)
        
        all_objects = ObjectIndexItemModel.select()
        for obj_model in all_objects:
            # Rebuild bbox list
            bbox = None
            if obj_model.bbox_x is not None:
                bbox = [obj_model.bbox_x, obj_model.bbox_y, obj_model.bbox_width, obj_model.bbox_height]
            
            obj_dc = ObjectIndexItem(
                object_id=obj_model.object_id,
                image_path=obj_model.image_path,
                node_id=obj_model.node_id,
                class_name=obj_model.class_name,
                class_id=obj_model.class_id,
                confidence=obj_model.confidence,
                bbox=bbox,
                embedding_idx=obj_model.embedding_idx
            )
            
            self.objects[obj_dc.object_id] = obj_dc
            
            if obj_dc.class_name:
                self.by_class[obj_dc.class_name].append(obj_dc.object_id)
            if obj_dc.image_path:
                self.by_image[obj_dc.image_path].append(obj_dc.object_id)
            if obj_dc.node_id:
                self.by_node[obj_dc.node_id].append(obj_dc.object_id)
        
        print(f"✓ Loaded {len(self.objects)} objects from database")

    def search_by_text(self, query: str, top_k: int = 12):
        """Search for objects/images similar to a text query using CLIP text embeddings."""
        if not query or self.index.ntotal == 0:
            return []

        # Ensure CLIP is ready
        self._ensure_clip_loaded()

        # Map embedding_idx -> object for quick lookup
        embedding_map = {}
        for obj in self.objects.values():
            if obj.embedding_idx is not None:
                embedding_map[obj.embedding_idx] = obj

        # Encode text with CLIP
        try:
            # Use list input to avoid character-level tokenization
            inputs = self.clip_processor(text=[query], return_tensors="pt", padding=True, truncation=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                text_emb = self.clip_model.get_text_features(**inputs)
                text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
                text_emb = text_emb.cpu().numpy().astype(np.float32)
        except Exception as e:
            print(f"Warning: Failed to encode text query '{query}': {e}")
            return []

        # Search in FAISS (L2 on normalized vectors approximates cosine similarity)
        search_k = min(top_k * 3, max(self.index.ntotal, top_k))
        distances, indices = self.index.search(text_emb, search_k)

        results = []
        for idx, dist in zip(indices[0], distances[0]):
            if idx == -1:
                continue
            obj = embedding_map.get(idx)
            if not obj:
                continue
            similarity = 1 - dist  # convert distance to similarity score
            results.append((obj, float(similarity)))
            if len(results) >= top_k:
                break

        return results
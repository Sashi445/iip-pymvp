from typing import Optional, Dict, List, Tuple
from core.knowledge_graph.node import KnowledgeGraphNodeDC
import json
from typing import Any
import networkx as nx
import pickle
import os

class KnowledgeGraph:
    def __init__(self):
        # Use NetworkX Graph to store nodes and edges
        self.graph = nx.Graph()
        # Keep a reference to nodes for backward compatibility
        self._nodes: Dict[str, KnowledgeGraphNodeDC] = {}
    
    @property
    def nodes(self) -> Dict[str, KnowledgeGraphNodeDC]:
        """Backward compatibility: return nodes dict"""
        return self._nodes
    
    def add_node(self, node: KnowledgeGraphNodeDC):
        if node.node_id in self._nodes:
            raise ValueError(f"Node with ID {node.node_id} already exists")
        self._nodes[node.node_id] = node
        # Add node to NetworkX graph with node data
        self.graph.add_node(node.node_id, node_data=node)
    
    def get_node(self, node_id: str) -> Optional[KnowledgeGraphNodeDC]:
        return self._nodes.get(node_id)
    
    def add_edge(self, source_id: str, target_id: str, similarity_score: float):
        """Add an edge between two nodes with similarity score as weight."""
        if source_id not in self._nodes or target_id not in self._nodes:
            raise ValueError(f"One or both nodes not found: {source_id}, {target_id}")
        self.graph.add_edge(source_id, target_id, weight=similarity_score, similarity=similarity_score)
    
    def get_edges(self) -> List[Tuple[str, str, float]]:
        """Get all edges as list of (source, target, similarity) tuples."""
        return [(u, v, data.get('similarity', data.get('weight', 0.0))) 
                for u, v, data in self.graph.edges(data=True)]
    
    def get_neighbors(self, node_id: str) -> List[str]:
        """Get all neighbor node IDs for a given node."""
        return list(self.graph.neighbors(node_id))
    
    def get_edge_similarity(self, source_id: str, target_id: str) -> Optional[float]:
        """Get similarity score for an edge, or None if edge doesn't exist."""
        if self.graph.has_edge(source_id, target_id):
            return self.graph[source_id][target_id].get('similarity', 
                                                       self.graph[source_id][target_id].get('weight', None))
        return None
    
    def get_networkx_graph(self) -> nx.Graph:
        """Get the underlying NetworkX graph for advanced operations."""
        return self.graph
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'KnowledgeGraph':
        graph = cls()
        # Restore nodes
        for node_id, node_data in data.get('nodes', {}).items():
            node = KnowledgeGraphNodeDC.from_dict(node_data)
            graph.add_node(node)
        # Restore edges if they exist
        for edge_data in data.get('edges', []):
            if len(edge_data) >= 3:
                source_id, target_id, similarity = edge_data[0], edge_data[1], edge_data[2]
                if source_id in graph._nodes and target_id in graph._nodes:
                    graph.add_edge(source_id, target_id, similarity)
        return graph
    
    @classmethod
    def from_json(cls, json_file: str) -> 'KnowledgeGraph':
        with open(json_file, 'r') as f:
            data = json.load(f)
        return cls.from_dict(data)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'nodes': {node_id: node.to_dict() for node_id, node in self._nodes.items()},
            'edges': self.get_edges()
        }
    
    def save(self, json_file: str):
        """Save graph to JSON file."""
        with open(json_file, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    def to_json(self, json_file: str):
        """Save graph to JSON file (alias for save)."""
        self.save(json_file)
    
    # ========== Pickle Format (Fast, Python-only) ==========
    
    def save_pickle(self, filepath: str):
        """
        Save graph using Python's pickle format.
        
        Pros:
        - Fastest serialization/deserialization
        - Preserves exact Python objects (no data loss)
        - Smallest file size for complex objects
        - Perfect for Python-only applications
        
        Best for: Fast loading/saving in desktop applications
        """
        with open(filepath, 'wb') as f:
            pickle.dump({
                'graph': self.graph,
                'nodes': self._nodes
            }, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  ✓ Graph saved to Pickle: {filepath}")
    
    @classmethod
    def from_pickle(cls, filepath: str) -> 'KnowledgeGraph':
        """Load graph from Pickle format."""
        graph = cls()
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            graph.graph = data['graph']
            graph._nodes = data['nodes']
        print(f"  ✓ Graph loaded from Pickle: {filepath}")
        return graph
    
    # ========== GraphML Format (For Visualization) ==========
    
    def save_graphml(self, filepath: str):
        """
        Save graph to GraphML format (XML-based).
        
        Pros:
        - Preserves all node and edge attributes
        - Human-readable XML format
        - Widely supported by graph tools (Gephi, Cytoscape, yEd, etc.)
        - Good for interoperability and debugging
        
        Best for: Visualization, debugging, sharing with other tools
        """
        # Create a copy of the graph with serializable node attributes
        graph_copy = self.graph.copy()
        
        # Convert node_data (KnowledgeGraphNodeDC) to dict for serialization
        for node_id in graph_copy.nodes():
            node_data = graph_copy.nodes[node_id].pop('node_data', None)
            if node_data:
                # Store node data as JSON-serializable dict
                graph_copy.nodes[node_id]['node_data_dict'] = json.dumps(node_data.to_dict())
                # Keep image_path as a direct attribute for easy access
                graph_copy.nodes[node_id]['image_path'] = node_data.image_path
                # Add label for visualization tools
                graph_copy.nodes[node_id]['label'] = os.path.basename(node_data.image_path)
        
        nx.write_graphml(graph_copy, filepath)
        print(f"  ✓ Graph saved to GraphML: {filepath}")
    
    @classmethod
    def from_graphml(cls, filepath: str) -> 'KnowledgeGraph':
        """Load graph from GraphML format."""
        graph = cls()
        nx_graph = nx.read_graphml(filepath)
        
        # Restore nodes
        for node_id in nx_graph.nodes():
            node_data_str = nx_graph.nodes[node_id].get('node_data_dict')
            if node_data_str:
                node_data_dict = json.loads(node_data_str)
                node = KnowledgeGraphNodeDC.from_dict(node_data_dict)
                graph.add_node(node)
            else:
                # Fallback: create minimal node if data missing
                image_path = nx_graph.nodes[node_id].get('image_path', '')
                node = KnowledgeGraphNodeDC(image_path=image_path, node_id=node_id)
                graph.add_node(node)
        
        # Restore edges
        for u, v, data in nx_graph.edges(data=True):
            similarity = data.get('similarity', data.get('weight', 0.0))
            if u in graph._nodes and v in graph._nodes:
                graph.add_edge(u, v, similarity)
        
        print(f"  ✓ Graph loaded from GraphML: {filepath}")
        return graph
    
    
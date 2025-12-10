# GUI Implementation Plan

## Overview

This document outlines the implementation plan for improving the GUI with focus on new features first, then bug fixes.

---

## Phase 1: Image Detail Window (HIGHEST PRIORITY)

### 1.1 Core Layout

```
┌─────────────────────────────────────────────────────────┐
│  [← Back]  Image Detail                    [Knowledge Graph] │
├──────────────┬──────────────────────────────────────────┤
│              │                                           │
│   SIDEBAR    │         MAIN IMAGE VIEW                   │
│              │         (Zoomable/Pannable)               │
│  Detected:   │                                           │
│  • Faces     │                                           │
│  • Scenes    │                                           │
│  • Objects   │                                           │
│              │                                           │
│  Metadata:   │                                           │
│  • Path      │                                           │
│  • Date      │                                           │
│  • Size      │                                           │
├──────────────┴──────────────────────────────────────────┤
│  RELATED IMAGES (Grouped by type)                       │
│  ┌──────────────────────────────────────────────────┐ │
│  │ Threshold: [━━━━━━━━●━━━━] 0.65  (Showing 12)   │ │
│  └──────────────────────────────────────────────────┘ │
│  ┌─────────┐ ┌─────────┐ ┌─────────┐                 │
│  │ Faces   │ │ Scenes  │ │ Objects │                 │
│  │ [thumb] │ │ [thumb] │ │ [thumb] │                 │
│  │ [thumb] │ │ [thumb] │ │ [thumb] │                 │
│  └─────────┘ └─────────┘ └─────────┘                 │
└─────────────────────────────────────────────────────────┘
```

### 1.2 Features to Implement

#### A. Main Image Display

- **Large image viewer** (fill available space)
- **Zoom functionality** (mouse wheel, pinch on trackpad)
- **Pan functionality** (drag when zoomed)
- **Fit to window / Actual size** toggle
- **Previous/Next image** navigation (keyboard: ← →)
- **Loading state** while image loads

#### B. Sidebar - Detected Content

- **Faces Section:**
  - List of detected faces with thumbnails
  - Show person_id if available
  - Show detection confidence
  - Click face → filter related images by this face
- **Scenes Section:**
  - List of detected scenes with labels
  - Show confidence scores
  - Click scene → filter related images by this scene
- **Objects Section:**

  - List of detected objects with labels
  - Show confidence scores
  - Click object → filter related images by this object

- **Metadata Section:**
  - Image path (truncated, full on hover)
  - File size
  - Creation date (if available)
  - Dimensions

#### C. Related Images Section (MOST IMPORTANT)

- **Three tabs/groups:**

  1. **Related by Faces** - Images with similar faces
  2. **Related by Scenes** - Images with similar scenes
  3. **Related by Objects** - Images with similar objects

- **Threshold Slider (NEW):**

  - **Slider control** at the top of related images section
  - Range: 0.0 to 1.0 (similarity threshold)
  - **Real-time filtering:** Only display images with similarity score > slider value
  - **Display current value:** Show threshold value next to slider (e.g., "Threshold: 0.65")
  - **Per-group threshold:** Each tab (Faces/Scenes/Objects) can have independent threshold
  - **Default value:** 0.5 (or configurable)
  - **Visual feedback:** Update grid immediately as slider moves

- **For each group:**

  - Grid of thumbnail images (filtered by threshold)
  - Click thumbnail → navigate to that image's detail view
  - Show similarity score on hover or as overlay
  - Display count: "Showing X images (threshold > 0.65)"
  - Scrollable if many results
  - Empty state: "No images found above threshold X" when slider too high

- **Query Logic:**
  - Use knowledge graph edges to find connected nodes
  - Group by edge type (face similarity, scene similarity, object similarity)
  - Sort by similarity score (highest first)
  - **Filter by threshold:** Only return images with similarity > threshold
  - Filter to same session (optional)

### 1.3 Data Access Functions Needed

````python
# Functions to implement in utils or new service module:

def get_related_images_by_faces(node_id: str, session_id: str, threshold: float = 0.0, limit: int = 100) -> List[Dict]:
    """Get images related by face similarity

    Args:
        node_id: Source node ID
        session_id: Session ID to filter by
        threshold: Minimum similarity score (0.0-1.0), only return images with score > threshold
        limit: Maximum number of results to return

    Returns:
        List of {node_id, image_path, similarity_score, face_id} sorted by similarity (highest first)
    """
    # Query NodeFaceAssociation to find nodes with shared faces
    # Use face_store to compute similarity
    # Filter by threshold: only include if similarity_score > threshold
    # Return list sorted by similarity_score descending

def get_related_images_by_scenes(node_id: str, session_id: str, threshold: float = 0.0, limit: int = 100) -> List[Dict]:
    """Get images related by scene similarity

    Args:
        node_id: Source node ID
        session_id: Session ID to filter by
        threshold: Minimum similarity score (0.0-1.0), only return images with score > threshold
        limit: Maximum number of results to return

    Returns:
        List of {node_id, image_path, similarity_score, scene_id} sorted by similarity (highest first)
    """
    # Query NodeSceneAssociation to find nodes with similar scenes
    # Use scene_store to compute similarity
    # Filter by threshold: only include if similarity_score > threshold
    # Return list sorted by similarity_score descending

def get_related_images_by_objects(node_id: str, session_id: str, threshold: float = 0.0, limit: int = 100) -> List[Dict]:
    """Get images related by object similarity

    Args:
        node_id: Source node ID
        session_id: Session ID to filter by
        threshold: Minimum similarity score (0.0-1.0), only return images with score > threshold
        limit: Maximum number of results to return

    Returns:
        List of {node_id, image_path, similarity_score, object_id} sorted by similarity (highest first)
    """
    # Query NodeObjectAssociation to find nodes with similar objects
    # Use object_store to compute similarity
    # Filter by threshold: only include if similarity_score > threshold
    # Return list sorted by similarity_score descending

def get_node_with_detections(node_id: str) -> KnowledgeGraphNodeDC:
    """Load full node data with all detections"""
    # Load from database using from_model
    # Return KnowledgeGraphNodeDC with faces, scenes, objects populated

### 1.4 Threshold Slider Implementation Details

#### UI Component
- **QSlider widget** with:
  - Range: 0 to 1000 (for precision, map to 0.0-1.0)
  - Default value: 500 (0.5)
  - Tick marks: Optional, at 0, 0.25, 0.5, 0.75, 1.0
  - Label: "Similarity Threshold: X.XX"
  - Count label: "Showing N images"

#### Behavior
- **Real-time updates:** Connect slider `valueChanged` signal to filter function
- **Debouncing:** Optional - wait 100-200ms after slider stops moving before querying
- **Per-tab threshold:** Each tab (Faces/Scenes/Objects) maintains its own threshold value
- **Query optimization:**
  - Cache all related images on first load
  - Filter cached results client-side for fast updates
  - Re-query from database only if needed (e.g., when switching tabs)

#### Filtering Logic
```python
# Pseudocode for threshold filtering
def filter_related_images(images: List[Dict], threshold: float) -> List[Dict]:
    """Filter images by similarity threshold"""
    filtered = [img for img in images if img['similarity_score'] > threshold]
    return sorted(filtered, key=lambda x: x['similarity_score'], reverse=True)
````

#### Performance Considerations

- **Initial load:** Fetch all related images (up to limit, e.g., 100) without threshold
- **Client-side filtering:** Apply threshold filter on cached results for instant updates
- **Database query:** Only re-query if threshold is very low and we need more results
- **Loading indicator:** Show spinner while filtering if dataset is large

```

### 1.4 Navigation
- **Back button** → Returns to Gallery
- **Keyboard shortcuts:**
  - `Esc` → Back to gallery
  - `←` → Previous image in session
  - `→` → Next image in session
  - `+` / `-` → Zoom in/out
  - `0` → Reset zoom

---

## Phase 2: Index Detail Window

### 2.1 Core Layout
```

┌─────────────────────────────────────────────────────────┐
│ [← Back] Session: [Name] │
├─────────────────────────────────────────────────────────┤
│ SESSION STATS │
│ • Total Images: 150 │
│ • Faces Detected: 342 │
│ • Scenes Detected: 150 │
│ • Objects Detected: 892 │
│ • Knowledge Graph Nodes: 150 │
│ • Knowledge Graph Edges: 1,234 │
├─────────────────────────────────────────────────────────┤
│ KNOWLEDGE GRAPH VISUALIZATION │
│ [Interactive Graph View - see 2.2] │
│ │
│ [Export Graph] [View Stats] │
└─────────────────────────────────────────────────────────┘

````

### 2.2 Interactive Knowledge Graph Visualization

#### A. Visualization Options
- **Library:** Use `pyqtgraph` or `matplotlib` with interactive backend
- **Layout:** Force-directed layout (spring layout from NetworkX)
- **Nodes:**
  - Represent images
  - Size based on number of connections
  - Color based on cluster/community
  - Show thumbnail on hover
  - Click node → Navigate to Image Detail view

- **Edges:**
  - Represent similarity relationships
  - Thickness based on similarity score
  - Color based on type (face=blue, scene=green, object=orange)
  - Show similarity score on hover

#### B. Interactive Features
- **Zoom/Pan:** Mouse wheel zoom, drag to pan
- **Filter by similarity threshold:** Slider to filter edges
- **Filter by type:** Checkboxes for face/scene/object edges
- **Highlight node:** Click to highlight and show connections
- **Community detection:** Button to detect and color clusters
- **Search node:** Text input to find and focus on specific image

#### C. Graph Statistics Panel
- Number of nodes
- Number of edges
- Average degree
- Number of connected components
- Largest component size
- Average similarity score

### 2.3 Implementation Details

```python
# Functions needed:

def load_session_graph(session_id: str) -> KnowledgeGraph:
    """Load knowledge graph for a session from database"""
    # Query all nodes for session
    # Reconstruct edges from similarity associations
    # Return KnowledgeGraph instance

def get_graph_statistics(graph: KnowledgeGraph) -> Dict:
    """Calculate graph statistics"""
    # Use NetworkX functions
    # Return dict with stats
````

---

## Phase 3: Dark Mode & Styling

### 3.1 Color Scheme (Dark Mode)

```python
DARK_THEME = {
    'background': '#1e1e1e',
    'surface': '#2d2d2d',
    'surface_light': '#3d3d3d',
    'text': '#e0e0e0',
    'text_secondary': '#a0a0a0',
    'accent': '#4a9eff',
    'accent_hover': '#5baaff',
    'border': '#404040',
    'success': '#4caf50',
    'warning': '#ff9800',
    'error': '#f44336',
}
```

### 3.2 Apply to All Windows

- **MainWindow:** Set dark background
- **IndexListWindow:** Dark table, dark buttons
- **IndexProgressWindow:** Dark progress bars, dark inputs
- **GalleryWindow:** Dark grid background
- **ImageDetailWindow:** Dark sidebar, dark image background
- **IndexDetailWindow:** Dark graph background

### 3.3 Minimal Design Principles

- **Clean spacing:** Generous padding and margins
- **Subtle borders:** Thin, low-contrast borders
- **Simple typography:** One or two font families max
- **Minimal icons:** Use text labels where possible, simple icons
- **Flat design:** No gradients, shadows, or 3D effects
- **Consistent spacing:** Use a spacing scale (4px, 8px, 16px, 24px, 32px)

---

## Phase 4: Gallery Enhancements

### 4.1 Time/Metadata Filters

- **Filter by date range:**
  - Date picker for start/end date
  - Filter images by creation/modification date
- **Filter by metadata:**

  - Has faces / No faces
  - Has scenes / No scenes
  - Has objects / No objects
  - Minimum number of faces/scenes/objects

- **Filter UI:**
  - Collapsible filter panel
  - Apply/Reset buttons
  - Show active filter count

### 4.2 Gallery Improvements

- **Fix existing bug:** Line 132 - `nodes.count()` before `nodes` defined
- **Better loading:** Show loading spinner while loading images
- **Lazy loading:** Load thumbnails as user scrolls
- **Sort options:** By date, by filename, by number of detections
- **View options:** Grid size selector (small/medium/large thumbnails)

---

## Phase 5: Navigation Flow Improvements

### 5.1 Complete Navigation Map

```
Index List (Home)
    ↓
    ├─→ Start New Index → Index Progress → [Auto] Gallery
    │
    └─→ View Session → Gallery
                        ↓
                    ├─→ Image Detail → [Related Image] → Image Detail (loop)
                    │
                    └─→ Index Detail (Knowledge Graph View)
                            ↓
                        [Click Node] → Image Detail
```

### 5.2 Navigation Improvements

- **Breadcrumbs:** Show current location (Home > Session > Image)
- **Back button:** Consistent placement, always functional
- **History:** Remember navigation history for back button
- **Deep linking:** Support navigating directly to image from graph

### 5.3 Signal Connections

- Complete all signal connections in MainWindow
- Add missing navigation signals
- Handle edge cases (no images, failed sessions, etc.)

---

## Phase 6: Bug Fixes (After MVP)

### 6.1 Known Bugs

1. **Gallery bug:** `nodes.count()` before `nodes` defined (line 132)
2. **Thread cleanup:** Ensure IndexProgress thread is properly cleaned up
3. **Error handling:** Add try-catch blocks where missing
4. **Memory leaks:** Ensure images are properly disposed

### 6.2 Code Quality

- Add docstrings to all new functions
- Add type hints where missing
- Refactor duplicate code
- Add logging for debugging

---

## Implementation Order

### Sprint 1: Image Detail Window (Core)

1. Create basic layout (sidebar + main image)
2. Implement image loading and display
3. Implement zoom/pan functionality
4. Load and display detected faces/scenes/objects in sidebar
5. Implement related images query functions (with threshold parameter)
6. Display related images grouped by type
7. **Add threshold slider to related images section**
8. **Implement real-time filtering based on slider value**
9. Add navigation (back, prev/next)

### Sprint 2: Image Detail Window (Polish)

1. Add keyboard shortcuts
2. Improve loading states
3. Add error handling
4. Polish UI/UX

### Sprint 3: Dark Mode

1. Define color scheme
2. Apply to all existing windows
3. Test consistency

### Sprint 4: Index Detail Window

1. Create layout
2. Implement session stats
3. Implement graph loading from database
4. Implement basic graph visualization
5. Add interactive features (zoom, filter, click)

### Sprint 5: Gallery Enhancements

1. Fix existing bug
2. Add time/metadata filters
3. Improve loading and performance

### Sprint 6: Navigation & Polish

1. Complete navigation flow
2. Add breadcrumbs
3. Fix remaining bugs
4. Final polish

---

## Technical Considerations

### Dependencies to Add

- `pyqtgraph` or `matplotlib` for graph visualization
- May need `Pillow` for better image handling (already have it)

### Performance

- **Lazy loading:** Load thumbnails on demand
- **Caching:** Cache loaded images and graph data
- **Threading:** Keep image loading in background threads
- **Pagination:** Limit related images query results

### Database Queries

- Optimize queries with proper indexes
- Use joins efficiently
- Consider caching frequently accessed data

---

## Success Criteria

### Image Detail Window

- ✅ Can view large image with zoom/pan
- ✅ Can see all detected faces/scenes/objects
- ✅ Can see related images grouped by type
- ✅ Can navigate to related images
- ✅ Smooth navigation and loading

### Index Detail Window

- ✅ Can view session statistics
- ✅ Can visualize knowledge graph interactively
- ✅ Can click nodes to navigate to images
- ✅ Can filter and explore graph

### Overall

- ✅ Dark mode applied consistently
- ✅ Minimal, clean design
- ✅ Smooth navigation flow
- ✅ No critical bugs
- ✅ Good performance with large datasets

---

## Notes

- Focus on functionality first, polish later
- Test with real data (large image sets)
- Keep code modular and reusable
- Document new functions well
- Consider future VLM integration (don't block it)

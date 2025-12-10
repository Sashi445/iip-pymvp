import sys
from PyQt6.QtWidgets import QApplication
from gui.MainWindow import MainWindow
from data.database import init_database
import os

import sys

def main():

    os.makedirs(".data", exist_ok=True)

    init_database(".data/database.db", should_create_tables=True)
    
    print("=" * 60)
    print("INITIALIZING MODELS")
    print("=" * 60)
    
    # Pre-download CLIP if not cached
    print("Checking CLIP model cache...")
    try:
        from transformers import CLIPModel
        CLIPModel.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
        print("✓ CLIP already cached")
    except:
        print("Downloading CLIP model (~605MB, this may take 5-10 minutes)...")
        print("This only happens once - the model will be cached.")
        CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        print("✓ CLIP downloaded and cached")
    
    print("\nLoading all embedding stores...")
    from core.faiss_stores.stores import init_stores
    init_stores()
    
    print("\n✓ All models loaded and ready!")
    print("=" * 60)
    
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
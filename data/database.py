from peewee import SqliteDatabase
import os 
import atexit

db = SqliteDatabase(None)

def init_database(database_path: str, should_create_tables: bool = False):
    db.init(database_path)

    if db.is_closed():
        db.connect()

    # Enable foreign key constraints (SQLite specific)
    db.execute_sql('PRAGMA foreign_keys = ON;')
    
    # Optional: Enable WAL mode for better concurrency
    db.execute_sql('PRAGMA journal_mode = WAL;')

    if should_create_tables:
        create_tables()

    print(f"Database initialized at {database_path}")
    return db

def get_database():
    return db

def create_tables():
    from data.models import BaseModel, IndexSession, KnowledgeGraphNode, NodeFaceAssociation, NodeSceneAssociation, NodeObjectAssociation, FaceIndexItem, SceneIndexItem, ObjectIndexItem
    models = [BaseModel, IndexSession, KnowledgeGraphNode, NodeFaceAssociation, NodeSceneAssociation, NodeObjectAssociation, FaceIndexItem, SceneIndexItem, ObjectIndexItem]
    db.create_tables(models)
    print(f"Tables created: {models}")

def close_database():
    if db.is_closed():
        return
    db.close()

atexit.register(close_database)
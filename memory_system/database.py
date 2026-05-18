"""
数据库连接与表结构管理
"""

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

from .exceptions import DatabaseError


class Database:
    """SQLite数据库管理类"""
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls, db_path: Optional[str] = None):
        """单例模式确保只有一个数据库连接"""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self, db_path: Optional[str] = None):
        if self._initialized:
            return
            
        self.db_path = db_path or "memory.db"
        self._local = threading.local()
        self._ensure_tables()
        self._initialized = True
    
    def _get_connection(self) -> sqlite3.Connection:
        """获取线程本地连接"""
        if not hasattr(self._local, 'connection') or self._local.connection is None:
            self._local.connection = sqlite3.connect(
                self.db_path,
                check_same_thread=False,
                detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES
            )
            # 启用外键约束
            self._local.connection.execute("PRAGMA foreign_keys = ON")
            # 启用WAL模式支持并发
            self._local.connection.execute("PRAGMA journal_mode = WAL")
        return self._local.connection
    
    def _ensure_tables(self):
        """创建数据库表结构"""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            # 主表：person_memory
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS person_memory (
                    uuid TEXT PRIMARY KEY,
                    last_seen_time REAL NOT NULL,
                    face_vectors_blob BLOB NOT NULL,
                    voice_vectors_blob BLOB NOT NULL,
                    face_appear_count INTEGER NOT NULL DEFAULT 0,
                    voice_appear_count INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    custom_name TEXT
                )
            """)
            
            # 对话历史表
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS conversation_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    uuid TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    FOREIGN KEY(uuid) REFERENCES person_memory(uuid) ON DELETE CASCADE
                )
            """)
            
            # 创建索引
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_conversation_uuid_time 
                ON conversation_history(uuid, timestamp DESC)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_last_seen 
                ON person_memory(last_seen_time)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_face_count 
                ON person_memory(face_appear_count)
            """)
            
            conn.commit()
        except sqlite3.Error as e:
            raise DatabaseError(f"创建表失败: {e}")
    
    def execute(self, sql: str, parameters: tuple = ()):
        """执行SQL语句"""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute(sql, parameters)
            conn.commit()
            return cursor
        except sqlite3.Error as e:
            raise DatabaseError(f"执行SQL失败: {e}")
    
    def executemany(self, sql: str, parameters_list: list):
        """批量执行SQL语句"""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.executemany(sql, parameters_list)
            conn.commit()
            return cursor
        except sqlite3.Error as e:
            raise DatabaseError(f"批量执行SQL失败: {e}")
    
    def fetchone(self, sql: str, parameters: tuple = ()):
        """查询单行数据"""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute(sql, parameters)
            return cursor.fetchone()
        except sqlite3.Error as e:
            raise DatabaseError(f"查询失败: {e}")
    
    def fetchall(self, sql: str, parameters: tuple = ()):
        """查询所有数据"""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute(sql, parameters)
            return cursor.fetchall()
        except sqlite3.Error as e:
            raise DatabaseError(f"查询失败: {e}")
    
    def close(self):
        """关闭当前线程的连接"""
        if hasattr(self._local, 'connection') and self._local.connection:
            self._local.connection.close()
            self._local.connection = None


def datetime_to_timestamp(dt: datetime) -> float:
    """将datetime转换为时间戳"""
    return dt.timestamp()


def timestamp_to_datetime(ts: float) -> datetime:
    """将时间戳转换为datetime"""
    return datetime.fromtimestamp(ts)


def serialize_vectors(vectors: list) -> bytes:
    """将向量列表序列化为JSON字节"""
    return json.dumps([v.model_dump() for v in vectors], default=str).encode('utf-8')


def deserialize_vectors(data: bytes, vector_class):
    """将JSON字节反序列化为向量列表"""
    if not data:
        return []
    items = json.loads(data.decode('utf-8'))
    return [vector_class(**item) for item in items]

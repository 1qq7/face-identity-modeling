"""
MemoryManager 核心实现
对应设计方案中的核心接口
"""

from datetime import datetime
from typing import List, Optional, Tuple

from .models import FaceVector, VoiceVector, PersonMemory, ConversationTurn
from .database import Database, datetime_to_timestamp, timestamp_to_datetime, serialize_vectors, deserialize_vectors
from .exceptions import PersonNotFoundError, DatabaseError


class MemoryManager:
    """记忆系统管理器 - 单例模式"""
    
    _instance = None
    
    def __new__(cls, db_path: Optional[str] = None):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self, db_path: Optional[str] = None):
        if self._initialized:
            return
        self.db = Database(db_path)
        self._initialized = True
    
    # ========== 5.1 初始化与数据加载 ==========
    
    def loadAllFaceData(self) -> List[Tuple[str, List[FaceVector]]]:
        """
        加载所有人脸数据 (uuid → [FaceVector])
        供人脸模块启动时建立匹配索引
        """
        try:
            rows = self.db.fetchall(
                "SELECT uuid, face_vectors_blob FROM person_memory"
            )
            result = []
            for row in rows:
                uuid, face_blob = row
                vectors = deserialize_vectors(face_blob, FaceVector)
                result.append((uuid, vectors))
            return result
        except DatabaseError:
            raise
        except Exception as e:
            raise DatabaseError(f"加载人脸数据失败: {e}")
    
    def loadAllVoiceData(self) -> List[Tuple[str, List[VoiceVector]]]:
        """
        加载所有声纹数据 (uuid → [VoiceVector])
        供声纹模块启动时建立匹配索引
        """
        try:
            rows = self.db.fetchall(
                "SELECT uuid, voice_vectors_blob FROM person_memory"
            )
            result = []
            for row in rows:
                uuid, voice_blob = row
                vectors = deserialize_vectors(voice_blob, VoiceVector)
                result.append((uuid, vectors))
            return result
        except DatabaseError:
            raise
        except Exception as e:
            raise DatabaseError(f"加载声纹数据失败: {e}")
    
    # ========== 5.2 身份创建与特征管理 ==========
    
    def createPerson(self, uuid: str) -> None:
        """
        创建空身份（仅 uuid + 创建时间 + 初始 lastSeenTime）
        由算法模块调用，在人脸注册时创建新身份
        """
        now = datetime.now()
        try:
            self.db.execute(
                """
                INSERT INTO person_memory 
                (uuid, last_seen_time, face_vectors_blob, voice_vectors_blob, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    uuid,
                    datetime_to_timestamp(now),
                    serialize_vectors([]),
                    serialize_vectors([]),
                    datetime_to_timestamp(now)
                )
            )
        except DatabaseError as e:
            if "UNIQUE constraint failed" in str(e):
                raise PersonNotFoundError(f"身份已存在: {uuid}")
            raise
    
    def getFaceVectors(self, uuid: str) -> List[FaceVector]:
        """获取指定身份的人脸特征向量"""
        try:
            row = self.db.fetchone(
                "SELECT face_vectors_blob FROM person_memory WHERE uuid = ?",
                (uuid,)
            )
            if not row:
                raise PersonNotFoundError(f"身份不存在: {uuid}")
            return deserialize_vectors(row[0], FaceVector)
        except DatabaseError:
            raise
    
    def getVoiceVectors(self, uuid: str) -> List[VoiceVector]:
        """获取指定身份的声纹特征向量"""
        try:
            row = self.db.fetchone(
                "SELECT voice_vectors_blob FROM person_memory WHERE uuid = ?",
                (uuid,)
            )
            if not row:
                raise PersonNotFoundError(f"身份不存在: {uuid}")
            return deserialize_vectors(row[0], VoiceVector)
        except DatabaseError:
            raise
    
    def updateFaceVectors(self, uuid: str, vectors: List[FaceVector]) -> None:
        """
        替换所有人脸特征向量（直接覆盖）
        由算法模块调用，读取→修改→写回流程
        """
        # 先检查身份是否存在
        row = self.db.fetchone(
            "SELECT 1 FROM person_memory WHERE uuid = ?",
            (uuid,)
        )
        if not row:
            raise PersonNotFoundError(f"身份不存在: {uuid}")
        
        self.db.execute(
            "UPDATE person_memory SET face_vectors_blob = ? WHERE uuid = ?",
            (serialize_vectors(vectors), uuid)
        )
    
    def updateVoiceVectors(self, uuid: str, vectors: List[VoiceVector]) -> None:
        """
        替换所有声纹特征向量（直接覆盖）
        由算法模块调用，读取→修改→写回流程
        """
        # 先检查身份是否存在
        row = self.db.fetchone(
            "SELECT 1 FROM person_memory WHERE uuid = ?",
            (uuid,)
        )
        if not row:
            raise PersonNotFoundError(f"身份不存在: {uuid}")
        
        self.db.execute(
            "UPDATE person_memory SET voice_vectors_blob = ? WHERE uuid = ?",
            (serialize_vectors(vectors), uuid)
        )
    
    def updateCustomName(self, uuid: str, name: str) -> None:
        """更新用户自定义名称"""
        row = self.db.fetchone(
            "SELECT 1 FROM person_memory WHERE uuid = ?",
            (uuid,)
        )
        if not row:
            raise PersonNotFoundError(f"身份不存在: {uuid}")
        
        self.db.execute(
            "UPDATE person_memory SET custom_name = ? WHERE uuid = ?",
            (name, uuid)
        )
    
    # ========== 5.3 交互记录 ==========
    
    def recordFaceAppearance(self, uuid: str, time: Optional[datetime] = None) -> None:
        """
        记录一次人脸出现（更新 lastSeenTime 和 faceAppearCount）
        由人脸识别模块在匹配成功后调用
        """
        if time is None:
            time = datetime.now()
        
        row = self.db.fetchone(
            "SELECT 1 FROM person_memory WHERE uuid = ?",
            (uuid,)
        )
        if not row:
            raise PersonNotFoundError(f"身份不存在: {uuid}")
        
        self.db.execute(
            """
            UPDATE person_memory 
            SET last_seen_time = ?, face_appear_count = face_appear_count + 1
            WHERE uuid = ?
            """,
            (datetime_to_timestamp(time), uuid)
        )
    
    def recordVoiceAppearance(self, uuid: str, time: Optional[datetime] = None) -> None:
        """
        记录一次声纹识别（更新 lastSeenTime 和 voiceAppearCount）
        由声纹识别模块在匹配成功后调用
        """
        if time is None:
            time = datetime.now()
        
        row = self.db.fetchone(
            "SELECT 1 FROM person_memory WHERE uuid = ?",
            (uuid,)
        )
        if not row:
            raise PersonNotFoundError(f"身份不存在: {uuid}")
        
        self.db.execute(
            """
            UPDATE person_memory 
            SET last_seen_time = ?, voice_appear_count = voice_appear_count + 1
            WHERE uuid = ?
            """,
            (datetime_to_timestamp(time), uuid)
        )
    
    def addConversationTurn(self, uuid: str, turn: ConversationTurn) -> None:
        """
        添加一条对话记录
        由Agent模块调用
        """
        # 验证身份存在
        row = self.db.fetchone(
            "SELECT 1 FROM person_memory WHERE uuid = ?",
            (uuid,)
        )
        if not row:
            raise PersonNotFoundError(f"身份不存在: {uuid}")
        
        self.db.execute(
            """
            INSERT INTO conversation_history (uuid, timestamp, role, content)
            VALUES (?, ?, ?, ?)
            """,
            (
                uuid,
                datetime_to_timestamp(turn.timestamp),
                turn.role,
                turn.content
            )
        )
    
    def getConversationHistory(
        self, 
        uuid: str, 
        limit: int, 
        offset: int = 0
    ) -> List[ConversationTurn]:
        """
        获取对话历史（按时间倒序，支持分页）
        供Agent获取上下文
        """
        try:
            rows = self.db.fetchall(
                """
                SELECT id, uuid, timestamp, role, content
                FROM conversation_history
                WHERE uuid = ?
                ORDER BY timestamp DESC
                LIMIT ? OFFSET ?
                """,
                (uuid, limit, offset)
            )
            
            return [
                ConversationTurn(
                    id=row[0],
                    uuid=row[1],
                    timestamp=timestamp_to_datetime(row[2]),
                    role=row[3],
                    content=row[4]
                )
                for row in rows
            ]
        except DatabaseError:
            raise
    
    # ========== 5.4 清理策略 ==========
    
    def personsToRemove(self, keepCount: int) -> List[str]:
        """
        获取需要删除的身份UUID列表
        清理优先级：
        1. 无任何对话记录（conversationCount = 0）
        2. faceAppearCount 升序（出现次数最少）
        3. lastSeenTime 升序（最近交互最久）
        """
        try:
            rows = self.db.fetchall(
                """
                SELECT 
                    pm.uuid,
                    pm.face_appear_count,
                    pm.last_seen_time,
                    COUNT(ch.id) as conversation_count
                FROM person_memory pm
                LEFT JOIN conversation_history ch ON pm.uuid = ch.uuid
                GROUP BY pm.uuid
                ORDER BY 
                    CASE WHEN COUNT(ch.id) = 0 THEN 0 ELSE 1 END,
                    pm.face_appear_count ASC,
                    pm.last_seen_time ASC
                """
            )
            
            if len(rows) <= keepCount:
                return []
            
            # 返回超出keepCount的uuid
            return [row[0] for row in rows[:-keepCount]]
        except DatabaseError:
            raise
    
    def enforceMaxPersonCount(self, maxCount: int = 10) -> None:
        """
        当总人数超过 maxCount 时，按优先级删除多余身份
        外键级联删除自动清空 conversation_history
        """
        to_remove = self.personsToRemove(maxCount)
        
        for uuid in to_remove:
            self.db.execute(
                "DELETE FROM person_memory WHERE uuid = ?",
                (uuid,)
            )
    
    # ========== 辅助方法 ==========
    
    def getPerson(self, uuid: str) -> Optional[PersonMemory]:
        """获取完整身份信息"""
        try:
            row = self.db.fetchone(
                """
                SELECT uuid, last_seen_time, face_vectors_blob, voice_vectors_blob,
                       face_appear_count, voice_appear_count, created_at, custom_name
                FROM person_memory WHERE uuid = ?
                """,
                (uuid,)
            )
            if not row:
                return None
            
            return PersonMemory(
                uuid=row[0],
                last_seen_time=timestamp_to_datetime(row[1]),
                face_vectors=deserialize_vectors(row[2], FaceVector),
                voice_vectors=deserialize_vectors(row[3], VoiceVector),
                face_appear_count=row[4],
                voice_appear_count=row[5],
                created_at=timestamp_to_datetime(row[6]),
                custom_name=row[7]
            )
        except DatabaseError:
            raise
    
    def getAllPersons(self) -> List[PersonMemory]:
        """获取所有身份信息"""
        try:
            rows = self.db.fetchall(
                """
                SELECT uuid, last_seen_time, face_vectors_blob, voice_vectors_blob,
                       face_appear_count, voice_appear_count, created_at, custom_name
                FROM person_memory
                """
            )
            
            return [
                PersonMemory(
                    uuid=row[0],
                    last_seen_time=timestamp_to_datetime(row[1]),
                    face_vectors=deserialize_vectors(row[2], FaceVector),
                    voice_vectors=deserialize_vectors(row[3], VoiceVector),
                    face_appear_count=row[4],
                    voice_appear_count=row[5],
                    created_at=timestamp_to_datetime(row[6]),
                    custom_name=row[7]
                )
                for row in rows
            ]
        except DatabaseError:
            raise
    
    def deletePerson(self, uuid: str) -> None:
        """删除身份及其所有关联数据"""
        row = self.db.fetchone(
            "SELECT 1 FROM person_memory WHERE uuid = ?",
            (uuid,)
        )
        if not row:
            raise PersonNotFoundError(f"身份不存在: {uuid}")
        
        self.db.execute(
            "DELETE FROM person_memory WHERE uuid = ?",
            (uuid,)
        )
    
    def clearAll(self) -> None:
        """清空所有数据（慎用）"""
        self.db.execute("DELETE FROM conversation_history")
        self.db.execute("DELETE FROM person_memory")

"""
记忆系统数据模型定义
对应设计方案中的数据模型
"""

from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, Field


class FaceVector(BaseModel):
    """人脸特征向量"""
    vector: List[float] = Field(description="特征向量数据，建议128-256维")

    class Config:
        json_schema_extra = {
            "example": {
                "vector": [0.1, 0.2, 0.3, 0.4],
            }
        }


class VoiceVector(BaseModel):
    """声纹特征向量"""
    vector: List[float] = Field(description="声纹特征向量")

    class Config:
        json_schema_extra = {
            "example": {
                "vector": [0.05, 0.1, 0.15, 0.2],
            }
        }


class PersonMemory(BaseModel):
    """身份记忆主表模型"""
    uuid: str = Field(description="唯一身份标识，由外部算法模块生成")
    last_seen_time: datetime = Field(default_factory=datetime.now, description="最近一次交互时间")
    face_vectors: List[FaceVector] = Field(default_factory=list, description="3-5个人脸特征")
    voice_vectors: List[VoiceVector] = Field(default_factory=list, description="3-7个声纹特征")
    face_appear_count: int = Field(default=0, ge=0, description="人脸出现总次数")
    voice_appear_count: int = Field(default=0, ge=0, description="声纹识别总次数")
    created_at: datetime = Field(default_factory=datetime.now, description="身份创建时间")
    custom_name: Optional[str] = Field(default=None, description="用户自定义名称")

    class Config:
        json_schema_extra = {
            "example": {
                "uuid": "550e8400-e29b-41d4-a716-446655440000",
                "last_seen_time": "2024-01-01T12:00:00",
                "face_vectors": [],
                "voice_vectors": [],
                "face_appear_count": 0,
                "voice_appear_count": 0,
                "created_at": "2024-01-01T10:00:00",
                "custom_name": None
            }
        }


class ConversationTurn(BaseModel):
    """对话历史记录"""
    id: Optional[int] = Field(default=None, description="数据库自增ID")
    uuid: str = Field(description="关联的身份UUID")
    timestamp: datetime = Field(default_factory=datetime.now, description="对话时间")
    role: str = Field(pattern="^(user|assistant)$", description="说话人角色")
    content: str = Field(min_length=1, description="对话内容")

    class Config:
        json_schema_extra = {
            "example": {
                "uuid": "550e8400-e29b-41d4-a716-446655440000",
                "timestamp": "2024-01-01T12:00:00",
                "role": "user",
                "content": "你好，机器人！"
            }
        }

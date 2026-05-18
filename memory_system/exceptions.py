"""
记忆系统自定义异常
"""


class MemorySystemError(Exception):
    """记忆系统基础异常"""
    pass


class PersonNotFoundError(MemorySystemError):
    """身份不存在异常"""
    pass


class DatabaseError(MemorySystemError):
    """数据库操作异常"""
    pass


class ValidationError(MemorySystemError):
    """数据验证异常"""
    pass

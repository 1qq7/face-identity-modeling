# 人脸身份建模系统

基于人脸特征的身份建模系统，专为Chatbot场景设计。

## 核心理念

这不是传统的"人脸识别"系统，而是一个**认知系统**，用于在持续交互中对人建立可收敛、可复用、可查询的身份模型。

详细设计理念请参考 [docs/prd.md](docs/prd.md)

## 核心特性

- **三阶段状态机**：建模中 → 比对中 → 已归属
- **延迟决策**：不会因为一帧不像就创建新身份
- **证据累积**：基于持续观测而非单帧判断
- **反匹配检查**：严格的Identity创建门槛，避免一人多ID
- **与memory_system集成**：自动持久化到长期记忆

## 架构设计

### 核心对象

- **Track**：短期连续观测，由face_tracker_id标识
- **Candidate**：临时候选实体，积累证据但尚未进入长期记忆
- **Identity**：长期身份实体，可被复用和再次匹配
- **Belief**：当前Track对已有Identity的证据分布

### 状态转换

```
Track创建 → MODELING（建模中）
  ↓ 积累足够观测
  ↓ 创建Candidate
  ↓
MATCHING（比对中）
  ↓ 与已有Identity匹配成功
  ↓ OR 满足晋升条件且通过反匹配
  ↓
IDENTIFIED（已归属）
```

## 快速开始

### 安装依赖

```bash
uv sync
```

### 运行测试

```bash
uv run python test_offline_data.py
```

测试脚本会：
1. 读取离线人脸特征消息（398条）
2. 逐条喂给FaceIdentityManager
3. 观察状态变化
4. 验证Identity创建和持久化

### 基本使用

```python
from face_identity import FaceIdentityManager
from memory_system import MemoryManager

# 初始化
memory_manager = MemoryManager("memory.db")
face_manager = FaceIdentityManager(memory_manager=memory_manager)

# 处理人脸特征消息
message = {
    'frame_id': 1,
    'timestamp': 1234.56,
    'face_tracker_id': 0,
    'feature': [0.1, 0.2, ...],  # 512维特征向量
    'yaw': 0.1,
    'pitch': -0.05,
    'roll': 0.02,
    'depth': 0.5
}
face_manager.process_message(message)

# 查询Track状态
state = face_manager.query_track_state(face_tracker_id=0)
print(state)
# {
#   'state': 'identified',
#   'uuid': '43948b45-0701-4e9d-bbc1-3ca474e8bcf8',
#   'duration': 5.2,
#   'observation_count': 30
# }

# 获取所有Identity
identities = face_manager.get_all_identities()
```

## 配置参数

在 `FaceIdentityManager` 中可调整的关键参数：

```python
# 初始化时配置
face_manager = FaceIdentityManager(
    memory_manager=memory_manager,
    enable_feature_update=False  # 是否允许更新Identity特征（默认False，避免漂移）
)

# 运行时参数
self.track_timeout = 5.0           # Track超时时间（秒）
self.similarity_threshold = 0.60   # 特征相似度阈值
self.confident_threshold = 0.70    # 置信度阈值
self.margin_threshold = 0.10       # 最佳匹配margin
```

在 `Candidate` 中的晋升条件：

- 持续时间 >= 2秒
- 高质量样本 >= 8个
- 特征内部稳定性（平均相似度 > 0.65）
- 视角覆盖度（yaw变化 > 0.15）

### 特征多样性保证

系统使用**MaxMin采样策略**选择代表性特征，确保：
- 第一个特征：最接近平均特征（最具代表性）
- 后续特征：与已选特征距离最大（最大化多样性）
- 避免特征同质化，提高识别鲁棒性

### 身份漂移控制

**默认策略**：Identity创建后不更新特征（`enable_feature_update=False`）
- ✅ 避免渐进式漂移
- ✅ 保持长期稳定性
- ❌ 无法适应长期变化（发型、年龄等）

**保守更新策略**：如需适应长期变化（`enable_feature_update=True`）
- 三重保护：相似度门槛(0.75) + 多样性检查(0.1) + 智能替换
- 只有真正增加多样性的高质量特征才会被采纳
- 替换最相似的特征（而不是最老的），保持多样性

详见 [docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md)

## 项目结构

```
.
├── face_identity/          # 人脸身份建模系统
│   ├── models.py          # 核心数据模型
│   ├── manager.py         # 身份建模管理器
│   └── __init__.py
├── memory_system/         # 长期记忆系统
│   ├── models.py
│   ├── manager.py
│   ├── database.py
│   └── __init__.py
├── data/                  # 测试数据
│   └── face_feature_message_1779094880.jsonl
├── docs/
│   └── prd.md            # 详细设计文档
├── test_offline_data.py  # 测试脚本
└── pyproject.toml
```

## 测试结果

使用398条离线消息测试：

- ✅ 成功创建1个Identity
- ✅ 正确识别同一个人20次
- ✅ 保存5个代表性特征向量
- ✅ 数据持久化到MemoryManager

## 设计原则

1. **禁止单帧分配身份**：任何Identity决策都基于持续观测
2. **禁止"未匹配即新建"**：不匹配只表示"暂时无法归属"
3. **创建比识别严格得多**：Identity创建极度保守
4. **所有人在创建前都是Candidate**：即使是第一个人
5. **Query是只读的**：查询不启动计算，只读取后台状态

## 与传统人脸识别的区别

| 维度 | 传统人脸识别 | 本系统 |
|------|------------|--------|
| 任务定义 | 单次识别 | 持续建模 |
| 输入假设 | 预先注册的人脸库 | 自然环境中的人 |
| 输出语义 | 认识/不认识 | 建模中/比对中/已归属 |
| 决策时机 | 尽快输出 | 延迟承诺 |
| 核心目标 | 单次准确率 | 长期一致性 |

## 后续优化方向

1. **跨Track的Candidate合并**：基于特征相似度合并不同Track的Candidate
2. **Identity老化机制**：长期未见的Identity降低优先级
3. **多模态融合**：结合声纹、姿态等信息
4. **在线学习**：持续更新Identity的代表性特征
5. **性能优化**：使用FAISS等向量检索库加速匹配

## License

MIT

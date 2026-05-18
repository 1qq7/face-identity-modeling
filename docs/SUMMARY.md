# 人脸身份建模系统 - 设计总结

## 项目概述

为Chatbot场景设计的人脸身份建模系统，实现了从"人脸识别"到"身份认知"的范式转变。

## 核心创新

### 1. 认知系统而非感知系统

传统人脸识别关注"看到了什么"，本系统关注"这意味着什么"：
- 不是判断"这张脸是谁"
- 而是确认"这个人是否是那个持续存在的他"

### 2. 三阶段状态机

```
MODELING (建模中)
  ↓ 证据积累
MATCHING (比对中)
  ↓ 匹配收敛
IDENTIFIED (已归属)
```

每个状态都有明确的语义：
- **建模中**：还在观察，证据不足
- **比对中**：有候选，但未收敛
- **已归属**：稳定归属到某个Identity

### 3. 延迟决策机制

- **不会因为一帧不像就创建新身份**
- **Candidate机制**：临时候选实体，积累证据
- **严格的晋升条件**：
  - 持续时间 >= 2秒
  - 高质量样本 >= 8个
  - 特征内部稳定性 > 0.65
  - 视角覆盖度 > 0.15

### 4. 反匹配检查

创建新Identity前，必须确保与所有已有Identity都不相似（相似度 < 0.60）。

这避免了"一人多ID"的问题。

## 技术实现

### 核心数据结构

```python
@dataclass
class Track:
    """短期连续观测"""
    face_tracker_id: int
    observations: List[FaceObservation]
    state: RecognitionState
    assigned_uuid: Optional[str]

@dataclass
class Candidate:
    """临时候选实体"""
    candidate_id: str
    tracks: List[Track]
    feature_samples: List[np.ndarray]
    yaw_coverage: List[float]
    pitch_coverage: List[float]

@dataclass
class Identity:
    """长期身份实体"""
    uuid: str
    representative_features: List[np.ndarray]
    created_at: float
    last_seen_at: float
    total_appearances: int

@dataclass
class Belief:
    """证据分布"""
    track_id: int
    identity_scores: Dict[str, float]
```

### 关键算法

#### 1. 特征相似度计算

使用余弦相似度，取与所有代表性特征的最大值：

```python
def _compute_similarity(track_feature, identity):
    max_similarity = 0.0
    for id_feature in identity.representative_features:
        sim = cosine_similarity(track_feature, id_feature)
        max_similarity = max(max_similarity, sim)
    return max_similarity
```

#### 2. Candidate晋升判断

```python
def has_sufficient_evidence(candidate):
    return (
        candidate.total_duration() >= 2.0 and
        len(candidate.feature_samples) >= 8 and
        candidate._check_feature_stability() and
        candidate._check_view_coverage()
    )
```

#### 3. 持续更新机制

在MATCHING状态下，持续将新的高质量观测添加到Candidate：

```python
for obs in track.get_high_quality_observations():
    if not is_duplicate(obs.feature, candidate.feature_samples):
        candidate.feature_samples.append(obs.feature)
        candidate.yaw_coverage.append(obs.yaw)
        candidate.pitch_coverage.append(obs.pitch)
```

## 测试结果

使用398条离线消息（同一个人在画面中移动）：

| 指标 | 结果 |
|------|------|
| 创建的Identity数量 | 1 |
| 识别次数 | 20 |
| 代表性特征数量 | 5 |
| 持久化到memory_system | ✓ |
| face_appear_count | 23 |

**关键验证点：**
- ✅ 即使face_tracker_id频繁变化（0, 4, 5, 6...），系统仍正确识别为同一个人
- ✅ 没有创建多余的Identity（避免了一人多ID）
- ✅ 状态转换正确：modeling → matching → identified
- ✅ 数据正确持久化到memory_system

## 与传统方案对比

| 维度 | 传统人脸识别 | 本系统 |
|------|------------|--------|
| **任务定义** | 单次识别 | 持续建模 |
| **输入假设** | 预先注册的人脸库 | 自然环境中的人 |
| **输出语义** | 认识/不认识 | 建模中/比对中/已归属 |
| **决策时机** | 尽快输出 | 延迟承诺 |
| **核心目标** | 单次准确率 | 长期一致性 |
| **错误代价** | 单次误判 | 污染长期记忆 |

## 设计原则

1. **禁止单帧分配身份**：任何Identity决策都基于持续观测
2. **禁止"未匹配即新建"**：不匹配只表示"暂时无法归属"
3. **创建比识别严格得多**：Identity创建极度保守
4. **所有人在创建前都是Candidate**：即使是第一个人
5. **Query是只读的**：查询不启动计算，只读取后台状态

## 适用场景

✅ **适合：**
- Chatbot与人的持续交互
- 需要长期记忆的场景
- 对"一人多ID"零容忍的场景
- 可以容忍短暂的"还不清楚"状态

❌ **不适合：**
- 门禁、考勤等一次性识别
- 需要实时、立即输出的场景
- 预先注册的人脸库管理
- 安防级身份认证

## 后续优化方向

### 短期优化

1. **性能优化**
   - 使用FAISS等向量检索库加速匹配
   - 批量处理消息
   - 异步持久化

2. **鲁棒性增强**
   - 处理tracker断裂和重连
   - 光照变化适应
   - 遮挡处理

### 中期优化

3. **跨Track的Candidate合并**
   - 基于特征相似度合并不同Track的Candidate
   - 解决tracker频繁切换的问题

4. **Identity老化机制**
   - 长期未见的Identity降低优先级
   - 自动清理过期Identity

### 长期优化

5. **多模态融合**
   - 结合声纹特征
   - 结合姿态、步态
   - 结合对话历史

6. **在线学习**
   - 持续更新Identity的代表性特征
   - 适应人脸的长期变化（年龄、发型等）

7. **分布式部署**
   - 支持多机器人共享Identity库
   - 云端同步

## 文件清单

```
face_identity/
├── models.py              # 核心数据模型 (300行)
├── manager.py             # 身份建模管理器 (350行)
└── __init__.py

memory_system/             # 已有的记忆系统
├── models.py
├── manager.py
├── database.py
└── __init__.py

test_offline_data.py       # 测试脚本 (150行)
example_usage.py           # 使用示例 (100行)
README.md                  # 项目文档
docs/prd.md               # 详细设计文档
pyproject.toml            # 项目配置
```

## 总结

本系统成功实现了从"人脸识别"到"身份认知"的转变，核心创新在于：

1. **认知系统设计**：不是判断"这张脸是谁"，而是确认"这个人是否是那个持续存在的他"
2. **延迟决策机制**：通过Candidate机制和严格的晋升条件，避免过早创建Identity
3. **反匹配检查**：确保不会因为tracker切换而创建多个Identity
4. **与memory_system无缝集成**：自动持久化到长期记忆

测试结果验证了系统的有效性：在398条消息中，正确识别同一个人20次，没有创建多余的Identity。

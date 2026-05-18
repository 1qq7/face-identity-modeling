"""
人脸身份建模系统的核心数据模型

根据PRD设计：
- Track: 短期连续观测，不代表身份
- Candidate: 临时候选实体，代表"可能是一个独立的人"，但尚未进入长期记忆
- Identity: 长期实体，代表系统确认存在、可被复用和再次匹配的内部身份对象
- Belief: 当前track对已有identity的证据分布
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Dict
from enum import Enum
import numpy as np


class RecognitionState(Enum):
    """身份识别状态"""
    MODELING = "modeling"      # 建模中：证据仍在积累
    MATCHING = "matching"      # 比对中：已有候选identity，但尚未收敛
    IDENTIFIED = "identified"  # 已归属：当前track已稳定归属于某个identity


@dataclass
class FaceObservation:
    """单次人脸观测"""
    frame_id: int
    timestamp: float
    feature: np.ndarray  # 512维特征向量
    yaw: float          # [-1, 1]
    pitch: float        # [-1, 1]
    roll: float         # [-1, 1]
    depth: float        # 单位：米

    def is_frontal(self, yaw_threshold: float = 0.3, pitch_threshold: float = 0.3) -> bool:
        """判断是否为正面角度"""
        return abs(self.yaw) < yaw_threshold and abs(self.pitch) < pitch_threshold

    def quality_score(self) -> float:
        """计算观测质量分数 [0, 1]"""
        # 基于角度和深度的质量评估
        angle_score = 1.0 - (abs(self.yaw) + abs(self.pitch)) / 2.0

        # 深度质量：0.3-0.8米为最佳范围
        if 0.3 <= self.depth <= 0.8:
            depth_score = 1.0
        elif self.depth < 0.3:
            depth_score = max(0.0, self.depth / 0.3)
        else:
            depth_score = max(0.0, 1.0 - (self.depth - 0.8) / 1.0)

        return (angle_score + depth_score) / 2.0


@dataclass
class Track:
    """
    短期连续观测

    Track代表一段连续的人脸观测序列，由face_tracker_id标识。
    它不代表身份，只是一段时间窗口内的连续观测。
    """
    face_tracker_id: int
    observations: List[FaceObservation] = field(default_factory=list)
    start_time: float = 0.0
    last_update_time: float = 0.0

    # 当前归属状态
    state: RecognitionState = RecognitionState.MODELING
    assigned_uuid: Optional[str] = None  # 如果已归属，记录UUID

    def add_observation(self, obs: FaceObservation):
        """添加新的观测"""
        if not self.observations:
            self.start_time = obs.timestamp
        self.observations.append(obs)
        self.last_update_time = obs.timestamp

    def duration(self) -> float:
        """Track持续时长（秒）"""
        if not self.observations:
            return 0.0
        return self.last_update_time - self.start_time

    def get_high_quality_observations(self, min_quality: float = 0.6) -> List[FaceObservation]:
        """获取高质量观测"""
        return [obs for obs in self.observations if obs.quality_score() >= min_quality]

    def has_frontal_view(self) -> bool:
        """是否包含正面观测"""
        return any(obs.is_frontal() for obs in self.observations)

    def get_mean_feature(self) -> Optional[np.ndarray]:
        """获取平均特征向量"""
        high_quality = self.get_high_quality_observations()
        if not high_quality:
            return None
        features = np.array([obs.feature for obs in high_quality])
        return np.mean(features, axis=0)


@dataclass
class Candidate:
    """
    临时候选实体

    Candidate代表"可能是一个独立的人"，但尚未进入长期记忆。
    它从Track中积累证据，只有满足严格条件才能晋升为Identity。
    """
    candidate_id: str  # 临时ID
    tracks: List[Track] = field(default_factory=list)
    created_at: float = 0.0

    # 积累的特征样本
    feature_samples: List[np.ndarray] = field(default_factory=list)

    # 视角覆盖度统计
    yaw_coverage: List[float] = field(default_factory=list)
    pitch_coverage: List[float] = field(default_factory=list)

    def add_track(self, track: Track):
        """添加Track到Candidate"""
        if not self.tracks:
            self.created_at = track.start_time
        self.tracks.append(track)

        # 提取高质量特征
        for obs in track.get_high_quality_observations():
            self.feature_samples.append(obs.feature)
            self.yaw_coverage.append(obs.yaw)
            self.pitch_coverage.append(obs.pitch)

    def total_duration(self) -> float:
        """总观测时长"""
        return sum(track.duration() for track in self.tracks)

    def total_observations(self) -> int:
        """总观测次数"""
        return sum(len(track.observations) for track in self.tracks)

    def has_sufficient_evidence(self) -> bool:
        """
        判断是否有足够证据晋升为Identity

        条件：
        1. 持续时间 >= 2秒（降低要求）
        2. 高质量样本 >= 8个（降低要求）
        3. 特征内部稳定性（方差不能太大）
        4. 视角覆盖度（至少有一定角度变化）
        """
        # 条件1: 持续时间
        if self.total_duration() < 2.0:
            return False

        # 条件2: 样本数量
        if len(self.feature_samples) < 8:
            return False

        # 条件3: 特征稳定性
        if not self._check_feature_stability():
            return False

        # 条件4: 视角覆盖
        if not self._check_view_coverage():
            return False

        return True

    def _check_feature_stability(self) -> bool:
        """检查特征稳定性"""
        if len(self.feature_samples) < 2:
            return False

        features = np.array(self.feature_samples)
        # 计算特征间的余弦相似度
        mean_feature = np.mean(features, axis=0)
        similarities = []
        for feat in features:
            sim = np.dot(feat, mean_feature) / (np.linalg.norm(feat) * np.linalg.norm(mean_feature))
            similarities.append(sim)

        # 平均相似度应该 > 0.65（降低要求，说明内部一致）
        return np.mean(similarities) > 0.65

    def _check_view_coverage(self) -> bool:
        """检查视角覆盖度"""
        if not self.yaw_coverage:
            return False

        # 至少要有一定的yaw变化范围（不能只是单一角度）
        yaw_range = max(self.yaw_coverage) - min(self.yaw_coverage)
        return yaw_range > 0.15  # 降低到至少15%的yaw变化

    def get_representative_features(self, n: int = 5) -> List[np.ndarray]:
        """
        获取代表性特征向量

        策略：最大化特征多样性
        1. 选择质量最高的特征作为第一个
        2. 迭代选择与已选特征距离最大的特征
        3. 确保覆盖不同的视角
        """
        if len(self.feature_samples) <= n:
            return self.feature_samples.copy()

        features = np.array(self.feature_samples)
        selected_indices = []

        # 第一个：选择最接近平均特征的（最具代表性）
        mean_feature = np.mean(features, axis=0)
        similarities = [
            np.dot(feat, mean_feature) / (np.linalg.norm(feat) * np.linalg.norm(mean_feature))
            for feat in features
        ]
        selected_indices.append(np.argmax(similarities))

        # 后续：迭代选择与已选特征距离最大的
        while len(selected_indices) < n:
            max_min_distance = -1
            best_idx = -1

            for i in range(len(features)):
                if i in selected_indices:
                    continue

                # 计算与所有已选特征的最小距离
                min_distance = float('inf')
                for selected_idx in selected_indices:
                    # 使用余弦距离（1 - 相似度）
                    similarity = np.dot(features[i], features[selected_idx]) / (
                        np.linalg.norm(features[i]) * np.linalg.norm(features[selected_idx])
                    )
                    distance = 1 - similarity
                    min_distance = min(min_distance, distance)

                # 选择最小距离最大的（离已选特征最远的）
                if min_distance > max_min_distance:
                    max_min_distance = min_distance
                    best_idx = i

            if best_idx != -1:
                selected_indices.append(best_idx)
            else:
                break

        return [self.feature_samples[i] for i in selected_indices]


@dataclass
class Identity:
    """
    长期身份实体

    Identity代表系统确认存在的人，存储在长期记忆中。
    它可以被复用和再次匹配。
    """
    uuid: str
    representative_features: List[np.ndarray] = field(default_factory=list)
    created_at: float = 0.0
    last_seen_at: float = 0.0
    total_appearances: int = 0

    def update_from_candidate(self, candidate: Candidate):
        """从Candidate更新Identity"""
        self.representative_features = candidate.get_representative_features()
        self.last_seen_at = max(track.last_update_time for track in candidate.tracks)
        self.total_appearances += 1

    def update_from_track(self, track: Track, enable_feature_update: bool = False):
        """
        从新的Track更新Identity（增量更新）

        Args:
            track: 新的Track
            enable_feature_update: 是否允许更新特征（默认False，避免漂移）
        """
        self.last_seen_at = track.last_update_time
        self.total_appearances += 1

        # 特征更新：默认关闭，避免身份漂移
        if enable_feature_update:
            new_features = [obs.feature for obs in track.get_high_quality_observations()]
            if new_features:
                # 保守策略：只有新特征与现有特征足够相似时才更新
                for new_feat in new_features:
                    # 计算与所有现有特征的相似度
                    max_similarity = 0.0
                    for existing_feat in self.representative_features:
                        sim = np.dot(new_feat, existing_feat) / (
                            np.linalg.norm(new_feat) * np.linalg.norm(existing_feat)
                        )
                        max_similarity = max(max_similarity, sim)

                    # 只有相似度 > 0.75 才考虑更新（避免漂移）
                    if max_similarity > 0.75:
                        # 检查是否增加了多样性
                        if self._should_add_feature(new_feat):
                            # 替换最相似的特征（而不是最老的）
                            most_similar_idx = self._find_most_similar_feature(new_feat)
                            self.representative_features[most_similar_idx] = new_feat
                            break

    def _should_add_feature(self, new_feature: np.ndarray) -> bool:
        """判断新特征是否增加了多样性"""
        if len(self.representative_features) < 3:
            return True

        # 计算新特征与现有特征的平均距离
        distances = []
        for existing_feat in self.representative_features:
            sim = np.dot(new_feature, existing_feat) / (
                np.linalg.norm(new_feature) * np.linalg.norm(existing_feat)
            )
            distances.append(1 - sim)

        avg_distance = np.mean(distances)
        # 只有平均距离 > 0.1 才认为增加了多样性
        return avg_distance > 0.1

    def _find_most_similar_feature(self, new_feature: np.ndarray) -> int:
        """找到与新特征最相似的现有特征的索引"""
        max_similarity = -1
        best_idx = 0

        for i, existing_feat in enumerate(self.representative_features):
            sim = np.dot(new_feature, existing_feat) / (
                np.linalg.norm(new_feature) * np.linalg.norm(existing_feat)
            )
            if sim > max_similarity:
                max_similarity = sim
                best_idx = i

        return best_idx


@dataclass
class Belief:
    """
    当前Track对已有Identity的证据分布

    Belief记录了当前Track与各个Identity的匹配置信度。
    """
    track_id: int
    identity_scores: Dict[str, float] = field(default_factory=dict)  # uuid -> score

    def update_score(self, uuid: str, score: float):
        """更新某个Identity的匹配分数"""
        self.identity_scores[uuid] = score

    def get_best_match(self) -> Optional[tuple[str, float]]:
        """获取最佳匹配的Identity"""
        if not self.identity_scores:
            return None
        best_uuid = max(self.identity_scores, key=self.identity_scores.get)
        return best_uuid, self.identity_scores[best_uuid]

    def is_confident(self, threshold: float = 0.75) -> bool:
        """判断是否有足够置信度"""
        best_match = self.get_best_match()
        if not best_match:
            return False
        return best_match[1] >= threshold

    def has_clear_winner(self, margin: float = 0.15) -> bool:
        """判断是否有明确的最佳匹配（与第二名差距足够大）"""
        if len(self.identity_scores) < 2:
            return True

        sorted_scores = sorted(self.identity_scores.values(), reverse=True)
        return sorted_scores[0] - sorted_scores[1] >= margin

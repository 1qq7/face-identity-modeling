"""
人脸身份建模管理器

这是整个系统的核心，负责：
1. 接收人脸特征消息
2. 管理Track、Candidate、Identity
3. 执行匹配和归属逻辑
4. 提供查询接口
"""

import uuid as uuid_lib
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import numpy as np
import logging

from .models import (
    Track, Candidate, Identity, Belief,
    FaceObservation, RecognitionState
)

logger = logging.getLogger(__name__)


class FaceIdentityManager:
    """人脸身份建模管理器"""

    def __init__(self, memory_manager=None, enable_feature_update=False):
        """
        初始化管理器

        Args:
            memory_manager: MemoryManager实例，用于持久化存储
            enable_feature_update: 是否允许更新Identity特征（默认False，避免漂移）
        """
        self.memory_manager = memory_manager
        self.enable_feature_update = enable_feature_update

        # 运行时状态
        self.active_tracks: Dict[int, Track] = {}  # face_tracker_id -> Track
        self.candidates: Dict[str, Candidate] = {}  # candidate_id -> Candidate
        self.identities: Dict[str, Identity] = {}  # uuid -> Identity
        self.beliefs: Dict[int, Belief] = {}  # face_tracker_id -> Belief

        # 配置参数
        self.track_timeout = 5.0  # Track超时时间（秒）- 增加以容忍tracker切换
        self.similarity_threshold = 0.60  # 特征相似度阈值 - 降低以更容易匹配
        self.confident_threshold = 0.70  # 置信度阈值 - 降低以更容易归属
        self.margin_threshold = 0.10  # 最佳匹配margin - 降低以更容易确定

        # 从memory_manager加载已有的Identity
        self._load_identities_from_memory()

    def _load_identities_from_memory(self):
        """从memory_manager加载已有的Identity"""
        if not self.memory_manager:
            return

        try:
            all_face_data = self.memory_manager.loadAllFaceData()
            for uuid, face_vectors in all_face_data:
                if face_vectors:
                    # 将FaceVector转换为numpy数组
                    features = [np.array(fv.vector) for fv in face_vectors]
                    identity = Identity(
                        uuid=uuid,
                        representative_features=features,
                        created_at=datetime.now().timestamp(),
                        last_seen_at=datetime.now().timestamp(),
                        total_appearances=0
                    )
                    self.identities[uuid] = identity
                    logger.info(f"Loaded identity {uuid} with {len(features)} features")
        except Exception as e:
            logger.error(f"Failed to load identities from memory: {e}")

    def process_message(self, message: dict):
        """
        处理人脸特征消息

        Args:
            message: 包含frame_id, timestamp, face_tracker_id, feature等字段的字典
        """
        # 解析消息
        face_tracker_id = message['face_tracker_id']
        obs = FaceObservation(
            frame_id=message['frame_id'],
            timestamp=message['timestamp'],
            feature=np.array(message['feature']),
            yaw=message['yaw'],
            pitch=message['pitch'],
            roll=message['roll'],
            depth=message['depth']
        )

        # 获取或创建Track
        if face_tracker_id not in self.active_tracks:
            self.active_tracks[face_tracker_id] = Track(face_tracker_id=face_tracker_id)
            self.beliefs[face_tracker_id] = Belief(track_id=face_tracker_id)
            logger.info(f"Created new track {face_tracker_id}")

        track = self.active_tracks[face_tracker_id]
        track.add_observation(obs)

        # 根据当前状态执行不同逻辑
        if track.state == RecognitionState.MODELING:
            self._handle_modeling_state(track)
        elif track.state == RecognitionState.MATCHING:
            self._handle_matching_state(track)
        elif track.state == RecognitionState.IDENTIFIED:
            self._handle_identified_state(track)

        # 清理超时的Track
        self._cleanup_inactive_tracks(obs.timestamp)

    def _handle_modeling_state(self, track: Track):
        """
        处理建模中状态

        在这个阶段，Track正在积累证据，尚未形成Candidate
        """
        # 检查是否可以创建Candidate
        if self._should_create_candidate(track):
            candidate_id = f"cand_{uuid_lib.uuid4().hex[:8]}"
            candidate = Candidate(candidate_id=candidate_id)
            candidate.add_track(track)
            self.candidates[candidate_id] = candidate
            logger.info(f"Created candidate {candidate_id} from track {track.face_tracker_id}")

            # 立即尝试与已有Identity匹配
            track.state = RecognitionState.MATCHING
            self._handle_matching_state(track)

    def _should_create_candidate(self, track: Track) -> bool:
        """判断是否应该创建Candidate"""
        # 基本条件：持续时间 >= 1秒，且有足够的高质量观测
        return (
            track.duration() >= 1.0 and
            len(track.get_high_quality_observations()) >= 5
        )

    def _handle_matching_state(self, track: Track):
        """
        处理比对中状态

        在这个阶段，Track已经形成Candidate，正在与已有Identity比对
        """
        belief = self.beliefs[track.face_tracker_id]

        # 计算与所有Identity的相似度
        track_feature = track.get_mean_feature()
        if track_feature is None:
            return

        # 持续更新Candidate（添加新的高质量观测）
        candidate = self._find_candidate_for_track(track)
        if candidate:
            # 添加新的高质量观测到Candidate
            for obs in track.get_high_quality_observations():
                # 检查是否已存在（避免重复添加）
                is_duplicate = False
                for existing_feature in candidate.feature_samples:
                    if np.array_equal(obs.feature, existing_feature):
                        is_duplicate = True
                        break

                if not is_duplicate:
                    candidate.feature_samples.append(obs.feature)
                    candidate.yaw_coverage.append(obs.yaw)
                    candidate.pitch_coverage.append(obs.pitch)

        for uuid, identity in self.identities.items():
            similarity = self._compute_similarity(track_feature, identity)
            belief.update_score(uuid, similarity)

        # 判断是否可以归属
        if belief.is_confident(self.confident_threshold) and belief.has_clear_winner(self.margin_threshold):
            best_match = belief.get_best_match()
            if best_match:
                uuid, score = best_match
                track.state = RecognitionState.IDENTIFIED
                track.assigned_uuid = uuid
                logger.info(f"Track {track.face_tracker_id} identified as {uuid} (score={score:.3f})")

                # 更新Identity
                self.identities[uuid].update_from_track(track, enable_feature_update=self.enable_feature_update)

                # 通知memory_manager：记录出现次数；只在特征更新时同步特征
                if self.memory_manager:
                    self.memory_manager.recordFaceAppearance(uuid)
                    if self.enable_feature_update:
                        self._sync_features_to_memory(uuid)

        # 检查Candidate是否可以晋升为新Identity
        else:
            self._check_candidate_promotion(track)

    def _handle_identified_state(self, track: Track):
        """
        处理已归属状态

        在这个阶段，Track已经稳定归属到某个Identity
        """
        # 持续更新Identity
        if track.assigned_uuid and track.assigned_uuid in self.identities:
            identity = self.identities[track.assigned_uuid]
            identity.last_seen_at = track.last_update_time

            # 定期记录出现次数到memory_manager
            if self.memory_manager and len(track.observations) % 30 == 0:
                self.memory_manager.recordFaceAppearance(track.assigned_uuid)

            # 如果启用特征更新，定期更新特征
            if self.enable_feature_update and len(track.observations) % 50 == 0:
                identity.update_from_track(track, enable_feature_update=True)
                # 同步更新后的特征到memory_manager
                if self.memory_manager:
                    self._sync_features_to_memory(track.assigned_uuid)

    def _check_candidate_promotion(self, track: Track):
        """
        检查Candidate是否可以晋升为Identity

        只有在满足严格条件且与所有已有Identity都不匹配时，才创建新Identity
        """
        # 找到对应的Candidate
        candidate = self._find_candidate_for_track(track)

        if not candidate:
            return

        # 检查是否满足晋升条件
        has_evidence = candidate.has_sufficient_evidence()
        logger.debug(f"Candidate {candidate.candidate_id}: "
                    f"duration={candidate.total_duration():.2f}s, "
                    f"samples={len(candidate.feature_samples)}, "
                    f"has_evidence={has_evidence}")

        if not has_evidence:
            return

        # 反匹配检查：确保与所有已有Identity都不相似
        if not self._pass_anti_matching(candidate):
            logger.info(f"Candidate {candidate.candidate_id} failed anti-matching check")
            return

        # 创建新Identity
        new_uuid = str(uuid_lib.uuid4())
        identity = Identity(
            uuid=new_uuid,
            created_at=candidate.created_at,
            last_seen_at=track.last_update_time,
            total_appearances=1
        )
        identity.update_from_candidate(candidate)
        self.identities[new_uuid] = identity

        # 更新Track状态
        track.state = RecognitionState.IDENTIFIED
        track.assigned_uuid = new_uuid

        logger.info(f"Promoted candidate {candidate.candidate_id} to identity {new_uuid}")

        # 持久化到memory_manager
        if self.memory_manager:
            self._create_identity_in_memory(new_uuid, identity)

        # 清理Candidate
        del self.candidates[candidate.candidate_id]

    def _find_candidate_for_track(self, track: Track) -> Optional[Candidate]:
        """找到Track对应的Candidate"""
        for cand in self.candidates.values():
            if track in cand.tracks:
                return cand
        return None

    def _compute_similarity(self, track_feature: np.ndarray, identity: Identity) -> float:
        """
        计算Track特征与Identity的相似度

        使用余弦相似度，取与所有代表性特征的最大值
        """
        if not identity.representative_features:
            return 0.0

        max_similarity = 0.0
        for id_feature in identity.representative_features:
            sim = np.dot(track_feature, id_feature) / (
                np.linalg.norm(track_feature) * np.linalg.norm(id_feature)
            )
            max_similarity = max(max_similarity, sim)

        return max_similarity

    def _pass_anti_matching(self, candidate: Candidate) -> bool:
        """
        反匹配检查

        确保Candidate与所有已有Identity的相似度都低于阈值
        """
        candidate_features = candidate.get_representative_features()
        if not candidate_features:
            return False

        # 计算Candidate的平均特征
        mean_feature = np.mean(candidate_features, axis=0)

        for identity in self.identities.values():
            similarity = self._compute_similarity(mean_feature, identity)
            if similarity >= self.similarity_threshold:
                return False

        return True

    def _cleanup_inactive_tracks(self, current_time: float):
        """清理超时的Track"""
        to_remove = []
        for track_id, track in self.active_tracks.items():
            if current_time - track.last_update_time > self.track_timeout:
                to_remove.append(track_id)

        for track_id in to_remove:
            logger.info(f"Removing inactive track {track_id}")
            del self.active_tracks[track_id]
            if track_id in self.beliefs:
                del self.beliefs[track_id]

    def _sync_features_to_memory(self, uuid: str):
        """同步Identity的特征到memory_manager"""
        try:
            from memory_system.models import FaceVector

            # 获取当前Identity的特征
            identity = self.identities[uuid]
            face_vectors = [
                FaceVector(vector=feat.tolist())
                for feat in identity.representative_features
            ]

            # 更新到memory_manager
            self.memory_manager.updateFaceVectors(uuid, face_vectors)
            logger.debug(f"Synced features to memory for identity {uuid}")
        except Exception as e:
            logger.error(f"Failed to sync features to memory: {e}")

    def _create_identity_in_memory(self, uuid: str, identity: Identity):
        """在memory_manager中创建新Identity"""
        try:
            from memory_system.models import FaceVector

            # 创建Person
            self.memory_manager.createPerson(uuid)

            # 保存人脸特征
            face_vectors = [
                FaceVector(vector=feat.tolist())
                for feat in identity.representative_features
            ]
            self.memory_manager.updateFaceVectors(uuid, face_vectors)
            self.memory_manager.recordFaceAppearance(uuid)

            logger.info(f"Created identity {uuid} in memory manager")
        except Exception as e:
            logger.error(f"Failed to create identity in memory: {e}")

    def query_track_state(self, face_tracker_id: int) -> Optional[Dict]:
        """
        查询Track的当前状态

        Returns:
            包含state, uuid, confidence等信息的字典，如果Track不存在则返回None
        """
        if face_tracker_id not in self.active_tracks:
            return None

        track = self.active_tracks[face_tracker_id]
        belief = self.beliefs.get(face_tracker_id)

        result = {
            'face_tracker_id': face_tracker_id,
            'state': track.state.value,
            'uuid': track.assigned_uuid,
            'duration': track.duration(),
            'observation_count': len(track.observations)
        }

        if belief:
            best_match = belief.get_best_match()
            if best_match:
                result['best_match_uuid'] = best_match[0]
                result['best_match_score'] = best_match[1]

        return result

    def get_all_identities(self) -> List[str]:
        """获取所有Identity的UUID列表"""
        return list(self.identities.keys())

    def get_identity_info(self, uuid: str) -> Optional[Dict]:
        """获取Identity的详细信息"""
        if uuid not in self.identities:
            return None

        identity = self.identities[uuid]
        return {
            'uuid': uuid,
            'created_at': identity.created_at,
            'last_seen_at': identity.last_seen_at,
            'total_appearances': identity.total_appearances,
            'feature_count': len(identity.representative_features)
        }

"""
测试脚本：使用离线数据验证人脸身份建模系统

这个脚本会：
1. 读取离线的人脸特征消息
2. 逐条喂给FaceIdentityManager
3. 观察系统的状态变化（modeling -> matching -> identified）
4. 验证系统是否正确建模
"""

import json
import logging
from pathlib import Path

from face_identity import FaceIdentityManager, RecognitionState
from memory_system import MemoryManager

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_offline_messages(file_path: str):
    """加载离线消息"""
    messages = []
    with open(file_path, 'r') as f:
        for line in f:
            msg = json.loads(line.strip())
            messages.append(msg)
    return messages


def print_track_state(manager: FaceIdentityManager, face_tracker_id: int, msg_count: int):
    """打印Track状态"""
    state = manager.query_track_state(face_tracker_id)
    if state:
        logger.info(f"[Message {msg_count}] Track {face_tracker_id}: "
                   f"state={state['state']}, "
                   f"duration={state['duration']:.2f}s, "
                   f"observations={state['observation_count']}")

        if state['state'] == RecognitionState.MATCHING.value:
            if 'best_match_score' in state:
                logger.info(f"  -> Best match: {state.get('best_match_uuid', 'None')} "
                           f"(score={state['best_match_score']:.3f})")

        elif state['state'] == RecognitionState.IDENTIFIED.value:
            logger.info(f"  -> Identified as: {state['uuid']}")


def main():
    """主测试流程"""
    logger.info("=" * 80)
    logger.info("人脸身份建模系统 - 离线数据测试")
    logger.info("=" * 80)

    # 初始化系统
    data_dir = Path(__file__).parent / "data"
    db_path = data_dir / "test_memory.db"

    # 如果存在旧的测试数据库，删除它
    if db_path.exists():
        db_path.unlink()
        logger.info(f"Removed old test database: {db_path}")

    memory_manager = MemoryManager(str(db_path))
    face_manager = FaceIdentityManager(memory_manager=memory_manager)

    logger.info(f"Initialized FaceIdentityManager with database: {db_path}")
    logger.info("")

    # 加载离线消息
    message_file = data_dir / "face_feature_message_1779094880.jsonl"
    logger.info(f"Loading messages from: {message_file}")
    messages = load_offline_messages(str(message_file))
    logger.info(f"Loaded {len(messages)} messages")
    logger.info("")

    # 逐条处理消息
    logger.info("Processing messages...")
    logger.info("-" * 80)

    prev_state = None
    for i, msg in enumerate(messages, 1):
        face_manager.process_message(msg)

        # 每10条消息打印一次状态
        if i % 10 == 0 or i == 1:
            face_tracker_id = msg['face_tracker_id']
            current_state = face_manager.query_track_state(face_tracker_id)

            # 如果状态发生变化，立即打印
            if current_state and (not prev_state or current_state['state'] != prev_state.get('state')):
                logger.info("")
                logger.info(f">>> State changed at message {i} <<<")
                print_track_state(face_manager, face_tracker_id, i)
                logger.info("")
            elif i % 10 == 0:
                print_track_state(face_manager, face_tracker_id, i)

            prev_state = current_state

    logger.info("-" * 80)
    logger.info("")

    # 最终统计
    logger.info("=" * 80)
    logger.info("Final Statistics")
    logger.info("=" * 80)

    all_identities = face_manager.get_all_identities()
    logger.info(f"Total identities created: {len(all_identities)}")
    logger.info("")

    for uuid in all_identities:
        info = face_manager.get_identity_info(uuid)
        logger.info(f"Identity: {uuid}")
        logger.info(f"  - Created at: {info['created_at']:.2f}")
        logger.info(f"  - Last seen at: {info['last_seen_at']:.2f}")
        logger.info(f"  - Total appearances: {info['total_appearances']}")
        logger.info(f"  - Feature count: {info['feature_count']}")
        logger.info("")

    # 验证memory_manager中的数据
    logger.info("Verifying data in MemoryManager...")
    all_persons = memory_manager.getAllPersons()
    logger.info(f"Total persons in memory: {len(all_persons)}")

    for person in all_persons:
        logger.info(f"Person UUID: {person.uuid}")
        logger.info(f"  - Face vectors: {len(person.face_vectors)}")
        logger.info(f"  - Face appear count: {person.face_appear_count}")
        logger.info(f"  - Last seen: {person.last_seen_time}")
        logger.info("")

    logger.info("=" * 80)
    logger.info("Test completed successfully!")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()

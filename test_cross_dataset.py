"""
跨数据集测试：验证系统能否识别同一个人

测试场景：
1. 使用第一个数据集建立Identity
2. 使用第二个数据集测试是否能正确识别为同一个人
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


def load_messages(file_path: str):
    """加载消息"""
    messages = []
    with open(file_path, 'r') as f:
        for line in f:
            msg = json.loads(line.strip())
            messages.append(msg)
    return messages


def test_cross_dataset_recognition():
    """跨数据集识别测试"""

    logger.info("=" * 80)
    logger.info("跨数据集识别测试")
    logger.info("=" * 80)

    data_dir = Path(__file__).parent / "data"
    db_path = data_dir / "cross_test_memory.db"

    # 删除旧数据库
    if db_path.exists():
        db_path.unlink()
        logger.info(f"Removed old database: {db_path}")

    memory_manager = MemoryManager(str(db_path))
    face_manager = FaceIdentityManager(memory_manager=memory_manager)

    # 阶段1：使用第一个数据集建立Identity
    logger.info("\n" + "=" * 80)
    logger.info("阶段1：使用第一个数据集建立Identity")
    logger.info("=" * 80)

    dataset1_path = data_dir / "face_feature_message_1779094880.jsonl"
    messages1 = load_messages(str(dataset1_path))
    logger.info(f"加载数据集1: {len(messages1)} 条消息")

    for i, msg in enumerate(messages1, 1):
        face_manager.process_message(msg)

        if i % 100 == 0:
            logger.info(f"已处理 {i}/{len(messages1)} 条消息")

    identities_after_dataset1 = face_manager.get_all_identities()
    logger.info(f"\n数据集1处理完成，创建了 {len(identities_after_dataset1)} 个Identity")

    if identities_after_dataset1:
        uuid1 = identities_after_dataset1[0]
        info1 = face_manager.get_identity_info(uuid1)
        logger.info(f"Identity UUID: {uuid1}")
        logger.info(f"  - 出现次数: {info1['total_appearances']}")
        logger.info(f"  - 特征数量: {info1['feature_count']}")
    else:
        logger.error("❌ 数据集1未能创建Identity，测试失败")
        return

    # 阶段2：使用第二个数据集测试识别
    logger.info("\n" + "=" * 80)
    logger.info("阶段2：使用第二个数据集测试识别")
    logger.info("=" * 80)

    dataset2_path = data_dir / "face_feature_message_1779099165.jsonl"
    messages2 = load_messages(str(dataset2_path))
    logger.info(f"加载数据集2: {len(messages2)} 条消息")

    # 统计识别结果
    identified_count = 0
    matching_count = 0
    modeling_count = 0
    identified_as_uuid1 = 0
    identified_as_other = 0

    for i, msg in enumerate(messages2, 1):
        face_manager.process_message(msg)

        # 查询状态
        face_tracker_id = msg['face_tracker_id']
        state = face_manager.query_track_state(face_tracker_id)

        if state:
            if state['state'] == RecognitionState.IDENTIFIED.value:
                identified_count += 1
                if state['uuid'] == uuid1:
                    identified_as_uuid1 += 1
                else:
                    identified_as_other += 1
            elif state['state'] == RecognitionState.MATCHING.value:
                matching_count += 1
            else:
                modeling_count += 1

        if i % 50 == 0:
            logger.info(f"已处理 {i}/{len(messages2)} 条消息 - "
                       f"已识别: {identified_count}, 比对中: {matching_count}, 建模中: {modeling_count}")

    # 最终统计
    logger.info("\n" + "=" * 80)
    logger.info("测试结果")
    logger.info("=" * 80)

    identities_after_dataset2 = face_manager.get_all_identities()
    logger.info(f"总Identity数量: {len(identities_after_dataset2)}")

    logger.info(f"\n数据集2识别统计:")
    logger.info(f"  - 已识别为数据集1的人: {identified_as_uuid1} 次")
    logger.info(f"  - 已识别为其他人: {identified_as_other} 次")
    logger.info(f"  - 比对中: {matching_count} 次")
    logger.info(f"  - 建模中: {modeling_count} 次")

    # 评估结果
    logger.info("\n" + "=" * 80)
    logger.info("评估")
    logger.info("=" * 80)

    if len(identities_after_dataset2) == 1:
        logger.info("✅ 成功：只创建了1个Identity（同一个人）")
    else:
        logger.warning(f"⚠️  创建了 {len(identities_after_dataset2)} 个Identity")
        for uuid in identities_after_dataset2:
            info = face_manager.get_identity_info(uuid)
            logger.info(f"  - {uuid}: 出现{info['total_appearances']}次")

    if identified_as_uuid1 > 0:
        recognition_rate = identified_as_uuid1 / len(messages2) * 100
        logger.info(f"✅ 识别率: {recognition_rate:.1f}% ({identified_as_uuid1}/{len(messages2)})")

        if recognition_rate > 50:
            logger.info("✅ 测试通过：系统成功识别为同一个人")
        else:
            logger.warning("⚠️  识别率较低，可能需要调整参数")
    else:
        logger.error("❌ 测试失败：未能识别为数据集1的人")

    if identified_as_other > 0:
        logger.warning(f"⚠️  有 {identified_as_other} 次被识别为其他人（可能是误判）")

    # 详细信息
    logger.info("\n" + "=" * 80)
    logger.info("所有Identity详细信息")
    logger.info("=" * 80)

    for uuid in identities_after_dataset2:
        info = face_manager.get_identity_info(uuid)
        logger.info(f"\nIdentity: {uuid}")
        logger.info(f"  - 创建时间: {info['created_at']:.2f}")
        logger.info(f"  - 最后出现: {info['last_seen_at']:.2f}")
        logger.info(f"  - 出现次数: {info['total_appearances']}")
        logger.info(f"  - 特征数量: {info['feature_count']}")

        if uuid == uuid1:
            logger.info(f"  - 标记: 来自数据集1")


if __name__ == "__main__":
    test_cross_dataset_recognition()

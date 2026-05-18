"""
简单使用示例：实时处理人脸特征消息
"""

from face_identity import FaceIdentityManager, RecognitionState
from memory_system import MemoryManager
import time


def example_realtime_processing():
    """模拟实时处理场景"""

    # 初始化系统
    memory_manager = MemoryManager("example_memory.db")
    face_manager = FaceIdentityManager(memory_manager=memory_manager)

    print("人脸身份建模系统已启动")
    print("=" * 60)

    # 模拟接收人脸特征消息
    # 在实际应用中，这些消息来自上游的人脸检测->跟踪->特征提取pipeline

    def on_face_feature_message(message):
        """处理人脸特征消息的回调函数"""

        # 处理消息
        face_manager.process_message(message)

        # 查询当前状态
        face_tracker_id = message['face_tracker_id']
        state = face_manager.query_track_state(face_tracker_id)

        if state:
            if state['state'] == RecognitionState.MODELING.value:
                print(f"[Track {face_tracker_id}] 建模中... "
                      f"已观测 {state['observation_count']} 帧")

            elif state['state'] == RecognitionState.MATCHING.value:
                print(f"[Track {face_tracker_id}] 比对中... "
                      f"持续时间 {state['duration']:.1f}s")
                if 'best_match_score' in state:
                    print(f"  -> 最佳匹配: {state['best_match_uuid'][:8]}... "
                          f"(相似度={state['best_match_score']:.3f})")

            elif state['state'] == RecognitionState.IDENTIFIED.value:
                print(f"[Track {face_tracker_id}] ✓ 已识别为: {state['uuid'][:8]}...")

    # 示例：处理消息流
    # 在实际应用中，这些消息来自消息队列或回调
    print("\n开始处理人脸特征消息流...\n")

    # 这里可以接入实际的消息源
    # 例如：
    # - 从消息队列读取
    # - 从回调函数接收
    # - 从文件读取（如test_offline_data.py）

    print("\n系统运行中，等待人脸特征消息...")
    print("提示：在实际应用中，调用 on_face_feature_message(msg) 处理每条消息")

    # 查询所有已知Identity
    print("\n" + "=" * 60)
    print("当前已知的Identity:")
    identities = face_manager.get_all_identities()
    if identities:
        for uuid in identities:
            info = face_manager.get_identity_info(uuid)
            print(f"  - {uuid}")
            print(f"    出现次数: {info['total_appearances']}")
            print(f"    特征数量: {info['feature_count']}")
    else:
        print("  (暂无)")


def example_query_by_face_tracker_id():
    """示例：通过face_tracker_id查询身份"""

    memory_manager = MemoryManager("example_memory.db")
    face_manager = FaceIdentityManager(memory_manager=memory_manager)

    # 假设上层对话系统需要知道当前画面中的人是谁
    face_tracker_id = 10  # 来自上游跟踪系统

    state = face_manager.query_track_state(face_tracker_id)

    if state is None:
        print(f"Track {face_tracker_id} 不存在")
        return None

    if state['state'] == RecognitionState.IDENTIFIED.value:
        # 已识别，可以获取UUID
        uuid = state['uuid']
        print(f"当前人物已识别: {uuid}")

        # 可以用这个UUID去memory_manager查询对话历史等
        person = memory_manager.getPerson(uuid)
        if person:
            print(f"  - 自定义名称: {person.custom_name or '(未设置)'}")
            print(f"  - 人脸出现次数: {person.face_appear_count}")
            print(f"  - 最后见面时间: {person.last_seen_time}")

        return uuid

    elif state['state'] == RecognitionState.MATCHING.value:
        print(f"正在比对中，尚未确定身份")
        return None

    else:  # MODELING
        print(f"正在建模中，证据还不够")
        return None


if __name__ == "__main__":
    print("人脸身份建模系统 - 使用示例")
    print()

    # 示例1：实时处理
    example_realtime_processing()

    print("\n" + "=" * 60)
    print("\n示例2：查询身份")
    example_query_by_face_tracker_id()

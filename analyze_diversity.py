"""
特征多样性分析工具

用于分析Identity的特征向量多样性，检测同质化和漂移风险
"""

import numpy as np
from pathlib import Path
from face_identity import FaceIdentityManager
from memory_system import MemoryManager


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """计算余弦相似度"""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def analyze_feature_diversity(identity_uuid: str, face_manager: FaceIdentityManager):
    """分析Identity的特征多样性"""

    identity = face_manager.identities.get(identity_uuid)
    if not identity:
        print(f"Identity {identity_uuid} 不存在")
        return

    features = identity.representative_features
    n = len(features)

    print(f"\n{'='*60}")
    print(f"Identity: {identity_uuid}")
    print(f"{'='*60}")
    print(f"特征数量: {n}")
    print(f"总出现次数: {identity.total_appearances}")
    print()

    if n < 2:
        print("特征数量不足，无法分析多样性")
        return

    # 计算所有特征对之间的相似度
    similarities = []
    print("特征对相似度矩阵:")
    print("    ", end="")
    for i in range(n):
        print(f"  F{i}  ", end="")
    print()

    for i in range(n):
        print(f"F{i}  ", end="")
        for j in range(n):
            if i == j:
                print("  1.00 ", end="")
            else:
                sim = cosine_similarity(features[i], features[j])
                similarities.append(sim)
                print(f" {sim:.3f} ", end="")
        print()

    # 统计分析
    avg_similarity = np.mean(similarities)
    max_similarity = np.max(similarities)
    min_similarity = np.min(similarities)
    std_similarity = np.std(similarities)

    print()
    print("多样性统计:")
    print(f"  平均相似度: {avg_similarity:.3f}")
    print(f"  最大相似度: {max_similarity:.3f}")
    print(f"  最小相似度: {min_similarity:.3f}")
    print(f"  标准差:     {std_similarity:.3f}")
    print()

    # 评估
    print("多样性评估:")
    if avg_similarity > 0.90:
        print("  ⚠️  特征同质化严重 (avg > 0.90)")
        print("  建议: 增加更多不同视角的样本")
    elif avg_similarity > 0.80:
        print("  ⚠️  特征多样性较低 (0.80 < avg < 0.90)")
        print("  建议: 可以考虑增加更多样本")
    else:
        print("  ✅ 特征多样性良好 (avg < 0.80)")

    if max_similarity > 0.95:
        print(f"  ⚠️  存在高度相似的特征对 (max = {max_similarity:.3f})")
        print("  建议: 可能有冗余特征")

    if min_similarity < 0.50:
        print(f"  ⚠️  存在差异很大的特征对 (min = {min_similarity:.3f})")
        print("  建议: 检查是否有异常特征")

    print()

    # 计算平均特征
    mean_feature = np.mean(features, axis=0)
    print("与平均特征的相似度:")
    for i, feat in enumerate(features):
        sim = cosine_similarity(feat, mean_feature)
        print(f"  F{i}: {sim:.3f}")

    print()


def compare_sampling_strategies():
    """对比不同采样策略的效果"""

    print("\n" + "="*60)
    print("采样策略对比")
    print("="*60)

    # 模拟场景：20个特征样本
    # 10个正面（高度相似）
    # 5个左侧面
    # 5个右侧面

    np.random.seed(42)

    # 生成模拟特征
    base_frontal = np.random.randn(512)
    base_left = np.random.randn(512)
    base_right = np.random.randn(512)

    features = []
    # 10个正面
    for _ in range(10):
        noise = np.random.randn(512) * 0.1
        features.append(base_frontal + noise)
    # 5个左侧
    for _ in range(5):
        noise = np.random.randn(512) * 0.15
        features.append(base_left + noise)
    # 5个右侧
    for _ in range(5):
        noise = np.random.randn(512) * 0.15
        features.append(base_right + noise)

    features = [f / np.linalg.norm(f) for f in features]  # 归一化

    # 策略1：均匀采样
    indices_uniform = np.linspace(0, len(features) - 1, 5, dtype=int)
    selected_uniform = [features[i] for i in indices_uniform]

    # 策略2：多样性采样（MaxMin）
    from face_identity.models import Candidate
    candidate = Candidate(candidate_id="test")
    candidate.feature_samples = [np.array(f) for f in features]
    selected_diverse = candidate.get_representative_features(n=5)

    # 计算多样性
    def calc_diversity(selected):
        similarities = []
        for i in range(len(selected)):
            for j in range(i+1, len(selected)):
                sim = cosine_similarity(selected[i], selected[j])
                similarities.append(sim)
        return np.mean(similarities)

    div_uniform = calc_diversity(selected_uniform)
    div_diverse = calc_diversity(selected_diverse)

    print(f"\n均匀采样:")
    print(f"  选择的索引: {indices_uniform}")
    print(f"  平均相似度: {div_uniform:.3f}")

    print(f"\n多样性采样 (MaxMin):")
    print(f"  平均相似度: {div_diverse:.3f}")

    print(f"\n改进效果:")
    improvement = (div_uniform - div_diverse) / div_uniform * 100
    print(f"  相似度降低: {improvement:.1f}%")
    print(f"  多样性提升: {'✅ 显著' if improvement > 10 else '⚠️ 一般'}")

    print()


def main():
    """主函数"""

    print("="*60)
    print("人脸身份建模系统 - 特征多样性分析")
    print("="*60)

    # 1. 对比采样策略
    compare_sampling_strategies()

    # 2. 分析实际Identity
    data_dir = Path(__file__).parent / "data"
    db_path = data_dir / "test_memory.db"

    if not db_path.exists():
        print("\n提示: 请先运行 test_offline_data.py 生成测试数据")
        return

    memory_manager = MemoryManager(str(db_path))
    face_manager = FaceIdentityManager(memory_manager=memory_manager)

    identities = face_manager.get_all_identities()

    if not identities:
        print("\n没有找到Identity")
        return

    print(f"\n找到 {len(identities)} 个Identity")

    for uuid in identities:
        analyze_feature_diversity(uuid, face_manager)


if __name__ == "__main__":
    main()

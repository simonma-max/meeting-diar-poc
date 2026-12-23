"""区间运算纯函数，无状态，方便单测"""


def merge_intervals(
    intervals: list[tuple[float, float]],
    gap_thresh: float = 0.2,
) -> list[tuple[float, float]]:
    """
    合并重叠或邻近的区间。

    Args:
        intervals: [(start, end), ...]
        gap_thresh: 两段间隔 < 该值则合并

    Returns:
        合并后的区间列表，按 start 排序
    """
    if not intervals:
        return []

    sorted_ivs = sorted(intervals, key=lambda x: x[0])
    merged = [sorted_ivs[0]]

    for cur_start, cur_end in sorted_ivs[1:]:
        last_start, last_end = merged[-1]
        if cur_start <= last_end + gap_thresh:
            merged[-1] = (last_start, max(last_end, cur_end))
        else:
            merged.append((cur_start, cur_end))

    return merged


def intersect(
    intervals_a: list[tuple[float, float]],
    intervals_b: list[tuple[float, float]],
    min_overlap: float = 0.05,
) -> list[tuple[float, float]]:
    """
    计算两组区间的交集，过滤掉小于 min_overlap 的片段。

    假设输入两组区间都已按 start 排序且内部无重叠。

    Args:
        intervals_a: 第一组区间（如 VAD 区间）
        intervals_b: 第二组区间（如 Speaker 区间）
        min_overlap: 最小交集阈值，低于此值忽略

    Returns:
        交集区间列表 [(start, end), ...]，按 start 排序
    """
    if not intervals_a or not intervals_b:
        return []

    results: list[tuple[float, float]] = []
    i, j = 0, 0

    while i < len(intervals_a) and j < len(intervals_b):
        a_start, a_end = intervals_a[i]
        b_start, b_end = intervals_b[j]

        # 计算交集
        inter_start = max(a_start, b_start)
        inter_end = min(a_end, b_end)

        if inter_end - inter_start >= min_overlap:
            results.append((inter_start, inter_end))

        # 移动指针：结束早的先推进
        if a_end < b_end:
            i += 1
        else:
            j += 1

    return results


def expand_interval(
    start: float,
    end: float,
    left: float,
    right: float,
    duration: float,
) -> tuple[float, float]:
    """
    扩边：start - left, end + right，边界截断到 [0, duration]。

    Args:
        start: 起始时间
        end: 结束时间
        left: 向左扩边秒数
        right: 向右扩边秒数
        duration: 音频总时长（用于边界截断）

    Returns:
        扩边后的 (start, end)
    """
    new_start = max(0.0, start - left)
    new_end = min(duration, end + right)
    return (new_start, new_end)


def resolve_fsmn_boundary(
    fsmn_start: float,
    fsmn_end: float,
    win_start: float,
    win_end: float,
) -> tuple[float, float]:
    """
    处理 FSMN -1 哨兵边界。

    FSMN 返回 -1 表示该端点超出窗口，应替换为窗口实际边界。

    Args:
        fsmn_start: FSMN 返回的起始时间（可能为 -1）
        fsmn_end: FSMN 返回的结束时间（可能为 -1）
        win_start: 窗口实际起始时间
        win_end: 窗口实际结束时间

    Returns:
        替换哨兵后的 (start, end)
    """
    if fsmn_start < 0:
        fsmn_start = win_start
    if fsmn_end < 0:
        fsmn_end = win_end
    return (fsmn_start, fsmn_end)

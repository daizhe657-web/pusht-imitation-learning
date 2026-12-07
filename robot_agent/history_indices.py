"""共享历史帧选择：两帧补齐五槽时只重复上一帧，不引入额外过去信息。"""


def history_frame_indices(frame, slots, mode):
    if isinstance(slots, bool) or not isinstance(slots, int) or slots < 1:
        raise ValueError("History slots must be a positive integer.")
    if frame < 0:
        raise ValueError("Current frame must be nonnegative.")
    if mode == "repeat_current":
        return [frame] * slots
    if mode == "two_frame_padded5":
        if slots != 5:
            raise ValueError("two_frame_padded5 requires five input slots.")
        return [max(0, frame - 1)] * 4 + [frame]
    if mode not in ("two_frame", "five_frame"):
        raise ValueError(f"Unsupported history mode: {mode}")
    if mode == "five_frame" and slots != 5:
        raise ValueError("five_frame requires five input slots.")
    return [max(0, frame - offset) for offset in reversed(range(slots))]

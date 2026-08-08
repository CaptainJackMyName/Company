"""管线中传递的控制消息（哨兵对象）。"""


class _Sentinel:
    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return self.name


# 放入队列以通知下游 handler 退出（避免队列死锁）
PIPELINE_END = _Sentinel("PIPELINE_END")

# LLM handler 发出：一轮回复的文本流结束
END_OF_RESPONSE = _Sentinel("END_OF_RESPONSE")

# TTS handler 发出：一轮回复的音频流结束（播放器据此恢复监听并切回 idle 视频）
AUDIO_RESPONSE_DONE = _Sentinel("AUDIO_RESPONSE_DONE")

# AudioPlayer 发出：口型对齐视频流开始 / 结束（两者之间传递 JPEG 帧 bytes）
VIDEO_STREAM_START = _Sentinel("VIDEO_STREAM_START")
VIDEO_STREAM_END = _Sentinel("VIDEO_STREAM_END")

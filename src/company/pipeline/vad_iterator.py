from __future__ import annotations

import logging

from collections import deque
from pathlib import Path
from threading import Lock

import numpy as np
import onnxruntime as ort

logger = logging.getLogger(__name__)


class OnnxVADIterator:
    """基于 ONNX Runtime 的 Silero VAD v5 流式活动检测迭代器。

    算法骨架与语义完全对齐 ``speech_to_speech.VAD.vad_iterator.VADIterator``
    （基于 PyTorch 的官方实现），只是把 ``torch.hub`` 加载换成本地 ONNX 文件
    推理，并把 ``torch.Tensor`` 换成 ``numpy.ndarray``。每次调用按
    ``window_size_samples``（16kHz 下为 512；8kHz 下为 256）大小的浮点窗口
    送入一帧，返回 ``None`` 表示“未触发 / 仍在说话”；返回 ``np.ndarray``
    表示“刚刚检测到一段完整语音”（包含按 ``speech_pad_ms`` 回填的前缀）。
    """

    def __init__(
        self,
        model_path: str | Path,
        threshold: float = 0.5,
        sampling_rate: int = 16000,
        min_silence_duration_ms: int = 500,
        speech_pad_ms: int = 30,
        providers: list[str] | None = None,
    ) -> None:
        """加载 ONNX 模型并按 Silero VAD 约定初始化流式状态。

        :param model_path: Silero VAD ONNX 文件路径（v5，本仓库的 ONNX 输入为
            ``input=(batch, samples)`` 2-D，``state=(2, batch, 128)``）。
        :param threshold: 触发阈值，超过视为语音。
        :param sampling_rate: 仅支持 8000 或 16000。
        :param min_silence_duration_ms: 低于 ``threshold - 0.15`` 持续该时长后
            判定语音段结束（同时把段末的低置信度样本一并切出，避免早切）。
        :param speech_pad_ms: 触发瞬间回填这一时长内的预缓冲音频，避免切掉段首。
        :param providers: ONNX Runtime EP 列表，默认 ``['CPUExecutionProvider']``。
        """
        if sampling_rate not in (8000, 16000):
            raise ValueError("OnnxVADIterator 仅支持 8000 或 16000 Hz 采样率")

        self.threshold = threshold
        self.sampling_rate = sampling_rate
        self.is_speaking = False
        self.buffer: list[np.ndarray] = []
        self.prefix_buffer: list[np.ndarray] = []
        self.active_speech_samples = 0
        self.last_utterance_active_speech_samples = 0
        self.last_prob = 0.0

        # 流式 LSTM 状态：v5 ONNX 导出维度为 (num_layers=2, batch, 128)
        # （部分老版本为 64；以本仓库的实际文件为准，详见 setup 时的断言）。
        self._state = np.zeros((2, 1, 128), dtype=np.float32)

        # 触发之前缓存最近 ``speech_pad_ms`` 的预缓冲音频，用于在触发瞬间
        # 将触发前的一段无语音样本拼接回检出段首部。
        self._pre_speech_buffer: deque[np.ndarray] = deque()
        self._pre_speech_samples = 0

        # 设计上 VADHandler 串行调用 ``__call__``，但仍然加锁便于上层多线程场景。
        self._lock = Lock()

        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Silero VAD 模型文件不存在: {self.model_path}")
        so = ort.SessionOptions()
        so.inter_op_num_threads = 1
        so.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=so,
            providers=providers or ["CPUExecutionProvider"],
        )

        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        self._input_names = [i.name for i in inputs]
        self._output_names = [o.name for o in outputs]
        # 输出名为 ``output`` 的张量为语音概率，另一个为下一帧 LSTM 状态。
        if "output" not in self._output_names:
            raise RuntimeError(
                f"Silero VAD ONNX 缺少 output 概率输出，实际输出: {self._output_names}"
            )
        # 仅 v5 提供 sample-rate 输入；其它导出可能省略。
        self._has_sr_input = "sr" in self._input_names

        # 16kHz -> 32ms 对应 512 样本；8kHz -> 32ms 对应 256 样本。
        self.window_size_samples = 512 if sampling_rate == 16000 else 256
        self.min_silence_samples = int(sampling_rate * min_silence_duration_ms / 1000)
        self.speech_pad_samples = int(sampling_rate * speech_pad_ms / 1000)

        self.reset_states()

    # ----- 状态管理 -----

    def reset_states(self) -> None:
        """重置 LSTM 状态与所有流式缓冲，与上游 ``VADIterator.reset_states`` 对齐。"""
        with self._lock:
            self._state[:] = 0.0
            self._pre_speech_buffer.clear()
            self._pre_speech_samples = 0
            self.triggered = False
            self.is_speaking = False
            self.temp_end = 0
            self.current_sample = 0
            self.buffer = []
            self.prefix_buffer = []
            self.active_speech_samples = 0
            self.last_utterance_active_speech_samples = 0
            self.last_prob = 0.0

    @staticmethod
    def _num_samples(chunk: np.ndarray) -> int:
        return int(chunk.shape[-1])

    def _trim_pre_speech_buffer(self) -> None:
        """保留尾部不超过 ``speech_pad_samples`` 的预缓冲，避免内存无限增长。"""
        while (
            self.speech_pad_samples > 0
            and self._pre_speech_buffer
            and self._pre_speech_samples > self.speech_pad_samples
        ):
            first = self._pre_speech_buffer[0]
            first_samples = self._num_samples(first)
            excess = self._pre_speech_samples - self.speech_pad_samples
            if excess >= first_samples:
                self._pre_speech_buffer.popleft()
                self._pre_speech_samples -= first_samples
                continue
            self._pre_speech_buffer[0] = first[excess:]
            self._pre_speech_samples -= excess

    def _remember_pre_speech(self, chunk: np.ndarray) -> None:
        """未触发时记录最近若干帧的音频样本，供后续 ``trigger`` 时回填。"""
        if self.speech_pad_samples <= 0:
            self._pre_speech_buffer.clear()
            self._pre_speech_samples = 0
            return
        self._pre_speech_buffer.append(chunk)
        self._pre_speech_samples += self._num_samples(chunk)
        self._trim_pre_speech_buffer()

    def speech_buffer(self) -> list[np.ndarray]:
        """完整的语音段（触发前缀 + 当前 buffer），仅供外部诊断使用。"""
        with self._lock:
            if not self.prefix_buffer:
                return list(self.buffer)
            return [*self.prefix_buffer, *self.buffer]

    # ----- 推理 -----

    def _infer(self, chunk: np.ndarray) -> float:
        """跑一帧 ONNX 推理，返回 0~1 语音概率，并就地更新 LSTM 状态。"""
        x = chunk.astype(np.float32, copy=False).reshape(1, -1)
        feeds: dict[str, np.ndarray] = {
            "input": x,
            "state": self._state,
        }
        if self._has_sr_input:
            feeds["sr"] = np.array(self.sampling_rate, dtype=np.int64)
        outs = self.session.run(None, feeds)

        # 按输出声明顺序定位概率向量与下一帧状态。
        prob_idx = self._output_names.index("output")
        if prob_idx == 0:
            prob_raw, state_next = outs[0], outs[1]
        else:
            state_next, prob_raw = outs[0], outs[1]
        self._state = state_next
        prob = float(np.asarray(prob_raw).reshape(-1)[0])
        self.last_prob = prob
        return prob

    # ----- 流式状态机 -----

    def __call__(self, chunk: np.ndarray) -> np.ndarray | None:
        """送入一帧浮点窗口，返回整段已结束语音，或 ``None``。

        状态机与上游完全一致：
        - ``speech_prob >= threshold`` 且未触发 -> 切到触发态，把最近
          ``speech_pad_samples`` 拼到段首；
        - 触发后 ``speech_prob >= threshold - 0.15`` 视为继续说话并累加
          ``active_speech_samples``；
        - 连续静音超过 ``min_silence_samples`` 时关闭当前段，拼接 prefix + buffer
          整段吐出。
        """
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if chunk.ndim != 1:
            raise ValueError("chunk 必须是一维数组")
        if chunk.size != self.window_size_samples:
            raise ValueError(
                f"chunk 长度 {chunk.size} 与模型期望的窗口 {self.window_size_samples} 不一致"
            )

        with self._lock:
            self.current_sample += chunk.size
            speech_prob = self._infer(chunk)

            # 触发：未触发且当前帧超过阈值
            if speech_prob >= self.threshold and not self.triggered:
                self.triggered = True
                self.is_speaking = True
                # 把触发前若干毫秒的音频回填到段首（speech pad）
                self.prefix_buffer = list(self._pre_speech_buffer)
                self._pre_speech_buffer.clear()
                self._pre_speech_samples = 0
                self.buffer.append(chunk)
                self.active_speech_samples = chunk.size
                self.last_utterance_active_speech_samples = 0
                logger.debug(
                    "VAD 触发 (prob=%.3f, threshold=%.2f), 开始采集语音段",
                    speech_prob, self.threshold,
                )
                return None

            # 未触发：仅累计预缓冲，不产出
            if not self.triggered:
                self._remember_pre_speech(chunk)
                return None

            # 已触发持续说话
            self.buffer.append(chunk)
            # 滞回：阈值附近 0.15 范围内仍视作语音
            if speech_prob >= self.threshold - 0.15:
                self.active_speech_samples += chunk.size
                if self.temp_end:
                    # 之前检测到静音但现在恢复说话了，清除静音标记
                    self.temp_end = 0
                return None

            # 疑似静音：speech_prob < threshold - 0.15
            if not self.temp_end:
                self.temp_end = self.current_sample
            if self.current_sample - self.temp_end < self.min_silence_samples:
                return None

            # 静音超过阈值：关闭当前语音段，吐出整段。
            # 注意：此处已持有 self._lock，不能直接调用会重复加锁的
            # speech_buffer()（threading.Lock 不可重入，会导致死锁），
            # 需就地拼接 prefix + buffer。
            self.temp_end = 0
            self.triggered = False
            self.is_speaking = False
            if self.prefix_buffer:
                spoken = [*self.prefix_buffer, *self.buffer]
            else:
                spoken = list(self.buffer)
            self.last_utterance_active_speech_samples = self.active_speech_samples
            self.active_speech_samples = 0
            self.buffer = []
            self.prefix_buffer = []
            if not spoken:
                return None
            spoken_result = np.concatenate(spoken)
            logger.debug(
                "VAD 语音段关闭 (总样本=%d, 活跃样本=%d, 时长≈%.2fs)",
                len(spoken_result),
                self.last_utterance_active_speech_samples,
                len(spoken_result) / self.sampling_rate,
            )
            return spoken_result

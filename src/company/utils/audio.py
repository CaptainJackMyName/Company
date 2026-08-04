import math

import numpy as np
from scipy import signal


def int2float(pcm: np.ndarray) -> np.ndarray:
    """int16 PCM 采样转 float32 [-1, 1] 区间。"""
    return (pcm.astype(np.float32) / 32768.0).clip(-1.0, 1.0)


class MicResampler:
    """把麦克风原生 PCM（多通道 / 高采样率）实时转换为单声道目标采样率的 int16。

    声道合并采用平均混音；采样率转换使用多相抗混叠 FIR 滤波器
    （``scipy.signal.resample_poly``），适合逐块流式处理，且没有
    FFT 重采样（``signal.resample``）的环形边界伪影。
    为获得整齐的对齐，输入块长度建议取 ``src_rate / dst_rate`` 的整数倍
    （如 48kHz -> 16kHz 时每块 1536 采样点，恰好输出 512 采样点）。
    """

    def __init__(self, src_rate: int, dst_rate: int = 16000) -> None:
        if src_rate <= 0 or dst_rate <= 0:
            raise ValueError("采样率必须为正整数")
        g = math.gcd(src_rate, dst_rate)
        self.src_rate = src_rate
        self.dst_rate = dst_rate
        self._up = dst_rate // g
        self._down = src_rate // g

    def __call__(self, pcm: np.ndarray) -> np.ndarray:
        """输入 (frames, channels) 或 (frames,) 的 int16 PCM，输出 (out_frames,) int16。"""
        x = pcm.astype(np.float32) / 32768.0
        if x.ndim == 2:
            x = x.mean(axis=1)  # 多声道平均混音为单声道
        if (self._up, self._down) != (1, 1):
            x = signal.resample_poly(x, self._up, self._down)
        return (x * 32768.0).clip(-32768.0, 32767.0).astype(np.int16)

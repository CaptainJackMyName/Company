import pyaudio
import numpy as np
from scipy import signal

CHUNK = 1024           # 每次读取的帧数（原始 48k 下）
FORMAT = pyaudio.paInt16
CHANNELS = 2
RATE_IN = 48000
RATE_OUT = 16000
# 重采样比例
RESAMPLE_RATIO = RATE_OUT / RATE_IN  # = 1/3

p = pyaudio.PyAudio()
stream = p.open(format=FORMAT,
                channels=CHANNELS,
                rate=RATE_IN,
                input=True,
                frames_per_buffer=CHUNK)

while True:
    data = stream.read(CHUNK)
    # 将 bytes 转为 numpy int16 数组，shape = (CHUNK * CHANNELS,)
    samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
    # 重塑为 (帧数, 通道数)
    frames = samples.reshape(-1, CHANNELS)
    # 声道合并（平均）
    mono = frames.mean(axis=1)
    # 重采样（scipy.signal.resample 要求输入为浮点）
    # 计算输出长度
    out_len = int(len(mono) * RESAMPLE_RATIO)
    mono_16k = signal.resample(mono, out_len)  # 返回浮点数组
    # 转换为 int16（如果 VAD 需要 int16）
    mono_16k_int16 = (mono_16k * 32768).astype(np.int16)

    # 现在 mono_16k_int16 就是 16kHz 单声道数据，可以喂给 VAD
    # 注意：VAD 可能期望 bytes 或 float，根据你使用的库调整
    # 例如 Silero-VAD 通常接受 float32 或 int16 的 numpy 数组

    # ... 调用 VAD 检测 ...

"""SoulX-FlashHead 口型对齐视频流客户端。

调用 ``POST /generate/stream``（multipart/form-data 上传条件图片 + 驱动音频），
把返回的 ``multipart/x-mixed-replace`` MJPEG 流按 JPEG 标记（FFD8...FFD9）
拆分为完整帧逐帧产出。服务端按 tgt_fps 限速推帧，因此帧到达节奏
即实时播放节奏，可与本地音频共用首帧时间轴保持同步。
"""

from __future__ import annotations

import logging
from pathlib import Path
from threading import Event
from typing import Iterator

import requests

logger = logging.getLogger(__name__)

_JPEG_SOI = b"\xff\xd8"
_JPEG_EOI = b"\xff\xd9"


def stream_lipsync_frames(
    base_url: str,
    image_path: str | Path,
    audio_wav: bytes,
    *,
    seed: int = 9999,
    use_face_crop: bool = False,
    stop_event: Event | None = None,
    connect_timeout_s: float = 10.0,
    read_timeout_s: float = 180.0,
) -> Iterator[bytes]:
    """请求 FlashHead 流式接口，逐帧产出 MJPEG 流中的 JPEG 字节。

    :param base_url: 服务地址，如 ``http://10.68.46.2:28012``
    :param image_path: 条件图片路径（如 beauty.jpg）
    :param audio_wav: 完整驱动音频（WAV 字节）
    :raises requests.RequestException: 连接失败或服务返回错误
    """
    url = base_url.rstrip("/") + "/generate/stream"
    image_path = Path(image_path)
    logger.info(
        "[FlashHead] POST %s (image=%s, 音频 %.1f KB)",
        url, image_path.name, len(audio_wav) / 1024,
    )
    with open(image_path, "rb") as img:
        files = {
            "image": (image_path.name, img, "image/jpeg"),
            "audio": ("audio.wav", audio_wav, "audio/wav"),
        }
        data = {
            "seed": str(seed),
            "use_face_crop": "true" if use_face_crop else "false",
        }
        with requests.post(
            url,
            files=files,
            data=data,
            stream=True,
            timeout=(connect_timeout_s, read_timeout_s),
        ) as resp:
            resp.raise_for_status()
            logger.info("[FlashHead] 已连接，等待视频帧...")
            buf = bytearray()
            frame_count = 0
            for chunk in resp.iter_content(chunk_size=65536):
                if stop_event is not None and stop_event.is_set():
                    logger.info("[FlashHead] 收到停止信号，中断读取（已收 %d 帧）", frame_count)
                    return
                buf.extend(chunk)
                while True:
                    soi = buf.find(_JPEG_SOI)
                    if soi < 0:
                        buf.clear()
                        break
                    eoi = buf.find(_JPEG_EOI, soi + 2)
                    if eoi < 0:
                        if soi > 0:
                            del buf[:soi]
                        break
                    frame_count += 1
                    yield bytes(buf[soi : eoi + 2])
                    del buf[: eoi + 2]
            logger.info("[FlashHead] 流读取结束，共 %d 帧", frame_count)

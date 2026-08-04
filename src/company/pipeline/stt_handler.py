from __future__ import annotations

import logging
import os
import numpy as np

from collections.abc import Iterator

from faster_whisper import WhisperModel
from rich.console import Console

from company.base_handler import BaseHandler

console = Console()
logger = logging.getLogger(__name__)


class FasterWhisperSTTHandler(BaseHandler[np.ndarray, str]):
    """语音识别（ASR）：使用 faster-whisper 在本地 CPU 上将语音转为文本。"""

    def setup(
        self,
        model_size_or_path: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
        language: str = "zh",
        beam_size: int = 5,
    ) -> None:
        os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
        self.language = None if language == "auto" else language
        self.beam_size = beam_size
        self.model = WhisperModel(
            model_size_or_path=model_size_or_path, 
            device=device, 
            compute_type=compute_type,
        )
        logger.info("Whisper 模型加载完成: %s (%s/%s)", model_size_or_path, device, compute_type)

    def process(self, audio: np.ndarray) -> Iterator[str]:
        audio_duration_s = len(audio) / 16000
        logger.info(
            "收到语音段，开始 faster-whisper 识别 (时长 %.2fs, 样本数 %d)...",
            audio_duration_s, len(audio),
        )
        segments, _info = self.model.transcribe(
            audio,
            language=self.language,
            beam_size=self.beam_size,
            without_timestamps=True,
        )
        text = " ".join(segment.text for segment in segments).strip()
        if not text:
            logger.warning(
                "Whisper 未识别到文本 (音频时长 %.2fs)，可能原因: 音频质量差、"
                "语言不匹配、或模型问题",
                audio_duration_s,
            )
            return

        logger.info("STT 最终识别结果: %s", text)
        console.print(f"[bold yellow]用户: {text}")
        yield text

    def cleanup(self) -> None:
        logger.debug("Stopping FasterWhisperSTTHandler")
        del self.model

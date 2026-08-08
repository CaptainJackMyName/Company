from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PACKAGE_ROOT = Path(__file__).resolve().parent

DEFAULT_VAD_MODEL_PATH = PACKAGE_ROOT / "models" / "silero-vad-v5" / "model.onnx"
DEFUALT_WHISPER_MODEL_DIR = os.path.join(PACKAGE_ROOT, "models", "faster-whisper", "small")
DEFAULT_IDLE_VIDEO_PATH = PACKAGE_ROOT / "assets" / "videos" / "idle_mode.mp4"
DEFAULT_SPEAK_VIDEO_PATH = PACKAGE_ROOT / "assets" / "videos" / "speak_mode.mp4"
DEFAULT_FLASHHEAD_IMAGE_PATH = PACKAGE_ROOT / "assets" / "images" / "beauty.jpg"

DEFAULT_SYSTEM_PROMPT = (
    "你是一个温柔、友好的AI伴侣。请用简短、口语化的中文回复，"
    "每次回复控制在两三句话以内，不要使用表情符号、列表或任何Markdown格式。"
)


@dataclass
class AppConfig:
    """应用全局配置。

    必填项（通过环境变量或项目根目录 .env 文件提供）：
    - LLM_BASE_URL / LLM_API_KEY / LLM_MODEL：大语言模型的 OpenAI 兼容接口
    """

    # VAD（silero-vad-v5，本地 ONNX，CPU 推理）
    vad_model_path: Path = DEFAULT_VAD_MODEL_PATH
    vad_threshold: float = 0.5
    sample_rate: int = 16000
    min_silence_ms: int = 500
    min_speech_ms: int = 250
    speech_pad_ms: int = 30

    # 麦克风设备原生参数（采集后实时重采样为 sample_rate 单声道）
    mic_sample_rate: int = 48000
    mic_channels: int = 2

    # STT（faster-whisper，本地 CPU 推理）
    whisper_model: str = DEFUALT_WHISPER_MODEL_DIR
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"
    stt_language: str = "zh"

    # LLM（远程 OpenAI 兼容接口）
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str = ""
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    chat_size: int = 20
    llm_temperature: float = 0.7
    llm_request_timeout_s: float = 60.0

    # TTS（vllm-omni 部署的 Qwen3-TTS 流式合成）
    tts_url: str = "http://10.68.46.2:28091"
    tts_model: str = "Qwen3-TTS-12Hz-1.7B-CustomVoice"
    tts_voice: str = "Vivian"
    tts_language: str = "Auto"
    tts_sample_rate: int = 24000

    # FlashHead（SoulX-FlashHead 口型对齐视频生成服务，MJPEG 流式接口）
    flashhead_url: str = "http://10.68.46.2:28012"
    flashhead_image: Path = DEFAULT_FLASHHEAD_IMAGE_PATH
    flashhead_seed: int = 9999
    flashhead_use_face_crop: bool = False
    flashhead_connect_timeout_s: float = 10.0
    flashhead_read_timeout_s: float = 180.0

    # UI
    idle_video: Path = DEFAULT_IDLE_VIDEO_PATH
    speak_video: Path = DEFAULT_SPEAK_VIDEO_PATH
    window_name: str = "AI Companion"

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> "AppConfig":
        load_dotenv(env_file or Path.cwd() / ".env")

        cfg = cls(
            llm_base_url=os.environ.get("LLM_BASE_URL") or None,
            llm_api_key=os.environ.get("LLM_API_KEY") or None,
            llm_model=os.environ.get("LLM_MODEL", ""),
        )
        if model := os.environ.get("WHISPER_MODEL"):
            cfg.whisper_model = model
        if url := os.environ.get("TTS_URL"):
            cfg.tts_url = url
        if voice := os.environ.get("TTS_VOICE"):
            cfg.tts_voice = voice
        if model := os.environ.get("TTS_MODEL"):
            cfg.tts_model = model
        if language := os.environ.get("TTS_LANGUAGE"):
            cfg.tts_language = language
        if prompt := os.environ.get("SYSTEM_PROMPT"):
            cfg.system_prompt = prompt
        if url := os.environ.get("FLASHHEAD_URL"):
            cfg.flashhead_url = url
        if image := os.environ.get("FLASHHEAD_IMAGE"):
            cfg.flashhead_image = Path(image)
        if seed := os.environ.get("FLASHHEAD_SEED"):
            cfg.flashhead_seed = int(seed)
        if rate := os.environ.get("MIC_SAMPLE_RATE"):
            cfg.mic_sample_rate = int(rate)
        if channels := os.environ.get("MIC_CHANNELS"):
            cfg.mic_channels = int(channels)

        missing = []
        if not cfg.llm_base_url:
            missing.append("LLM_BASE_URL")
        if not cfg.llm_api_key:
            missing.append("LLM_API_KEY")
        if not cfg.llm_model:
            missing.append("LLM_MODEL")
        if missing:
            raise RuntimeError(
                "缺少必需的配置项: " + ", ".join(missing) + "。请在环境变量或项目根目录 .env 文件中配置。"
            )
        if not cfg.vad_model_path.is_file():
            raise RuntimeError(f"VAD 模型文件不存在: {cfg.vad_model_path}")
        return cfg

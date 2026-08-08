from __future__ import annotations

import logging

from queue import Queue
from threading import Event

from rich.console import Console

from company.audio.audio_player import AudioPlayer
from company.audio.mic_streamer import MicStreamer
from company.config import AppConfig
from company.pipeline.llm_handler import OpenAILLMHandler
from company.pipeline.stt_handler import FasterWhisperSTTHandler
from company.pipeline.tts_handler import QwenTTSHandler
from company.pipeline.vad_handler import VADHandler
from company.ui.video_player import VideoPlayer
from company.utils.thread_manager import ThreadManager

console = Console()
logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        level=logging.INFO,
    )
    try:
        config = AppConfig.from_env()
    except RuntimeError as e:
        console.print(f"[red]配置错误: {e}")
        raise SystemExit(1) from e

    console.print(
        f"[bold]AI 伴侣启动中[/bold] | LLM: {config.llm_model} | "
        f"ASR: faster-whisper/{config.whisper_model} | TTS: {config.tts_model} ({config.tts_voice})"
    )

    stop_event = Event()
    should_listen = Event()  # 置位 = 正在监听用户说话
    should_listen.set()
    speaking = Event()  # 置位 = AI 语音播放中（驱动 speak 视频）

    # 管线队列：mic -> VAD -> ASR -> LLM -> TTS -> speaker
    audio_in_queue: Queue = Queue()
    spoken_prompt_queue: Queue = Queue()
    text_prompt_queue: Queue = Queue()
    lm_response_queue: Queue = Queue()
    audio_out_queue: Queue = Queue()
    video_frame_queue: Queue = Queue()  # AudioPlayer -> VideoPlayer 的口型视频帧

    vad = VADHandler(
        stop_event,
        queue_in=audio_in_queue,
        queue_out=spoken_prompt_queue,
        setup_args=(should_listen,),
        setup_kwargs={
            "model_path": config.vad_model_path,
            "threshold": config.vad_threshold,
            "sample_rate": config.sample_rate,
            "min_silence_ms": config.min_silence_ms,
            "min_speech_ms": config.min_speech_ms,
            "speech_pad_ms": config.speech_pad_ms,
        },
    )
    stt = FasterWhisperSTTHandler(
        stop_event,
        queue_in=spoken_prompt_queue,
        queue_out=text_prompt_queue,
        setup_kwargs={
            "model_size_or_path": config.whisper_model,
            "device": config.whisper_device,
            "compute_type": config.whisper_compute_type,
            "language": config.stt_language,
        },
    )
    llm = OpenAILLMHandler(
        stop_event,
        queue_in=text_prompt_queue,
        queue_out=lm_response_queue,
        setup_kwargs={
            "base_url": config.llm_base_url,
            "api_key": config.llm_api_key,
            "model": config.llm_model,
            "system_prompt": config.system_prompt,
            "chat_size": config.chat_size,
            "temperature": config.llm_temperature,
            "request_timeout_s": config.llm_request_timeout_s,
        },
    )
    tts = QwenTTSHandler(
        stop_event,
        queue_in=lm_response_queue,
        queue_out=audio_out_queue,
        setup_kwargs={
            "url": config.tts_url,
            "model": config.tts_model,
            "voice": config.tts_voice,
            "language": config.tts_language,
        },
    )

    mic = MicStreamer(
        stop_event,
        output_queue=audio_in_queue,
        should_listen=should_listen,
        speaking=speaking,
        sample_rate=config.sample_rate,
        chunk_size=512 if config.sample_rate == 16000 else 256,
        mic_sample_rate=config.mic_sample_rate,
        mic_channels=config.mic_channels,
    )
    player = AudioPlayer(
        stop_event,
        input_queue=audio_out_queue,
        frame_queue=video_frame_queue,
        should_listen=should_listen,
        speaking=speaking,
        sample_rate=config.tts_sample_rate,
        flashhead_url=config.flashhead_url,
        flashhead_image=config.flashhead_image,
        flashhead_seed=config.flashhead_seed,
        flashhead_use_face_crop=config.flashhead_use_face_crop,
        flashhead_connect_timeout_s=config.flashhead_connect_timeout_s,
        flashhead_read_timeout_s=config.flashhead_read_timeout_s,
    )

    manager = ThreadManager([mic, vad, stt, llm, tts, player])
    manager.start()

    video = VideoPlayer(
        stop_event,
        speaking=speaking,
        idle_video=config.idle_video,
        speak_video=config.speak_video,
        frame_queue=video_frame_queue,
        window_name=config.window_name,
    )
    console.print("[green]启动完成，请开始说话。")
    try:
        video.run()  # 视频窗口需运行在主线程，阻塞直至用户退出
    except KeyboardInterrupt:
        console.print("\n[yellow]收到中断信号，正在退出...")
        stop_event.set()
    finally:
        manager.stop()
        console.print("[green]已退出。")


if __name__ == "__main__":
    main()

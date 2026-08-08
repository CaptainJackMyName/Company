from __future__ import annotations

import asyncio
import base64
import logging
import time
from pathlib import Path
from queue import Empty, Queue
from threading import Event

from company.pipeline.messages import VIDEO_STREAM_END, VIDEO_STREAM_START

logger = logging.getLogger(__name__)

POLL_INTERVAL_S = 0.1
STREAM_FRAME_INTERVAL_S = 0.03  # 口型视频流模式下的画面刷新间隔

# 中文状态名映射，仅用于日志输出
_STATE_NAMES: dict[str, str] = {"idle": "待机", "speak": "说话中", "lipsync": "口型视频"}

# 1x1 透明 PNG，作为 Image 控件的初始占位 src（首帧到达后立即被替换）
_TRANSPARENT_PIXEL = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


class VideoPlayer:
    """基于 Flet（Flutter）的 Windows 桌面端前台视频窗口（运行在主线程）。

    平时循环播放 idle 视频。当 AudioPlayer 向 ``frame_queue`` 推入
    SoulX-FlashHead 生成的口型对齐视频帧（MJPEG 拆出的 JPEG 字节，
    以 ``VIDEO_STREAM_START`` / ``VIDEO_STREAM_END`` 包裹）时，切换到
    图片控件逐帧显示，与扬声器中的音频同步播放；流结束后切回 idle 循环。

    若 FlashHead 服务不可用，AudioPlayer 回退为仅播放音频，此时仍按
    ``speaking`` 事件在 idle / speak 视频间切换（旧逻辑兜底）。

    若视频文件缺失或 flet 不可用，则退化为无界面模式（仅日志提示），
    不影响语音管线运行。
    """

    def __init__(
        self,
        stop_event: Event,
        speaking: Event,
        idle_video: str | Path,
        speak_video: str | Path,
        frame_queue: Queue,
        window_name: str = "AI Companion",
    ) -> None:
        self.stop_event = stop_event
        self.speaking = speaking
        self.idle_video = Path(idle_video)
        self.speak_video = Path(speak_video)
        self.frame_queue = frame_queue
        self.window_name = window_name
        self._video = None
        self._image = None
        self._active: int | None = None
        self._active_name = "idle"
        self._index: dict[str, int] = {}

    def run(self) -> None:
        try:
            import flet as ft
            import flet_video as ftv
        except ImportError:
            logger.warning("未安装 flet / flet-video，以无界面模式运行")
            self._headless_loop()
            return

        self._ft = ft
        self._ftv = ftv
        try:
            ft.app(target=self._build_page)  # 阻塞直至用户关闭窗口
        finally:
            self.stop_event.set()
            logger.debug("VideoPlayer stopped")

    async def _build_page(self, page) -> None:
        ft = self._ft
        ftv = self._ftv

        page.title = self.window_name
        page.bgcolor = ft.Colors.BLACK
        page.padding = 0
        page.window.width = 960
        page.window.height = 600
        page.window.min_width = 480
        page.window.min_height = 320
        page.on_disconnect = lambda e: self.stop_event.set()

        # 按 idle、speak 顺序收集存在的视频，记录各自在 playlist 中的下标
        media: list = []
        self._index = {}
        for name, path in (("idle", self.idle_video), ("speak", self.speak_video)):
            if path.is_file():
                self._index[name] = len(media)
                media.append(ftv.VideoMedia(str(path.resolve())))
            else:
                logger.warning("视频文件不存在: %s", path)

        # 缺哪个视频就用另一个顶上，保证任何状态下都有画面
        if media and "idle" not in self._index:
            self._index["idle"] = self._index["speak"]
        if media and "speak" not in self._index:
            self._index["speak"] = self._index["idle"]

        controls: list = []
        if media:
            # 静音：语音播报由 AudioPlayer 独立走扬声器，避免视频原声混入
            self._video = ftv.Video(
                expand=True,
                playlist=media,
                playlist_mode=ftv.PlaylistMode.SINGLE,  # 循环播放当前媒体
                autoplay=True,
                muted=True,
                show_controls=False,
                fit=ft.BoxFit.CONTAIN,
                filter_quality=ft.FilterQuality.MEDIUM,
                on_error=lambda e: logger.error("视频播放错误: %s", e.data),
            )
            controls.append(self._video)
            self._active = self._index["idle"]
            self._active_name = "idle"
        else:
            logger.warning("没有可用的视频资源，仅显示占位画面")
            controls.append(
                ft.Container(
                    content=ft.Text("AI Companion", color=ft.Colors.WHITE_54, size=24),
                    alignment=ft.Alignment.CENTER,
                    expand=True,
                )
            )

        # 口型对齐视频帧显示控件（逐帧更新 JPEG 字节），默认隐藏，
        # 叠在视频控件之上，推流期间遮挡 idle/speak 画面
        # 注：flet>=0.80 的 Image.src 为必填，支持 URL / base64 字符串 / 原始字节
        self._image = ft.Image(
            src=_TRANSPARENT_PIXEL,
            visible=False,
            expand=True,
            fit=ft.BoxFit.CONTAIN,
            gapless_playback=True,
        )
        controls.append(self._image)

        page.add(ft.Stack(controls=controls, expand=True))
        page.update()

        page.run_task(self._poll_speaking)

    async def _poll_speaking(self) -> None:
        """轮询口型视频帧队列与 speaking 事件，驱动画面切换。"""
        streaming = False
        while not self.stop_event.is_set():
            start, end, frame = self._drain_frame_queue()

            if start and not streaming:
                streaming = True
                logger.info(
                    "切换视频状态: %s -> %s",
                    _STATE_NAMES.get(self._active_name, self._active_name),
                    _STATE_NAMES["lipsync"],
                )
                self._image.visible = True

            if frame is not None:
                self._image.src = frame  # 新版 flet 的 src 直接支持原始字节

            if start or frame is not None:
                try:
                    self._image.update()
                except Exception as e:
                    logger.debug("更新视频帧失败: %s", e)

            if end and streaming:
                streaming = False
                logger.info("口型视频流结束，切回 idle 循环")
                self._image.visible = False
                try:
                    self._image.update()
                except Exception:
                    pass
                self._jump_to("idle")

            if not streaming:
                want_name = "speak" if self.speaking.is_set() else "idle"
                self._jump_to(want_name)

            await asyncio.sleep(STREAM_FRAME_INTERVAL_S if streaming else POLL_INTERVAL_S)

    def _drain_frame_queue(self) -> tuple[bool, bool, bytes | None]:
        """非阻塞取空帧队列，返回 (流开始, 流结束, 最新一帧)。

        显示速度跟不上时丢弃过期帧、只保留最新一帧，避免画面积压滞后于音频。
        """
        start = end = False
        latest: bytes | None = None
        while True:
            try:
                item = self.frame_queue.get_nowait()
            except Empty:
                break
            if item is VIDEO_STREAM_START:
                start = True
            elif item is VIDEO_STREAM_END:
                end = True
            elif isinstance(item, (bytes, bytearray)) and item:
                latest = bytes(item)
        return start, end, latest

    def _jump_to(self, name: str) -> None:
        """切换 playlist 中循环播放的媒体（jump_to 会从头开始播放）。"""
        if self._video is None or name not in self._index:
            return
        want = self._index[name]
        if want == self._active:
            return
        prev = self._active_name
        self._active = want
        self._active_name = name
        logger.info(
            "切换视频状态: %s -> %s (playlist index %d)",
            _STATE_NAMES.get(prev, prev),
            _STATE_NAMES.get(name, name),
            want,
        )
        try:
            self._video.jump_to(want)
        except Exception as e:
            logger.warning("切换视频失败: %s", e)

    def _headless_loop(self) -> None:
        while not self.stop_event.is_set():
            time.sleep(0.2)

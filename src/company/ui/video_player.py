from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from threading import Event

logger = logging.getLogger(__name__)

POLL_INTERVAL_S = 0.1

# 中文状态名映射，仅用于日志输出
_STATE_NAMES: dict[str, str] = {"idle": "待机", "speak": "说话中"}


class VideoPlayer:
    """基于 Flet（Flutter）的 Windows 桌面端前台视频窗口（运行在主线程）。

    平时循环播放 idle 视频；当 ``speaking`` 事件置位（AI 语音播放中）时
    切换到 speak 视频，播放结束后自动切回 idle。关闭窗口即退出应用。

    实现方式：单个 ``flet_video.Video`` 播放器的 playlist 中依次放入
    idle / speak 两个媒体，``playlist_mode=SINGLE`` 使当前媒体无限循环，
    状态切换时通过 ``jump_to`` 跳到另一个媒体并从头播放。

    若视频文件缺失或 flet 不可用，则退化为无界面模式（仅日志提示），
    不影响语音管线运行。
    """

    def __init__(
        self,
        stop_event: Event,
        speaking: Event,
        idle_video: str | Path,
        speak_video: str | Path,
        window_name: str = "AI Companion",
    ) -> None:
        self.stop_event = stop_event
        self.speaking = speaking
        self.idle_video = Path(idle_video)
        self.speak_video = Path(speak_video)
        self.window_name = window_name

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
        self._index: dict[str, int] = {}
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

        if not media:
            logger.warning("没有可用的视频资源，仅显示占位画面")
            page.add(
                ft.Container(
                    content=ft.Text("AI Companion", color=ft.Colors.WHITE_54, size=24),
                    alignment=ft.Alignment.CENTER,
                    expand=True,
                )
            )
            page.update()
            return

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
        page.add(self._video)
        page.update()

        self._active = self._index["idle"]
        self._active_name = "idle"
        page.run_task(self._poll_speaking)

    async def _poll_speaking(self) -> None:
        """轮询 speaking 事件，驱动 idle / speak 视频切换。"""
        while not self.stop_event.is_set():
            want_name = "speak" if self.speaking.is_set() else "idle"
            want = self._index[want_name]
            if want != self._active:
                prev = self._active_name
                self._active = want
                self._active_name = want_name
                logger.info(
                    "切换视频状态: %s -> %s (playlist index %d)",
                    _STATE_NAMES.get(prev, prev),
                    _STATE_NAMES.get(want_name, want_name),
                    want,
                )
                try:
                    # jump_to 会从头开始播放目标媒体
                    self._video.jump_to(want)
                except Exception as e:
                    logger.warning("切换视频失败: %s", e)
            await asyncio.sleep(POLL_INTERVAL_S)

    def _headless_loop(self) -> None:
        while not self.stop_event.is_set():
            time.sleep(0.2)

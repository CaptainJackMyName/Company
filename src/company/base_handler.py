from __future__ import annotations

import logging
from queue import Empty, Queue
from threading import Event
from time import perf_counter
from typing import Any, Generic, Iterator, TypeVar

from company.pipeline.messages import PIPELINE_END

logger = logging.getLogger(__name__)

InT = TypeVar("InT")
OutT = TypeVar("OutT")


class BaseHandler(Generic[InT, OutT]):
    """管线组件基类。

    每个组件拥有独立的输入/输出队列并运行在独立线程中：
    从 ``queue_in`` 取出的对象交由 ``process`` 处理，产出的结果逐个放入
    ``queue_out``。要正常停止 handler，请设置 ``stop_event`` 并向其输入队列
    放入 ``PIPELINE_END``（handler 退出时会自动向下游转发 ``PIPELINE_END``）。
    """

    def __init__(
        self,
        stop_event: Event,
        queue_in: Queue,
        queue_out: Queue,
        setup_args: tuple[Any, ...] = (),
        setup_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.stop_event = stop_event
        self.queue_in = queue_in
        self.queue_out = queue_out
        self.setup(*setup_args, **(setup_kwargs or {}))
        self._times: list[float] = []

    def setup(self, *args: Any, **kwargs: Any) -> None:
        pass

    def process(self, item: InT) -> Iterator[OutT]:
        raise NotImplementedError

    def run(self) -> None:
        logger.debug("%s: handler thread started", self.__class__.__name__)
        while not self.stop_event.is_set():
            try:
                # 带超时地取数据，以便周期性检查 stop_event
                item = self.queue_in.get(timeout=0.1)
            except Empty:
                continue

            if item is PIPELINE_END:
                logger.debug("%s: stopping thread", self.__class__.__name__)
                break

            start_time = perf_counter()
            try:
                for output in self.process(item):
                    self._times.append(perf_counter() - start_time)
                    if self.last_time > self.min_time_to_debug:
                        logger.log(self.timing_log_level, "%s: %.3f s", self.__class__.__name__, self.last_time)
                    self.queue_out.put(output)
                    logger.info("[BaseHandler] %s put -> queue_out (qsize=%d)",
                                self.__class__.__name__, self.queue_out.qsize())
                    start_time = perf_counter()
            except Exception as e:
                logger.error(
                    "%s: error in process(): %s: %s",
                    self.__class__.__name__,
                    type(e).__name__,
                    e,
                    exc_info=True,
                )

        self.cleanup()
        self.queue_out.put(PIPELINE_END)

    @property
    def last_time(self) -> float:
        return self._times[-1] if self._times else 0.0

    @property
    def min_time_to_debug(self) -> float:
        return 0.001

    @property
    def timing_log_level(self) -> int:
        return logging.DEBUG

    def cleanup(self) -> None:
        pass

import logging
import threading
from collections.abc import Sequence
from typing import Any

logger = logging.getLogger(__name__)


class ThreadManager:
    """管理执行各 handler 任务的多个线程。"""

    def __init__(self, handlers: Sequence[Any]) -> None:
        self.handlers = handlers
        self.threads: list[threading.Thread] = []

    def start(self) -> None:
        for handler in self.handlers:
            thread = threading.Thread(target=handler.run, name=handler.__class__.__name__)
            thread.daemon = False
            self.threads.append(thread)
            thread.start()

    def wait(self) -> None:
        for thread in self.threads:
            thread.join()

    def stop(self) -> None:
        for handler in self.handlers:
            handler.stop_event.set()

        for thread in self.threads:
            if thread.is_alive():
                thread.join(timeout=5.0)
                if thread.is_alive():
                    logger.warning("Thread %s did not terminate within timeout", thread.name)

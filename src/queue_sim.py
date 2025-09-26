from collections import deque
from typing import Any, List


class FifoQueue:
    def __init__(self):
        self._q = deque()

    def put_batch(self, items: List[Any]) -> None:
        for it in items:
            self._q.append(it)

    def get_batch(self, max_items: int) -> List[Any]:
        out = []
        for _ in range(min(max_items, len(self._q))):
            out.append(self._q.popleft())
        return out

    def __len__(self) -> int:
        return len(self._q)



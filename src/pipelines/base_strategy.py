from abc import ABC, abstractmethod

class RetrievalStrategy(ABC):
    @abstractmethod
    def generate(self, query: str, **kwargs) -> tuple[str, float, dict[str, int]]:
        """
        يجب أن تُرجع الدالة الإجابة النصية وزمن TTFT ومعلومات الاستخدام
        """
        pass
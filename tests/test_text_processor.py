from pathlib import Path
from cli.text_processor import TextProcessor


class TestTextProcessor:
    def test_process_basic_text(self):
        processor = TextProcessor()

        result = processor.process("Hello! Hello to the World!")

        assert len(result) == 3
        assert result.count('hello') == 2
        assert result.count('world') == 1

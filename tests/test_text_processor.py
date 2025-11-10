from pathlib import Path
from cli.text_processor import TextProcessor


class TestTextProcessor:
    def test_process_basic_text(self):
        processor = TextProcessor()

        result = processor.process("Hello to the World!")

        assert len(result) == 2
        assert 'hello' in result
        assert 'world' in result

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smartdoc.long_docs import pieces  # noqa: E402


def words(n):
    return " ".join(f"w{i}" for i in range(n))


class PiecesTest(unittest.TestCase):
    def test_short_text_is_one_piece(self):
        self.assertEqual(pieces(words(10)), [words(10)])

    def test_empty_text(self):
        self.assertEqual(pieces(""), [])
        self.assertEqual(pieces(None), [])

    def test_pieces_are_window_sized(self):
        out = pieces(words(150), window=60)
        self.assertEqual([len(p.split()) for p in out], [60, 60, 30])

    def test_short_last_piece_is_dropped(self):
        out = pieces(words(130), window=60)  # last piece has 10 words < 30
        self.assertEqual([len(p.split()) for p in out], [60, 60])

    def test_long_document_is_capped_and_keeps_first_and_last(self):
        out = pieces(words(60 * 500), window=60, max_pieces=64)
        self.assertEqual(len(out), 64)
        self.assertTrue(out[0].startswith("w0 "))
        self.assertTrue(out[-1].endswith(f"w{60 * 500 - 1}"))


if __name__ == "__main__":
    unittest.main()

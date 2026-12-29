import unittest

from jpllm_cpu.tokenizer_iface import FallbackTokenizer, Tokenizer


class TestFallbackTokenizer(unittest.TestCase):
    def test_is_labelled_fallback(self):
        self.assertTrue(FallbackTokenizer.is_fallback)
        self.assertIsInstance(FallbackTokenizer(), Tokenizer)

    def test_round_trip(self):
        tok = FallbackTokenizer()
        text = "hello world hello"
        self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_round_trip_japanese_single_piece(self):
        tok = FallbackTokenizer()
        text = "こんにちは"
        self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_empty(self):
        tok = FallbackTokenizer()
        self.assertEqual(tok.encode(""), [])
        self.assertEqual(tok.decode([]), "")

    def test_byte_encoding_round_trip(self):
        tok = FallbackTokenizer()
        ids = tok.encode_bytes("ab")
        self.assertEqual(ids, [97 + 256, 98 + 256])
        self.assertEqual(tok.decode(ids), "ab")


if __name__ == "__main__":
    unittest.main()

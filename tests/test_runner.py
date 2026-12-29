import unittest

from jpllm_cpu.runner import run_programme


class TestRunnerDryRun(unittest.TestCase):
    def test_dry_run_structure_and_honesty_flags(self):
        result = run_programme("hello world")
        self.assertTrue(result["dry_run"])
        self.assertFalse(result["served_by_backend"])
        self.assertTrue(result["served_by_fallback_tokenizer"])
        self.assertEqual(result["output_text"], "")
        self.assertEqual(result["token_count"], 2)
        self.assertEqual(result["prompt"], "hello world")
        self.assertIn("dry-run", result["completion_marker"])

    def test_dry_run_japanese_prompt(self):
        result = run_programme("こんにちは 世界")
        self.assertTrue(result["dry_run"])
        self.assertFalse(result["served_by_backend"])
        self.assertEqual(result["token_count"], 2)


if __name__ == "__main__":
    unittest.main()

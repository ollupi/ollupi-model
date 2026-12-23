import io
import json
import sys
from contextlib import redirect_stderr, redirect_stdout
import unittest
from unittest.mock import patch

import prefix_bench as bench


def event(**fields):
    return b"data: " + json.dumps(fields).encode() + b"\n"


class PrefixBenchTest(unittest.TestCase):
    def test_same_task_only_line_order_changes(self):
        answers = set()
        for i in range(8):
            a, expected = bench.inquiry("batch", i, 8, "query_first")
            b, price = bench.inquiry("batch", i, 8, "catalog_first")
            a, b = a[0]["content"], b[0]["content"]
            self.assertCountEqual(a.splitlines(), b.splitlines())
            self.assertEqual(price, expected)
            sku = a.splitlines()[1].split()[-1]
            self.assertIn(f"型号 {sku} | 单价 {price} |", a)
            answers.add(price)
        self.assertEqual(len(answers), 8)

    def test_system_head_does_not_include_query(self):
        a, expected = bench.inquiry("batch", 1, 8, "system_catalog")
        b, _ = bench.inquiry("batch", 2, 8, "system_catalog")
        single, price = bench.inquiry("batch", 1, 8, "catalog_first")
        self.assertEqual(expected, price)
        self.assertEqual([m["role"] for m in a], ["system", "user"])
        self.assertEqual(a[0], b[0])
        self.assertNotEqual(a[1], b[1])
        self.assertEqual(a[0]["content"] + a[1]["content"], single[0]["content"])

    def test_first_text_and_final_usage(self):
        lines = iter([
            b": ping\n", event(choices=[dict(delta={"role": "assistant"})]),
            event(choices=[dict(delta={"reasoning_content": "thinking"})]),
            event(choices=[dict(delta={"content": "12"})]),
            event(choices=[dict(delta={"content": "3"}, finish_reason="stop")]),
            event(choices=[], usage=dict(prompt_tokens=103, completion_tokens=3,
                                         prompt_tokens_details=dict(cached_tokens=96))),
            b"data: [DONE]\n",
        ])

        def chunks():
            for i, line in enumerate(lines):
                clock.return_value = 10 + i
                yield line

        with patch.object(bench.time, "perf_counter") as clock:
            row = bench.read_stream(chunks(), 10)
        self.assertEqual(row["answer"], "123")
        self.assertEqual(row["first_text_ms"], 3000)
        self.assertEqual(row["finish"], "stop")
        self.assertEqual(row["cached_tokens"], 96)

    def test_incomplete_stream(self):
        content = event(choices=[dict(delta={"content": "123"})])
        for lines in ([content], [event(error="busy")], [b"data: [DONE]"]):
            with self.assertRaises(ValueError):
                bench.read_stream(lines, 0)

    def test_missing_usage_and_failed_requests(self):
        row = bench.read_stream([event(choices=[dict(delta={"content": "1"})]),
                                 b"data: [DONE]"], 0)
        row.update(correct=True, total_ms=50)
        samples = [row, dict(correct=False, total_ms=2), dict(correct=False, error="busy")]
        stats = bench.summarize([dict(seconds=2, samples=samples)])
        self.assertIsNone(stats["median_cached_tokens"])
        self.assertEqual(stats["median_total_ms"], 50)
        self.assertEqual(stats["correct_per_second"], 0.5)
        self.assertEqual(stats["requests"], 3)
        self.assertEqual(stats["errors"], 1)

    def test_cli_pairs_rounds_and_rejects_truncation(self):
        requests = []

        def respond(request, timeout):
            body = json.loads(request.data)
            requests.append(body)
            prompt = body["messages"][0]["content"]
            lines = prompt.splitlines()
            sku = next(line.split()[-1] for line in lines if line.startswith("询价型号"))
            price = next(line.split()[4] for line in lines if line.startswith("型号 " + sku))
            finish = "length" if len(requests) == 2 else "stop"
            return io.BytesIO(event(choices=[dict(delta={"content": price},
                                                   finish_reason=finish)]) + b"data: [DONE]")

        argv = ["bench", "--template-reasoning-effort", "off", "--requests", "1"]
        output = io.StringIO()
        with patch.object(sys, "argv", argv), patch.object(
                bench.urllib.request.OpenerDirector, "open", side_effect=respond
        ), redirect_stdout(output), redirect_stderr(io.StringIO()):
            self.assertEqual(bench.main(), 1)
        result = json.loads(output.getvalue())
        self.assertEqual(len(requests), 8)
        self.assertEqual(requests[0]["chat_template_kwargs"], {"reasoning_effort": "off"})
        self.assertNotIn("reasoning_effort", requests[0])
        blocks = result["blocks"]
        self.assertEqual([b["layout"] for b in blocks],
                         ["query_first", "catalog_first", "catalog_first", "query_first"])
        self.assertNotEqual(blocks[0]["batch"], blocks[2]["batch"])
        self.assertEqual(result["summary"]["query_first"]["correct"], 1)
        self.assertEqual(result["summary"]["catalog_first"]["correct"], 2)


if __name__ == "__main__":
    unittest.main()

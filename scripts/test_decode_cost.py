"""Cross-check the inventory against direct formulas for this specific model."""
import json
import unittest
from pathlib import Path

from decode_cost import estimate

TENSORS = json.loads((Path(__file__).resolve().parents[1] /
                      'notes/2026-12-23-decode/tensors.json').read_text())


class DecodeCostTest(unittest.TestCase):
    def test_matrices(self):
        d = estimate(TENSORS, 8192, 170)
        g = d['groups']
        # Slot sizes also match the three sizes in the Splash status snapshot.
        slots = [1900544, 2310144, 2048000]
        self.assertEqual(g['routed']['read'], 8*(16*slots[0]+16*slots[1]+8*slots[2]))
        self.assertEqual(g['routed']['flops'], 40*8*3*2*2048*512)
        self.assertEqual(g['head']['read'], 248320*2048//256*212)
        self.assertEqual(g['head']['flops'], 248320*2048*2)
        self.assertEqual(g['gdn']['flops'], 30*2*(2048*(12288+64+4096)+4*8192))
        self.assertEqual(g['hyper']['flops'], 2*(81*2*8192*256+80*8192*4))
        self.assertEqual(g['attention']['flops'], 10*2*2048*(8192+2*512+4096+512+128))
        self.assertEqual(g['shared_router']['flops'], 40*2*2048*(3*512+256+1))
        self.assertEqual(g['gdn_state']['read'], 60*1024**2)
        self.assertEqual(g['kv_attention']['read'], 10*2048*2*2*256*9//16)
        self.assertEqual(g['qsa_scores']['read'], 10*2048*128*2)
        self.assertEqual(g['lookup']['read'], 2*2048*18//32)
        self.assertAlmostEqual(d['tokens_s']*d['traffic'], 170e9, delta=0.001)

    def test_sparse_boundary(self):
        for n, expected in [(1,1),(2048,2048),(2051,2051),(2052,2048),(32769,2049)]:
            d = estimate(TENSORS, n, 170)
            self.assertEqual(d['attended'], expected)
            self.assertEqual('qsa_scores' in d['groups'], n >= 2052)

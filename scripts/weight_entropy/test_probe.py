"""Synthetic reference distributions and saved v6 cross-checks."""
import json
from pathlib import Path
import random
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
NOTES = HERE.parents[1]/'notes'


class TestProbe(unittest.TestCase):
    def test_reference_frames(self):
        # Constant, uniform nibble, alternating fifth bit, all 256 Q8 symbols.
        cases = [(3,bytes(4)+bytes(16),0), (23, bytes(8)+bytes(range(256))[::2], None),
                 (12,bytes(16)+bytes(i*17 for i in range(16))*8,4),
                 (13,bytes(16)+bytes([0x55])*32+bytes(128),1),
                 (8, b''.join(bytes(2)+bytes(range(i,i+32)) for i in range(0,256,32)),8)]
        random_bytes = random.Random(3)
        for kind, size in [(3,20),(23,136),(12,144),(13,176),(8,34)]:
            cases.append((kind,random_bytes.randbytes(size*400),None))
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryFile() as f:
            query = ''
            for kind, data, _ in cases:
                query += f'{f.tell()} {len(data)} {kind}\n'
                f.write(data)
            f.flush()
            for mode in ('entropy','sample'):
                exe = Path(tmp)/mode
                flags = ['-I/opt/homebrew/include','-L/opt/homebrew/lib','-lzstd'] if mode=='sample' else []
                subprocess.run(['clang++','-std=c++17',HERE/(mode+'.cpp'),*flags,'-o',exe],check=True)
                result = subprocess.check_output([exe,str(f.fileno())],input=query,text=True,pass_fds=(f.fileno(),))
                for (_,data,expected), line in zip(cases,result.splitlines(),strict=True):
                    row = json.loads(line)
                    if mode=='sample':
                        self.assertGreater(row['sample'],0)
                        self.assertLessEqual(row['sample'],len(data))
                    elif expected is not None:
                        self.assertAlmostEqual(row['H'],expected)

    def test_saved_baseline(self):
        from report import summarize
        folder = NOTES/'2026-12-24-weight-entropy'
        result = summarize(*(json.loads((folder/(k+'.json')).read_text()) for k in ('entropy','sample')))
        ref = json.loads((NOTES/'2026-12-24-atomic-v6/cost.json').read_text())[0]
        self.assertEqual(result['main']['raw'],ref['target_gguf_bytes'])
        self.assertEqual(result['all']['raw'],result['main']['raw']+result['predictor']['raw'])
        for k,row in result.items():
            if k.startswith('step/'):
                self.assertEqual(row['raw'],ref['groups'][k[5:]]['read'])
        self.assertEqual(result['step']['raw'],sum(v['raw'] for k,v in result.items() if k.startswith('step/')))


if __name__ == '__main__':
    unittest.main()

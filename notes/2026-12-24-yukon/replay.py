"""CPU-only, history-only lookup replay on two public contest fixtures. No model or Metal."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile

WINNER = "d81696c17187e632e53166d27ad1754145d198bb"
SPLASH = "4250b8664936b2cfb21d556bea517c9dfe1961a8"
PROBE = r"""
#include "model/LookupProposals.hpp"
#include <iostream>
int main() {
    splash::model::LookupIndex index;
    uint32_t token;
    while (std::cin >> token) {
        index.append({&token, 1});
        std::cout << index.match().length;
        for (auto next : index.proposals(127)) std::cout << " " << next;
        std::cout << "\n";
    }
}
"""


def source(repo, commit, path):
    return subprocess.check_output(['git', '-C', repo, 'show', commit + ':' + path])


def build(repo, work):
    for path in ['model/LookupProposals.cpp', 'model/LookupProposals.hpp',
                 'ops/LaneRows.hpp', 'metal/abi/ExecutionGeometry.h', 'metal/abi/VerifyTree.h']:
        dst = work / path
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(source(repo, SPLASH, 'runtime/' + path))
    (work/'probe.cpp').write_text(PROBE)
    exe = work/'probe'
    subprocess.run(['clang++', '-std=c++20', '-O2', '-I', work, work/'probe.cpp',
                    work/'model/LookupProposals.cpp', '-o', exe], check=True)
    return exe


def measure(exe, name, prompt, expected):
    # The prefill token is the anchor. The next 128 tokens are held out at
    # each lookup. The C++ probe sees each prefix exactly once, in order.
    ids = prompt + expected
    stream = subprocess.check_output([exe], text=True, input=' '.join(map(str, ids)))
    rows = [list(map(int, line.split())) for line in stream.splitlines()]
    assert len(rows) == len(ids)
    output = expected[1:]
    for cap in [8, 16, 32, 128]:
        at = steps = used = proposed = accepted = long = max_run = 0
        while at < len(output):
            length, *chain = rows[len(prompt)+at]
            # Only allow a wider chain after a 12-token match with enough history.
            width = cap if length >= 12 and len(chain) >= 15 else 8
            draft = chain[:min(width-1, len(output)-at-1)]
            matched = 0
            for candidate in draft:
                if candidate != output[at+matched]:
                    break
                matched += 1
            steps += 1
            proposed += len(draft)
            accepted += matched
            used += bool(draft)
            long += len(draft) > 7
            max_run = max(max_run, matched)
            # Correct the first mismatch or append a bonus, as in greedy verify.
            at += matched + 1
        assert at == accepted + steps == len(output)
        yield [name, cap, steps, used, proposed, accepted, long, max_run]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('splash', type=Path)
    p.add_argument('champion', type=Path)
    args = p.parse_args()
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['fixture', 'cap', 'rounds', 'lookup_rounds', 'proposed', 'accepted',
                     'rounds_over_7_drafts', 'longest_accepted'])
    with tempfile.TemporaryDirectory() as folder:
        exe = build(args.splash, Path(folder))
        for kind in ['iterate', 'submit']:
            path = f'correctness_prompts/qwen4-35b-a3b-mlx-v1/public-local-{kind}.golden.json'
            case = json.loads(source(args.champion, WINNER, path))['cases'][0]
            assert len(case['prompt_tokens']) == 512 and len(case['expected_tokens']) == 129
            writer.writerows(measure(exe, kind, case['prompt_tokens'], case['expected_tokens']))


if __name__ == '__main__':
    main()

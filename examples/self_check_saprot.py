"""Check all three supplied SaProt CPU examples against independent references.

The installed package, licensed pretrained backbone, base task checkpoint 1 and
an executable Foldseek binary must be available. This does not test GPU output.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import tempfile


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--foldseek', required=True, type=Path)
    parser.add_argument('--report', type=Path, help='Optional JSON result file')
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve(strict=True)
    foldseek = args.foldseek.resolve(strict=True)
    report_path = args.report.resolve() if args.report else None
    if not foldseek.is_file() or not os.access(foldseek, os.X_OK):
        parser.error('--foldseek must be an executable file')
    expected_checkpoint = '0dced635875299e8257f87317da2c71eac14b14af6f0f309d8f9694d7b7897f8'
    if sha(checkpoint) != expected_checkpoint:
        parser.error('These references require the unchanged SaProtdG_weights_1_lora.ckpt base checkpoint')
    directory = Path(__file__).resolve().parent
    examples = json.loads((directory/'expected_cpu.json').read_text())['examples']
    references = json.loads((directory/'expected_saprot_cpu.json').read_text())
    expected = {r['name']: r for r in references['rows']}
    assert len(examples) == len(expected) == 3
    assert set(expected) == {r['name'] for r in examples}
    for row in examples:
        assert sha(directory/row['structure']) == row['sha256'] == expected[row['name']]['structure_sha256']
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    import torch
    import SaProtdG
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(11)
    model = SaProtdG.SaProtdG(str(checkpoint))
    model.eval()
    assert next(model.parameters()).device.type == 'cpu'
    assert next(model.parameters()).dtype == torch.float32
    results = []
    original_cwd = Path.cwd()
    # The existing structure tokenizer writes temporary files in the working
    # directory. Isolate those files without changing the tokenizer itself.
    with tempfile.TemporaryDirectory(prefix='saprot_cpu_check_') as work:
        try:
            os.chdir(work)
            for row in examples:
                for enabled in [False, True]:
                    _, prediction, sequence = SaProtdG.SaProtdG_predict(
                        model, str(directory/row['structure']), chain_id='A',
                        cdna_rescale=enabled, foldseek_path=str(foldseek))
                    assert sequence[::2] == row['sequence']
                    tokens_sha256 = hashlib.sha256(sequence.encode()).hexdigest()
                    assert tokens_sha256 == expected[row['name']]['combined_sequence_sha256']
                    value = float(prediction[0])
                    reference = expected[row['name']]['on' if enabled else 'off']
                    difference = abs(value-reference)
                    passed = math.isfinite(value) and difference <= references['tolerance']
                    results.append(dict(name=row['name'],cdna_rescale=enabled,prediction=value,
                        expected=reference,absolute_difference=difference,passed=passed,
                        structure_sha256=row['sha256'],combined_sequence_sha256=tokens_sha256))
                    print(row['name'], 'ON' if enabled else 'OFF',
                          f'prediction={value:.9f} difference={difference:.3g}',
                          'PASS' if passed else 'FAIL', flush=True)
        finally:
            os.chdir(original_cwd)
    passed = all(r['passed'] for r in results)
    record = dict(checked_utc=datetime.now(timezone.utc).isoformat(),passed=passed,
        model='saprot',device='cpu',dtype='float32',batch_size=1,rows=results,
        maximum_absolute_difference=max(r['absolute_difference'] for r in results),
        tolerance=references['tolerance'],checkpoint_sha256=sha(checkpoint),
        foldseek_sha256=sha(foldseek),module_path=str(Path(SaProtdG.__file__).resolve()),
        module_sha256=sha(SaProtdG.__file__),script_sha256=sha(Path(__file__)),
        reference_sha256=sha(directory/'expected_saprot_cpu.json'),
        dependency_versions={name:importlib.metadata.version(name) for name in
            ['torch','transformers','peft','gemmi','huggingface-hub','numpy']},
        scope='Three prespecified structures, both readouts, one base checkpoint. No GPU, all-checkpoint or complete-paper reproduction claim.')
    if report_path:
        report_path.parent.mkdir(parents=True,exist_ok=True)
        report_path.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())

import json
from dataclasses import replace

import pytest

from eval.checkpoints import experiment_identity, prepare_run
from eval.run_rebuild import execute_unit
from retrieval.config import RetrievalConfig


def test_identity_tracks_code_data_indexes_and_configuration(tmp_path):
    (tmp_path / 'eval/data').mkdir(parents=True)
    (tmp_path / 'corpus').mkdir()
    code = tmp_path / 'agent.py'
    data = tmp_path / 'eval/data/I.jsonl'
    code.write_text('original code')
    data.write_text('original question')
    config = RetrievalConfig(corpus_dir=tmp_path / 'corpus')
    config.dense_index_path.write_bytes(b'original vectors')
    model = {'model': 'fixture', 'temperature': 0}

    def identity(cfg=config, provider=model):
        return experiment_identity(cfg, provider, root=tmp_path)

    initial = identity()
    assert identity() == initial
    assert identity(replace(config, rrf_k=10)) != initial
    assert identity(provider={**model, 'temperature': 1}) != initial
    for path in (code, data, config.dense_index_path):
        original = path.read_bytes()
        path.write_bytes(b'changed')
        assert identity() != initial
        path.write_bytes(original)
        assert identity() == initial


def test_run_rejects_mixed_and_legacy_results_without_overwriting(tmp_path):
    output = tmp_path / 'run'
    prepare_run(output, 'first')
    result = output / 'per_sample.jsonl'
    result.write_text('existing result')
    prepare_run(output, 'first')
    with pytest.raises(ValueError, match='new --output-dir'):
        prepare_run(output, 'changed')
    assert result.read_text() == 'existing result'
    legacy = tmp_path / 'legacy'
    legacy.mkdir()
    (legacy / 'old.json').write_text('[]')
    with pytest.raises(ValueError, match='legacy'):
        prepare_run(legacy, 'first')
    assert not (legacy / 'experiment_identity.json').exists()


class Searcher:
    def __init__(self):
        self.calls = 0

    def search(self, query, **kwargs):
        self.calls += 1
        return [{'chunk_id': query}]


def test_checkpoint_reuses_only_matching_inputs_and_experiment(tmp_path):
    config = RetrievalConfig(corpus_dir=tmp_path / 'corpus')
    searcher = Searcher()
    row = {'id': 'r1', 'query': 'first', 'ground_truth_chunk_ids': ['first']}

    def run(value=row, identity='experiment-1'):
        unit = ('retrieval-dense-r1', 'retrieval', [value], 'dense')
        return execute_unit(unit, tmp_path, config, searcher, {}, identity)

    first = run()
    assert run() == first
    assert searcher.calls == 1
    changed = run({**row, 'query': 'second'})
    assert changed[0]['retrieved_chunk_ids'] == ['second']
    assert searcher.calls == 2
    run(identity='experiment-2')
    assert searcher.calls == 3
    path = tmp_path / 'checkpoints/retrieval-dense-r1.json'
    path.write_text(json.dumps([{'stale': True}]))
    assert run() == first
    assert searcher.calls == 4

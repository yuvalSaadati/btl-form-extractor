import json
import sys

from btl.schema import blank_form


def test_evaluation_runs_each_document_once(monkeypatch, tmp_path):
    import btl.evaluate as evaluation
    import btl.pipeline as pipeline

    docs = tmp_path / 'documents'
    labels = tmp_path / 'ground_truth'
    docs.mkdir()
    labels.mkdir()
    (docs / 'sample.pdf').write_bytes(b'document')
    truth = blank_form().model_dump()
    (labels / 'sample.json').write_text(json.dumps(truth), encoding='utf-8')
    output = tmp_path / 'result.json'
    calls = []

    def fake_run(data, deployment=None):
        calls.append((data, deployment))
        return truth, {'template_status': 'matched', 'ocr_seconds': 1,
                       'extraction_seconds': 2, 'issues': [],
                       'candidate_extraction': {'llm_calls': 0}}, None, []

    monkeypatch.setattr(pipeline, 'run', fake_run)
    monkeypatch.setattr(sys, 'argv', ['btl.evaluate', '--data', str(docs),
        '--expected', str(labels), '--output', str(output), '--deployment', 'test'])
    evaluation.main()
    result = json.loads(output.read_text(encoding='utf-8'))
    assert calls == [(b'document', 'test')]
    assert result['summary']['evaluated'] == 1
    assert result['summary']['exact_field_accuracy'] == 1
    assert 'by_mode' not in result['summary']
    assert 'mode' not in result['documents'][0]

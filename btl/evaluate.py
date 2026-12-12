import argparse
import json
from pathlib import Path
import unicodedata
from btl.schema import Form, flatten, blank_form
from btl.field_utils import RETIRED_MEDICAL_FIELD, valid_medical_code

def canonicalize_expected(expected):
    result = Form.model_validate(expected).model_dump()
    medical = result['medicalInstitutionFields']
    old, new = medical['medicalDiagnoses'], medical['natureOfAccident']
    if old:
        if not valid_medical_code(old) or (new and new != old):
            raise ValueError('Conflicting or nonnumeric legacy medical label; review ground truth manually')
        medical['natureOfAccident'] = old
        medical['medicalDiagnoses'] = ''
    return result, bool(old)


def canonical(path, value):
    value = ' '.join(unicodedata.normalize('NFKC', value).split())
    if path.endswith(('.day', '.month')) and value.isascii() and value.isdigit():
        return str(int(value))
    if path in ('idNumber','landlinePhone','mobilePhone'):
        return ''.join(c for c in value if c not in ' -()')
    return value

def compare(predicted, expected):
    p = flatten(Form.model_validate(predicted).model_dump())
    expected, migrated = canonicalize_expected(expected)
    e = flatten(expected)
    # Keep the reserved field in the output contract, and score it as empty.
    correct = predicted_filled = expected_filled = exact = 0
    mismatches = []
    for path, actual in p.items():
        a, b = canonical(path, actual), canonical(path, e[path])
        exact += a == b
        predicted_filled += bool(a)
        expected_filled += bool(b)
        correct += bool(a and b and a == b)
        if a != b:
            mismatches.append({'field': path, 'predicted': actual, 'expected': e[path], 'type': 'missed' if not a else 'unexpected' if not b else 'wrong_value'})
    return {'exact_field_accuracy': exact/len(e), 'nonempty_precision': correct/predicted_filled if predicted_filled else None, 'nonempty_recall': correct/expected_filled if expected_filled else None, 'correct_nonempty': correct, 'predicted_nonempty': predicted_filled, 'expected_nonempty': expected_filled, 'total_fields': len(e), 'exact_fields': exact, 'mismatches': mismatches, 'legacy_medical_label_migrated': migrated}

def main():
    parser = argparse.ArgumentParser(description='Generate ground-truth template or evaluate documents against manually annotated JSON.')
    parser.add_argument('--template', type=Path)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--expected', type=Path)
    parser.add_argument('--deployment')
    parser.add_argument('--output', type=Path, default=Path('results/evaluation.json'))
    args = parser.parse_args()
    if not args.data or not args.expected:
        parser.error('--data and --expected are required for evaluation')
    for label, directory in [('Documents', args.data), ('Ground truth', args.expected)]:
        if not directory.is_dir():
            parser.error(f'{label} directory does not exist: {directory.resolve()}')
    from dotenv import load_dotenv
    from btl.pipeline import run
    load_dotenv(Path(__file__).resolve().parents[1]/'.env')
    reports, skipped = [], []
    for path in sorted(args.data.iterdir()):
        if path.suffix.lower() not in ('.pdf','.jpg','.jpeg'):
            continue
        expected_path = args.expected / (path.stem + '.json')
        if not expected_path.exists():
            skipped.append({'file': path.name, 'reason': 'No ground truth'})
            continue
        try:
            truth = Form.model_validate_json(expected_path.read_text(encoding='utf-8')).model_dump()
            predicted, validation, _, _ = run(path.read_bytes(), args.deployment)
            trace = validation['candidate_extraction']
            row = {'file': path.name, **compare(predicted, truth), 'template_status': validation['template_status'], 'ocr_seconds': validation['ocr_seconds'], 'extraction_seconds': validation['extraction_seconds'], 'validation_warning_count': len(validation['issues']), 'candidate_extraction': trace}
            if 'deterministic_form' in trace:
                row['extractor_metrics'] = {'deterministic': compare(trace['deterministic_form'], truth)}
            reports.append(row)
        except Exception as e:
            skipped.append({'file': path.name, 'reason': type(e).__name__})
    def summarize(rows):
        sums = {key: sum(r[key] for r in rows) for key in ('exact_fields','total_fields','correct_nonempty','predicted_nonempty','expected_nonempty')}
        def ratio(a,b):
            return sums[a]/sums[b] if sums[b] else None
        precision,recall=ratio('correct_nonempty','predicted_nonempty'),ratio('correct_nonempty','expected_nonempty')
        return {'evaluated':len(rows),'exact_field_accuracy':ratio('exact_fields','total_fields'),'nonempty_precision':precision,'nonempty_recall':recall,'nonempty_f1': (2*precision*recall/(precision+recall) if precision is not None and recall is not None and precision+recall else (0.0 if precision is not None and recall is not None else None))}
    summary = {**summarize(reports), 'skipped_or_failed': len(skipped), 'legacy_medical_labels_migrated': sum(r['legacy_medical_label_migrated'] for r in reports)}
    stage_rows = [r['extractor_metrics'] for r in reports if 'extractor_metrics' in r]
    if stage_rows:
        summary['extractor_metrics'] = {stage: summarize([r[stage] for r in stage_rows]) for stage in ('deterministic',)}
    summary['llm_calls'] = sum(r['candidate_extraction'].get('llm_calls', 0) for r in reports)
    summary['mean_requested_fields'] = (sum(len(r['candidate_extraction'].get('requested_fields', [])) for r in reports)/len(reports) if reports else None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'summary': summary, 'documents': reports, 'skipped': skipped}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    if not reports or any(s['reason'] != 'No ground truth' for s in skipped):
        raise SystemExit(1)

if __name__ == '__main__':
    main()

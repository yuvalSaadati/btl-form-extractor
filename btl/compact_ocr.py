"""Build compact, source-ID preserving context for the selective GPT request."""
from btl.region_mapper import center, inside, load_template
from btl.candidate_extraction import LABELS
from btl.validate import normalized


def source_position(source, pages):
    p = source.get('page')
    polygon = source.get('polygon')
    if p is None and source.get('regions'):
        p = source['regions'][0]['page']
        polygon = source['regions'][0].get('polygon')
    p = p if p is not None else 1
    geo = pages.get(p, {})
    xy = center(polygon, geo.get('width'), geo.get('height'))
    return p, xy


def build_targeted_payload(ocr, requested, groups, direct, reasons):
    matched = ocr.template_context.get('status') == 'matched'
    template = load_template() if matched else None
    evidence = {e.field: e.source_ids for e in direct.evidence}
    from btl.schema import flatten
    values = flatten(direct.form.model_dump())
    positions = {sid: source_position(s, ocr.pages) for sid, s in ocr.sources.items()}
    # Prefer words and marks; retain line/cell text if it contains tokens not
    # represented by words on that page. This protects against a lossy dedupe.
    word_tokens = {}
    for sid, source in ocr.sources.items():
        if source['kind'] == 'word':
            word_tokens.setdefault(positions[sid][0], set()).update(
                normalized(t) for t in source.get('text','').split() if normalized(t))
    def useful(sid, source):
        if source['kind'] in ('word','selection_mark'):
            return True
        tokens = {normalized(t) for t in source.get('text','').split() if normalized(t)}
        return bool(tokens - word_tokens.get(positions[sid][0], set()))
    pool = {sid for sid,s in ocr.sources.items() if (not matched or positions[sid][0] == 1)
            and s.get('text','').strip() and useful(sid,s)}
    accepted = {sid for p, ids in evidence.items() if p not in requested for sid in ids}
    include = set()
    context = {}
    broad_search = not matched
    def box(r):
        return [round(x*1000) for x in r]
    for p in requested:
        expected = [r['region'] for r in template['fields'].values() if p in r['targets']] if template else []
        candidates = list(dict.fromkeys(c['source_id'] for r in groups[p] for c in r['candidates']))
        near = {sid for sid in pool if positions[sid][0]==1 and any(inside(positions[sid][1], r, .035) for r in expected)}
        if not candidates or not expected:
            broad_search = True
        refs = set(candidates) | set(evidence.get(p, [])) | near
        include.update(refs)
        context[p] = {'reasons': reasons[p], 'deterministic_value': values[p],
                      'deterministic_source_ids': evidence.get(p, []),
                      'candidate_regions': [{'name': r['name'], 'label': r.get('label'), 'candidate_ids': [c['source_id'] for c in r['candidates']]} for r in groups[p]],
                      'expected_regions': [box(r) for r in expected],
                      'nearby_source_ids': sorted(near)}
    # Missing mappings can be displaced. Include one shared unused source pool,
    # plus printed labels/marks, rather than duplicating it per missing field.
    if broad_search:
        include.update(sid for sid in pool if sid not in accepted or normalized(ocr.sources[sid]['text']) in LABELS)
    # Related date/address context is carried in the requested fields themselves.
    # A known accepted value's source may occur nearby, but cannot be reassigned.
    include = {sid for sid in include if sid in ocr.sources and (not matched or positions[sid][0]==1)}
    records = []
    for sid,s in ocr.sources.items():
        if sid not in include:
            continue
        page,xy = positions[sid]
        conf = s.get('confidence')
        records.append([sid,s['kind'],page,s['text'],*((round(x*1000) for x in xy) if xy else (None,None)),round(conf*1000) if conf is not None else None])
    return {'field_context':context, 'sources':records, 'already_used_source_ids':sorted(accepted & include), 'template_matched':matched}, include

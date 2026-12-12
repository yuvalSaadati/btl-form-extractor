from io import BytesIO
import os
from dataclasses import dataclass, field

@dataclass
class OCRResult:
    markdown: str
    sources: dict
    pages: dict = field(default_factory=dict)
    template_context: dict = field(default_factory=dict)

    def payload(self):
        return {'markdown': self.markdown, 'sources': self.sources, 'template_context': self.template_context}

def _polygon(obj):
    return list(obj.polygon or [])

def _confidence(line, words):
    scores = []
    for span in line.spans or []:
        for word in words:
            s = word.span
            if s and s.offset < span.offset + span.length and s.offset + s.length > span.offset and word.confidence is not None:
                scores.append(word.confidence)
    return round(min(scores), 3) if scores else None

def build_payload(result):
    sources = {}
    pages = {}
    for page in result.pages or []:
        p = page.page_number
        pages[p] = {'width': page.width, 'height': page.height, 'angle': page.angle, 'unit': str(page.unit)}
        for i, word in enumerate(page.words or [], 1):
            sources[f'p{p}-w{i}'] = {'kind': 'word', 'page': p, 'text': word.content, 'polygon': _polygon(word), 'confidence': word.confidence}
        for i, line in enumerate(page.lines or [], 1):
            sources[f'p{p}-l{i}'] = {'kind': 'line', 'page': p, 'text': line.content, 'polygon': _polygon(line), 'confidence': _confidence(line, page.words or [])}
        for i, mark in enumerate(page.selection_marks or [], 1):
            sources[f'p{p}-m{i}'] = {'kind': 'selection_mark', 'page': p, 'text': str(getattr(mark.state, 'value', mark.state)), 'polygon': _polygon(mark), 'confidence': mark.confidence}
    for i, table in enumerate(result.tables or [], 1):
        for cell in table.cells or []:
            regions = cell.bounding_regions or []
            sources[f't{i}-r{cell.row_index}-c{cell.column_index}'] = {'kind': 'table_cell', 'text': cell.content, 'row_span': cell.row_span, 'column_span': cell.column_span, 'regions': [{'page': r.page_number, 'polygon': list(r.polygon or [])} for r in regions], 'confidence': None}
    return OCRResult(result.content or '', sources, pages)

def analyze_document(data: bytes):
    from azure.ai.documentintelligence import DocumentIntelligenceClient
    from azure.core.credentials import AzureKeyCredential
    if not (data.startswith(b'%PDF-') or data.startswith(b'\xff\xd8\xff')):
        raise ValueError('Only PDF and JPEG files are accepted.')
    with DocumentIntelligenceClient(endpoint=os.environ['AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT'], credential=AzureKeyCredential(os.environ['AZURE_DOCUMENT_INTELLIGENCE_KEY'])) as client:
        poller = client.begin_analyze_document('prebuilt-layout', body=BytesIO(data), content_type='application/octet-stream', output_content_format='markdown', string_index_type='unicodeCodePoint')
        return build_payload(poller.result(timeout=180))

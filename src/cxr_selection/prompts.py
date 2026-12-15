"""Report-grounded text prompts for the generator (source-exact report spans plus a view cue)."""
import re

from .common import LABELS

TOPICS = {
    'Lung Opacity': re.compile(r'opaci(?:ty|ties|fication)|airspace|infiltrat|parenchymal', re.I),
    'Atelectasis': re.compile(r'atelecta|volume loss', re.I),
    'Enlarged Cardiomediastinum': re.compile(r'mediastin', re.I),
    'Consolidation': re.compile(r'consolidat', re.I),
}
HEADINGS = re.compile(r'(?m)^[ \t]*([A-Z][A-Z /()\-]{1,60}):[ \t]*')
ADMINISTRATIVE = re.compile(r'\b(?:recommend\w*|follow.?up|discussed|telephone|wet read|reason for|history:)\b', re.I)
MULTI_VIEW = re.compile(r'\blateral\b|\btwo views\b|\bfrontal and lateral\b', re.I)
DEPENDENT_START = re.compile(r'^[\s\d.)-]*(?:they|this|these|it|is|are|was|were|and|but|or|which|that|otherwise|while|although|with this|as before)\b', re.I)
MAX_TOKENS = 77


def normalize(text):
    return re.sub(r'\s+', ' ', text).strip()


def sections(text):
    """IMPRESSION / FINDINGS / CONCLUSION sections of the final report, else the whole body."""
    final = list(re.finditer(r'FINAL REPORT', text))
    start = final[-1].end() if final else 0
    headers = list(HEADINGS.finditer(text, start))
    found = []
    for i, header in enumerate(headers):
        name = header[1].strip()
        if name not in ('IMPRESSION', 'FINDINGS', 'CONCLUSION'):
            continue
        begin = header.end()
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        while begin < end and text[begin].isspace():
            begin += 1
        while end > begin and text[end - 1].isspace():
            end -= 1
        if begin < end:
            found.append((name, begin, end))
    return found or [('FINAL_REPORT_BODY', start, len(text))]


def sentence_spans(text, begin, end):
    boundaries = [begin]
    for match in re.finditer(r'(?<=[.!?])\s+(?=[A-Z0-9])', text[begin:end]):
        preceding = text[max(begin, begin + match.start() - 10):begin + match.start()]
        if re.search(r'(?:a\.m\.|p\.m\.|Dr\.|vs\.|e\.g\.|i\.e\.)$', preceding, re.I):
            continue
        boundaries.append(begin + match.end())
    boundaries.append(end)
    return sorted(set(boundaries))


def choose_prompt(text, labels, view, tokenizer):
    """Best source-exact span that fits the 77-token limit together with the view cue.

    Preference: mentions every positive finding, starts as a standalone sentence, no multi-view or
    administrative wording, full section, Impression/Conclusion first, then the longest span.
    No words are added or truncated apart from the 'Frontal AP/PA chest.' cue.
    """
    candidates = []
    for section, begin, end in sections(text):
        boundaries = sentence_spans(text, begin, end)
        spans = {(begin, end)}
        spans.update((left, right) for i, left in enumerate(boundaries[:-1]) for right in boundaries[i + 1:])
        for left, right in spans:
            excerpt = normalize(text[left:right])
            if not excerpt:
                continue
            full = left == begin and right == end
            missing = sum(labels[label] == '1' and not pattern.search(excerpt) for label, pattern in TOPICS.items())
            dependent = bool(DEPENDENT_START.search(excerpt)) or excerpt.startswith('.')
            rank = (missing, dependent, bool(MULTI_VIEW.search(excerpt)), bool(ADMINISTRATIVE.search(excerpt)),
                    not full, section not in ('IMPRESSION', 'CONCLUSION'), -len(excerpt), left)
            candidates.append((rank, section, excerpt))
    for _, section, excerpt in sorted(candidates):
        prompt = f'Frontal {view} chest. ' + excerpt
        tokens = tokenizer(prompt, truncation=False, add_special_tokens=True)['input_ids']
        if len(tokens) <= MAX_TOKENS:
            return dict(section=section, prompt=prompt, token_count=len(tokens))
    return None


def signature(row):
    """Four-bit label signature, e.g. '0100'; None when any label is uncertain or missing."""
    values = [str(row[label]).strip() for label in LABELS]
    return ''.join(values) if all(v in ('0', '1') for v in values) else None

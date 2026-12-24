"""Read the CHIP-CDEE schema, align string annotations, and generate BERT windows."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from evaluate import norm_event, STATES
from aliases import alias_key
from normalizer_v4 import TermNormalizer

ATTR = ('anatomy_list', 'character')
TENDENCY = ('', '否定', '不确定')


def read_rows(path, labeled=True):
    raw = Path(path).read_text(encoding='utf-8-sig').strip()
    data = json.loads(raw) if raw.startswith('[') else [json.loads(x) for x in raw.splitlines() if x.strip()]
    if not data:
        raise ValueError(f'{path} 数据为空')
    seen = set()
    for index, row in enumerate(data, 1):
        if not isinstance(row, dict) or not isinstance(row.get('text'), str) or not row['text'].strip():
            raise ValueError(f'{path} 第 {index} 条缺少非空 text')
        rid = row.get('id')
        if type(rid) in (int, str) and str(rid).strip():
            key = ('id', str(rid))
        else:
            key = ('text', row['text'])
        if key in seen:
            raise ValueError(f'{path} 第 {index} 条文档键重复，请给每条记录设置唯一 id')
        seen.add(key)
        if labeled:
            if not isinstance(row.get('event'), list):
                raise ValueError(f'{path} 第 {index} 条缺少 event 列表，请检查是否为无标签测试集')
            for number, event in enumerate(row['event'], 1):
                try:
                    norm_event(event)
                except ValueError as error:
                    raise ValueError(f'第 {index} 条，第 {number} 个事件，{error}') from None
    return data


def fingerprint(text):
    clean = ''.join(unicodedata.normalize('NFKC',text).lower().split())
    return hashlib.sha256(clean.encode('utf-8')).hexdigest()


def check_split(train, dev):
    duplicates = {fingerprint(x['text']) for x in train} & {fingerprint(x['text']) for x in dev}
    if duplicates:
        raise ValueError(f'训练集与验证集有 {len(duplicates)} 种重复文本，先用 prepare.py 按文档去重划分')
    for name, data in [('train', train), ('dev', dev)]:
        if not any(row['event'] for row in data):
            raise ValueError(f'{name} 的事件全为空，请确认是否提供了带标签的数据')


def compact(text):
    """Return a normalized string and a character map back to the original text."""
    values, positions = [], []
    for i, char in enumerate(text):
        for norm in unicodedata.normalize('NFKC', char).lower():
            if not norm.isspace():
                values.append(norm)
                positions.append(i)
    return ''.join(values), positions


def occurrences(source, positions, term):
    query, _ = compact(term)
    if not query:
        return []
    return [(positions[m.start()], positions[m.start()+len(query)-1]+1)
            for m in re.finditer('(?=' + re.escape(query) + ')', source)]


def gap(a, b):
    return max(0, a[0]-b[1], b[0]-a[1])


def align(text, events, counts, aliases=None, audit=None, doc_id=None):
    """Weak supervision. Resolve repeated mentions by local attributes, flag unresolved ties."""
    source, positions = compact(text)
    aliases = aliases or TermNormalizer()
    result = []
    used = set()
    for event_index, event in enumerate(events, 1):
        name, anatomy, chars, state = norm_event(event)
        counts['events'] += 1
        counts[state] += 1
        term_hits = defaultdict(set)
        for term in aliases.terms(name):
            for span in occurrences(source, positions, term):
                term_hits[span].add(alias_key(term))
        options = sorted(term_hits)
        fields = [(role, value, sorted({span for term in aliases.terms(value, ATTR[role])
                                       for span in occurrences(source, positions, term)}))
                  for role, terms in enumerate((anatomy, chars)) for value in terms]
        counts['attributes'] += len(fields)
        counts['attribute_not_found'] += sum(not opts for _, _, opts in fields)
        audit_row = {'doc_id':doc_id, 'event_index':event_index, 'core_name':name,
                     'anatomy_list':list(anatomy), 'character':list(chars),
                     'tendency':state, 'core_candidates':options,
                     'selected_core':None, 'attributes':[], 'status':None}
        for role, value, opts in fields:
            audit_row['attributes'].append({'field':'anatomy_list' if role == 0 else 'character',
                                            'value':value,'candidates':opts,'selected':None})
        if not options:
            counts['core_not_found'] += 1
            audit_row['status'] = 'core_not_found'
            if audit is not None:
                audit.append(audit_row)
            continue
        if len(options)>1:
            counts['repeated_core'] += 1
        def distance(span):
            return sum(min(gap(span, opt) for opt in opts)
                       for _, _, opts in fields if opts)
        available = [span for span in options if span not in used]
        if not available:
            counts['core_collision'] += 1
            audit_row['status'] = 'core_collision'
            if audit is not None:
                audit.append(audit_row)
            continue
        best = min(available, key=distance)
        tie = sum(distance(span)==distance(best) for span in available)>1
        if tie:
            counts['ambiguous_core'] += 1
        used.add(best)
        audit_row['selected_core'] = best
        audit_row['status'] = 'ambiguous_core' if tie else 'aligned'
        if alias_key(name) not in term_hits[best]:
            counts['core_alias_used'] += 1
        attributes = []
        for field_index, (role, value, opts) in enumerate(fields):
            if not opts:
                continue
            chosen = min(opts, key=lambda s:gap(best,s))
            if sum(gap(best, s)==gap(best,chosen) for s in opts)>1:
                counts['ambiguous_attribute'] += 1
            audit_row['attributes'][field_index]['selected'] = chosen
            attributes.append((role,chosen))
        if audit is not None:
            audit.append(audit_row)
        result.append((best, STATES.index(state), attributes, tie, options, len(fields)))
    return result

@dataclass
class Window:
    doc: int
    text: str
    ids: list
    offsets: list
    cores: dict = field(default_factory=dict)   # inclusive token span -> state, -100 ignores state
    attrs: set = field(default_factory=set)    # (role, start, end)
    edges: set = field(default_factory=set)    # (core, attribute)
    ignored: set = field(default_factory=set)
    uncertain_links: set = field(default_factory=set)

    def raw(self, span):
        return self.offsets[span[0]][0], self.offsets[span[1]][1]


def build_windows(rows, tokenizer, max_length, stride, labeled=False, aliases=None):
    if not 8 <= max_length <= 512 or not 0 <= stride < max_length-2:
        raise ValueError('需要 8 ≤ max_length ≤ 512，且 0 ≤ stride < max_length - 2')
    result, counts = [], Counter(documents=len(rows))
    aliases = aliases or TermNormalizer()
    for doc, row in enumerate(rows):
        text = row['text']
        enc = tokenizer(text, truncation=True, max_length=max_length, stride=stride,
                        return_overflowing_tokens=True, return_offsets_mapping=True)
        events = align(text, row['event'], counts, aliases) if labeled else []
        covered, linked = set(), set()
        for ids, offsets in zip(enc['input_ids'], enc['offset_mapping']):
            win = Window(doc, text, ids, offsets)
            starts = {l:i for i,(l,r) in enumerate(offsets) if l<r}
            ends = {r:i for i,(l,r) in enumerate(offsets) if l<r}
            def to_tokens(chars):
                left, right = chars
                if left in starts and right in ends:
                    return starts[left], ends[right]
                return None
            for n, (chars, state, attrs, tie, options, expected) in enumerate(events):
                for other in options:
                    alternative = to_tokens(other)
                    if alternative:
                        win.ignored.add(alternative)
                core = to_tokens(chars)
                if core:
                    covered.add(n)
                    win.cores[core] = -100 if tie else state
                local = []
                for role, attribute in attrs:
                    span = to_tokens(attribute)
                    if span:
                        item = (role, *span)
                        win.attrs.add(item)
                        local.append(item)
                        if core:
                            win.edges.add((core, item))
                if core and (tie or len(local)<expected):
                    win.uncertain_links.add(core)
                if core and len(local)==expected:
                    linked.add(n)
            win.ignored.difference_update(win.cores)
            result.append(win)
        counts['token_boundary_or_window_loss'] += len(events)-len(covered)
        counts['cores_in_windows'] += len(covered)
        counts['all_fields_in_one_window'] += len(linked)
        counts['multi_window_docs'] += int(len(enc['input_ids'])>1)
    counts['windows'] = len(result)
    return result, dict(counts)


def stats_for_rows(rows):
    return {i:[norm_event(e) for e in row['event']] for i,row in enumerate(rows)}


def raw_prediction(row, events):
    # Never copy the input's event field into model predictions.
    out = {'text':row['text'], 'event':events}
    if 'id' in row:
        out['id'] = row['id']
    return out



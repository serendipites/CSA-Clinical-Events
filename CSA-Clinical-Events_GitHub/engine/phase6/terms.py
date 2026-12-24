"""Experimental schema mappings, fitted on training documents only."""
from collections import Counter
from copy import deepcopy

from normalizer_v4 import norm_key
from phase5.terms import Terms

MODES = ('raw', 'v5', 'expanded', 'dictionary', 'composition')
# surface, canonical core, required/implied field, value. These are annotation
# conventions, not clinician-validated synonyms or diagnostic rules.
CANDIDATES = (
    ('鳞状细胞癌', '鳞癌', '', ''), ('黑蒙', '黑朦', '', ''),
    ('寒战', '寒颤', '', ''), ('反酸', '返酸', '', ''),
    ('黑曚', '黑朦', '', ''), ('黑曚', '黒朦', '', ''),
    ('眼黄', '黄染', 'anatomy_list', '眼'), ('身黄', '黄染', 'anatomy_list', '身'),
    ('阴道流血', '出血', 'anatomy_list', '阴道'),
    ('高热', '发热', 'character', '高'), ('低热', '发热', 'character', '低'),
    ('体重无明显变化', '体重变化', 'character', '明显'),
    ('体重无明显变化', '体重改变', 'character', '明显'),
    ('体重未见明显下降', '体重下降', 'character', '明显'),
    ('体重无明显改变', '体重改变', 'character', '明显'),
    ('体重无明显减轻', '体重减轻', 'character', '明显'),
    ('咳白色泡沫痰', '咳痰', 'character', '白色'),
    ('咳白色黏痰', '咳痰', 'character', '白色'),
    ('咳少量白色粘痰', '咳痰', 'character', '白色'),
)


def matches(e, core, field, value):
    if e['core_name'] != core:
        return False
    if field == 'anatomy_list':
        return e[field] == [value]
    return not field or value in e[field]


def screen(rows, candidates=CANDIDATES):
    names = {norm_key(e['core_name']) for row in rows for e in row['event']}
    forms = Counter(norm_key(rule[0]) for rule in candidates)
    review = []
    for form, core, field, value in candidates:
        docs, hits = set(), set()
        for row in rows:
            text = row['text']
            if form not in text:
                continue
            docs.add(norm_key(text))
            if core not in text and any(matches(e, core, field, value) for e in row['event']):
                hits.add(norm_key(text))
        if forms[norm_key(form)] != 1:
            status = 'ambiguous_target'
        elif norm_key(form) in names:
            status = 'existing_core'
        elif len(hits) < 2:
            status = 'low_support'
        elif len(hits) / len(docs) < 0.8:
            status = 'low_document_agreement'
        else:
            status = 'experimental'
        review.append(dict(surface=form, core=core, field=field, value=value,
                           documents=len(docs), supporting_docs=len(hits), status=status))
    return review


class SharedTerms(Terms):
    def __init__(self, mapping=None, sites=(), compounds=None):
        super().__init__(mapping, sites)
        self.compounds = compounds or {}

    def export(self):
        return dict(super().export(), compounds=self.compounds)

    @classmethod
    def restore(cls, obj):
        return cls(obj['verified'], obj['sites'], obj.get('compounds', {}))

    def align_rows(self, rows):
        aligned, changed = super().align_rows(rows)
        for row in aligned:
            for i, event in enumerate(row['event']):
                if event['core_name'] in row['text']:
                    continue
                forms = [form for form, rule in self.compounds.items()
                         if form in row['text'] and matches(event, *rule)]
                if len(forms) == 1:
                    row['event'][i] = dict(event, core_name=forms[0])
                    changed += 1
        return aligned, changed

    def normalize_event(self, event):
        rule = self.compounds.get(event['core_name'])
        if not rule:
            return super().normalize_event(event)
        core, field, value = rule
        event['core_name'] = core
        if value not in event[field]:
            event[field].append(value)
        # The neural assertion prediction is preserved even for negated phrases.
        return event


def fit_modes(train, dictionary):
    old = Terms.fit(train, dictionary)
    aliases = old.as_json()
    compounds = {}
    review = screen(train)
    for item in review:
        if item['status'] != 'experimental':
            continue
        surface, core, field, value = (item[k] for k in ('surface', 'core', 'field', 'value'))
        if old.canonicalize(surface) != surface or surface in {s+'痛' for s in old.sites}:
            raise ValueError('Conflicting V5 surface: ' + surface)
        if field:
            compounds[surface] = [core, field, value]
        else:
            aliases['core_name'].setdefault(core, []).append(surface)
    return {'raw': SharedTerms(), 'v5': SharedTerms.restore(old.export()),
            'expanded': SharedTerms(aliases, old.sites, compounds),
            'dictionary': SharedTerms(aliases),
            'composition': SharedTerms(None, old.sites, compounds)}, review


def restore_predictions(rows, terms):
    """Reconstruct normalized output and separate core edits from injected attributes."""
    renamed, restored, changes = [], [], Counter()
    for row in rows:
        names, final = [], []
        for raw in row['event']:
            e = deepcopy(raw)
            e['core_name'] = terms.canonicalize(e['core_name'])
            terms.normalize_event(e)
            changes['renamed'] += int(e['core_name'] != raw['core_name'])
            for field in ('anatomy_list', 'character'):
                changes['added_' + field] += len(e[field]) - len(raw[field])
            names.append(dict(raw, core_name=e['core_name']))
            final.append(e)
        renamed.append(dict(row, event=names))
        restored.append(dict(row, event=final))
    return renamed, restored, dict(changes)

"""Auditable field-specific concept-to-surface mappings for v4."""
import json
import unicodedata
from pathlib import Path


FIELDS = ('core_name', 'anatomy_list', 'character')


def norm_key(value):
    return ''.join(unicodedata.normalize('NFKC', value).lower().split())


class TermNormalizer:
    """Map observed strings to canonical labels using field-specific vocabularies.

    The loader also accepts the flat ``core -> aliases`` format used by v1-v3.
    A collision is deliberately left unchanged instead of arbitrarily choosing a
    concept. Only ``verified`` mappings are active in the v4 JSON format.
    """

    def __init__(self, mapping=None):
        mapping = mapping or {}
        if 'verified' in mapping:
            mapping = mapping['verified']
        elif any(k in mapping for k in FIELDS):
            pass
        elif mapping and not all(isinstance(v, list) for v in mapping.values()):
            raise ValueError('术语文件须为按字段分组的 verified 词表')
        if not any(k in mapping for k in FIELDS):
            mapping = {'core_name': mapping}
        self.maps = {}
        self.reverse = {}
        for field in FIELDS:
            entries = mapping.get(field, {})
            if not isinstance(entries, dict):
                raise ValueError(f'{field} 须为规范术语到别名列表的映射')
            reverse = {}
            clean = {}
            for canonical, aliases in entries.items():
                if not isinstance(canonical, str) or not canonical.strip():
                    raise ValueError('规范术语不得为空')
                if not isinstance(aliases, list) or not all(isinstance(x, str) and x.strip() for x in aliases):
                    raise ValueError(f'{field}/{canonical} 的 aliases 须为非空字符串列表')
                canonical = canonical.strip()
                unique, seen = [], {norm_key(canonical)}
                for alias in aliases:
                    alias = alias.strip()
                    key = norm_key(alias)
                    if key and key not in seen:
                        seen.add(key)
                        unique.append(alias)
                        reverse.setdefault(key, set()).add(canonical)
                clean[canonical] = unique
                reverse.setdefault(norm_key(canonical), set()).add(canonical)
            self.maps[field] = clean
            self.reverse[field] = {k: tuple(sorted(v)) for k, v in reverse.items()}

    @classmethod
    def load(cls, path=None):
        if path is None:
            return cls()
        path = Path(path)
        raw = json.loads(path.read_text(encoding='utf-8-sig'))
        if not isinstance(raw, dict):
            raise ValueError('术语文件须为 JSON 对象')
        return cls(raw)

    def terms(self, canonical, field='core_name'):
        if field not in FIELDS:
            raise ValueError(f'未知字段 {field}')
        return (canonical, *self.maps[field].get(canonical, ()))

    def canonicalize(self, surface, field='core_name'):
        if field not in FIELDS:
            raise ValueError(f'未知字段 {field}')
        concepts = self.reverse[field].get(norm_key(surface), ())
        return concepts[0] if len(concepts) == 1 else surface.strip()

    def as_json(self):
        return {field: {k: list(v) for k, v in sorted(self.maps[field].items())}
                for field in FIELDS}

    def summary(self):
        return {'canonical_names': {f: len(self.maps[f]) for f in FIELDS},
                'alias_forms': {f: sum(len(v) for v in self.maps[f].values()) for f in FIELDS},
                'active': any(self.maps[f] for f in FIELDS)}

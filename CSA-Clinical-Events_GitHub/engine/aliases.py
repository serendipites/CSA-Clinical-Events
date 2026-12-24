"""Explicit alias support for ICD-normalized core names."""
import json
import unicodedata
from pathlib import Path


def alias_key(value):
    return ''.join(unicodedata.normalize('NFKC', value).lower().split())


class CoreAliasIndex:
    def __init__(self, mapping=None):
        self.mapping = {}
        for canonical, values in (mapping or {}).items():
            if not isinstance(canonical, str) or not canonical.strip():
                raise ValueError('别名词表的规范 core_name 必须是非空字符串')
            canonical = canonical.strip()
            if isinstance(values, dict):
                values = values.get('aliases')
            if not isinstance(values, list) or not all(isinstance(x, str) and x.strip() for x in values):
                raise ValueError(f'规范名 {canonical!r} 的 aliases 必须是字符串列表')
            unique = []
            seen = {alias_key(canonical)}
            for value in values:
                value = value.strip()
                key = alias_key(value)
                if key and key not in seen:
                    unique.append(value)
                    seen.add(key)
            self.mapping[canonical] = tuple(unique)

        reverse = {}
        direct = {}
        for canonical, values in self.mapping.items():
            direct.setdefault(alias_key(canonical), set()).add(canonical)
            for value in (canonical, *values):
                reverse.setdefault(alias_key(value), set()).add(canonical)
        self.reverse = {key: tuple(sorted(values)) for key, values in reverse.items()}
        self.direct = {key: tuple(sorted(values)) for key, values in direct.items()}

    @classmethod
    def load(cls, path=None):
        if path is None:
            return cls()
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f'别名词表不存在：{path}')
        raw = json.loads(path.read_text(encoding='utf-8-sig'))
        if not isinstance(raw, dict):
            raise ValueError('别名文件须为 JSON 对象，格式为规范 core_name 到 aliases 列表的映射')
        return cls(raw)

    def terms(self, canonical):
        return (canonical, *self.mapping.get(canonical, ()))

    def canonicalize(self, surface):
        key = alias_key(surface)
        direct = self.direct.get(key, ())
        if len(direct) == 1:
            return direct[0]
        matches = self.reverse.get(key, ())
        return matches[0] if len(matches) == 1 else surface.strip()

    def as_json(self):
        return {key: list(values) for key, values in sorted(self.mapping.items())}

    def summary(self):
        aliases = {alias_key(value) for values in self.mapping.values() for value in values}
        ambiguous = sum(len(values) > 1 for values in self.reverse.values())
        return {'canonical_names': len(self.mapping), 'alias_forms': len(aliases),
                'ambiguous_forms': ambiguous}


EMPTY_ALIASES = CoreAliasIndex()

"""V5 only. The archived data and training programs are never edited."""

from collections import Counter

from normalizer_v4 import TermNormalizer


class Terms(TermNormalizer):
    """Train-only compositional normalization, restricted to supported anatomy strings."""

    def __init__(self, mapping=None, sites=()):
        super().__init__(mapping)
        self.sites = frozenset(sites)

    @classmethod
    def fit(cls, rows, dictionary, min_docs=2):
        support, conflicting = Counter(), set()
        for row in rows:
            seen = set()
            for event in row["event"]:
                name, sites = event["core_name"], event["anatomy_list"]
                conflicting.add(name)
                if name == "疼痛" and name not in row["text"] and len(sites) == 1:
                    site = sites[0].strip()
                    if site and site + "痛" in row["text"]:
                        seen.add(site)
            support.update(seen)
        sites = sorted(s for s, n in support.items() if n >= min_docs and s + "痛" not in conflicting)
        dictionary = TermNormalizer.load(dictionary)
        # Drop ambiguous aliases on the training side too, mirroring decoding.
        safe = {
            field: {
                name: [a for a in forms if dictionary.canonicalize(a, field) == name]
                for name, forms in entries.items()
            }
            for field, entries in dictionary.as_json().items()
        }
        return cls(safe, sites)

    def align_rows(self, rows):
        # Rewrite the training copy only. Avoid an overlapping shorter match for another site.
        changed, result = 0, []
        for row in rows:
            events = []
            text = row["text"]
            for e in row["event"]:
                sites = e["anatomy_list"]
                if e["core_name"] == "疼痛" and "疼痛" not in text and len(sites) == 1:
                    site = sites[0].strip()
                    if site in self.sites and site + "痛" in text:
                        e = dict(e, core_name=site + "痛")
                        changed += 1
                events.append(e)
            result.append(dict(row, event=events))
        return result, changed

    def normalize_event(self, event):
        name = event["core_name"]
        if name.endswith("痛") and name[:-1] in self.sites:
            # A compound implies a site. Never discard an existing predicted site.
            site = name[:-1]
            event["core_name"] = "疼痛"
            if site not in event["anatomy_list"]:
                event["anatomy_list"].append(site)
        return event

    def export(self):
        return {"verified": self.as_json(), "sites": sorted(self.sites)}


def records(window, cores, attrs, states, pairs, terms):
    from decode_v4 import event_records
    for key, margin, event in event_records(window, cores, attrs, states, pairs, terms):
        yield key, margin, terms.normalize_event(event)


def inputs(rows):
    return [{"text": r["text"]} for r in rows]

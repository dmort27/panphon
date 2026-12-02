import os.path
from importlib.resources import files

import yaml

from panphon import _panphon, permissive


class Collapser(object):
    """Collapse IPA segments into broad classes defined by a YAML table."""

    def __init__(
            self, tablename: str = 'dolgopolsky_prime.yml', feature_set: str = 'spe+',
            feature_model: str = 'strict'
    ) -> None:
        """Construct a Collapser.

        Args:
            tablename (str): name of a YAML file in `panphon/data` listing
                rules, each with a feature `def` and a `label`
            feature_set (str): feature system to be used by `FeatureTable`
            feature_model (str): 'strict' or 'permissive' feature model
        """
        fm = {'strict': _panphon.FeatureTable,
              'permissive': permissive.PermissiveFeatureTable}
        self.fm = fm[feature_model](system=feature_set)
        self.rules = self._load_table(tablename)

    def _load_table(self, tablename: str) -> list[tuple[set[tuple[str, str]], str]]:
        fn = os.path.join('data', tablename)
        with files('panphon').joinpath(fn).open('r', encoding='utf-8') as f:
            rules = []
            table = yaml.load(f.read(), Loader=yaml.FullLoader)
            for rule in table:
                rules.append((_panphon.fts(rule['def']), rule['label']))
        return rules

    def collapse(self, s: str) -> str:
        """Replace each segment of `s` with the label of the first matching rule.

        Segments matching no rule are dropped.

        Args:
            s (str): IPA string

        Returns:
            str: concatenation of the labels of the segments of `s`
        """
        segs = []
        for seg in self.fm.seg_regex.findall(s):
            fts = self.fm.fts(seg)
            for mask, label in self.rules:
                if self.fm.match(mask, fts):
                    segs.append(label)
                    break
        return ''.join(segs)

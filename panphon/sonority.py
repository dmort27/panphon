
from __future__ import annotations

from collections.abc import Iterable
from typing import cast

from . import _panphon
from . import permissive

from ._panphon import fts
from .feature_systems import DEFAULT_SYSTEM


class BoolTree(object):
    """Simple decision tree specialized for sonority classes"""
    def __init__(
        self,
        test: bool | None = None,
        t_node: BoolTree | int | None = None,
        f_node: BoolTree | int | None = None,
    ) -> None:
        """Construct a BoolTree object

        Args:
            test (bool | None): test for whether to traverse the true-node or
                         the false-node (`BoolTree.t_node` or
                         `BoolTree.f_node`)
            t_node (BoolTree | int | None): node to follow if test is `True`
            f_node (BoolTree | int | None): node to follow if test is `False`
        """
        self.test = test
        self.t_node = t_node
        self.f_node = f_node

    def get_value(self) -> int | None:
        """Traverse the tree according to the node tests and return the leaf.

        Returns:
            int | None: the value of the leaf reached by following
                `t_node` when `test` is truthy and `f_node` otherwise
        """
        if self.test:
            if isinstance(self.t_node, BoolTree):
                return self.t_node.get_value()
            else:
                return self.t_node
        else:
            if isinstance(self.f_node, BoolTree):
                return self.f_node.get_value()
            else:
                return self.f_node


class Sonority(object):
    """Determine the sonority of a segment"""
    def __init__(self, feature_set: str = 'spe+', feature_model: str = 'strict') -> None:
        """Construct a Sonority object

        Args:
            feature_set (str): feature system to be used by `FeatureTable`;
                only 'panphon' (alias 'spe+') is supported because sonority
                classes are defined in terms of PanPhon's features
            feature_model (str): 'strict' or 'permissive' feature model
        """
        fm = {'strict': _panphon.FeatureTable,
              'permissive': permissive.PermissiveFeatureTable}
        self.fm = fm[feature_model](system=feature_set)
        if self.fm.system.name != DEFAULT_SYSTEM:
            raise ValueError(
                f"Sonority supports only the '{DEFAULT_SYSTEM}' feature system, "
                f"not '{self.fm.system.name}'."
            )

    def sonority_from_fts(self, seg: Iterable[tuple[str, str]]) -> int:
        """Given a segment as features, returns the sonority on a scale of 1
           to 9.

        Args:
            seg (Iterable[tuple[str, str]]): collection of (value, feature)
                        pairs representing a segment (vowel or consonant)

        Returns:
           int: sonority of `seg` between 1 and 9
        """

        def match(m: str) -> bool:
            """Check whether `seg` has the features in `m`.

            Args:
                m (str): feature specification such as '+son'

            Returns:
                bool: True if every feature in `m` is in `seg`
            """
            return self.fm.match(fts(m), seg)

        minusHi = BoolTree(match('-hi'), 9, 8)
        minusNas = BoolTree(match('-nas'), 6, 5)
        plusVoi1 = BoolTree(match('+voi'), 4, 3)
        plusVoi2 = BoolTree(match('+voi'), 2, 1)
        plusCont = BoolTree(match('+cont'), plusVoi1, plusVoi2)
        plusSon = BoolTree(match('+son'), minusNas, plusCont)
        minusCons = BoolTree(match('-cons'), 7, plusSon)
        plusSyl = BoolTree(match('+syl'), minusHi, minusCons)
        return cast(int, plusSyl.get_value())

    def sonority(self, seg: str) -> int:
        """Given a segment as a Unicode IPA string, returns the sonority on
           a scale of 1 to 9.

        Args:
            seg (str): IPA consonant or vowel

        Returns:
           int: sonority of `seg` between 1 and 9
        """
        return self.sonority_from_fts(self.fm.fts(seg))

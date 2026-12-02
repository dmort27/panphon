#!/usr/bin/env python

import argparse
import copy
from collections.abc import Collection, Iterable
from typing import cast

import yaml

import csv

from panphon.feature_systems import validate_feature_names


class Segment(object):
    """Class modeling phonological segment."""

    def __init__(self, form: str, features: dict[str, str]) -> None:
        """Construct Segment object.

        Args:
            form (str): the segment as ipa
            features (dict[str, str]): the segment's feature values, keyed
                by feature name
        """
        self.form = form
        self.features = features

    def __repr__(self) -> str:
        """Output string representation of Segment."""
        return 'Segment("{}", {})'.format(self.form, repr(self.features))

    def feature_vector(self, feature_names: Iterable[str]) -> list[str]:
        """Return feature vector for segment.

        Args:
            feature_names (Iterable[str]): ordered names of features

        Returns:
            list[str]: feature values
        """
        return [self.features[ft] for ft in feature_names]


class Diacritic(object):
    """An object encapsulating a diacritic's properties."""

    def __init__(
        self,
        marker: str,
        position: str,
        conditions: list[dict[str, str]],
        exclude: list[str],
        content: dict[str, str],
    ) -> None:
        """Construct a diacritic object.

        Args:
            marker (str): the string form of the diacritic
            position (str): 'pre' or 'post', determining whether the diacritic
                            attaches before or after the base
            conditions (list[dict[str, str]]): alternative feature
                               specifications on which application of
                               diacritic is conditional
            exclude (list[str]): segment forms to which the diacritic will
                            not be applied
            content (dict[str, str]): feature specification that will override
                            existing feature specifications when diacritics
                            is applied
        """
        self.marker = marker
        assert position in ["pre", "post"]
        self.position = position
        self.exclude = exclude
        self.conditions = conditions
        self.content = content

    def match(self, segment: Segment) -> bool:
        """Check whether the diacritic can apply to a segment.

        Args:
            segment (Segment): candidate base segment

        Returns:
            bool: True if `segment` is not excluded and its features include
                at least one non-empty condition
        """
        if segment.form not in self.exclude:
            for condition in self.conditions:
                # Skip empty conditions - they should not match all segments
                if not condition:
                    continue
                if set(condition.items()) <= set(segment.features.items()):
                    return True
            return False
        else:
            return False

    def apply(self, segment: Segment) -> Segment | None:
        """Apply the diacritic to a segment.

        Args:
            segment (Segment): base segment; it is not modified

        Returns:
            Segment | None: a new segment with the marker attached and the
                content features overridden, or None if the diacritic does
                not match `segment`
        """
        if self.match(segment):
            new_seg = copy.deepcopy(segment)
            for k, v in self.content.items():
                new_seg.features[k] = v
            if self.position == "post":
                new_seg.form = "{}{}".format(new_seg.form, self.marker)
            else:
                new_seg.form = "{}{}".format(self.marker, new_seg.form)
            return new_seg
        else:
            return None


class Combination(object):
    """A sequence of diacritics applied together."""

    def __init__(
        self, diacritics: dict[str, Diacritic], name: str, sequence: Iterable[str]
    ) -> None:
        """Construct a combination of diacritics.

        Args:
            diacritics (dict[str, Diacritic]): all diacritics, by name
            name (str): name of the combination
            sequence (Iterable[str]): names of the diacritics to apply, in
                order
        """
        self.name = name
        self.sequence = [diacritics[d] for d in sequence]

    def apply(self, segment: Segment) -> Segment | None:
        """Apply every diacritic in the combination to a segment, in order.

        Args:
            segment (Segment): base segment; it is not modified

        Returns:
            Segment | None: the resulting segment, or None if any diacritic
                in the sequence fails to match
        """
        new_seg = copy.deepcopy(segment)
        for dia in self.sequence:
            if dia.match(new_seg):
                new_seg = cast(Segment, dia.apply(new_seg))
            else:
                return None
        return new_seg


def read_ipa_bases(ipa_bases: str) -> list[Segment]:
    """Read base segments from a CSV file.

    Args:
        ipa_bases (str): path to a CSV file with an `ipa` column followed by
            one column per feature

    Returns:
        list[Segment]: the base segments, in file order
    """
    segments = []
    with open(ipa_bases, "r", encoding="utf-8") as f:
        dictreader = csv.DictReader(f)
        for record in dictreader:
            form = record["ipa"]
            features = {k: v for k, v in record.items() if k != "ipa"}
            segments.append(Segment(form, features))
    return segments


def parse_dia_defs(
    dia_defs: str, names: Collection[str] | None = None
) -> tuple[dict[str, Diacritic], list[Combination]]:
    """Read diacritic and combination definitions from a YAML file.

    Args:
        dia_defs (str): path to the YAML file
        names (Collection[str] | None): if given, the feature names that the
                              conditions and content of diacritics may use

    Returns:
        tuple[dict[str, Diacritic], list[Combination]]: dict of `Diacritic`s
            by name and list of `Combination`s
    """
    with open(dia_defs, "r", encoding="utf-8") as f:
        defs = yaml.load(f.read(), Loader=yaml.FullLoader)
    diacritics = {}
    for dia in defs["diacritics"]:
        if names is not None:
            used = [*dia["content"], *(k for c in dia["conditions"] for k in c)]
            validate_feature_names(used, names, f"Diacritic '{dia['name']}'")
        if "exclude" in dia:
            exclude = dia["exclude"]
        else:
            exclude = []
        diacritics[dia["name"]] = Diacritic(
            dia["marker"], dia["position"], dia["conditions"], exclude, dia["content"]
        )
    combinations = []
    for comb in defs["combinations"]:
        combinations.append(Combination(diacritics, comb["name"], comb["combines"]))
    return diacritics, combinations


def sort_all_segments(
    sort_order: str, all_segments: Iterable[Segment], names: Collection[str] | None = None
) -> list[Segment]:
    """Sort segments by the features listed in a YAML sort-order file.

    Args:
        sort_order (str): path to the YAML file
        all_segments (Iterable[Segment]): `Segment`s to sort
        names (Collection[str] | None): if given, the feature names that the
                              sort order may use

    Returns:
        list[Segment]: the sorted segments
    """
    all_segments_list = list(all_segments)
    with open(sort_order, "r", encoding="utf-8") as f:
        field_order = yaml.load(f.read(), Loader=yaml.FullLoader)
    if names is not None:
        validate_feature_names(
            (field["name"] for field in field_order), names, f"Sort order {sort_order}"
        )
    for field in reversed(field_order):
        all_segments_list.sort(
            key=lambda seg: seg.features[field["name"]], reverse=field["reverse"]
        )
    return all_segments_list


def write_ipa_all(
    ipa_bases: str, ipa_all: str, all_segments: Iterable[Segment], sort_order: str
) -> None:
    """Sort segments and write them to a CSV file.

    Args:
        ipa_bases (str): path to the bases CSV file, whose header supplies
            the output columns
        ipa_all (str): path of the CSV file to write
        all_segments (Iterable[Segment]): segments to write
        sort_order (str): path to the YAML sort-order file
    """
    with open(ipa_bases, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        fieldnames = next(reader)
    with open(ipa_all, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        all_segments_list = sort_all_segments(sort_order, all_segments, fieldnames[1:])
        for segment in all_segments_list:
            fields = copy.copy(segment.features)
            fields["ipa"] = segment.form
            writer.writerow(fields)


def main(ipa_bases: str, ipa_all: str, dia_defs: str, sort_order: str) -> None:
    """Generate all segments from bases and diacritics and write them out.

    Args:
        ipa_bases (str): path to the bases CSV file
        ipa_all (str): path of the CSV file to write
        dia_defs (str): path to the YAML diacritic definitions
        sort_order (str): path to the YAML sort-order file
    """
    segments = read_ipa_bases(ipa_bases)
    diacritics, combinations = parse_dia_defs(dia_defs, list(segments[0].features))
    all_segments = set(segments)
    for diacritic in diacritics.values():
        for segment in segments:
            new_seg = diacritic.apply(segment)
            if new_seg is not None:
                all_segments.add(new_seg)
    for combination in combinations:
        for segment in segments:
            new_seg = combination.apply(segment)
            if new_seg is not None:
                all_segments.add(new_seg)
    write_ipa_all(ipa_bases, ipa_all, all_segments, sort_order)


def cli_main() -> None:
    """Entry point for the generate_ipa_all script."""
    parser = argparse.ArgumentParser()
    parser.add_argument("bases", help="File containing IPA bases (ipa_bases.csv)")
    parser.add_argument(
        "all", help="File to which all IPA segments is to be written (ipa_all.csv)"
    )
    parser.add_argument(
        "-d",
        "--dia",
        required=True,
        help="Diacritic definition file (default=diacritic_definitions.yml)",
    )
    parser.add_argument(
        "-s", "--sort-order", required=True, help="File definiting sort order."
    )
    args = parser.parse_args()
    main(args.bases, args.all, args.dia, args.sort_order)


if __name__ == "__main__":
    cli_main()

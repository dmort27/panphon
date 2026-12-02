
import regex as re
import csv
import os.path
from importlib.resources import files
from typing import Any


class XSampa(object):
    """Convert X-SAMPA transcriptions to IPA."""

    def __init__(self, delimiter: str = ' ') -> None:
        """Construct an XSampa converter.

        Args:
            delimiter (str): string separating segments in X-SAMPA input
        """
        self.delimiter = delimiter
        self.xs_regex, self.xs2ipa = self.read_xsampa_table()

    def read_xsampa_table(self) -> tuple[Any, dict[str, str]]:
        """Read the IPA/X-SAMPA correspondence table shipped with panphon.

        Returns:
            tuple[Any, dict[str, str]]: a compiled `regex` pattern matching
                any X-SAMPA symbol (longest first) and a dict mapping
                X-SAMPA symbols to IPA
        """
        # Holds a str path, then the Traversable for it.
        filename: Any = os.path.join('data', 'ipa-xsampa.csv')
        filename = files('panphon').joinpath(filename)
        with filename.open('r', encoding='utf-8') as f:
            xs2ipa = {x[1]: x[0] for x in csv.reader(f)}
        xs = sorted(xs2ipa.keys(), key=len, reverse=True)
        xs_regex = re.compile('|'.join(list(map(re.escape, xs))))
        return xs_regex, xs2ipa

    def convert(self, xsampa: str) -> str:
        """Convert an X-SAMPA string to IPA.

        Unrecognized characters are skipped.

        Args:
            xsampa (str): X-SAMPA transcription with segments separated by
                `self.delimiter`

        Returns:
            str: the corresponding IPA string (delimiters removed)
        """
        def seg2ipa(seg: str) -> str:
            """Convert one delimited X-SAMPA chunk to IPA.

            Args:
                seg (str): X-SAMPA chunk

            Returns:
                str: IPA for the recognized symbols in `seg`
            """
            ipa = []
            while seg:
                match = self.xs_regex.match(seg)
                if match:
                    ipa.append(self.xs2ipa[match.group(0)])
                    seg = seg[len(match.group(0)):]
                else:
                    seg = seg[1:]
            return ''.join(ipa)
        ipasegs = list(map(seg2ipa, xsampa.split(self.delimiter)))
        return ''.join(ipasegs)

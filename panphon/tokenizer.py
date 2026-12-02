import unicodedata
from importlib import resources
import pandas as pd
import marisa_trie  # type: ignore


class Tokenizer:
    """Tokenize strings into sequences of phonemes."""
    def __init__(self, ipa_file: str = 'ipa_all.csv') -> None:
        """Construct a Tokenizer from an IPA segment table.

        Args:
            ipa_file (str): name of a CSV file in `panphon.data` whose `ipa`
                column lists the phonemes to recognize
        """
        with resources.files("panphon.data").joinpath(ipa_file).open("r", encoding='utf-8') as f:
            self.df = pd.read_csv(f)
        self.phonemes = list(self.df['ipa'])
        self.phonemes_bytes = [(p.encode('utf-8'), ) for p in self.df['ipa']]
        self.pairs = list(zip(self.phonemes, self.phonemes_bytes))
        # print(f'self.pairs = {self.pairs[:10]} ... {self.pairs[-10:]}')
        self.trie = marisa_trie.RecordTrie('@s', self.pairs)

    def prefixes(self, s: str) -> list[str]:
        """Return all prefixes of s that are in the trie.

        Args:
            s (str): string whose prefixes are looked up

        Returns:
            list[str]: the prefixes of `s` that are known phonemes
        """
        return self.trie.prefixes(s)

    def longest_prefix(self, s: str) -> str:
        """Return the longest prefix of s that is in the trie.

        Args:
            s (str): string whose prefixes are looked up

        Returns:
            str: the longest prefix of `s` that is a known phoneme, or the
                empty string if there is none
        """
        prefixes = self.prefixes(s)
        if not prefixes:
            return ''
        else:
            return sorted(prefixes, key=len)[-1]

    def tokenize(self, ipa: str) -> list[str]:
        """Convert IPA string into a sequence of phoneme tokens

        Args:
            ipa (str): An IPA string as unicode

        Returns:
            list[str]: a list of strings corresponding to phonemes

            Non-IPA segments are skipped.
        """
        tokens: list[str] = []
        ipa = unicodedata.normalize('NFD', ipa)
        while ipa:
            token = self.longest_prefix(ipa)
            if token:
                tokens.append(token)
                ipa = ipa[len(token):]
            else:
                ipa = ipa[1:]
        return tokens
from __future__ import annotations

import pickle


class TrieNode:
    """Node of a character trie; the root node represents the whole trie."""

    def __init__(self) -> None:
        self.children: dict[str, TrieNode] = {}
        self.is_end_of_word = False
        self.value: str | None = None

    def insert(self, word: str) -> None:
        """Insert a word into the trie rooted at this node.

        Args:
            word (str): word to insert; the final node stores it as its value
        """
        node = self
        for ch in word:
            if ch not in node.children:
                node.children[ch] = TrieNode()
            node = node.children[ch]
        node.is_end_of_word = True
        node.value = word

    def serialize(self, file_path: str) -> None:
        """Pickle the trie rooted at this node to a file.

        Args:
            file_path (str): path of the file to write
        """
        with open(file_path, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def deserialize(file_path: str) -> TrieNode:
        """Load a trie previously written with `TrieNode.serialize`.

        Args:
            file_path (str): path of the pickle file to read

        Returns:
            TrieNode: the root node of the unpickled trie
        """
        with open(file_path, 'rb') as f:
            return pickle.load(f)
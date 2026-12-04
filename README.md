# PanPhon

PanPhon is a database of segments in the International Phonetic Alphabet (IPA) and their equivalents in terms of (articulatory) phonological features, together with a Python library for working with it. With PanPhon you can:

* look up the **feature vector** of an IPA segment or word ([`FeatureTable`](#looking-up-features-featuretable));
* compute the **feature error rate** (FER, also known as the phonetic feature error rate, PFER) and phoneme error rate between hypotheses and references ([quick start](#quick-start-computing-feature-error-rate));
* compute **feature-based edit distances** between IPA strings ([`Distance`](#distance-measures-panphondistance));
* choose between PanPhon's own feature system and the features of **PHOIBLE** ([feature systems](#feature-systems-panphon-and-phoible));
* **match natural classes and feature patterns** against segments and words;
* **tokenize** IPA strings and **validate** IPA text.

## Citing PanPhon

If you use PanPhon in research, please cite the [following paper](https://www.aclweb.org/anthology/C/C16/C16-1328.pdf):

David R. Mortensen, Patrick Littell, Akash Bharadwaj, Kartik Goyal, Chris Dyer, Lori Levin (2016). "PanPhon: A Resource for Mapping IPA Segments to Articulatory Feature Vectors." *Proceedings of COLING 2016, the 26th International Conference on Computational Linguistics: Technical Papers*, pages 3475–3484, Osaka, Japan, December 11-17 2016.

Or in BibTeX:

```
@inproceedings{Mortensen-et-al:2016,
  author    = {David R. Mortensen and
               Patrick Littell and
               Akash Bharadwaj and
               Kartik Goyal and
               Chris Dyer and
               Lori S. Levin},
  title     = {PanPhon: {A} Resource for Mapping {IPA} Segments to Articulatory Feature Vectors},
  booktitle = {Proceedings of {COLING} 2016, the 26th International Conference on Computational Linguistics: Technical Papers},
  pages     = {3475--3484},
  publisher = {{ACL}},
  year      = {2016}
}
```

## Contents

* [Installation](#installation)
* [Quick start: computing feature error rate](#quick-start-computing-feature-error-rate)
* [Feature systems: `panphon` and `phoible`](#feature-systems-panphon-and-phoible)
* [Looking up features: `FeatureTable`](#looking-up-features-featuretable)
  * [Segments, words, and validation](#segments-words-and-validation)
  * [Converting words to feature arrays](#converting-words-to-feature-arrays)
  * [Natural classes and pattern matching](#natural-classes-and-pattern-matching)
* [The `Segment` class](#the-segment-class)
* [Distance measures: `panphon.distance`](#distance-measures-panphondistance)
* [Other tools](#other-tools)
* [Command-line tools](#command-line-tools)
* [The feature system and data files](#the-feature-system-and-data-files) (including the [PHOIBLE features](#phoible-features))
* [Configuration and rule files](#configuration-and-rule-files)
* [Testing](#testing)
* [License](#license)

## Installation

PanPhon requires Python 3.10 or later. Install it from PyPI (its dependencies are installed automatically):

```bash
$ pip install panphon
```

To work on the code, install from a clone of the repository instead:

```bash
$ git clone https://github.com/dmort27/panphon.git
$ cd panphon
$ pip install -e .
```

## Quick start: computing feature error rate

The most common use of PanPhon is computing the **feature error rate** (FER) between a list of hypotheses (for example, the output of a grapheme-to-phoneme or speech recognition system) and a list of references, both written in IPA. Where phoneme error rate (PER) counts every mismatched segment as a full error, FER charges only for the articulatory features in which the segments differ, so `b` for `p` is a much smaller error than `a` for `p`.

FER is the same thing as the **phonetic feature error rate** (PFER) found in the literature: both names refer to the feature edit distance between hypotheses and references, normalized by the number of segments in the references. PanPhon's `feature_error_rate` computes it, and the underlying [feature edit distance](#distance-measures-panphondistance) is available for single pairs of strings as `feature_edit_distance`.

```python
>>> import panphon.distance
>>> dst = panphon.distance.Distance()
>>> hyp = ["bat", "dɔk"]    # hypotheses (e.g. system output)
>>> ref = ["pat", "dɔɡ"]    # references (e.g. gold standard)
>>> round(dst.feature_error_rate(hyp, ref), 4)
0.0139
>>> round(dst.phoneme_error_rate(hyp, ref), 4)
0.3333
```

In this example both pairs differ by a single substitution (`b`/`p` and `k`/`ɡ`), and in each case the two segments differ only in the feature `voi` (voicing). Under PER each of the two substitutions is a whole error, so the error rate is 2/6. Under FER each costs one feature out of 24 (1/24; PanPhon's own feature system has 24 features), so the error rate is (2/24)/6.

How the number is computed:

* `feature_error_rate(hyp, ref)` takes two parallel lists of IPA strings. The `i`th hypothesis is compared with the `i`th reference, so the lists should have the same length.
* The cost of each pair is its [feature edit distance](#distance-measures-panphondistance), the minimum cost of editing the hypothesis into the reference. A substitution costs the fraction of features that differ; a feature that is unspecified (`0`) in one segment and specified in the other counts half as much as a `+`/`-` difference. Inserting or deleting a segment costs nearly 1 (a little less for segments with unspecified features).
* The costs are summed over all pairs and divided by the **total number of segments in the references**, so FER is a corpus-level (micro-averaged) rate. To get the rate for a single pair, pass one-item lists: `dst.feature_error_rate([h], [r])`.
* If either list is empty, the result is `0.0`.

If you want the raw distance for a single pair rather than a rate, use `feature_edit_distance`:

```python
>>> round(dst.feature_edit_distance("bat", "pat"), 4)    # one feature of 24
0.0417
>>> round(dst.feature_edit_distance("pa", "pat"), 3)     # insertion of a whole segment
0.896
```

A few things to keep in mind when evaluating real data:

* **Segmentation follows the IPA.** PanPhon divides strings into segments that include their diacritics (`tʰ` and `t͡ʃ` are one segment each; `ɑʊ` is two). Tone letters (`˥ ˧ ˩`) are segments too, and count in the denominator.
* **Unknown characters are skipped.** Characters that are not part of a known IPA segment (spaces, punctuation, a stray `?`) are silently dropped, from the hypotheses and the references alike. Check your data with `FeatureTable().validate_word(word)`, which returns `False` if a word contains anything that is not a valid segment (see [below](#segments-words-and-validation)).
* **Some segments share feature vectors.** For example, central vowels are deliberately given the same features as neighboring front or back vowels (see [Central vowels](#central-vowels)), so substituting `ʉ` for `y` costs nothing.
* **Input must be IPA** for `feature_error_rate`. Other distance functions (such as `feature_edit_distance`) accept X-SAMPA if you pass `xsampa=True`.
* **The feature system matters.** By default the features are PanPhon's own. To compute FER over PHOIBLE's features instead, construct the `Distance` object with `system="phoible"` (see [below](#feature-systems-panphon-and-phoible)).

## Feature systems: `panphon` and `phoible`

PanPhon can describe segments with more than one phonological feature system. The system is chosen with the optional `system` argument of `FeatureTable` and `Distance`:

| `system` | Features | Data | License |
| --- | --- | --- | --- |
| `"panphon"` (default) | PanPhon's own 24 features, based on Chomsky & Halle (1968) and Odden (see [below](#ipa-character-databases-ipa_basescsv-and-ipa_allcsv)) | `ipa_all.csv`, distributed with PanPhon | MIT |
| `"phoible"` | The 37 features of [PHOIBLE 2.0](https://phoible.org/) (see [below](#phoible-features)) | **downloaded on first use** | CC BY-SA 3.0 |

```python
import panphon
import panphon.distance

ft = panphon.FeatureTable()                          # PanPhon's features (the default)
ft = panphon.FeatureTable(system="phoible")          # PHOIBLE's features
dst = panphon.distance.Distance(system="phoible")    # feature-based distances over PHOIBLE's features

ft.names[:5]    # ['tone', 'stress', 'syllabic', 'short', 'long']
len(ft.names)   # 37
```

Everything that depends on the features (feature vectors, `Segment` objects, feature edit distance, feature error rate, and so on) then uses the selected system. Note that the two systems have different features, so the number and names of features differ (24 for `panphon`, 37 for `phoible`), and feature vectors from different systems cannot be compared with each other.

### Downloading PHOIBLE on first use

Because PHOIBLE is released under a CC BY-SA license, it cannot be distributed with PanPhon (which is released under the MIT license). **PanPhon therefore downloads PHOIBLE the first time `system="phoible"` is used**, so an internet connection is needed on first use:

1. PanPhon downloads the PHOIBLE 2.0.1 CLDF release from [Zenodo](https://zenodo.org/records/2677911).
2. It converts the release's `parameters.csv` to the structure of `ipa_all.csv`, and saves the result as `panphon/data/phoible_ipa_all.csv`, in PanPhon's data directory (which therefore needs to be writable).
3. From then on, the saved file is used and no network access is needed.

The conversion drops segments written as alternatives (e.g. `n̪|n`) and segments with unspecified (`N`) feature values, reduces contour values of complex segments (e.g. `-,+` for *high* in a diphthong) to `0` unless all of their parts agree, and normalizes segments to Unicode NFD, as for `ipa_all.csv`.

**If you use PHOIBLE in published research, please cite it.** PanPhon issues a `panphon.feature_systems.CitationReminder` warning with the citation whenever PHOIBLE data are loaded. You can silence it with `warnings.filterwarnings("ignore", category=CitationReminder)`.

```
@book{phoible,
  address   = {Jena},
  editor    = {Steven Moran and Daniel McCloy},
  publisher = {Max Planck Institute for the Science of Human History},
  title     = {PHOIBLE 2.0},
  url       = {https://phoible.org/},
  year      = {2019}
}
```

### Differences between the systems

* **Weights.** Each system has its own feature weights for [weighted feature edit distance](#distance-measures-panphondistance): `feature_weights.csv` for `panphon` and `phoible_feature_weights.csv` for `phoible`. Weights are matched to features by name. The PHOIBLE weights are currently uniform (all 1), so `weighted_feature_edit_distance` treats all PHOIBLE features alike.
* **PanPhon-only functionality.** Some functionality is defined in terms of PanPhon's own features and is available only with `system="panphon"`: the `permissive` feature model, `Sonority`, and the Dolgopolsky-class methods (such as `Distance.dolgo_prime_distance`). Asking for the `permissive` model or a Dolgopolsky-class method with `system="phoible"` raises a `ValueError`. (`panphonvec` always uses PanPhon's own features.)
* **Other systems.** Further feature systems can be added by registering a `panphon.feature_systems.FeatureSystem` with `register_feature_system`, or by passing a `FeatureSystem` instance directly as `system`. (`feature_set` is a deprecated alias of `system`.)

## Looking up features: `FeatureTable`

The `FeatureTable` class provides a straightforward API for accessing the segment-feature relationships encoded in the IPA database (`panphon/data/ipa_all.csv`, which is generated from `ipa_bases.csv` and `diacritic_definitions.yml`; see [Data files](#the-feature-system-and-data-files)). It is the foundation of the rest of the library. By default it uses PanPhon's own feature system; pass `system="phoible"` to use [PHOIBLE's features](#feature-systems-panphon-and-phoible) instead. The examples in this section use the default system.

Note that this API uses faster, more rational, data structures (see the [`Segment` class](#the-segment-class)). The old API is still available in the module `_panphon`.

```python
>>> import panphon
>>> ft = panphon.FeatureTable()
>>> ft.names    # the features, in the order used in vectors
['syl', 'son', 'cons', 'cont', 'delrel', 'lat', 'nas', 'strid', 'voi', 'sg', 'cg', 'ant', 'cor', 'distr', 'lab', 'hi', 'lo', 'back', 'round', 'velaric', 'tense', 'long', 'hitone', 'hireg']
>>> ft.fts('ʃ')    # features of a single segment (a Segment object)
<Segment [-syl, -son, +cons, +cont, -delrel, -lat, -nas, +strid, -voi, -sg, -cg, -ant, +cor, +distr, -lab, -hi, -lo, -back, -round, -velaric, 0tense, -long, 0hitone, 0hireg]>
>>> ft.word_fts(u'swit')    # features of each segment in a word
[<Segment [-syl, -son, +cons, +cont, -delrel, -lat, -nas, +strid, -voi, -sg, -cg, +ant, +cor, -distr, -lab, -hi, -lo, 0back, -round, -velaric, 0tense, -long, 0hitone, 0hireg]>, <Segment [-syl, +son, -cons, +cont, -delrel, -lat, -nas, 0strid, +voi, -sg, -cg, -ant, -cor, 0distr, +lab, +hi, -lo, +back, +round, -velaric, 0tense, -long, 0hitone, 0hireg]>, <Segment [+syl, +son, -cons, +cont, 0delrel, -lat, -nas, 0strid, +voi, -sg, -cg, 0ant, -cor, 0distr, -lab, +hi, -lo, -back, -round, -velaric, +tense, -long, 0hitone, 0hireg]>, <Segment [-syl, -son, +cons, -cont, -delrel, -lat, -nas, 0strid, -voi, -sg, -cg, +ant, +cor, -distr, -lab, -hi, -lo, 0back, -round, -velaric, 0tense, -long, 0hitone, 0hireg]>]
>>> ft.word_fts(u'swit')[0].match({'cor': 1})
True
>>> ft.word_fts(u'swit')[0] >= {'cor': 1}
True
>>> ft.word_fts(u'swit')[1] >= {'cor': 1}
False
>>> ft.word_to_vector_list(u'sauɹ', numeric=False)
[['-', '-', '+', '+', '-', '-', '-', '+', '-', '-', '-', '+', '+', '-', '-', '-', '-', '-', '-', '-', '0', '-', '0', '0'], ['+', '+', '-', '+', '-', '-', '-', '0', '+', '-', '-', '0', '-', '0', '-', '-', '+', '-', '-', '-', '+', '-', '0', '0'], ['+', '+', '-', '+', '-', '-', '-', '0', '+', '-', '-', '0', '-', '0', '+', '+', '-', '+', '+', '-', '+', '-', '0', '0'], ['-', '+', '-', '+', '-', '-', '-', '0', '+', '-', '-', '+', '+', '-', '-', '+', '-', '+', '+', '-', '0', '-', '0', '0']]
```

## Feature Systems

PanPhon can represent segments with more than one phonological feature system. The system is chosen with the optional `system` argument of `FeatureTable` (and of `panphon._panphon.FeatureTable` and `panphon.distance.Distance`):

| `system` | Features | Data | License |
| --- | --- | --- | --- |
| `"panphon"` (default) | PanPhon's features, based on Chomsky & Halle (1968) and Odden (see [below](#ipa-character-databases-ipa_basescsv-and-ipa_allcsv)) | `ipa_all.csv`, distributed with PanPhon | MIT |
| `"phoible"` | The features of [PHOIBLE 2.0](https://phoible.org/) (see [below](#phoible-features)) | downloaded on first use | CC BY-SA 3.0 |

```python
>>> import panphon, panphon.distance
>>> ft = panphon.FeatureTable(system="phoible")
>>> ft.names[:5]
['tone', 'stress', 'syllabic', 'short', 'long']
>>> dst = panphon.distance.Distance(system="phoible")
```

Because PHOIBLE is licensed under CC BY-SA, it cannot be distributed with PanPhon. The first time `system="phoible"` is used, PanPhon downloads the PHOIBLE 2.0.1 CLDF release from [Zenodo](https://zenodo.org/records/2677911), converts its `parameters.csv` to the structure of `ipa_all.csv`, and saves the result as `panphon/data/phoible_ipa_all.csv`. After that, the saved file is used and no network access is needed. The conversion:

* drops segments written as alternatives (e.g. `n̪|n`) and segments with unspecified (`N`) feature values;
* reduces contour values of complex segments (e.g. `-,+` for *high* in a diphthong) to `0` unless all their parts agree; and
* normalizes segments to Unicode NFD, as for `ipa_all.csv`.

**If you use PHOIBLE in published research, please cite it.** PanPhon issues a `panphon.feature_systems.CitationReminder` warning with the citation whenever PHOIBLE data are loaded (you can silence it with `warnings.filterwarnings("ignore", category=CitationReminder)`):

```
@book{phoible,
  address   = {Jena},
  editor    = {Steven Moran and Daniel McCloy},
  publisher = {Max Planck Institute for the Science of Human History},
  title     = {PHOIBLE 2.0},
  url       = {https://phoible.org/},
  year      = {2019}
}
```

Each feature system has its own feature weights for weighted distances (`feature_weights.csv` for `panphon`, `phoible_feature_weights.csv` for `phoible`). Weights are matched to features by name. The PHOIBLE weights are currently uniform (all 1). The number and order of features always follow the columns of the system's segment table.

Some functionality is defined in terms of PanPhon's own features and so is available only with `system="panphon"`: `PermissiveFeatureTable` (and `feature_model="permissive"`), `Sonority`, and Dolgopolsky-class methods such as `Distance.dolgo_prime_distance`.

Other feature systems can be added by registering a `panphon.feature_systems.FeatureSystem` with `register_feature_system`, or by passing a `FeatureSystem` instance directly as `system`.

## Summary of Functionality

### Segments, words, and validation

```python
>>> ft.ipa_segs('tʰɑʊ˧˥')    # divide a word into segments
['tʰ', 'ɑ', 'ʊ', '˧', '˥']
>>> ft.seg_known('ʃ'), ft.seg_known('Q')    # is this a segment in the database?
(True, False)
>>> ft.validate_word('pɑt'), ft.validate_word('pɑt?')    # is every character part of a valid segment?
(True, False)
>>> ft.filter_string('pɑt?')    # remove everything that is not a valid segment
'pɑt'
>>> ft.filter_segs(['p', 'Q', 'a'])
['p', 'a']
```

`ipa_segs`, `word_fts`, and the vector functions below silently skip characters that are not part of a known segment, and `ft.fts('Q')` for an unknown segment returns a segment with every feature set to `0`. Use `validate_word` if you need to know whether your data is clean. All of these methods take a `normalize` argument (default `True`) that Unicode-normalizes the input (NFD) first.

### Converting words to feature arrays

The method `word_array` takes a list of feature names and a word and returns a NumPy array in which each row corresponds to a segment in the word and each column to one of the specified features:

```python
>>> ft.word_array(['syl', 'son', 'cont'], u'sɑlti')
array([[-1, -1,  1],
       [ 1,  1,  1],
       [-1,  1,  1],
       [-1, -1, -1],
       [ 1,  1,  1]])
```

To get complete feature vectors, use `word_to_vector_list`. It returns one vector per segment, as strings (`'+'`, `'-'`, `'0'`) or, with `numeric=True`, as integers. It can also take X-SAMPA input (`xsampa=True`):

```python
>>> ft.word_to_vector_list(u'sɑ', numeric=False)
[['-', '-', '+', '+', '-', '-', '-', '+', '-', '-', '-', '+', '+', '-', '-', '-', '-', '0', '-', '-', '0', '-', '0', '0'], ['+', '+', '-', '+', '0', '-', '-', '0', '+', '-', '-', '0', '-', '0', '-', '-', '+', '+', '-', '-', '+', '-', '0', '0']]
>>> ft.word_to_vector_list(u'sɑ', numeric=True)
[[-1, -1, 1, 1, -1, -1, -1, 1, -1, -1, -1, 1, 1, -1, -1, -1, -1, 0, -1, -1, 0, -1, 0, 0], [1, 1, -1, 1, 0, -1, -1, 0, 1, -1, -1, 0, -1, 0, -1, -1, 1, 1, -1, -1, 1, -1, 0, 0]]
>>> ft.word_to_vector_list('sA', numeric=True, xsampa=True) == ft.word_to_vector_list(u'sɑ', numeric=True)
True
```

`vector_list_to_word` goes the other way. If a vector does not correspond to any segment, it raises a `ValueError`, unless you pass `fuzzy_search=True`, in which case the closest segment is returned. When several segments share a feature vector, the one ranked highest in `panphon/data/canonical_phonemes.csv` is returned.

```python
>>> ft.vector_list_to_word(ft.word_to_vector_list(u'sɑlti', numeric=True))
'salti'
```

Note that `ɑ` came back as `a`: the two have identical feature vectors in PanPhon, and `a` is preferred.

`bag_of_features` returns a single vector of counts, one for each feature-value pair (`+syl`, `0syl`, `-syl`, ...), which is a convenient fixed-length representation of a word:

```python
>>> ft.bag_of_features(u'sɑlti').shape
(72,)
```

### Natural classes and pattern matching

The `FeatureTable` includes operations on sets of segments (such as phoneme inventories) and feature specifications, and it also allows matching of fixed-width, feature-based patterns. Feature specifications are dictionaries from feature names to values.

```python
>>> ft.fts_intersection(['p', 't', 'k'])    # features shared by all of the segments
<Segment [-syl, -son, +cons, -cont, -delrel, -lat, -nas, 0strid, -voi, -sg, -cg, -lo, -round, -velaric, 0tense, -long, 0hitone, 0hireg]>
>>> ft.fts_match_all({'son': -1}, ['p', 't', 'k'])    # do all of them match?
True
>>> ft.fts_match_any({'son': 1}, ['p', 't', 'a'])    # does any of them match?
True
>>> ft.fts_count({'son': -1}, ['p', 't', 'a'])    # how many of them match?
2
>>> ft.fts_contrast({'ant': 1, 'cor': -1}, 'voi', ['p', 'b', 't', 'd'])    # do labials contrast in voicing?
True
>>> 'p' in ft.all_segs_matching_fts({'voi': -1, 'cont': -1, 'lab': 1})    # which segments match a feature mask?
True
```

(`all_segs_matching_fts` searches the whole table, so its results also include segments with diacritics, such as `pʰ`.)

Fixed-width patterns are lists of feature dictionaries, one per segment. `match_pattern` returns the matching segments, or `None`:

```python
>>> ft.match_pattern([{'son': -1}, {'syl': 1}], 'ta') is not None
True
>>> ft.match_pattern([{'son': -1}, {'syl': 1}], 'ts') is None
True
```

Patterns can also be written as feature strings and compiled into regular expressions over IPA strings:

```python
>>> pat = ft.compile_regex_from_str('[-son -cont][+son +cont]')    # a stop followed by a sonorant continuant
>>> bool(pat.match('pj')), bool(pat.match('ts'))
(True, False)
```

## The `Segment` class

The `Segment` class, defined in the `panphon.segment` module, is used to represent analyzed segments in the `panphon.FeatureTable` class (code found in `panphon.featuretable`). It provides performance advantages over the old list-of-tuples representation, is more Pythonic, and provides additional functionality.

### Construction

There are two main ways to construct a `Segment` object:

```python
>>> from panphon.segment import Segment
>>> Segment(['syl', 'son', 'cont'], {'syl': -1, 'son': -1, 'cont': 1})
<Segment [-syl, -son, +cont]>
>>> Segment(['syl', 'son', 'cont'], ftstr='[-syl, -son, +cont]')
<Segment [-syl, -son, +cont]>
```

In both cases, the first argument passed to the constructor is a list of feature names. This specifies what features a segment has as well as their canonical ordering (used, for example, when a feature vector for a segment is returned as a list). The second argument is a dictionary of feature name-feature value pairs. The feature values are integers from the set {-1, 0, 1} (equivalent to {-, 0, +}). This dictionary can be omitted if the keyword argument `ftstr` is included. This string is scanned for sequences of (-|0|+)(\w+), which are interpreted as name-value (really value-name) pairs.

### Basic querying and updating

`Segment` objects implement a dictionary-like interface for manipulating key-value pairs:

```python
>>> a = Segment(['syl', 'son', 'cont'], {'syl': -1, 'son': -1, 'cont': 1})
>>> a
<Segment [-syl, -son, +cont]>
>>> a['syl']
-1
>>> a['son'] = 1
>>> a
<Segment [-syl, +son, +cont]>
>>> a.update({'son': -1, 'cont': -1})
>>> a
<Segment [-syl, -son, -cont]>
```

### Set operations

The `match` method asks whether the `Segment` object on which it is called has a superset of the features contained in the dictionary passed to it as an argument. The `>=` operator is an alias for the `match` method:

```python
>>> a = Segment(['syl', 'son', 'cont'], {'syl': -1, 'son': -1, 'cont': 1})
>>> a.match({'son': -1, 'cont': 1})
True
>>> a.match({'son': -1, 'cont': -1})
False
>>> a >= {'son': -1, 'cont': 1}
True
>>> a >= {'son': 1, 'cont': 1}
False
```

The `intersection` method asks which features the `Segment` object on which it is called and the dictionary or `Segment` object that is passed to it as an argument share. The `&` operator is an alias for the `intersection` method:

```python
>>> a = Segment(['syl', 'son', 'cont'], {'syl': -1, 'son': -1, 'cont': 1})
>>> a.intersection({'syl': -1, 'son': 1, 'cont': -1})
<Segment [-syl]>
>>> a & {'syl': -1, 'son': 1, 'cont': -1}
<Segment [-syl]>
```

### Vector representations

`Segment` objects can return their vector representations, either as a list of integers or as a list of strings, using the `numeric` and `strings` methods:

```python
>>> a = Segment(['syl', 'son', 'cont'], {'syl': -1, 'son': -1, 'cont': 1})
>>> a.numeric()
[-1, -1, 1]
>>> a.strings()
['-', '-', '+']
```

### Comparing segments

`Segment` objects can also be compared with each other directly: `hamming_distance` counts the features in which two segments differ, `differing_specs` names them, and the `norm_`-prefixed variants (such as `norm_hamming_distance`) are normalized by the length of the vector. There are also `distance` and `weighted_distance` methods (and normalized versions) that use the absolute difference between feature values, optionally weighted by the (impressionistic) feature weights described [below](#distance-measures-panphondistance).

```python
>>> p, b = ft.fts('p'), ft.fts('b')
>>> p.hamming_distance(b)
1
>>> p.differing_specs(b)
['voi']
```

## Distance measures: `panphon.distance`

The `panphon.distance` module includes the `Distance` class, which includes various methods for computing the distance between Unicode IPA strings, including convenience methods (really "inconvenience methods") for computing Levenshtein distance, but--more importantly--methods for computing similarity metrics related to articulatory features. In these methods the cost of a substitution is based upon the Hamming distance between the feature vectors or upon edit weights for individual features. In addition to the [feature error rate](#quick-start-computing-feature-error-rate) functions, the methods include the following:

`panphon.distance.Distance` .**levenshtein_distance**

A Python implementation of Levenshtein's string edit distance.

`panphon.distance.Distance` .**fast_levenshtein_distance**

A C implementation of Levenshtein's string edit distance. Unsurprisingly, much faster than the former.

`panphon.distance.Distance` .**dolgo_prime_distance**

Fast Levenshtein distance after collapsing segments into an enhanced version of Dolgopolsky's equivalence classes.

`panphon.distance.Distance` .**feature_edit_distance**

Edit distance where each feature-edit has cost 1/*n*, where *n* is the number of features in the [feature system](#feature-systems-panphon-and-phoible) (24 for `panphon`, 37 for `phoible`). Edits from unspecified to specified cost 1/2*n*. Insertions and deletions cost 1, less 1/2*n* for each unspecified feature of the segment. This is the distance used by `feature_error_rate` (the feature error rate, FER, also known as PFER), which is this distance summed over a corpus and divided by the number of reference segments.

`panphon.distance.Distance` .**hamming_feature_edit_distance**

Edit distance where each feature-edit has cost 1/*n*. Edits from unspecified to specified also cost 1/*n*. Insertions and deletions each cost 1.

`panphon.distance.Distance` .**partial_hamming_feature_edit_distance**

Edit distance where each feature-edit has cost 1/*n* and edits from unspecified to specified cost 1/2*n*, as in `feature_edit_distance`, but where insertions and deletions each cost 1, as in `hamming_feature_edit_distance`.

`panphon.distance.Distance` .**weighted_feature_edit_distance**

Edit distance where costs of feature edits are differently weighted depending on their class and subjective variability. The weights are read from `panphon/data/feature_weights.csv` for the `panphon` feature system (and `phoible_feature_weights.csv` for `phoible`), with one weight per feature in the order of `FeatureTable.names`, and are available as `Distance().fm.weights`.

> **A caveat about the weights.** The weights used in weighted feature edit distance were determined impressionistically. They do not represent firm empirical work. Treat results from the weighted measures accordingly, and consider the unweighted measures (such as `feature_edit_distance`) if you need a measure that does not depend on these judgments. The weights for the `phoible` system are currently uniform (all 1), as no weights have been worked out for it yet.

`panphon.distance.Distance` .**phoneme_error_rate** and **feature_error_rate**

Corpus-level error rates over parallel lists of hypotheses and references, as described in the [quick start](#quick-start-computing-feature-error-rate). `feature_error_rate` computes the feature error rate (FER), which is also known as the phonetic feature error rate (PFER).

All of the distance methods have the same interface and patterns of usage, demonstrated below:

```python
>>> import panphon.distance
>>> dst = panphon.distance.Distance()
>>> dst.dolgo_prime_distance(u'pops', u'bobz')
0
>>> dst.dolgo_prime_distance(u'pops', u'bobo')
1
```

Most of them also come in several variants, named by suffix or prefix:

* **`_div_maxlen`** (for example `feature_edit_distance_div_maxlen`): the distance divided by the length (in segments) of the longer of the two strings, so that it is comparable across words of different lengths.
* **`jt_`** (for example `jt_feature_edit_distance`): the same measure, but insertions and deletions cost only 1/4 as much.
* **`xsampa=True`**: the strings are in X-SAMPA rather than IPA (available for the feature-based methods).

```python
>>> round(dst.feature_edit_distance_div_maxlen('bat', 'pat'), 4)
0.0139
>>> round(dst.feature_edit_distance('pA', 'bA', xsampa=True), 4)
0.0417
```

The `Distance` constructor takes an optional `system` (the [feature system](#feature-systems-panphon-and-phoible): `'panphon'`, the default, or `'phoible'`) and `feature_model` (`'segment'`, the default, `'strict'`, or `'permissive'`):

```python
dst = panphon.distance.Distance()                   # PanPhon's features
dst = panphon.distance.Distance(system="phoible")   # PHOIBLE's features (downloaded on first use)
```

The feature system determines the feature vectors, and so the number of features, the costs per feature, and the weights used by the weighted measures.

## Other tools

* **Sonority.** The `Sonority` class (in `panphon.sonority`) has methods for computing sonority scores for segments, on a scale from 1 (voiceless stops) to 9 (non-high vowels).

* **Feature vectors as NumPy arrays.** The module `panphon.panphonvec` encodes IPA strings as NumPy arrays of feature vectors, directly from `ipa_bases.csv` and the diacritic rules, and decodes them back into IPA.

* **Tokenizing IPA.** The `Tokenizer` class (in `panphon.tokenizer`) splits an IPA string into a list of segments, skipping anything that is not IPA.

* **X-SAMPA.** The `XSampa` class (in `panphon.xsampa`) converts X-SAMPA strings to IPA.

```python
>>> from panphon.sonority import Sonority
>>> son = Sonority()
>>> [son.sonority(seg) for seg in ['a', 'p', 'n', 's', 'l']]
[9, 1, 5, 3, 6]
>>> import panphon.panphonvec as pv
>>> vectors = pv.encode('tʃa')
>>> vectors.shape    # a row of 24 feature values for each segment
(3, 24)
>>> pv.decode(vectors)
'tʃa'
>>> from panphon.tokenizer import Tokenizer
>>> Tokenizer().tokenize('tʰɑʊ˧˥pu')
['tʰ', 'ɑ', 'ʊ', '˧', '˥', 'p', 'u']
>>> from panphon.xsampa import XSampa
>>> XSampa().convert('tS_hA')
't͡ʃʰɑ'
```

## Command-line tools

### The `validate_ipa` script

Checks Unicode IPA text from STDIN for well-formedness. For each position in the input that is not part of a valid segment, it prints a message to STDERR:

```bash
$ printf 'pʰa\nta?\n' | validate_ipa
IPA not valid at position 2 in "ta?".
```

### The `align_wordlists` script

Aligns two lists of "cognates" (CSV files of pairs of gloss and word) using a specified distance metric (`-d`: `hamming`, `weighted`, `levenshtein`, or `dogol-leven`; the default is `hamming`) and reports the result of the alignment. The `levenshtein` option requires the `python-Levenshtein` package, which is not installed with PanPhon.

### The `generate_ipa_all.py` Script

#### Summary

This small Python program allows the user to apply sets of rules, defined in YAML, for adding diacritics and modifiers to IPA segments based upon their phonological features.

#### Usage

To generate a segment features file (```ipa_all.csv```), use the following **in the panphon data directory**:

```bash
$ generate_ipa_all.py ipa_bases.csv -d diacritic_definitions.yml -s sort_order.yml ipa_all.csv
```

Note that this will overwrite your existing ```ipa_all.csv``` file, which is often what you want.

## The feature system and data files

This package also includes multiple data files. The most important of these is `ipa_bases.csv`, a CSV table of IPA characters with definitions in terms of phonological features. From it, and the `diacritic_definitions.yml` file, the comprehensive `ipa_all.csv` (the table that `FeatureTable` reads) is generated. Besides the tools above, the package includes the data files and the configuration and rule files described in this section and the next. The features described here are those of the default `panphon` feature system; the features of the optional `phoible` system are listed under [PHOIBLE Features](#phoible-features).

### IPA Character Databases: `ipa_bases.csv` and `ipa_all.csv`

The IPA Character Table is a CSV file in which the first column contains an IPA segment and each subsequent column contains a phonological feature, coded as +, -, or 0. The features are as follows:

* **syl**: syllabic
* **son**: sonorant
* **cons**: consonantal
* **cont**: continuant
* **delrel**: delayed release
* **lat**: lateral
* **nas**: nasal
* **strid**: strident
* **voi**: voice
* **sg**: spread glottis
* **cg**: constricted glottis
* **ant**: anterior
* **cor**: coronal
* **distr**: distributed
* **lab**: labial
* **hi**: high (vowel/consonant, not tone)
* **lo**: low (vowel/consonant, not tone)
* **back**: back
* **round**: round
* **velaric**: velaric airstream mechanism (click)
* **tense**: tense
* **long**: long
* **hitone**: high tone (for tone letters; Yip-style tone feature)
* **hireg**: high register (for tone letters; Yip-style register feature)

Inspiration for the data in these tables is drawn primarily from two sources: the data files for [HsSPE](https://github.com/dmort27/HsSPE) and Bruce Hayes's [feature spreadsheet](http://www.linguistics.ucla.edu/people/hayes/IP/#features). It has since been re-rationalized based on evidence from a wide range of sources. As such, any special relationship to these prior inspirations has been eliminated.

The IPA Character Table `ipa_bases.csv` is intended to contain all of the unmodified segmental symbols in IPA, as well as all common affricates and dually-articulated segments. It is meant to be augmented by the rule-driven application of diacritics and modifiers.

#### Specification of `ant` and `back`

The features `ant` and `back` jointly encode the place of the primary oral constriction, and they are specified as a *contrastive hierarchy*: `ant` splits first, and `back` is dependent on it. A value is `0` only when it cannot make a contrast.

| Place | `ant` | `back` |
|---|---|---|
| labial, dental, alveolar (e.g. `p t s n`) | `+` | `0` |
| postalveolar, retroflex, palatal (e.g. `ʃ ɖ c j`) | `-` | `-` |
| velar, uvular, pharyngeal (e.g. `k q ħ`) | `-` | `+` |
| vowels (e.g. `i u a`) | `0` | `+` or `-` |

* `back` is `0` on anterior consonants, because tongue-body retraction does not distinguish primary places among them. It is specified (`+` or `-`) on every non-anterior segment, where it distinguishes palatals from velars and uvulars.
* The exceptions are anterior segments where `back` is the only difference from a neighbor: `ɫ` (`+back`) contrasts with `l` and `l̪` (`-back`), and `ɹ` is inherently `+back`.
* Secondary articulation is added by the diacritics (`ʲ`, `ʷ`, `ˠ`, `ˤ`), which set `back` explicitly, so `t` is `0back`, `tʲ` is `-back` and `tʷ`, `tˠ` and `tˤ` are `+back`.
* `ant` is `0` only on vowels, which have no consonantal place. Dually articulated labial-velars (`k͡p ɡ͡b`) are `-ant +back`, like `w`, and the bilabial click `ʘ` is `+ant` like `p`.

#### Specification of `delrel`

Delayed release is only meaningful for stops and affricates, so `delrel` is `0` on all vowels (`[+syl +son]`). The `Syllabic` diacritic (`◌̩`) likewise sets `delrel` to `0`, so syllabic consonants (`n̩`, `l̩`, ...) follow the same rule.

#### Specification of `strid`

`strid` is only specified on fricatives and affricates:

* `+strid`: alveolar (including dental sibilants `s̪ z̪`), post-alveolar (including retroflex `ʂ ʐ ʈ͡ʂ ɖ͡ʐ`, alveolo-palatal sibilants, and `ɧ`), labiodental and uvular fricatives and affricates (e.g. `s z ʃ ʒ ʂ ɕ f v χ ʁ t͡s t͡ʃ d͡ʑ p͡f q͡χ`).
* `-strid`: all other fricatives and affricates (e.g. `ɸ β θ ð ç ʝ x ɣ ħ ʕ`, the lateral fricatives `ɬ ɮ`, and affricates such as `p͡ɸ k͡x c͡ç t͡ɬ`).
* `0strid`: all other segments (stops, nasals, approximants including `h ɦ ʍ`, trills, taps, clicks, vowels, tones).

Diacritics do not change `strid`, so, for example, `sʼ`, `ʃʰ` and `s̩` are `+strid` and `tʰ` is `0strid`.

#### Central vowels

There is no feature that separates central vowels from front or back ones, so central vowels deliberately *collide* with their neighbors:

* central unrounded vowels (`ɨ ə ɘ ɜ ɐ`) are `+back` and share feature vectors with back unrounded vowels (`ɨ`/`ɯ`, `ɘ`/`ɤ`/`ɐ`/`ʌ`);
* central rounded vowels (`ʉ ɵ ɞ`) are `-back` and share feature vectors with front rounded vowels (`ʉ`/`y`, `ɵ`/`ø`, `ɞ`/`œ`).

When a vector shared by several segments is decoded (`FeatureTable.vector_list_to_word`, `panphonvec.decode`), the segment ranked highest in `canonical_phonemes.csv` is returned (so `ɐ` decodes to `ʌ`, `ʉ` to `y`). To change which symbol is preferred, reorder that file.
### PHOIBLE Features

With `system="phoible"`, segments are described with the 37 features of [PHOIBLE 2.0](https://phoible.org/parameters), coded as +, -, or 0 (see [Feature Systems](#feature-systems) for how the data are obtained and converted):

* **tone**: tone (the segment is a tone)
* **stress**: stress
* **syllabic**: syllabic
* **short**: short (extra-short)
* **long**: long
* **consonantal**: consonantal
* **sonorant**: sonorant
* **continuant**: continuant
* **delayedRelease**: delayed release
* **approximant**: approximant
* **tap**: tap
* **trill**: trill
* **nasal**: nasal
* **lateral**: lateral
* **labial**: labial
* **round**: round
* **labiodental**: labiodental
* **coronal**: coronal
* **anterior**: anterior
* **distributed**: distributed
* **strident**: strident
* **dorsal**: dorsal
* **high**: high
* **low**: low
* **front**: front
* **back**: back
* **tense**: tense
* **retractedTongueRoot**: retracted tongue root
* **advancedTongueRoot**: advanced tongue root
* **periodicGlottalSource**: periodic glottal source (voicing)
* **epilaryngealSource**: epilaryngeal source
* **spreadGlottis**: spread glottis
* **constrictedGlottis**: constricted glottis
* **fortis**: fortis
* **raisedLarynxEjective**: raised larynx (ejective)
* **loweredLarynxImplosive**: lowered larynx (implosive)
* **click**: click

See Moran & McCloy (2019) and the [PHOIBLE documentation](https://phoible.org/conventions) for the definitions of these features.

### PHOIBLE Features

With `system="phoible"`, segments are described with the 37 features of [PHOIBLE 2.0](https://phoible.org/parameters), coded as +, -, or 0 (see [Feature systems](#feature-systems-panphon-and-phoible) for how the data are obtained and converted):

* **tone**: tone (the segment is a tone)
* **stress**: stress
* **syllabic**: syllabic
* **short**: short (extra-short)
* **long**: long
* **consonantal**: consonantal
* **sonorant**: sonorant
* **continuant**: continuant
* **delayedRelease**: delayed release
* **approximant**: approximant
* **tap**: tap
* **trill**: trill
* **nasal**: nasal
* **lateral**: lateral
* **labial**: labial
* **round**: round
* **labiodental**: labiodental
* **coronal**: coronal
* **anterior**: anterior
* **distributed**: distributed
* **strident**: strident
* **dorsal**: dorsal
* **high**: high
* **low**: low
* **front**: front
* **back**: back
* **tense**: tense
* **retractedTongueRoot**: retracted tongue root
* **advancedTongueRoot**: advanced tongue root
* **periodicGlottalSource**: periodic glottal source (voicing)
* **epilaryngealSource**: epilaryngeal source
* **spreadGlottis**: spread glottis
* **constrictedGlottis**: constricted glottis
* **fortis**: fortis
* **raisedLarynxEjective**: raised larynx (ejective)
* **loweredLarynxImplosive**: lowered larynx (implosive)
* **click**: click

See Moran & McCloy (2019) and the [PHOIBLE documentation](https://phoible.org/conventions) for the definitions of these features.

## Configuration and Rule Files

This package includes two files that control the behavior of ```generate_ipa_all.py```. These are intended to be edited by the end user. Both are written in [YAML](http://www.yaml.org/), a standardized, human-readable and human-editable data serialization language.

### Sort Order Specification: sort_order.yml

The file `sort_order.yml` controls the ordering of segments in the output of the Diacritic Application Tool. It is a sequence of maps, each with two fields:

* **name** The name of a feature.
* **reverse** A boolean value (True or False) specifying whether sorting on the named feature will be reversed or not.

The order of the features determines the priority of sorting.

The file `sort_order_schema.yml` is a [Kwalify](http://www.kuwata-lab.com/kwalify/) schema that defines a syntactically valid sort order file.

### Diacritic and Modifier Rules: diacritic_definitions.yml

The most important file for controlling the Diacritic Application Tool is `diacritic_definitions.yml`, a list of rules for applying diacritics and modifiers to IPA segments based on their phonological features. It has two sections, **diacritics** and **combinations**. Each of these is the key to an item in the top-level map.

#### Diacritics

The key **diacritics** points to a list of rules for applying diacritics/modifiers to bases. Each rule is a map with the following fields:

* **marker.** The Unicode diacritic or modifier.
* **name.** The name of the series derived from applying the diacritic or modifier.
* **position.** The position of the diacritic relative to the base (pre or post).
* **conditions.** A list of conditions, each of them consisting of an associative array of feature specifications, under which the diacritic or modifier will be applied to a base.
* **exclude.** A sequence of segments to be excluded from the application of the diacritic/modifier even if they match the conditions.
* **content.** The feature specifications that will be set if the diacritic or modifier is applied, given as a map of feature specifications.

#### Combinations

The key **combinations** likewise points to a list of rules for combining the rules in **diacritics**. These rules are very simple, and include only the following fields:

* **name.** The name of the combined category.
* **combines.** A sequence of the names of the rules from
  **diacritics** that are to be combined.

The file `diacritic_definitions_schema.yml` is a [Kwalify](http://www.kuwata-lab.com/kwalify/) schema that defines a syntactically valid diacritics definition file.

## Testing

The tests are in `panphon/test`. Run them from the root of the repository with:

```bash
$ python -m unittest discover -s panphon/test
```

## License

PanPhon is released under the MIT license; see `LICENSE.txt`.

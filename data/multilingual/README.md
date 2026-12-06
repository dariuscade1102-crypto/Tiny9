# TINY9 multilingual starter corpus

This directory contains a small, original starter corpus separated by label:

- `english.txt` — English natural language.
- `cpp.txt` — C++.
- `python.txt` — Python.
- `javascript.txt` — JavaScript.
- `html_css.txt` — HTML and CSS.
- `csharp.txt` — C#.

The examples and explanations were written for this project and are released under the
project's CC0 data dedication. The manifest records each source and license. Add larger
legally usable datasets by adding rows to `manifest.tsv`; do not silently scrape books,
websites, repositories, or documentation.

Formatting is intentionally retained: indentation, newlines, punctuation, operators, braces,
quotes, and whitespace are part of the training signal. The samples are not a claim of language
proficiency. They are smoke-test material for the data pipeline and per-language evaluation.

Build a balanced corpus in C++:

```text
build\\Release\\tiny9_multidata.exe data\\multilingual\\manifest.tsv data\\multilingual\\balanced.txt
```

The packer emits explicit `<|language=...|>` boundaries and caps each language at the same
byte quota (the smallest available labeled source by default), so one language cannot dominate.

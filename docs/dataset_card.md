# Dataset card: KazNERD

| | |
|---|---|
| Name | KazNERD — Kazakh Named Entity Recognition Dataset |
| Authors | Rustem Yeshpanov, Yerbolat Khassanov, Huseyin Atakan Varol (ISSAI) |
| Paper | *KazNERD: Kazakh Named Entity Recognition Dataset*, LREC 2022 — https://aclanthology.org/2022.lrec-1.44 |
| Source used here | Official files from https://github.com/IS2AI/KazNERD (`KazNERD/IOB2_{train,valid,test}.txt`); identical splits to `issai/KazNERD` on the Hugging Face Hub |
| License | CC BY 4.0 (attribution required) |
| Language / domain | Kazakh; news and TV text |
| Annotation | Manual, following the authors' Kazakh annotation guidelines; IOB2 scheme, CoNLL-2002 format (one `word tag` pair per line) |
| Size | 112,702 sentences; 136,337 entities counted by `B-` tags in this project (the paper reports 136,333) |

## Splits (official, used unchanged)

| Split | Sentences | Share |
|---|---|---|
| train | 90,228 | 80% |
| validation | 11,167 | 10% |
| test | 11,307 | 10% |

The split is kept as published so results are comparable with the paper. Model and hyperparameter selection uses
only train and validation; the test split is evaluated once. Exact and near-duplicate sentences across splits are
measured in Cell 4 (`results/leakage_check.csv`), and the test score is also reported on the subset of test sentences
without a near-duplicate in train.

## Label definitions (25 types, from the annotation guidelines)

| Type | Meaning |
|---|---|
| ADAGE | Proverbs and sayings |
| ART | Titles of works of art, TV / internet programmes, articles; awards and prizes; stock indices |
| CARDINAL | Cardinal numbers and fractions |
| CONTACT | Addresses, phone numbers, links, e-mail addresses |
| DATE | Periods of at least one day; age expressions |
| DISEASE | Diseases |
| EVENT | Disasters, revolutions, battles and wars, public actions, performances, holidays, sports events, anniversaries |
| FACILITY | Buildings and structures, transport infrastructure, landmarks |
| GPE | Geo-political entities: countries, cities, regions, districts, villages, states, provinces, islands with local government |
| LANGUAGE | Languages |
| LAW | Laws and legal documents |
| LOCATION | Non-GPE places: continents, celestial bodies, mountains, water bodies, islands without government, city districts, large regions, fictional places |
| MONEY | Monetary amounts |
| NORP | Nationalities, religious and political affiliations, Kazakh zhuz and clan affiliations |
| NON_HUMAN | Names of animals and fictional animal characters |
| ORDINAL | Ordinal numbers and adjectives derived from them |
| ORGANISATION | Government bodies, companies, educational institutions, NGOs, media and other organisations |
| PERCENTAGE | Percentages |
| PERSON | People's names |
| POSITION | Positions, job titles and roles |
| PRODUCT | Products |
| PROJECT | Projects, programmes, initiatives |
| QUANTITY | Measurements with units |
| TIME | Times shorter than a day |
| MISCELLANEOUS | Entities that fit no other type |

Each type has `B-` and `I-` tags; together with `O` this gives 51 tags.

## Entity distribution (counted in this project, `results/entity_distribution.csv`)

| Type | train | validation | test |
|---|---|---|---|
| CARDINAL | 23,551 | 2,886 | 2,824 |
| DATE | 20,226 | 2,609 | 2,611 |
| GPE | 14,108 | 1,693 | 1,742 |
| PERSON | 10,893 | 1,352 | 1,332 |
| ORGANISATION | 6,093 | 759 | 735 |
| POSITION | 4,937 | 601 | 603 |
| MONEY | 3,678 | 441 | 441 |
| PERCENTAGE | 3,384 | 443 | 456 |
| ORDINAL | 3,105 | 379 | 386 |
| QUANTITY | 3,094 | 407 | 407 |
| NORP | 2,972 | 370 | 372 |
| ART | 1,953 | 225 | 229 |
| TIME | 1,874 | 212 | 230 |
| LOCATION | 1,759 | 204 | 212 |
| FACILITY | 1,752 | 195 | 198 |
| PROJECT | 1,694 | 206 | 211 |
| EVENT | 1,352 | 150 | 156 |
| DISEASE | 1,032 | 118 | 123 |
| PRODUCT | 592 | 73 | 73 |
| LAW | 425 | 54 | 55 |
| LANGUAGE | 352 | 45 | 46 |
| MISCELLANEOUS | 194 | 24 | 26 |
| CONTACT | 161 | 18 | 20 |
| ADAGE | 159 | 18 | 19 |
| NON_HUMAN | 6 | 1 | 1 |

The distribution is highly imbalanced (CARDINAL has ~3,900× more training entities than NON_HUMAN), which is why
macro-F1 and per-type F1 are reported alongside micro-F1. Per-type test F1 for the rarest types rests on very few
examples (e.g. one NON_HUMAN entity in test) and should be read with care.

## Preprocessing in this project

None beyond reading the files: the text is already word-tokenized with punctuation separated. No lower-casing,
stemming, lemmatization or stop-word removal is applied, because capitalization and suffixes carry entity information
in Kazakh and the subword tokenizer handles morphology. Normalization (lower-case, digits → 0, punctuation removed)
is used only to detect near-duplicate sentences.

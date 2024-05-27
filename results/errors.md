# Errors at budget 400, seed 0

## mbert / hi  (macro-F1 0.214)

| class | support | F1 |
| --- | ---: | ---: |
| india | 357 | 0.83 |
| international | 212 | 0.63 |
| sport | 72 | 0.82 |
| entertainment | 71 | 0.72 |
| science | 61 | 0.00 |
| news | 49 | 0.00 |
| southasia | 10 | 0.00 |
| pakistan | 8 | 0.00 |
| business | 7 | 0.00 |
| social | 6 | 0.00 |
| china | 5 | 0.00 |
| institutional | 4 | 0.00 |
| learningenglish | 3 | 0.00 |
| multimedia | 1 | 0.00 |

most common mistakes (true -> predicted):

- science -> international: 57
- news -> international: 37
- international -> india: 34
- india -> international: 30
- india -> entertainment: 14

## tfidf-char / hi  (macro-F1 0.230)

| class | support | F1 |
| --- | ---: | ---: |
| india | 357 | 0.79 |
| international | 212 | 0.65 |
| sport | 72 | 0.76 |
| entertainment | 71 | 0.77 |
| science | 61 | 0.25 |
| news | 49 | 0.00 |
| southasia | 10 | 0.00 |
| pakistan | 8 | 0.00 |
| business | 7 | 0.00 |
| social | 6 | 0.00 |
| china | 5 | 0.00 |
| institutional | 4 | 0.00 |
| learningenglish | 3 | 0.00 |
| multimedia | 1 | 0.00 |

most common mistakes (true -> predicted):

- international -> india: 55
- science -> international: 34
- news -> international: 26
- news -> india: 21
- sport -> india: 19

## tfidf-word / hi  (macro-F1 0.173)

| class | support | F1 |
| --- | ---: | ---: |
| india | 357 | 0.74 |
| international | 212 | 0.61 |
| sport | 72 | 0.55 |
| entertainment | 71 | 0.48 |
| science | 61 | 0.03 |
| news | 49 | 0.00 |
| southasia | 10 | 0.00 |
| pakistan | 8 | 0.00 |
| business | 7 | 0.00 |
| social | 6 | 0.00 |
| china | 5 | 0.00 |
| institutional | 4 | 0.00 |
| learningenglish | 3 | 0.00 |
| multimedia | 1 | 0.00 |

most common mistakes (true -> predicted):

- international -> india: 74
- entertainment -> india: 38
- sport -> india: 35
- science -> international: 35
- science -> india: 25

## mbert / ta  (macro-F1 0.890)

| class | support | F1 |
| --- | ---: | ---: |
| tamil-cinema | 282 | 0.91 |
| spirituality | 194 | 0.88 |
| business | 193 | 0.88 |

most common mistakes (true -> predicted):

- tamil-cinema -> spirituality: 20
- business -> tamil-cinema: 17
- business -> spirituality: 12
- spirituality -> business: 9
- spirituality -> tamil-cinema: 8

## tfidf-char / ta  (macro-F1 0.891)

| class | support | F1 |
| --- | ---: | ---: |
| tamil-cinema | 282 | 0.91 |
| spirituality | 194 | 0.87 |
| business | 193 | 0.89 |

most common mistakes (true -> predicted):

- spirituality -> tamil-cinema: 17
- business -> tamil-cinema: 17
- business -> spirituality: 16
- tamil-cinema -> spirituality: 15
- spirituality -> business: 5

## tfidf-word / ta  (macro-F1 0.790)

| class | support | F1 |
| --- | ---: | ---: |
| tamil-cinema | 282 | 0.83 |
| spirituality | 194 | 0.70 |
| business | 193 | 0.84 |

most common mistakes (true -> predicted):

- spirituality -> tamil-cinema: 66
- business -> tamil-cinema: 31
- spirituality -> business: 16
- business -> spirituality: 8
- tamil-cinema -> spirituality: 6

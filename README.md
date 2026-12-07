# Sentence classification of medical abstracts

Which part of a clinical-trial abstract is this sentence from? This project labels every sentence as **Background**, **Objective**, **Methods**, **Results** or **Conclusions**, using the PubMed RCT dataset (the 20k-abstract subset, about 240,000 sentences).

A university BioInfo project by Reina Al Masri and Mahmoud El Kasaby. The full write-up is in [`report.md`](report.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/accuracy-dark.svg">
  <img src="assets/accuracy-light.svg" alt="Horizontal bar chart of test accuracy. TF-IDF bigrams 76.48%, scispaCy embeddings 77.22%, bigrams plus embeddings 81.70%, adding sentence position about 88%." width="640">
</picture>

## Results

| Model | Test accuracy | Macro-F1 |
|---|---|---|
| TF-IDF bigrams (baseline) | 76.48% | 0.70 |
| scispaCy word embeddings | 77.22% | 0.71 |
| Bigrams + embeddings | 81.70% | 0.75 |
| **+ sentence position** | **about 88%** | **about 0.85** |

All four use the same classifier, multinomial Logistic Regression, so the differences come from the features alone. The report gives the last row as approximate.

**What I learned**

- **Structure beat sophistication.** One number, the sentence's relative position in the abstract, gave the biggest single gain (about 6 points). Background sits near the start and Conclusions near the end, and that cleanly separates classes whose wording overlaps.
- **Lexical and semantic features are complementary.** Combining them added 5.22 points over the baseline, far more than the embeddings alone (+0.74).
- **The hard cases are real ambiguity.** Results mistaken for Methods is the most common error, then Objective for Background. Many such sentences describe a procedure inside the results.
- **Tuning changed nothing.** A grid search on the baseline confirmed the default settings were already optimal.

## How it works

```mermaid
flowchart LR
    A["Abstract sentence"] --> B["TF-IDF bigrams<br/>5,000 features"]
    A --> C["scispaCy vectors<br/>200 dimensions, averaged"]
    A --> D["Relative position<br/>0.0 first, 1.0 last"]
    B --> E["Logistic Regression"]
    C --> E
    D --> E
    E --> F["Background · Objective · Methods<br/>Results · Conclusions"]
```

BioBERT (`dmis-lab/biobert-base-cased-v1.2`) was also tried as a frozen feature extractor. Extracting embeddings took over 40 minutes on CPU, so it isn't part of the final comparison.

## Data

[PubMed 200k RCT](https://github.com/Franck-Dernoncourt/pubmed-rct) (Dernoncourt and Lee, 2017), using the 20k subset with its train, dev and test splits. 907 noisy sentences of two words or fewer, such as trial registration numbers, were removed. The dataset is downloaded by the notebooks and git-ignored.

## Repository map

| File | What it holds |
|---|---|
| [`Project.ipynb`](Project.ipynb) | The full study: exploration, cleaning, all models, error analysis |
| [`preproject.ipynb`](preproject.ipynb) | The TF-IDF bigrams baseline |
| [`pubmed_rct_biobert.ipynb`](pubmed_rct_biobert.ipynb) | BioBERT frozen embeddings (exploratory) |
| [`report.md`](report.md) | The written report |

## Run it

```bash
git clone https://github.com/Franck-Dernoncourt/pubmed-rct      # the dataset
pip install pandas numpy scipy scikit-learn matplotlib seaborn spacy scispacy
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_md-0.5.4.tar.gz
jupyter lab Project.ipynb
```

The BioBERT notebook also needs `torch` and `transformers`.

## Limits

- One classifier throughout. Gradient-boosted trees or a neural network might do better.
- Each sentence is classified on its own. A sequence model such as a CRF could enforce valid label orders.
- Only the 20k subset was used, and BioBERT wasn't fully integrated, both for compute reasons.
- During development a first hyperparameter sweep touched the test set. It was redone on the dev set, and the numbers didn't change.

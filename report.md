# Sentence Classification of Medical Abstracts Using Lexical and Semantic Features: A Study on the PubMed RCT Dataset

**Authors:** Reina Al Masri, Mahmoud El Kasaby

---

## Abstract

This report presents a comparative study of sentence-level classification methods applied to the PubMed 200k RCT dataset, which contains sentences from structured medical abstracts annotated with five rhetorical roles: Background, Objective, Methods, Results, and Conclusions. We implement and evaluate two primary approaches — a bag-of-words baseline using TF-IDF bigrams and a biomedical embeddings model using pre-trained word vectors from scispaCy — as well as a combined model that concatenates both feature representations. Logistic Regression is used as the classifier across all experiments. The baseline bigram model achieves 76.48% accuracy (macro-F1: 0.70), the embeddings model reaches 77.22% (macro-F1: 0.71), and the combined model attains the best performance at 81.70% accuracy (macro-F1: 0.75). Error analysis reveals that the dominant confusion patterns occur between semantically similar classes, particularly Results–Methods and Objective–Background. Our results demonstrate that lexical and semantic features capture complementary signals and that their combination yields substantial improvements over either approach alone.

*Word count: ~180*

---

## 1. Introduction

The exponential growth of biomedical literature presents a significant challenge for researchers seeking to efficiently extract structured knowledge from scientific publications. PubMed alone indexes over 35 million citations, with thousands of new abstracts published daily. Randomized controlled trial (RCT) abstracts follow a consistent rhetorical structure — Background, Objective, Methods, Results, and Conclusions — yet this structure is not always explicitly annotated. Automatically classifying sentences according to their rhetorical role enables downstream applications such as evidence-based medicine, systematic reviews, and clinical decision support.

The task of sentence classification in medical abstracts is a multi-class text classification problem where each sentence must be assigned one of five labels. This project addresses this task using the PubMed 200k RCT dataset, a benchmark corpus specifically designed for this purpose. We implement two approaches as required by the assignment: a bag-of-words baseline restricted to bigram features together with a model based on pre-trained biomedical word embeddings. Additionally, we explore whether combining both feature types yields further improvements.

The remainder of this report is structured as follows. Section 2 describes the dataset and preprocessing steps. Section 3 details the methodology for each model. Section 4 presents the experimental setup. Section 5 reports results. Sections 6 and 7 provide error analysis and discussion, respectively. We conclude with limitations and future directions.

---

## 2. Dataset Description

### 2.1 The PubMed RCT Corpus

The PubMed 200k RCT dataset, introduced by Dernoncourt and Lee (2017), contains approximately 200,000 abstracts from randomized controlled trials indexed in PubMed. Each sentence is annotated with one of five rhetorical labels:

- **Background**: contextual information motivating the study.
- **Objective**: the stated aim or research question.
- **Methods**: description of experimental procedures and design.
- **Results**: quantitative findings and outcomes.
- **Conclusions**: interpretation and implications of results.

Due to computational constraints, we use the 20k subset (PubMed_20k_RCT), which contains 20,000 abstracts. The dataset is provided with pre-defined train, development, and test splits.

### 2.2 Dataset Statistics

The raw dataset contains 240,387 sentences distributed across three splits: 180,040 for training, 30,212 for development, and 30,135 for testing. The mean number of sentences per abstract is 12.0, consistent with the structured IMRAD format typical of RCT publications.

### 2.3 Class Distribution

The dataset exhibits a clear class imbalance. Results and Methods together account for approximately 65% of all sentences, while Objective represents only about 8%. This imbalance is consistent across all three splits, indicating that it is intrinsic to the domain rather than an artifact of the sampling strategy. The implications of this imbalance for model performance are discussed in Section 7.

### 2.4 Preprocessing

An exploratory analysis identified 907 noisy sentences with two or fewer words, consisting primarily of clinical trial registration numbers (e.g., "NCT00123456"), isolated punctuation artifacts ("I."), and truncated metadata ("no ."). These sentences carry no discriminative content and were removed from all splits, yielding 179,373 training sentences, 30,089 development sentences, and 30,018 test sentences (239,480 total).

Tokenization was performed using scispaCy's `en_core_sci_md` model in tokenizer-only mode, which provides biomedical-aware tokenization without the computational overhead of the full NLP pipeline. No further preprocessing such as stemming or stopword removal was applied, as the TF-IDF weighting and the embedding model handle feature weighting implicitly.

---

## 3. Methodology

### 3.1 Baseline Model — TF-IDF Bigrams

The assignment requires a baseline model using only bigram features. We employ TF-IDF (Term Frequency–Inverse Document Frequency) vectorization restricted to bigrams (ngram_range = (2, 2)) with a vocabulary limited to the 5,000 most frequent bigrams. This configuration captures two-word collocations such as "p =", "patients with", "to evaluate", and "randomized controlled" that are indicative of specific rhetorical roles.

The resulting TF-IDF matrix is extremely sparse (99.85% zeros), meaning each sentence activates only a small subset of the available bigrams. The classifier is a multinomial Logistic Regression with L2 regularization, an iterative solver (L-BFGS), and a maximum of 1,000 iterations. The random seed is fixed at 42 for reproducibility.

Hyperparameter tuning was conducted using GridSearchCV with 3-fold cross-validation on the training set, exploring regularization strength (C ∈ {0.01, 0.1, 1.0, 10.0}), solver choice ({L-BFGS, LIBLINEAR}), and class weighting ({None, balanced}). The search confirmed that the default parameters (C = 1.0, L-BFGS solver, no class reweighting) were already optimal. The tuned model produced zero prediction changes compared to the default, and accuracy remained at 76.48%.

### 3.2 Embeddings-Based Model

To capture semantic relationships beyond surface-level word co-occurrences, we implement a model based on pre-trained biomedical word embeddings. We use the 200-dimensional word vectors from scispaCy's `en_core_sci_md` model, which was trained on biomedical text and captures domain-specific semantic similarities (e.g., "hypertension" and "blood pressure" are close in vector space).

For each sentence, we compute a fixed-length representation by averaging the word vectors of all tokens, producing a 200-dimensional dense feature vector. While averaging discards word order information, it provides a simple and effective sentence-level representation that captures the overall semantic content.

The classifier is again Logistic Regression with the same configuration as the baseline. Hyperparameter selection was performed on the development set by evaluating C ∈ {0.01, 0.1, 1.0, 10.0}. C = 1.0 yielded the best development accuracy, confirming that default regularization is appropriate. The final model is trained on the training set only, and the test set is used exclusively for final evaluation.

The decision to train on the training set alone — rather than on the union of training and development sets — was made to preserve the development set as an independent validation checkpoint, which has higher methodological value given that the training set is already large (179K sentences).

### 3.3 Combined Model

As an additional experiment beyond the two required approaches, we explore whether combining bigram and embedding features yields further improvements. The TF-IDF bigram vectors (5,000 sparse features) and embedding vectors (200 dense features) are concatenated into a single 5,200-dimensional feature space using horizontal stacking. A Logistic Regression classifier is trained on this combined representation.

The motivation for this combination is that bigrams and embeddings capture complementary information: bigrams excel at detecting discriminative keyword patterns (e.g., "p =" for Results), while embeddings capture broader semantic similarity between related biomedical concepts. We hypothesize that their combination should outperform either representation in isolation.

---

## 4. Experimental Setup

### 4.1 Data Splits and Evaluation Protocol

The PubMed 20k RCT dataset provides pre-defined train, development, and test splits. We adhere to the following protocol throughout all experiments:

- The **training set** (179,373 sentences) is used exclusively for model fitting and, in the case of the baseline model, for cross-validated hyperparameter search.
- The **development set** (30,089 sentences) is used for hyperparameter selection (the C-sweep for the embeddings model) and for intermediate validation to assess generalization before final evaluation.
- The **test set** (30,018 sentences) is used only once, at the very end, to report final unbiased performance metrics.

This strict separation ensures that no modeling decision is influenced by test set performance, preventing data leakage and overfitting to the evaluation data.

### 4.2 Evaluation Metrics

We report accuracy as the primary metric for overall comparison, alongside macro-averaged F1-score, which gives equal weight to each class regardless of support and is therefore more informative in the presence of class imbalance. Per-class precision, recall, and F1-score are reported to identify class-specific strengths and weaknesses. Confusion matrices are used for detailed error analysis.

---

## 5. Results

### 5.1 Model Comparison

The following table summarizes the performance of all models on the test set:

| Model | Test Accuracy | Macro-F1 |
|---|---|---|
| TF-IDF Bigrams (Baseline) | 76.48% | 0.70 |
| TF-IDF Bigrams (Tuned) | 76.48% | 0.70 |
| Biomedical Embeddings | 77.22% | 0.71 |
| **Combined (Bigrams + Embeddings)** | **81.70%** | **0.75** |

Hyperparameter tuning for the baseline produced no change in predictions, confirming that the default Logistic Regression configuration is already optimal for this feature space. The embeddings model outperforms the baseline by a modest 0.74 percentage points, while the combined model achieves a substantial 5.22 percentage point improvement over the baseline.

### 5.2 Per-Class Performance

The following table reports per-class F1-scores for the three distinct models:

| Class | Bigrams F1 | Embeddings F1 | Combined F1 |
|---|---|---|---|
| Background | 0.56 | 0.58 | 0.64 |
| Objective | 0.58 | 0.58 | 0.60 |
| Methods | 0.84 | 0.84 | 0.89 |
| Results | 0.84 | 0.85 | 0.88 |
| Conclusions | 0.67 | 0.69 | 0.75 |

Methods and Results are consistently the easiest classes to predict across all models, likely because they contain distinctive lexical and semantic markers (statistical terms, methodological vocabulary). Objective and Background are the most challenging, as they share similar phrasing patterns when describing the research context.

### 5.3 Overfitting Analysis

To verify that our models generalize well, we compare accuracy across all three data splits. Both the bigram model (~7-point train-test gap) and the embeddings model (~4-point train-test gap) show relatively small differences, consistent with expectations for linear models of this complexity. The development and test accuracies are closely aligned in all cases, confirming that the evaluation is reliable and that no systematic overfitting has occurred.

---

## 6. Error Analysis

### 6.1 Dominant Confusion Patterns

Error analysis based on confusion matrices reveals consistent patterns across all models. The most frequent misclassification is Results predicted as Methods (1,200 errors for bigrams, 1,044 for embeddings, 780 for the combined model). This is followed by Objective confused with Background and Conclusions confused with Results.

These confusion patterns reflect genuine semantic overlap between classes. For example, a sentence such as *"survival analyses were used to assess the association between admission scores and mortality"* describes an analytical method applied to results data, making it ambiguous whether it belongs to Methods or Results.

### 6.2 Feature-Level Insights

Analysis of the bigrams most associated with misclassified Results sentences reveals that they contain method-describing phrases ("were randomized", "randomly assigned", "to receive") rather than the statistical reporting terms typical of correctly classified Results sentences ("p =", "95 ci", "p <"). This indicates that these misclassified sentences describe experimental procedures within the results section — a common pattern in RCT abstracts where authors interleave methodology with outcomes.

### 6.3 Cross-Model Error Transfer

Comparing predictions between models, we find that the embeddings model fixed 2,936 sentences that bigrams misclassified but simultaneously broke 2,712 that bigrams had correct, yielding a net gain of only 224 sentences. The combined model provides a much better trade-off: it fixes 2,322 sentences relative to the embeddings model while breaking only 977, for a net gain of 1,345 sentences. This asymmetry confirms that the combined representation is genuinely more robust rather than simply averaging the two models' errors.

### 6.4 Persistent Errors

The combined model still struggles with Objective versus Background (709 errors, slightly worse than the embeddings model's 565). This degradation occurs because both bigrams and embeddings represent these two classes similarly — their vocabulary overlaps substantially, and their semantic content is inherently close. The Objective class, being the smallest (8% of data), also has fewer training examples from which to learn discriminative patterns.

---

## 7. Discussion

### 7.1 Lexical vs. Semantic Features

The relatively small gap between bigrams (76.48%) and embeddings (77.22%) suggests that, for this task, lexical patterns and semantic representations capture partially overlapping information. Bigrams are effective at detecting highly discriminative keyword pairs such as "p =" (Results) and "to evaluate" (Objective), while embeddings excel at grouping semantically related expressions that use different surface forms. Their combination (81.70%) demonstrates that these two feature types are largely complementary — the substantial improvement comes from capturing both precise lexical cues and broader semantic context.

### 7.2 Impact of Class Imbalance

The dataset's class imbalance (Results and Methods dominate at ~65% combined, while Objective comprises only ~8%) is reflected in the per-class F1-scores: the majority classes consistently achieve F1 above 0.84, while minority classes remain below 0.65. We tested `class_weight='balanced'` during hyperparameter search, which re-weights the loss function inversely proportional to class frequencies. However, this did not improve macro-F1 or accuracy. This outcome is likely explained by the fact that even the smallest class (Objective, with approximately 14,000 training sentences) provides sufficient examples for the linear model to learn reasonable decision boundaries. The imbalance is moderate rather than extreme, and class reweighting introduces noise by amplifying the influence of minority examples that may themselves be ambiguous.

### 7.3 Strengths and Weaknesses

The primary strength of our approach lies in its simplicity and reproducibility. Logistic Regression, combined with well-chosen features, achieves competitive performance while remaining fully interpretable: we can examine which bigrams and which embedding dimensions contribute most to each class decision.

The main weakness is the reliance on averaged word vectors for sentence representation. Averaging discards word order, syntactic structure, and positional context — all of which carry discriminative information. For instance, the sequential flow of rhetorical roles within an abstract (Background typically precedes Objective, which precedes Methods) is an entirely unused signal.

---

## 8. Limitations

Several limitations of this work should be acknowledged. First, we employ a single classifier architecture (Logistic Regression) across all experiments. While this provides a controlled comparison of feature representations, more expressive classifiers such as neural networks or gradient-boosted trees might achieve higher performance. Specifically, deep learning approaches such as CNNs or LSTMs operating on token-level embeddings — rather than averaged sentence vectors — could capture word order and local context that our models discard.

Second, we do not exploit the sequential structure of abstracts. The position of a sentence within its abstract (first, middle, last) is known to be a strong predictor of its rhetorical role. Incorporating positional features or modeling the abstract as a sequence of sentences would likely improve classification, particularly for the Objective and Conclusions classes that tend to appear at predictable positions.

Third, computational constraints led us to use the 20k subset rather than the full 200k dataset. Training on the full corpus could improve performance, particularly for minority classes.

Finally, our sentence representations rely on a single embedding model (scispaCy `en_core_sci_md`). More recent contextual embedding models such as BioBERT or PubMedBERT produce context-dependent representations that could better capture the nuanced semantic differences between classes.

---

## 9. Conclusion

This project investigated sentence classification in medical abstracts using the PubMed 20k RCT dataset. We implemented and evaluated three approaches: a TF-IDF bigrams baseline (76.48% accuracy), a biomedical embeddings model (77.22%), and a combined model (81.70%). The combined model, which concatenates lexical bigram features with semantic embedding features, achieves the best performance by capturing complementary signals.

Our error analysis reveals that the dominant errors arise from genuine semantic ambiguity between classes, particularly Results–Methods and Objective–Background. These confusions reflect the inherent overlap in how researchers describe their work rather than fundamental model limitations.

The key methodological insight from this project is that even simple feature engineering — combining two complementary representations — can yield substantial improvements over individual feature types. The 5.2 percentage point gain from combination exceeds what either hyperparameter tuning or feature type selection achieved independently.

For future work, incorporating sentence position within the abstract, using contextual embeddings from pre-trained language models such as BioBERT, and employing sequence-level models that consider the rhetorical structure of entire abstracts represent the most promising directions for further improvement.

---

## 10. Reflection

Several aspects of this project required careful methodological consideration. The most significant correction during the development process involved hyperparameter selection for the embeddings model: an initial implementation performed the C-sweep directly on the test set, which constitutes data leakage. This was corrected to use the development set for all tuning decisions, reserving the test set exclusively for final evaluation. While the resulting metrics did not change (C = 1.0 was optimal in both cases), the corrected methodology is essential for the validity of the reported results.

We also spent time investigating the class imbalance problem and ultimately decided against using balanced class weights after empirical testing showed no benefit. This decision was informed by the observation that even the smallest class contains over 14,000 training examples — far more than typically required for a linear classifier to learn stable decision boundaries.

With additional time, the most impactful improvement would be incorporating sentence position features, which the literature suggests can provide a 3–5 percentage point improvement on this specific task due to the predictable rhetorical flow of RCT abstracts.

---

**Suggested Title:** *Sentence Classification of Medical Abstracts Using Lexical and Semantic Features: A Study on the PubMed RCT Dataset*

**Estimated Word Count:** ~2,800 words

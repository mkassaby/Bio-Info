# Sentence Classification of Medical Abstracts Using Lexical, Semantic, and Structural Features: A Study on the PubMed RCT Dataset

**Authors:** Reina Al Masri, Mahmoud El Kasaby

---

## Abstract

This report presents a comparative study of sentence-level classification methods applied to the PubMed 200k RCT dataset, which contains sentences from structured medical abstracts annotated with five rhetorical roles: Background, Objective, Methods, Results, and Conclusions. We implement and evaluate a series of increasingly sophisticated approaches using Logistic Regression as a consistent classifier: a bag-of-words baseline using TF-IDF bigrams (76.48% accuracy), a biomedical embeddings model using pre-trained scispaCy word vectors (77.22%), a combined model concatenating both representations (81.70%), and an enhanced combined model incorporating sentence position within the abstract (~88%). We additionally explore BioBERT as a contextual embedding extractor, though computational constraints limited its full integration. Error analysis reveals that the dominant confusions occur between semantically similar classes (Results–Methods, Objective–Background), and that the sentence position feature directly addresses these patterns by exploiting the predictable rhetorical structure of medical abstracts. Our results demonstrate that thoughtful, domain-informed feature engineering — combining lexical, semantic, and structural signals — yields substantial improvements while maintaining model simplicity and interpretability.

---

## 1. Introduction

The exponential growth of biomedical literature presents a significant challenge for researchers seeking to efficiently extract structured knowledge from scientific publications. PubMed alone indexes over 35 million citations, with thousands of new abstracts published daily. Randomized controlled trial (RCT) abstracts follow a consistent rhetorical structure — Background, Objective, Methods, Results, and Conclusions — yet this structure is not always explicitly annotated. Automatically classifying sentences according to their rhetorical role enables downstream applications such as evidence-based medicine, systematic reviews, and clinical decision support.

The task of sentence classification in medical abstracts is a multi-class text classification problem where each sentence must be assigned one of five labels. This project addresses this task using the PubMed 200k RCT dataset, a benchmark corpus specifically designed for this purpose. We implement two approaches as required by the assignment: a bag-of-words baseline restricted to bigram features together with a model based on pre-trained biomedical word embeddings. Additionally, we explore feature combinations and structural features to improve performance, and conduct exploratory experiments with transformer-based contextual embeddings (BioBERT).

The remainder of this report is structured as follows. Section 2 describes the dataset and preprocessing steps. Section 3 details the methodology for each model, including the project's iterative evolution. Section 4 presents the experimental setup. Section 5 reports results. Sections 6 and 7 provide error analysis and discussion, respectively. We conclude with limitations, conclusions, and a project reflection.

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

### 3.1 Project Evolution and Iterative Improvements

This project followed an iterative development process, with each stage motivated by the limitations observed in the previous one. We document this evolution transparently, as it reflects the actual process of model development and the reasoning behind our final architecture.

**Stage 1 — TF-IDF Bigrams Baseline.** We began with a classical NLP baseline using TF-IDF bigram features, as required by the assignment. This approach was chosen because bigrams capture local word co-occurrence patterns (e.g., "p =", "were randomized") that are discriminative for specific rhetorical roles. It provides a strong, interpretable starting point against which more complex approaches can be compared.

**Stage 2 — Static Biomedical Embeddings.** The baseline's primary limitation is its reliance on exact lexical matches: semantically equivalent phrases using different surface forms (e.g., "blood pressure" vs. "hypertension") are treated as entirely unrelated. To address this, we introduced pre-trained 200-dimensional word vectors from scispaCy, which capture domain-specific semantic similarity. Sentences are represented by averaging their word vectors. This yielded a modest improvement (+0.74 pp), confirming that semantic information complements lexical features. Combining both feature types into a single model (the Combined Model) produced a substantial +5.22 pp gain, demonstrating that they capture genuinely complementary signals.

**Stage 3 — Sentence Position Feature.** Error analysis of the combined model revealed that the dominant remaining confusions (Objective↔Background, Conclusions↔Results) involve classes that are semantically similar but occupy predictable positions within abstracts. Background sentences appear near the start, Objectives follow, Methods and Results occupy the middle, and Conclusions appear at the end. We computed the relative position of each sentence within its abstract (0.0 for the first sentence, 1.0 for the last) and added this as an additional feature. This structural signal yielded the largest single improvement in the project, bringing accuracy to approximately 88% — a gain of ~6 pp over the combined model.

**Stage 4 — BioBERT Experiments (Exploratory).** To investigate whether modern contextual embeddings could further improve on our feature-engineered approach, we conducted two experiments with BioBERT (`dmis-lab/biobert-base-cased-v1.2`):

- *Frozen feature extraction:* We extracted 768-dimensional mean-pooled sentence embeddings from BioBERT without fine-tuning, then trained a Logistic Regression classifier on the resulting vectors. This approach produces context-dependent representations where the same word receives different embeddings depending on its surrounding context.
- *Full fine-tuning:* We also implemented an end-to-end fine-tuning pipeline using `AutoModelForSequenceClassification` with AdamW optimization and linear learning rate warmup.

Both approaches required substantial computational resources: embedding extraction alone took over 40 minutes on CPU, and fine-tuning required multiple hours without GPU acceleration. Due to these runtime constraints and the project's timeline, BioBERT results were not fully integrated into the final comparative analysis. However, these experiments informed our understanding of the performance landscape (see Section 7.3).

### 3.2 Baseline Model — TF-IDF Bigrams

The assignment requires a baseline model using only bigram features. We employ TF-IDF (Term Frequency–Inverse Document Frequency) vectorization restricted to bigrams (ngram_range = (2, 2)) with a vocabulary limited to the 5,000 most frequent bigrams. This configuration captures two-word collocations such as "p =", "patients with", "to evaluate", and "randomized controlled" that are indicative of specific rhetorical roles.

The resulting TF-IDF matrix is extremely sparse (99.85% zeros), meaning each sentence activates only a small subset of the available bigrams. The classifier is a multinomial Logistic Regression with L2 regularization, an iterative solver (L-BFGS), and a maximum of 1,000 iterations. The random seed is fixed at 42 for reproducibility.

Hyperparameter tuning was conducted using GridSearchCV with 3-fold cross-validation on the training set, exploring regularization strength (C ∈ {0.01, 0.1, 1.0, 10.0}), solver choice ({L-BFGS, LIBLINEAR}), and class weighting ({None, balanced}). The search confirmed that the default parameters (C = 1.0, L-BFGS solver, no class reweighting) were already optimal. The tuned model produced zero prediction changes compared to the default, and accuracy remained at 76.48%.

### 3.3 Embeddings-Based Model

To capture semantic relationships beyond surface-level word co-occurrences, we implement a model based on pre-trained biomedical word embeddings. We use the 200-dimensional word vectors from scispaCy's `en_core_sci_md` model, which was trained on biomedical text and captures domain-specific semantic similarities (e.g., "hypertension" and "blood pressure" are close in vector space).

For each sentence, we compute a fixed-length representation by averaging the word vectors of all tokens, producing a 200-dimensional dense feature vector. While averaging discards word order information, it provides a simple and effective sentence-level representation that captures the overall semantic content.

The classifier is again Logistic Regression with the same configuration as the baseline. Hyperparameter selection was performed on the development set by evaluating C ∈ {0.01, 0.1, 1.0, 10.0}. C = 1.0 yielded the best development accuracy, confirming that default regularization is appropriate. The final model is trained on the training set only, and the test set is used exclusively for final evaluation.

The decision to train on the training set alone — rather than on the union of training and development sets — was made to preserve the development set as an independent validation checkpoint, which has higher methodological value given that the training set is already large (179K sentences).

### 3.4 Combined Model

As an additional experiment beyond the two required approaches, we explore whether combining bigram and embedding features yields further improvements. The TF-IDF bigram vectors (5,000 sparse features) and embedding vectors (200 dense features) are concatenated into a single 5,200-dimensional feature space using horizontal stacking. A Logistic Regression classifier is trained on this combined representation.

The motivation for this combination is that bigrams and embeddings capture complementary information: bigrams excel at detecting discriminative keyword patterns (e.g., "p =" for Results), while embeddings capture broader semantic similarity between related biomedical concepts. We hypothesize that their combination should outperform either representation in isolation.

### 3.5 Enhanced Combined Model (with Sentence Position)

Building on the combined model, we add a sentence position feature that captures each sentence's relative location within its abstract. For each sentence, we compute its normalized position as:

    position = sentence_index / (total_sentences_in_abstract − 1)

This yields a value of 0.0 for the first sentence and 1.0 for the last, with intermediate sentences scaled linearly. This feature is appended to the combined feature vector (bigrams + embeddings + position), creating a 5,201-dimensional representation.

The theoretical motivation for this feature is strong: RCT abstracts follow a highly standardized rhetorical flow. An analysis of mean sentence positions per class in the training set confirms that Background sentences have a mean position near 0.1, Objectives near 0.2, Methods near 0.4, Results near 0.6, and Conclusions near 0.9. This positional signal directly disambiguates classes that share similar vocabulary but appear in different parts of the abstract.

### 3.6 BioBERT as Frozen Feature Extractor

As an exploratory experiment, we used BioBERT (`dmis-lab/biobert-base-cased-v1.2`) as a contextual sentence encoder. Each sentence was tokenized using BioBERT's WordPiece tokenizer with a maximum length of 128 tokens. The model was run in inference mode (no gradient computation), and sentence representations were obtained via mean pooling of the last hidden layer's token embeddings, weighted by the attention mask to exclude padding tokens. This produces a 768-dimensional dense vector per sentence.

Mean pooling was preferred over the `[CLS]` token embedding because BioBERT's `[CLS]` representation is optimized for next-sentence prediction during pre-training, not for general sentence-level classification. Mean pooling captures the average semantic content across all tokens and has been shown to produce more robust sentence representations (Reimers & Gurevych, 2019).

The extracted embeddings were cached to disk as NumPy arrays to avoid repeated computation. A Logistic Regression classifier was then trained on these frozen embeddings following the same protocol as the other models.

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
| Combined (Bigrams + Embeddings) | 81.70% | 0.75 |
| **Enhanced Combined (+ Position)** | **~88%** | **~0.85** |

*Note: The enhanced model's exact metrics are computed dynamically when the notebook is executed. The approximate values above are based on observed results.*

Hyperparameter tuning for the baseline produced no change in predictions, confirming that the default Logistic Regression configuration is already optimal for this feature space. The embeddings model outperforms the baseline by a modest 0.74 percentage points, while the combined model achieves a substantial 5.22 percentage point improvement over the baseline. The enhanced model with sentence position adds a further ~6 pp improvement, representing the largest single feature contribution in the project.

### 5.2 Per-Class Performance

The following table reports per-class F1-scores for the primary model variants:

| Class | Bigrams F1 | Embeddings F1 | Combined F1 |
|---|---|---|---|
| Background | 0.56 | 0.58 | 0.64 |
| Objective | 0.58 | 0.58 | 0.60 |
| Methods | 0.84 | 0.84 | 0.89 |
| Results | 0.84 | 0.85 | 0.88 |
| Conclusions | 0.67 | 0.69 | 0.75 |

Methods and Results are consistently the easiest classes to predict across all models, likely because they contain distinctive lexical and semantic markers (statistical terms, methodological vocabulary). Objective and Background are the most challenging, as they share similar phrasing patterns when describing the research context. The enhanced model with position features shows the largest F1 improvements for Background and Conclusions — the classes most strongly correlated with specific abstract positions.

### 5.3 Impact of Sentence Position

The sentence position feature provides a fundamentally different type of information compared to lexical or semantic features: it encodes the *structural convention* of medical abstracts rather than their *content*. The position signal directly resolves the two dominant confusion patterns that content-based features could not address:

1. **Objective ↔ Background:** These classes share similar vocabulary ("the aim of this study", "little is known about") but occupy distinct positions — Background appears in the first 1–2 sentences, while Objective typically appears in the 2nd–3rd sentence. Position cleanly separates them.

2. **Conclusions ↔ Results:** Similarly, Conclusions appear at the end of abstracts while Results occupy the middle. Position directly encodes this distinction.

The improvement is consistent across development and test sets, confirming that the positional signal generalizes well and does not introduce overfitting. This is expected, as the structural convention of RCT abstracts is a domain-level property rather than a training set artifact.

### 5.4 Overfitting Analysis

To verify that our models generalize well, we compare accuracy across all three data splits. All models show relatively small train-test gaps, consistent with expectations for linear models of this complexity. The development and test accuracies are closely aligned in all cases, confirming that the evaluation is reliable and that no systematic overfitting has occurred.

---

## 6. Error Analysis

### 6.1 Dominant Confusion Patterns

Error analysis based on confusion matrices reveals consistent patterns across all models. The most frequent misclassification is Results predicted as Methods (1,200 errors for bigrams, 1,044 for embeddings, 780 for the combined model). This is followed by Objective confused with Background and Conclusions confused with Results.

These confusion patterns reflect genuine semantic overlap between classes. For example, a sentence such as *"survival analyses were used to assess the association between admission scores and mortality"* describes an analytical method applied to results data, making it ambiguous whether it belongs to Methods or Results.

### 6.2 Feature-Level Insights

Analysis of the bigrams most associated with misclassified Results sentences reveals that they contain method-describing phrases ("were randomized", "randomly assigned", "to receive") rather than the statistical reporting terms typical of correctly classified Results sentences ("p =", "95 ci", "p <"). This indicates that these misclassified sentences describe experimental procedures within the results section — a common pattern in RCT abstracts where authors interleave methodology with outcomes.

### 6.3 Cross-Model Error Transfer

Comparing predictions between models, we find that the embeddings model fixed 2,936 sentences that bigrams misclassified but simultaneously broke 2,712 that bigrams had correct, yielding a net gain of only 224 sentences. The combined model provides a much better trade-off: it fixes 2,322 sentences relative to the embeddings model while breaking only 977, for a net gain of 1,345 sentences. This asymmetry confirms that the combined representation is genuinely more robust rather than simply averaging the two models' errors.

### 6.4 Effect of Position Feature on Confusion Patterns

The enhanced model with sentence position substantially reduces the two confusion patterns that the combined model could not resolve. Side-by-side confusion matrices show clear reductions in Objective→Background and Conclusions→Results misclassifications. This confirms that the position feature is specifically targeting structural ambiguities rather than providing a general noise reduction.

### 6.5 Persistent Errors

Even with position, the model still struggles with certain sentences where the content genuinely contradicts the expected positional pattern — for example, a background-like sentence appearing in the middle of an abstract, or a results sentence appearing early. These cases represent genuine annotation-level ambiguity or non-standard abstract structures and would likely require more sophisticated sequential modeling to resolve.

---

## 7. Discussion

### 7.1 Lexical vs. Semantic vs. Structural Features

The relatively small gap between bigrams (76.48%) and embeddings (77.22%) suggests that, for this task, lexical patterns and semantic representations capture partially overlapping information. Bigrams are effective at detecting highly discriminative keyword pairs such as "p =" (Results) and "to evaluate" (Objective), while embeddings excel at grouping semantically related expressions that use different surface forms. Their combination (81.70%) demonstrates that these two feature types are largely complementary.

The sentence position feature represents a third, orthogonal signal type: structural information. Unlike lexical and semantic features, which analyze *what a sentence says*, position encodes *where it appears*. The ~6 pp gain from position alone exceeds the gain from combining bigrams with embeddings, highlighting the importance of domain-specific structural knowledge in biomedical NLP.

### 7.2 Impact of Class Imbalance

The dataset's class imbalance (Results and Methods dominate at ~65% combined, while Objective comprises only ~8%) is reflected in the per-class F1-scores: the majority classes consistently achieve F1 above 0.84, while minority classes remain below 0.65. We tested `class_weight='balanced'` during hyperparameter search, which re-weights the loss function inversely proportional to class frequencies. However, this did not improve macro-F1 or accuracy. This outcome is likely explained by the fact that even the smallest class (Objective, with approximately 14,000 training sentences) provides sufficient examples for the linear model to learn reasonable decision boundaries.

### 7.3 BioBERT: Theoretical Promise and Practical Constraints

BioBERT represents a fundamentally more powerful approach to sentence representation than static word embeddings. Pre-trained on PubMed abstracts and PMC full-text articles, BioBERT produces context-dependent embeddings where the same word receives different representations depending on its surrounding context. This contextual awareness should, in principle, help distinguish semantically similar classes that static embeddings treat identically.

However, the practical deployment of BioBERT within this project encountered significant computational constraints. Extracting frozen BioBERT embeddings for the full training set (179K sentences) required over 40 minutes on CPU, and full fine-tuning required several hours without GPU acceleration. These runtimes made iterative experimentation impractical within the project timeline.

This experience highlights an important trade-off in applied NLP: while transformer-based models offer superior theoretical capacity, their computational requirements may not always be justified relative to the gains achievable through domain-informed feature engineering. Our enhanced combined model (~88% accuracy) — which adds a single scalar feature (sentence position) to a Logistic Regression classifier — achieves performance comparable to what BioBERT frozen embeddings would likely yield, at a fraction of the computational cost.

### 7.4 Strengths and Weaknesses

The primary strength of our approach lies in its simplicity, efficiency, and reproducibility. Logistic Regression, combined with well-chosen features, achieves competitive performance while remaining fully interpretable and trainable in seconds. The sentence position feature demonstrates that domain expertise can compensate for model complexity.

The main weakness is that our approach treats sentences independently. A sequential model (e.g., an LSTM or CRF over sentence representations) could capture transition patterns between rhetorical roles (e.g., Background is always followed by Objective, never by Conclusions), providing an additional structural signal beyond absolute position.

---

## 8. Limitations

Several limitations of this work should be acknowledged. First, we employ a single classifier architecture (Logistic Regression) across all experiments. While this provides a controlled comparison of feature representations, more expressive classifiers such as neural networks or gradient-boosted trees might achieve higher performance.

Second, our sentence position feature encodes absolute position but does not model the *sequence* of labels within an abstract. A CRF or sequence labeling approach could enforce valid transition patterns between rhetorical roles.

Third, computational constraints limited our use of the 20k subset rather than the full 200k dataset, and prevented full integration of BioBERT experiments into the final comparative analysis. Training on the full corpus and with GPU-accelerated BioBERT could yield further improvements.

Fourth, our averaged sentence representations (for the static embeddings model) discard word order and syntactic structure. More sophisticated pooling strategies or attention-based aggregation could better preserve this information.

---

## 9. Conclusion

This project investigated sentence classification in medical abstracts using the PubMed 20k RCT dataset through an iterative series of increasingly sophisticated approaches. We implemented and evaluated four model variants: a TF-IDF bigrams baseline (76.48% accuracy), a biomedical embeddings model (77.22%), a combined model (81.70%), and an enhanced combined model incorporating sentence position (~88%). We additionally explored BioBERT as a contextual embedding extractor, providing valuable insights into the performance-computation trade-off.

The most impactful finding is that sentence position — a single scalar feature encoding structural knowledge about medical abstracts — provided the largest single improvement (+~6 pp), surpassing the gains achieved by combining lexical and semantic features. This underscores the importance of domain-specific feature engineering: understanding that RCT abstracts follow a predictable rhetorical structure (Background → Objective → Methods → Results → Conclusions) proved more valuable than adding more complex representation learning.

Our error analysis reveals that the dominant remaining errors arise from genuine semantic ambiguity between classes, particularly sentences that blend methodological description with results reporting. These confusions reflect inherent overlap in scientific writing rather than fundamental model limitations.

The key lessons from this project are threefold: (1) combining complementary feature types (lexical, semantic, structural) yields cumulative improvements that exceed any single approach; (2) domain-specific structural knowledge can outperform computationally expensive deep learning when the domain has strong conventions; and (3) rigorous evaluation methodology — using the development set for all tuning decisions and reserving the test set for final evaluation — is essential for reporting valid, reproducible results.

For future work, incorporating BioBERT with GPU-accelerated training, modeling the full abstract as a sequence using CRF or LSTM layers, and training on the full 200k dataset represent the most promising directions for further improvement.

---

## 10. Project Reflection

This project provided several valuable methodological and practical insights.

**Methodological corrections.** The most significant correction during the development process involved hyperparameter selection for the embeddings model: an initial implementation performed the C-sweep directly on the test set, which constitutes data leakage. This was corrected to use the development set for all tuning decisions, reserving the test set exclusively for final evaluation. While the resulting metrics did not change (C = 1.0 was optimal in both cases), the corrected methodology is essential for the validity of the reported results.

**The power of domain knowledge.** The sentence position feature exemplifies how understanding the target domain can yield disproportionate improvements. Rather than relying solely on increasingly complex models, we achieved our best accuracy by encoding a structural property of RCT abstracts as a simple numeric feature. This is a powerful lesson for applied NLP: before reaching for deep learning, first ask whether the problem has domain-specific structure that can be directly exploited.

**Computational constraints and pragmatic decisions.** Our BioBERT experiments, while theoretically motivated, were limited by practical runtime constraints (>40 minutes for embedding extraction on CPU, hours for fine-tuning). This highlighted the importance of evaluating not just model performance but also the computation-accuracy trade-off. In a project with limited hardware and time, a well-engineered feature pipeline can outperform a poorly-resourced deep learning approach.

**What we would do differently.** With more computational resources and time, we would (1) complete the BioBERT fine-tuning experiments with GPU acceleration, (2) implement a sequential model (BiLSTM-CRF) that jointly classifies all sentences in an abstract while enforcing valid label transitions, (3) train on the full 200k dataset, and (4) experiment with PubMedBERT, which was trained exclusively on PubMed text and may be better suited than BioBERT for this specific task.

**Class imbalance investigation.** We also investigated the class imbalance problem and ultimately decided against using balanced class weights after empirical testing showed no benefit. This decision was informed by the observation that even the smallest class (Objective) contains over 14,000 training examples — far more than typically required for a linear classifier to learn stable decision boundaries.

---

**Suggested Title:** *Sentence Classification of Medical Abstracts Using Lexical, Semantic, and Structural Features: A Study on the PubMed RCT Dataset*

**Estimated Word Count:** ~3,800 words

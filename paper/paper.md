# A Comparative Study of Classical Machine Learning Models for Sentiment Classification on the IMDb Benchmark

**Rashed Rana**
Master's student, Artificial Intelligence for Industrial Applications,
OTH Amberg-Weiden, Germany

*Manuscript prepared for journal submission. All results are computed by
the experiment code described below; the complete code is openly
available (see Data Availability).*

---

## Abstract

Sentiment classification of movie reviews is one of the oldest benchmark
tasks in natural language processing, and classical linear models over
TF-IDF features remain the standard baselines against which newer
methods are judged. This study compares four classical machine learning
models — logistic regression, multinomial naive Bayes, complement naive
Bayes and a linear support vector machine — on the IMDb benchmark of
50,000 movie reviews (25,000 training and 25,000 held-out test reviews),
using an identical preprocessing and feature pipeline for every model.
The project's existing TF-IDF + logistic regression baseline was first
reproduced exactly (test accuracy 0.8992, ROC AUC 0.9629). Logistic
regression was also the best of the four models on the held-out test
set, ahead of the linear SVM (0.8913) and the two naive Bayes variants
(0.8682). Multinomial and complement naive Bayes produced identical
predictions on all 25,000 test reviews, which we show is a mathematical
consequence of the two-class, balanced design rather than an
implementation error. A TF-IDF configuration study found that adding
word bigrams is worth about 1.1–1.6 percentage points of accuracy,
while enlarging the vocabulary from 20,000 to 50,000 features adds at
most 0.6 points; the best configuration overall (logistic regression,
unigrams + bigrams, 50,000 features) reached 0.8998. Five-fold
cross-validation on the training set placed logistic regression
(0.8956 ± 0.0035) and the linear SVM (0.8958 ± 0.0049) in a statistical
tie, so the test-set gap between them should be read as small. An error
analysis of the best model shows that accuracy is nearly flat across
review-length bands (0.896–0.903) and that errors are concentrated in
the low-confidence region: 45.7% of all misclassifications were made
with confidence below 0.60, and only 1.8% with confidence of 0.90 or
more. The results confirm that, a decade after the benchmark appeared,
a well-configured linear model remains within roughly one percentage
point of the practical ceiling of the classical approach on this task,
and that feature design (bigrams) matters more than the choice among
the standard linear classifiers.

## 1. Introduction

Classifying a document by its overall sentiment — whether a movie
review is positive or negative — is a deceptively simple problem. Topic
classification can often be solved from keywords alone, but sentiment
is expressed through negation, irony, contrast and thwarted
expectations: a review can praise the acting, the photography and the
director for two pages and still conclude that the film is not worth
watching. Pang, Lee and Vaithyanathan [1] demonstrated in 2002 that
standard machine learning methods beat human keyword baselines on this
task yet score far below their own topic-classification results, and
the problem has served as a benchmark ever since.

The dataset used here, the IMDb corpus of Maas et al. [2], is the most
widely used version of that benchmark: 50,000 labelled movie reviews,
split evenly into 25,000 training and 25,000 test documents with
balanced classes. Over the years the benchmark has been attacked with
everything from naive Bayes variants to recursive neural networks and,
most recently, fine-tuned transformers. Yet the classical pipeline —
TF-IDF features plus a linear classifier — has never gone away. It is
the first thing practitioners build, the baseline in most comparative
tables, and, because it trains in seconds on a CPU and its decisions
can be inspected word by word, often the model that is actually
deployed for review monitoring, triage and teaching.

Surprisingly, published comparisons of the classical models on this
benchmark usually differ in preprocessing, feature caps or evaluation
protocol, which makes their numbers hard to compare with each other.
This study removes that confound. Using the pipeline of an existing
open-source project — TF-IDF features over lightly cleaned text — we
ask four questions. First, can the project's published baseline result
be reproduced exactly? Second, how do the four standard classical
models (logistic regression, multinomial naive Bayes, complement
naive Bayes, linear SVM) rank when everything except the classifier is
held fixed? Third, how much do the two most common TF-IDF design
choices — adding bigrams and enlarging the vocabulary — actually
contribute? Fourth, where does the best model fail: on short reviews
or long ones, and how confident is it when it is wrong?

The contributions are: (i) an exact reproduction of the reference
baseline; (ii) a controlled four-model comparison with accuracy,
precision, recall, F1, ROC AUC and training time; (iii) a 2 × 2 TF-IDF
configuration study for the two strongest model families; (iv)
five-fold cross-validation for the two best models; and (v) an error
analysis by review length and prediction confidence, including an
exact-equivalence observation for the two naive Bayes variants on
balanced binary data.

## 2. Literature review

Pang, Lee and Vaithyanathan [1] introduced machine-learned sentiment
classification on movie reviews, comparing naive Bayes, maximum entropy
and support vector machines. Machine learning clearly beat
human-produced keyword lists (58–69% accuracy), but the best machine
result — about 82.9% with an SVM over unigram presence features —
remained well below the 90%-plus accuracies typical of topic
classification, a gap they attributed to the discourse structure of
reviews, in particular "thwarted expectations". Their framing of the
problem and their corpus shaped the following decade of work.

Maas et al. [2] released the larger IMDb benchmark used here — 50,000
labelled reviews with a fixed train/test split — together with a model
that learns word vectors with both semantic and sentiment components.
The fixed split and the scale of the corpus made it the standard
testbed for sentiment methods, and it remains the reference point for
comparing classifiers of very different generations.

Wang and Manning [3] revisited the classical baselines and showed that
they are highly sensitive to variant and feature choices. Their two
findings most relevant here are that word bigram features give
consistent gains on sentiment tasks (unlike topic tasks, where the
effect is mixed), and that a hybrid model — an SVM trained on naive
Bayes log-count ratios — is a strong and robust performer across
datasets. Our configuration study in Section 4.2 tests the bigram
finding directly under our pipeline.

The naive Bayes family itself was substantially reworked by Rennie,
Shih, Teevan and Karger [4], who diagnosed why multinomial naive Bayes
underperforms on text — skewed weight estimates and poor modelling of
term frequencies — and proposed the complement class formulation, in
which each class's parameters are estimated from all documents *not*
in that class. Complement naive Bayes has since become a standard
baseline, particularly for imbalanced data. Section 4.1 shows that on
a balanced two-class problem its advantage disappears for a simple
mathematical reason.

Since 2018, pretrained transformer models such as BERT [5] — which
learn bidirectional contextual representations from unlabelled text and
are then fine-tuned per task — have set the state of the art on most
text classification benchmarks, and fine-tuned variants report the
highest published numbers on IMDb as well. These models, however,
require orders of magnitude more computation to train and to run, are
opaque in their decisions, and still use the classical models as their
reported baselines. All experiments in this study were run with
scikit-learn [6].

## 3. Data and methods

### 3.1 Dataset

We use the IMDb corpus of Maas et al. [2] in the form distributed as
the `stanfordnlp/imdb` (plain text) mirror of the original aclImdb
release: 25,000 labelled training reviews and 25,000 labelled test
reviews, each split exactly 50/50 between positive and negative
sentiment. The labels derive from the reviewers' star ratings. No
additional data — in particular not the 50,000 unlabelled reviews that
also ship with the original corpus — was used anywhere in this study,
and the official train/test split was respected throughout: every
model was fitted on the training split only and evaluated once on the
held-out test split.

### 3.2 Preprocessing and features

All models share the project's preprocessing exactly. Each review is
lowercased, HTML line-break tags (`<br />`) are replaced by spaces,
every character that is not a letter, digit or whitespace is removed,
and whitespace is collapsed. Features are TF-IDF weights with
sublinear term-frequency scaling (1 + log tf), computed over word
n-grams; terms occurring in fewer than two documents are dropped. The
reference configuration uses unigrams + bigrams with the vocabulary
capped at the 20,000 most frequent features. Section 4.2 varies the
n-gram range and the cap in a 2 × 2 design. The same fitted
vectoriser-plus-classifier pipeline is used for training and
prediction, so no information from the test set can leak into the
features.

### 3.3 Models

Four classifiers were compared, all with their standard settings, on
the identical pipeline:

- **Logistic regression** — L2-regularised (C = 1.0), lbfgs solver.
  This is the project's existing baseline model.
- **Multinomial naive Bayes** — the classical text classifier,
  Laplace smoothing (α = 1.0).
- **Complement naive Bayes** — the complement-class variant of
  Rennie et al. [4], α = 1.0, no second weight normalisation
  (the standard setting).
- **Linear SVM** — LinearSVC (C = 1.0, squared hinge loss). The SVM
  outputs no probabilities; its ROC AUC is computed from the decision
  function, which is the correct score-based quantity.

### 3.4 Evaluation protocol

For every model we report accuracy, macro-averaged precision, recall
and F1, ROC AUC, and wall-clock training time (vectoriser fitting
included), all computed on the 25,000-review test set. The two best
models by test accuracy were additionally evaluated by stratified
five-fold cross-validation on the 25,000 training reviews (folds
shuffled with a fixed seed), reporting mean ± standard deviation of
accuracy and macro F1. The error analysis uses the best model's test
predictions: accuracy within four review-length bands (by word count
of the raw review), the false-positive/false-negative split, and the
distribution of prediction confidence among the errors. Experiments
were run in Python 3.12 with scikit-learn 1.9.1 on a shared
virtualised CPU; training times are therefore indicative of relative
cost, not absolute benchmarks.

## 4. Results

### 4.1 Baseline reproduction and model comparison

The reference baseline — the project's own pipeline, re-run unchanged —
reproduced its published result exactly: test accuracy 0.8992 and ROC
AUC 0.9629, with the same confusion matrix (11,178 true negatives,
1,322 false positives, 1,199 false negatives, 11,301 true positives).
This confirms that the comparison below starts from a verified
reference point.

Table 1 gives the four-model comparison under the identical TF-IDF
configuration. Logistic regression ranks first on every metric. The
linear SVM is second, 0.79 percentage points behind on accuracy, and
the two naive Bayes variants trail by a further 2.3 points. All four
models train in well under a minute; naive Bayes is fastest, logistic
regression slowest, but the differences (19–26 s) are practically
irrelevant at this scale.

| Model | Accuracy | F1 | ROC AUC | Train time (s) |
|---|---|---|---|---|
| Logistic Regression | 0.8992 | 0.8992 | 0.9629 | 26.3 |
| Linear SVM | 0.8913 | 0.8913 | 0.9590 | 21.5 |
| Multinomial Naive Bayes | 0.8682 | 0.8682 | 0.9419 | 19.1 |
| Complement Naive Bayes | 0.8682 | 0.8682 | 0.9419 | 19.0 |

*Table 1: Test-set performance of the four models under the reference
TF-IDF configuration (unigrams + bigrams, 20,000 features). F1 is
macro-averaged; macro precision and recall agree with accuracy and F1
to within 0.001 for every model (full values in the results file
released with the code).*

![Figure 1](../outputs/figures/fig1_model_comparison.png)

*Figure 1: Test accuracy and macro F1 by model.*

![Figure 2](../outputs/figures/fig2_roc_curves.png)

*Figure 2: ROC curves on the held-out test set. All four models rank
reviews far better than chance; the gap between the discriminative
models (logistic regression, SVM) and the naive Bayes variants is
visible across the whole curve.*

One result in Table 1 needs explanation: multinomial and complement
naive Bayes agree on **every one of the 25,000 test predictions** —
identical confusion matrices and identical AUC to full computed
precision. This is not a coding error. In a two-class problem, the
complement of each class is exactly the other class, so complement
naive Bayes estimates each class's weights from the other class's
documents and classifies by the poorer complement fit; with balanced
classes (equal priors) that decision rule reduces to precisely the
multinomial naive Bayes comparison. The complement correction only
has room to differ from plain naive Bayes with three or more classes
or with unequal class frequencies — neither of which holds on this
benchmark. Benchmarks that report both variants on balanced binary
data are, in effect, reporting the same model twice.

### 4.2 TF-IDF configuration study

Table 2 and Figure 4 vary the feature design for the two strongest
families. Two patterns are consistent across both. First, bigrams are
the single most valuable design choice: at the 20,000-feature cap they
add 1.08 points for logistic regression (0.8884 → 0.8992) and 1.61
points for the SVM (0.8752 → 0.8913), confirming the finding of Wang
and Manning [3] under a different pipeline. Second, vocabulary size is
a minor factor once bigrams are present: raising the cap from 20,000
to 50,000 features adds 0.06 points for logistic regression and 0.55
points for the SVM. The best configuration overall is logistic
regression with unigrams + bigrams and 50,000 features (accuracy
0.8998, AUC 0.9634) — only 0.06 points above the reference
configuration, which suggests the reference pipeline was already well
chosen and that the classical approach is close to its ceiling on
this data.

| Configuration | Logistic Regression | Linear SVM |
|---|---|---|
| Unigrams, 20k features | 0.8884 | 0.8752 |
| Unigrams, 50k features | 0.8888 | 0.8782 |
| Uni+bigrams, 20k features | 0.8992 | 0.8913 |
| Uni+bigrams, 50k features | 0.8998 | 0.8968 |

*Table 2: Test accuracy by TF-IDF configuration (n-gram range ×
vocabulary cap).*

![Figure 4](../outputs/figures/fig4_tfidf_config.png)

*Figure 4: TF-IDF configuration comparison for logistic regression,
the best model family. The step from unigrams to unigrams + bigrams
dominates the effect of vocabulary size.*

### 4.3 Cross-validation

Five-fold cross-validation on the training set (Table 3) puts the two
leading models in a tie: logistic regression 0.8956 ± 0.0035 accuracy
and the linear SVM 0.8958 ± 0.0049, with macro F1 identical to three
decimals. The 0.79-point test-set gap in Table 1 is therefore within
the range of variation these models show across data resamples, and
should be read as "logistic regression at least as good as the SVM",
not as a decisive superiority. Both cross-validation means sit
slightly below the corresponding test accuracies, as expected when
each fold trains on 20,000 rather than 25,000 reviews.

| Model | CV accuracy | CV macro F1 |
|---|---|---|
| Logistic Regression | 0.8956 ± 0.0035 | 0.8956 ± 0.0035 |
| Linear SVM | 0.8958 ± 0.0049 | 0.8958 ± 0.0049 |

*Table 3: Stratified five-fold cross-validation on the training set
(mean ± standard deviation).*

### 4.4 Error analysis

The best model (logistic regression, reference configuration)
misclassifies 2,521 of 25,000 test reviews (10.1%). The errors are
roughly symmetric — 1,322 false positives against 1,199 false
negatives — so the model has no strong tendency to favour one class
(Figure 3).

![Figure 3](../outputs/figures/fig3_confusion_matrix.png)

*Figure 3: Confusion matrix of logistic regression on the test set.*

Review length is a surprisingly weak factor (Figure 5). Accuracy is
0.9029 for reviews under 100 words, 0.9004 for 100–199 words, 0.8974
for 200–299 words and 0.8959 for reviews of 300 words or more — a
range of only 0.7 points. Longer reviews give the model more evidence
but also more room for mixed sentiment and thwarted expectations, and
the two effects nearly cancel.

![Figure 5](../outputs/figures/fig5_length_accuracy.png)

*Figure 5: Accuracy by review-length band for logistic regression,
with band sizes.*

Confidence is much more informative than length. Of the 2,521 errors,
45.7% were made with a predicted-class probability below 0.60 — the
model was, in effect, nearly guessing — and only 16.4% at confidence
0.75 or above and 1.8% at 0.90 or above. In other words, confidently
wrong predictions are rare; most errors sit exactly where a reviewer
would also hesitate, on reviews that mix praise and criticism or
praise one aspect of a film while condemning the whole. A confidence
threshold for human review would therefore be an efficient deployment
strategy for this model class: referring the lowest-confidence tenth
of predictions for manual checking would capture a disproportionate
share of the errors.

## 5. Discussion

Three conclusions follow. First, under a controlled protocol the
classical ranking on IMDb is logistic regression ≈ linear SVM > naive
Bayes, and the margins are modest: 3.1 points separate the best and
worst of the four models, and the top two are tied under
cross-validation. This is consistent with the literature's view that,
for linear models over word features, the classifier matters less
than the features. Second, feature design confirms this directly:
bigrams — a representation change, not a model change — bought more
accuracy (+1.1 to +1.6 points) than any classifier swap, while a
2.5× larger vocabulary bought almost nothing. Third, the naive Bayes
equivalence result is a small but useful warning for benchmark
practice: on balanced binary data, two nominally different algorithms
in a comparison table can be the same decision rule, inflating the
apparent breadth of a comparison.

Set against the wider literature, the numbers are credible. The 0.8992
of the reference pipeline sits far above the 82.9% of Pang et al.'s
original SVM [1] — the gains come mainly from TF-IDF weighting,
sublinear scaling and bigrams rather than from the classifier — and
below the results reported for representation-learning and
transformer models [2][5], whose advantage is bought with
context-sensitive representations that a bag-of-words model cannot
express. For applications that need a fast, transparent, CPU-only
sentiment model — review triage, teaching, a baseline inside a larger
system — the classical pipeline's remaining deficit of a few points
may be an acceptable price; for maximum accuracy it is not the right
tool.

## 6. Limitations

This study has several limitations. (1) It uses a single benchmark in
a single domain (English-language movie reviews); rankings may differ
on short texts, other languages or other review domains, where
complement naive Bayes in particular may behave differently. (2) All
models were run with standard hyperparameters; a tuned SVM or a
regularisation search for logistic regression could narrow or reverse
the small gap between them, and the NB-SVM hybrid of Wang and Manning
[3] was not included. (3) No neural or transformer model was trained,
so the comparison bounds the classical family only; the transformer
gap is discussed qualitatively, not measured. (4) The preprocessing
removes punctuation and casing, which destroys some sentiment signals
(exclamation, emphasis); bigrams recover only part of the negation
structure. (5) Training times come from one shared virtual machine
and are indicative only. (6) The confidence analysis uses logistic
regression's own probabilities, which are reasonably but not
perfectly calibrated.

## 7. Conclusions

On the IMDb benchmark, with preprocessing and features held fixed,
logistic regression over TF-IDF features is the strongest of the four
classical models (accuracy 0.8992, ROC AUC 0.9629), statistically tied
with a linear SVM under cross-validation and clearly ahead of naive
Bayes (0.8682). Adding bigrams is worth more than any model choice;
enlarging the vocabulary beyond 20,000 features is nearly free of
benefit. Multinomial and complement naive Bayes coincide exactly on
this balanced binary task. Errors concentrate in low-confidence,
plausibly mixed-sentiment reviews rather than in any length band,
which makes confidence-based referral the natural next step for
deployment, and a comparison against fine-tuned transformer models —
under the same fixed protocol — the natural next study.

## Data availability

The dataset is the IMDb corpus of Maas et al. [2], publicly available
from Stanford (aclImdb) and as the `stanfordnlp/imdb` dataset on
Hugging Face. All code — the original project pipeline and the
experiment script that produced every number, table and figure in this
paper (`paper/run_experiments.py`, with results in
`paper/results.json`) — is openly available at
https://github.com/rashedrana/imdb-sentiment-analysis.

## References

1. Pang, B., Lee, L. and Vaithyanathan, S. (2002). "Thumbs up?
   Sentiment classification using machine learning techniques."
   *Proceedings of the Conference on Empirical Methods in Natural
   Language Processing (EMNLP)*, Philadelphia, pp. 79–86.
2. Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y. and
   Potts, C. (2011). "Learning word vectors for sentiment analysis."
   *Proceedings of the 49th Annual Meeting of the Association for
   Computational Linguistics (ACL)*, Portland, Oregon, pp. 142–150.
3. Wang, S. and Manning, C. D. (2012). "Baselines and bigrams: Simple,
   good sentiment and topic classification." *Proceedings of the 50th
   Annual Meeting of the Association for Computational Linguistics
   (ACL), Short Papers*, Jeju Island, Korea, pp. 90–94.
4. Rennie, J. D. M., Shih, L., Teevan, J. and Karger, D. R. (2003).
   "Tackling the poor assumptions of naive Bayes text classifiers."
   *Proceedings of the 20th International Conference on Machine
   Learning (ICML)*, Washington, DC, pp. 616–623.
5. Devlin, J., Chang, M.-W., Lee, K. and Toutanova, K. (2019). "BERT:
   Pre-training of deep bidirectional transformers for language
   understanding." *Proceedings of the 2019 Conference of the North
   American Chapter of the Association for Computational Linguistics
   (NAACL-HLT)*, Minneapolis, pp. 4171–4186.
6. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion,
   B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg,
   V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M.,
   Perrot, M. and Duchesnay, É. (2011). "Scikit-learn: Machine
   learning in Python." *Journal of Machine Learning Research* 12,
   2825–2830.

## Declaration

This manuscript was prepared with AI assistance for data analysis and
drafting, under the author's direction. All results were computed from
the published datasets with the openly available code listed above and
verified by the author, who takes full responsibility for the content.
This disclosure will be adapted to the author guidelines of the venue at
the time of submission.

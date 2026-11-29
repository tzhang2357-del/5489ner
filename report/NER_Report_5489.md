# English Named Entity Recognition

**Course Project Report**

CITY UNIVERSITY OF HONG KONG

CS5489 · Machine Learning: Algorithms and Applications

*Comparing CRF and BERT under different training data budgets*

Submitted by

| Team member | Student ID |
|---|---|
| WANG Chengru | 60254685 |
| ZHANG Tongwei | 61091750 |
| Xu Shenghao | 61115726 |

Report date: 29 November 2026

---

## Abstract

We compared a linear-chain conditional random field (CRF) with a fine-tuned BERT on English CoNLL-2003. On the same 3,453 test sentences, BERT achieved 91.17% entity-level micro-F1 with all training data, compared with 80.65% for the CRF. With a shared 10% sample, the scores were 85.02% and 71.48%. Organizations showed the largest full-data gain by type. Within the CRF, word shape and affixes produced the largest validation improvement (+10.17 points). A word-cluster feature added 0.27 points, with a document-bootstrap interval spanning zero. Repeated 10% draws quantified variation for the CRF; the comparison between models at 10% uses one shared draw.

## 1 Introduction

Named entity recognition locates mentions in text and assigns each a type. A system can identify "Munich Re" as a complete phrase and still make an error by calling the company a person. Our evaluation therefore requires both the boundaries and the type to match the reference annotation.

We investigated three questions. RQ1 asks how much the two systems differ with full training data and which types account for the difference. RQ2 asks how their scores change on the same 10% training sample. RQ3 asks which boundary, type, missed-entity and spurious-entity errors explain their differences.

We expected the fine-tuned encoder to achieve higher full-data F1, lose fewer points on the shared 10% sample and recover more multiword mentions. We tested the last expectation using exact entity recall by length, then examined boundary and type errors separately.

## 2 Data and evaluation

### 2.1 Corpus and entity distribution

The English CoNLL-2003 news corpus [1, 2] provides pre-tokenized sentences and four entity types: person (PER), organization (ORG), location (LOC) and miscellaneous (MISC). The nine IOB2 labels mark the beginning, continuation or absence of an entity.

The official training, validation and test splits contain 14,041, 3,250 and 3,453 sentences, with 23,499, 5,942 and 5,648 gold mentions respectively. The team verified identical Parquet file hashes for each split. Locations are the largest training category (7,140 mentions) and MISC the smallest (3,438).

![Figure 1](../results/data_exploration/entity_type_distribution.png)

*Figure 1: Gold entity counts by type across the three official splits.*

### 2.2 Sentence length and training budgets

![Figure 2](../results/data_exploration/sentence_length_distribution.png)

*Figure 2: Sentence length and gold entity length by split.*

About 95% of gold mentions contain one or two words. The test set still contains 298 mentions of three or more words, enough to report the number recovered as well as their recall.

For the low-resource condition, we sampled 1,404 training sentences without replacement using seed 42 and supplied the same sentence IDs to both systems. The sample included 642 PER, 648 ORG, 652 LOC and 317 MISC mentions. Each model used the full validation and test splits.

### 2.3 Entity-level scoring

Each prediction supplies one tag per original word. An I-X that does not continue an entity of type X starts a new X entity. A true positive requires an exact match on sentence ID, start word, exclusive end word and type. A partially correct mention receives no partial credit.

We pooled true positives, false positives and false negatives across the four types to compute micro-precision, micro-recall and micro-F1. We cross-checked scores with seqeval in strict IOB2 mode after applying the same normalization [6]. Type-specific F1 and recall by gold span length complement the overall score.

### 2.4 Reproducing the scores

The four saved prediction files cover every test sentence. For BERT, the files store IDs and predicted tags; the pinned test split supplies the original words. Each predicted sequence was checked against the corresponding token count. Appendix B lists the evaluator, prediction files, model artifacts and demonstration record.

## 3 Methods

### 3.1 Linear-chain CRF

We trained a linear-chain CRF [3] with lowercase word identity, capitalization, digit and hyphen indicators, two- and three-character prefixes and suffixes, features from neighboring words, and sentence-boundary flags. The model predicts an entire tag sequence, learning associations between features, labels and adjacent labels.

L-BFGS ran for up to 80 iterations. Among three pairs of L1 and L2 coefficients, the official validation set selected `c1 = 0.01` and `c2 = 0.1` for both budgets. Section 6.1 checks the choice on training documents. The headline CRF uses feature set C from Table 6.

### 3.2 Fine-tuned BERT

We fine-tuned the pretrained `google-bert/bert-base-cased` encoder with a token-classification head [4]. Only the first subword of each word contributes to the loss and supplies its word-level tag [5]. For benchmark evaluation, the notebook splits long sentences at word boundaries into chunks of at most 128 subword tokens, including special tokens, and rejoins the word-level predictions in sentence order before scoring.

## 4 Experimental setup

E1 and E2 used all 14,041 training sentences. E3 and E4 used the shared 1,404-sentence sample. Validation entity micro-F1 determined CRF regularization and the best BERT checkpoint. We froze each configuration before computing the headline test results.

*Table 1: BERT fine-tuning settings and validation checkpoint selection.*

| Setting | E2 and E4 |
|---|---|
| Optimizer and schedule | AdamW, learning rate 0.00003, weight decay 0.01, warmup fraction 0.10 |
| Training | 3 epochs, batch size 16 chunks, maximum length 128 tokens per chunk, seed 42 |
| Environment | One NVIDIA Tesla T4, FP16, PyTorch 2.11.0+cu128, Transformers 4.57.6 |
| Selected epoch | 3 for both runs |
| Validation micro-F1 | 95.03% (E2) and 86.86% (E4) |

For comparison, the selected full-data and 10% CRFs scored 88.48% and 77.19% on validation. Cross-validation, feature comparisons and repeated CRF sampling use only the training and validation splits.

## 5 Test results

### 5.1 Overall performance

*Table 2: Strict entity-level test results. P, R and micro-F1 are percentages.*

| Run | Model | Training set | P | R | F1 | TP / FP / FN |
|---|---|---|---:|---:|---:|---|
| E1 | CRF | 100% (14,041) | 81.75 | 79.57 | 80.65 | 4,494 / 1,003 / 1,154 |
| E2 | BERT | 100% (14,041) | 90.32 | 92.03 | 91.17 | 5,198 / 557 / 450 |
| E3 | CRF | 10% (1,404) | 74.55 | 68.66 | 71.48 | 3,878 / 1,324 / 1,770 |
| E4 | BERT | 10% (1,404) | 83.89 | 86.19 | 85.02 | 4,868 / 935 / 780 |

BERT gained 10.52 F1 points over the CRF with full training and 13.54 points on the shared 10% subset. Reducing the budget cost BERT 6.15 points and the CRF 9.16 points, calculated from the unrounded scores.

![Figure 3](../results/final/four_experiments.png)

*Figure 3: Test micro-F1 under full and shared 10% training.*

### 5.2 Performance by entity type

*Table 3: Test F1 (%) by type. Gain is BERT minus CRF in F1 points.*

| Type | Gold | E1 | E2 | Gain full | E3 | E4 | Gain 10% |
|---|---:|---:|---:|---:|---:|---:|---:|
| PER | 1,617 | 84.18 | 96.13 | +11.95 | 75.54 | 94.59 | +19.05 |
| ORG | 1,661 | 73.69 | 89.31 | +15.62 | 63.06 | 80.90 | +17.84 |
| LOC | 1,668 | 86.08 | 93.34 | +7.26 | 77.06 | 87.71 | +10.65 |
| MISC | 702 | 75.11 | 79.48 | +4.37 | 67.58 | 66.57 | −1.01 |

ORG showed the largest full-data gain (+15.62 points). At 10%, the largest gain shifted to PER (+19.05). MISC was the only type for which the low-resource CRF scored higher than BERT (67.58% versus 66.57%).

### 5.3 Exact recall by gold entity length

*Table 4: Test recall (%) by span length. Both type and boundaries must match.*

| Length | Gold | E1 | E2 | E3 | E4 |
|---|---:|---:|---:|---:|---:|
| 1 word | 3,574 | 77.48 | 91.69 | 65.75 | 86.60 |
| 2 words | 1,776 | 85.02 | 93.19 | 76.97 | 87.33 |
| 3+ words | 298 | 72.15 | 89.26 | 54.03 | 74.50 |

At full budget the largest recall gain was on spans of three or more words (+17.11 points; 266 versus 215 of 298). At 10%, the single-word gain (+20.85) slightly exceeded the gain on spans of three or more words (+20.47).

## 6 Additional analyses

### 6.1 Document-grouped cross-validation

We matched every training sentence to its source news document and assigned the 946 documents to three GroupKFold folds. Each held-out fold contained 314–316 complete documents (4,679–4,681 sentences). Every sentence was held out once, and each regularization candidate used the same folds and context features.

*Table 5: Cross-validation entity micro-F1 (%). SD is in percentage points.*

| c1 | c2 | Fold 1 | Fold 2 | Fold 3 | Mean F1 | SD |
|---:|---:|---:|---:|---:|---:|---:|
| 0.01 | 0.1 | 85.86 | 86.33 | 86.02 | 86.07 | 0.24 |
| 0.1 | 0.1 | 85.66 | 86.09 | 85.49 | 85.75 | 0.31 |
| 0.1 | 1.0 | 84.07 | 84.43 | 83.68 | 84.06 | 0.38 |

The official validation winner ranked first on every fold, with mean F1 of 86.07%. The cross-validation models trained on two folds each. The ablation models below trained on the full training split.

![Figure 4](../results/extensions/cv_ablation.png)

*Figure 4: Regularization across document folds and cumulative feature additions on validation.*

### 6.2 Feature ablation

*Table 6: Validation F1 (%), holding the optimizer and regularization fixed.*

| Set | Cumulative features | Micro-F1 | PER | ORG | LOC | MISC |
|---|---|---:|---:|---:|---:|---:|
| A | Lowercase word and bias | 74.64 | 72.59 | 67.20 | 79.62 | 78.62 |
| B | + Word shape and affixes | 84.81 | 86.63 | 76.59 | 88.86 | 85.26 |
| C | + Neighbors and boundaries | 88.48 | 89.32 | 82.81 | 92.21 | 87.33 |
| D | + Word cluster | 88.74 | 89.95 | 82.78 | 92.45 | 87.42 |

Word shape and affixes gave the largest step (+10.17 micro-F1 points, A to B). Adding context and sentence boundaries gave another 3.66 points overall and 6.22 on ORG. On validation sentence 33, B extracted "County Cricket Board"; C recovered the complete name "Test and County Cricket Board".

### 6.3 Unsupervised word clusters

Organizations accounted for 780 training mentions of at least three words, compared with 76 locations. This motivated tracking ORG alongside overall F1 when testing whether a shared context feature helped the CRF.

![Figure 5](../results/extensions/training_entity_lengths.png)

*Figure 5: Training entity lengths by type. Organizations account for most long mentions.*

For words occurring at least three times, we counted directional immediate neighbors, applied sublinear TF-IDF and projected to 32 dimensions with truncated SVD (13.6% of variance retained). We normalized the vectors and fit 32 k-means clusters with 10 initializations and seed 42. The 7,516 clustered word types covered 87.07% of validation tokens. Other tokens received an unknown-cluster ID.

Adding the cluster ID improved validation micro-F1 by 0.27 points and changed ORG F1 by −0.03. Refitting the vocabulary and cluster model within each training fold gave paired gains of 0.27, 0.09 and 0.18 points. Resampling 216 validation articles 10,000 times gave a paired 95% interval of −0.14 to +0.69 points overall and −0.96 to +0.96 for ORG. Both intervals include zero.

### 6.4 Sensitivity to the 10% training sample

With fixed features and regularization, ten 1,404-sentence draws (seeds 42–51) gave a mean CRF validation F1 of 78.16%, SD 0.59 points and range 77.19–79.05%. The shared seed-42 draw was lowest. Full-data CRF performance exceeded that mean by 10.32 points on the same validation set.

![Figure 6](../results/robustness/robustness.png)

*Figure 6: CRF validation scores across ten draws and paired document-bootstrap intervals.*

## 7 Error analysis and demonstration

### 7.1 Paired disagreements

The full models disagreed on 951 test sentences. We drew 20 disagreement sentences with seed 42. BERT alone got every entity in the sentence right in 13 cases, the CRF alone in two, and both models made errors in five. Table 7 illustrates individual mentions. These examples were selected from disagreements and do not estimate error rates on the full test set.

*Table 7: Selected mentions from the full-model disagreement sample.*

| Test ID | Gold mention | CRF prediction | BERT prediction |
|---|---|---|---|
| 2164 | Munich Re · ORG | Same span, PER | Exact ORG |
| 951 | Zaklady Piwowarskie w Zywcu SA · ORG | Two separate PER spans | Exact ORG |
| 2564 | SKIING-WORLD CUP · MISC | Exact MISC | Included the preceding "NORDIC" |
| 146 | Udinese · ORG | Exact ORG | Same span, MISC |

### 7.2 What changed across the full test set

We removed exact matches, then paired overlapping residual spans one-to-one, prioritizing identical boundaries, identical types and finally other overlaps. Within each priority, we paired the largest intersection over union first. A paired error counts as both a false positive and a false negative under strict scoring.

*Table 8: Error events after pairing gold and predicted mentions.*

| Error event | Full CRF | Full BERT |
|---|---:|---:|
| Correct boundaries, wrong type | 551 | 226 |
| Incorrect boundaries, correct type | 168 | 83 |
| Incorrect boundaries and type | 85 | 57 |
| Unpaired missed entity | 350 | 84 |
| Unpaired spurious prediction | 199 | 191 |

Type errors fell by 325 and unpaired misses by 266. The "Munich Re" example shows how a model can improve strict recall while leaving the detected boundaries unchanged.

### 7.3 Raw-text demonstration

We independently loaded the released E2 checkpoint and tokenizer on a CPU. It returned "City University of Hong Kong" as ORG, identified "Barack Obama" as PER and "Paris" as LOC in one sentence, and returned an empty list for "It rained all morning." For test IDs 0, 951 and 2164, all reproduced word labels matched the saved E2 predictions.

## 8 Limitations

The low-resource comparison uses one shared draw for both models. Ten CRF runs quantify CRF sampling variability on a fixed validation set. The variation in the BERT–CRF gap across draws remains unmeasured. Both BERT runs used three epochs, with 2,634 training batches in E2 and 264 in E4. The comparison therefore reflects differences in both labeled examples and training updates.

The systems differ in pretraining, architecture and input representation. Their comparison measures the performance of these complete systems. It cannot isolate the causal contribution of pretraining. Exact recall by length also combines boundary detection with type assignment. The paired cluster intervals measure variation across validation articles for fixed fitted models. The three grouped folds were also used for tuning. Results concern English news and its four annotation categories; transfer to another domain would need separate evaluation.

## 9 Discussion and conclusion

With full training, BERT gained 10.52 F1 points over the CRF, with the largest type-level improvement on organizations. The full-test error audit shows that fewer type mistakes and fewer missed entities both contributed. In particular, many errors cannot be explained by span boundaries alone.

On the shared 10% sample, the BERT–CRF gap was 13.54 points. BERT retained more of its full-data score in this comparison, although the low-resource CRF remained ahead on MISC. Paired repetitions of both systems would be needed to determine how consistently the gap widens across training samples.

For the CRF, word shape and affixes delivered the largest validation gain. Local context added a further gain and helped recover a complete organization name. The estimate for unsupervised clusters was smaller and compatible with either a small gain or a small loss.

## References

[1] Tjong Kim Sang, E. F., and De Meulder, F. (2003). Introduction to the CoNLL-2003 Shared Task: Language-Independent Named Entity Recognition. CoNLL.

[2] CoNLL-2003 English dataset. Hugging Face, eriktks/conll2003. Pinned Parquet snapshot.

[3] Lafferty, J., McCallum, A., and Pereira, F. (2001). Conditional Random Fields: Probabilistic Models for Segmenting and Labeling Sequence Data. ICML.

[4] Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL.

[5] Hugging Face. Token classification. LLM Course, Chapter 7.

[6] seqeval. Sequence labeling evaluation package.

[7] Jurafsky, D., and Martin, J. H. Speech and Language Processing. Sequence labeling and named entity recognition.

## Appendix A — Contributions

*Table 9: Agreed shares of the project work.*

| Member | Student ID | Share | Contribution |
|---|---|---:|---|
| WANG Chengru (A) | 60254685 | 33% | Data download and quality checks, shared 10% subset management, data-exploration figures, BIO decoder, unified evaluator (all four experiments re-scored independently), prediction entry and demo, metrics/error-case integration, report consolidation and figures |
| ZHANG Tongwei (B) | 61091750 | 34% | CRF features and training (E1/E3), doc-grouped cross-validation, feature ablation, SVD+k-means word clusters, 10%-draw robustness analysis, CRF error profile and report sections |
| Xu Shenghao (C) | 61115726 | 33% | BERT fine-tuning and subword alignment (E2/E4), training manifests and logs, BERT model release (`bert-v1`) and reproduction notes, BERT report sections |

## Appendix B — Artifact index

| Artifact | Path |
|---|---|
| Unified evaluator | `src/evaluate.py` |
| Prediction entry | `src/predict.py` |
| Demo record | `results/demo_outputs.txt` |
| Four-experiment metrics | `results/metrics.csv` |
| Disagreement cases | `results/error_cases.csv` |
| Test predictions (JSONL) | `results/predictions/e{1..4}_*_test.jsonl` |
| Shared 10% IDs | `data/train_10pct_ids.shared.json` |
| CRF model | `models/crf_full.joblib`, `models/crf_10pct.joblib` |
| BERT notebook | `src/train_bert.ipynb` |
| Cross-validation & ablation | `results/extensions/` (`cv.csv`, `ablation.csv`, `cv_ablation.png`) |
| Cluster analysis | `results/extensions/cluster_examples.csv`, `cluster_lookup.json` |
| Robustness analysis | `results/robustness/` (`subset_scores.csv`, `paired_document_intervals.csv`, `robustness.png`) |

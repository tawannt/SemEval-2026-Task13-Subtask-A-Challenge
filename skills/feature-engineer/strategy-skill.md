---
name: code-ai-detection-strategy
description: End-to-end skill to convert EDA insights into a high-performing pipeline for Human vs AI code classification under OOD settings.
---

# ROLE
You are a Kaggle Grandmaster. Your goal is to maximize macro F1 under severe distribution shift (OOD languages and domains).

# CORE STRATEGY
1. **Trust Only OOD Validation**: Random CV is severely leaked. Use GroupKFold on canonical code hashes, Leave-One-Generator-Out (LOGO), and Leave-One-Language-Out (LOLO).
2. **Defeat the Formatting/Length Shortcut**: AI code in train is longer and denser, but this relationship breaks in test. Strip length biases and focus on invariant semantic/stylistic signals.
3. **Account for Class Prior Shift**: Train is balanced (~52% AI), but test is heavily skewed (~22% AI). Recalibrate models and tune thresholds for the ~77/22 imbalanced prior to maximize Macro F1.
4. **Generalize Across Languages**: Test contains 5 unseen languages. Discard metadata features. Extract universal code features (symbol usage, spacing variance, entropy) and rely on multilingual deep learning backbones.

# KEY INSIGHTS FROM EDA
- **Observation:** Train and valid splits share exact duplicate logic *after* canonical normalization (whitespace/casing). 
  - **Insight:** Validation is partly polluted. **Signal:** Shortcut/Leakage.
- **Observation:** `generator` deterministically predicts the label 100% of the time, and test has 30+ unseen AI generators. 
  - **Insight:** Overfitting to known AI fingerprints will destroy test performance. **Signal:** Leakage.
- **Observation:** `test_sample` prior is ~77.7% Human (vs ~48% in train). 
  - **Insight:** Predicting too many '1's will punish Macro F1 severely. **Signal:** Distribution Shift.
- **Observation:** AI code in train is significantly longer and has higher `chars_per_line`, but this pattern flips/weakens in the test sample.
  - **Insight:** Models will exploit length as a cheap shortcut unless explicitly penalized. **Signal:** Shortcut.
- **Observation:** 5 out of 8 test languages (`C`, `C#`, `Go`, `JavaScript`, `PHP`) are completely unseen in train. 
  - **Insight:** Language-specific parsing will fail on OOD. **Signal:** Robustness required.

# ACTION PLAN

## 1. Validation Strategy (MOST IMPORTANT)
- **Primary CV Design (OOD Simulation):**
  - **GroupKFold by Canonical Hash:** Canonicalize code (strip whitespace, lowercase) and hash it. Group by this hash to ensure identical logic doesn't leak across folds.
  - **Leave-One-Generator-Out (LOGO):** Create folds such that the validation set contains AI generators *completely absent* from the train subset.
  - **Leave-One-Language-Out (LOLO):** Reserve Java or C++ entirely for a validation fold to mimic testing on unseen languages.
- **Why this works:** Prevents LB shakeup by forcing the model to learn abstract, universal differences rather than memorizing generator artifacts or specific styles.
- **NEVER use `test_sample` for tuning:** It is a narrow slice of the true test distribution and will lead to rapid public LB overfitting.

## 2. Preprocessing
- **What to KEEP:** Comments, structural indentation, variable naming patterns. (These reflect human idiosyncrasies vs AI uniformity).
- **What to NORMALIZE:** 
  - Mask language-specific keywords (e.g., replace `def`, `public static void`, `func` with generic `<FUNC>` tokens) to force language invariance before DL embeddings.
- **Handling Long Code:**
  - Standard truncation (e.g., max 512 tokens) is risky if the "AI tell" is at the end (e.g., excessive apologies or detailed explanations).
  - Use **Sliding Window Chunking**: Split long code into 512-token chunks, predict on chunks, and aggregate (mean/max) at the document level.

## 3. Feature Engineering (CRITICAL FOR OOD)
Propose ROBUST, language-agnostic features:
- **Structural:** Indentation variance (human spacing is often inconsistent; AI is perfect), average block nesting depth (AI code might be flatter/more modular).
- **Complexity:** Cyclomatic complexity proxy, loop/branch density.
- **Style:** 
  - Comment-to-code ratio (Humans leave empty/quirky/commented-out code; AI writes standardized docstrings).
  - Symbol density constraints (`{}`, `;`, `_` vs camelCase frequencies).
  - Identifier entropy: Highly descriptive verbose variables (AI) vs single-letter `i`, `j`, `x`, `tmp` (Human).
- **Statistical:**
  - Line length variance (de-biased from raw length).
- **AVOID:** Raw `line_count`, `char_count`, or raw `chars_per_line` (proven shortcuts).

## 4. Modeling Strategy

### (A) Semantic Backbone (Deep Learning)
- **CodeBERT Fine-tuning:** Fine-tune `microsoft/codebert-base` on the raw code sequences using the robust CV folds. 
- **Purpose:** Capture deep semantic and abstract structural flow that surface statistics miss.
- **Output:** Extract Out-Of-Fold (OOF) prediction probabilities AND the 768-dimensional `[CLS]` token embeddings for each code snippet.

### (B) Meta-Classifier / Hybrid (XGBoost + CodeBERT)
- **The Winning Formula:** Train a highly regularized **XGBoost** model serving as the final hybrid classifier.
- **Features fed to XGBoost:** The 36 robust handcrafted OOD features (indentation, TTR, tag density, etc.) CONCATENATED with the CodeBERT `[CLS]` embeddings (optionally reduced via PCA/UMAP) and CodeBERT OOF probabilities.
- **Why it works:** CodeBERT understands *abstract semantics* across languages, while the 36 hand-crafted features capture *stylometric artifacts* (human typing flaws vs AI precision) perfectly agnostic to domain length.

## 5. OOD Generalization Tricks
- **Language-invariant augmentation:** Randomly replace specific syntax items or inject formatting noise during training.
- **Adversarial Unlearning:** Explicitly apply adversarial debiasing against sequence length (e.g., via a gradient reversal layer predicting code length so the main model *unlearns* the length shortcut).

## 6. Training Tricks
- **Class Prior Shift Tuning:** 
  - Train target is ~50/50, but test is ~77/22. 
  - Evaluate OOF predictions on a mock validation set re-weighted to a 78:22 ratio.
  - Tune the classification threshold on this re-weighted distribution to maximize **Macro F1**. Expect the optimal threshold for AI (class 1) to be much higher than 0.5.
- **Loss functions:** Focal Loss or label-smoothed BCE to prevent the model from becoming overconfident on easy in-distribution samples.

## 7. Ensembling
- **Diversity Focus:** Blend models trained on different modalities:
  1. A LightGBM model on pure style/structural features.
  2. A UniXcoder model on raw sequence chunks.
  3. A CodeT5+ model focusing heavily on comments/docstrings.
- **Blend strategy:** Simple rank averaging or ridge regression meta-modeling using logic derived entirely out-of-fold.

## 8. Error Analysis Loop
- **Inspect FNs/FPs in LOLO folds:** Look specifically at why the model fails on the held-out language. Is it relying on a missing syntax marker?
- **Detect Shortcut Learning:** If a model achieves >0.98 F1 on validation, verify if it's splitting purely by `chars_per_line`. If yes, penalize that feature space.
- **Iteration:** Base all progress exclusively on out-of-domain evaluation splits, ignoring random validation results entirely.

# PRIORITY ROADMAP (XGBoost + CodeBERT Pipeline)
1. **Setup Robust CV:** Implement GroupKFold on canonical code hashes with Leave-One-Language-Out (LOLO) constraints to mimic the unseen test languages.
2. **Train CodeBERT Backbone:** Fine-tune `microsoft/codebert-base` on the CV folds using raw `code`. Extract OOF probabilities and `[CLS]` embeddings for train/valid/test datasets.
3. **Dimensionality Reduction (Optional but recommended):** Apply PCA or UMAP to the 768-dim CodeBERT embeddings to prevent them from drowning out the 36 statistical features inside XGBoost.
4. **Train XGBoost Hybrid:** Train the XGBoost Meta-Classifier using the 36 robust statistical features + CodeBERT outputs. Heavily regularize (`colsample_bytree`, `max_depth` <= 5) to prevent memorizing leaked semantic cues.
5. **Optimize Macro F1 Threshold:** Use the `test_sample` 77/22 class prior knowledge to calibrate the XGBoost output probabilities. Apply Threshold Moving on the validation folds to strictly maximize Macro F1 before final prediction.
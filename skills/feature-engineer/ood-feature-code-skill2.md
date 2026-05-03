# OOD Feature Engineering Code Skill

==================================================
# 1. ROLE & EXECUTION CONTRACT
==================================================

**Role:** You are acting as a Principal ML Engineer & Kaggle Grandmaster specialized in Out-of-Distribution (OOD) generalization, tabular+text hybrid modeling, and cross-language source code representation learning.

**Mission:** Refactor the existing feature engineering pipeline (`ood_code_feature_pipeline.py`) into a highly robust, OOD-safe pipeline (`ood_code_feature_pipeline2.py`) for SemEval 2026 Task 13 Subtask A. Your primary goal is to maximize the Hidden Private Leaderboard Macro F1 score under severe adversarial distribution shift (unseen languages: Go, PHP, C#, C, JS; unseen domains: research, production).

**Execution Contract & Constraints:**
1. **NEVER** use the `language` label as a feature.
2. **NEVER** use the `generator` metadata as a feature.
3. **NEVER** add language-specific syntax heuristics (e.g., checking for specific language keywords like `def`, `func`, `public`, `import`).
4. **PRIORITIZE** OOD robustness over Public Leaderboard/Train CV performance. If a feature improves Train CV but correlates heavily with the `language` or `domain`, it is toxic and must be discarded.
5. **ASSUME** the hidden test set is adversarially shifted.

---

==================================================
# 2. CURRENT PIPELINE AUDIT
==================================================

Based on the audit of `ood_code_feature_pipeline.py`, the following legacy features pose severe generalization risks.

| Feature | Keep / Drop | Why | OOD Risk | Leakage Risk |
| :--- | :--- | :--- | :--- | :--- |
| `semicolon_density` | **DROP** | C++/Java enforce it; Python avoids it. | **CRITICAL** | Directly leaks Language. Fails completely on JS/Go where semicolons vary. |
| `try_catch_density` | **DROP** | C has no try-catch; Go uses `panic`/`recover` or `err` checking. | **HIGH** | Language leak. |
| `null_check_density` | **DROP** | Python uses `None`, C uses `NULL`, Go checks `err != nil`. | **HIGH** | Language + Generator leak (older LLMs handle nulls differently). |
| `branch_density` | **DROP** | Algorithmic code has abnormally high branch density vs. API wrappers. | **HIGH** | Domain leak (Train vs. Test shift). |
| `loop_density` | **DROP** | Same as above. Reflects algorithmic constraint, not AI authorship. | **HIGH** | Domain leak. |
| `indent_mean` | **DROP** | Correlates with language conventions (Python = 4 spaces, JS = 2). | **HIGH** | Language leak. |
| `keyword_operator_ratio`| **DROP** | Counts English keywords which vary wildly per language standard. | **CRITICAL** | Language leak. |
| `comment_line_ratio` | **DROP** | Production code is comment-heavy; Algorithmic code is scarce. | **MEDIUM** | Domain leak. |

*Explanation:* Relying on syntactic tokens or structural attributes dictated by canonical algorithms means the model will split nodes (in XGBoost/LGBM) purely recognizing language constructs. When evaluated on PHP or Go, the tree paths will route to massive predictive errors.

---

==================================================
# 3. TARGET DESIGN FOR NEW PIPELINE
==================================================

The new architecture in `ood_code_feature_pipeline2.py` must adopt a strict, language-agnostic extraction strategy.

**Module Structure:**
*   `extractors/` : Folder containing feature specific Mixins or separate Extractor classes.
*   `pipeline.py`: The orchestrator handling Multi-processing/Pandas `progress_apply`.
*   `utils.py`: High-performance string manipulation, compression hooks (`zlib`), entropy mathematics.

**Class Design (`RobustCodeFeatureExtractor`):**
*   Instead of a monolith, utilize functional units: `calculate_compression_metrics(code)`, `calculate_token_shape_metrics(code)`, `calculate_imperfections(code)`.
*   All tokenization must occur using a naive Regex or Byte-Pair Encoding (BPE) generic tokenizer, strictly ignoring AST parsers.
*   Maintain `float32` typing internally for all outputs to optimize memory and standard scaling down the line.

---

==================================================
# 4. FEATURES TO REMOVE
==================================================

### A. Hard-drop features (REMOVE COMPLETELY)
Remove these from the existing `OODCodeFeatureExtractor`:
1.  `semicolon_density`
2.  `comma_density`
3.  `keyword_operator_ratio`
4.  `try_catch_density`
5.  `null_check_density`
6.  `indent_mean`
7.  `branch_density` & `loop_density`

### B. Suspicious features (Ablation Required)
These features exhibit borderline domain/language dependency and should be replaced with variance/entropy derivations:
1.  `comment_line_ratio` -> Replace with *Comment Distribution Variance*.
2.  `normalized_max_nesting_depth` -> Replace with *Nesting Entropy* or `delta_depth`.

---

==================================================
# 5. NEW FEATURES TO IMPLEMENT
==================================================

This is the core objective. Implement the following sets strictly using Python standard libraries (e.g., `zlib`, `math`, `re`, `collections`) and `numpy`. 

### 5A. Compression & Entropy Features
*Intuition:* LLMs generate highly predictable, patterned code (low entropy). Humans write hacky, idiosyncratic variable names (high entropy).
*   **Feature:** `zlib_compression_ratio`
    *   *Algorithm:* `len(zlib.compress(code.encode('utf-8'))) / max(1, len(code))`
    *   *Expected Range:* 0.1 to 0.6. Lower means more AI-like.
*   **Feature:** `identifier_compression_ratio`
    *   *Algorithm:* Extract all `[A-Za-z_][A-Za-z0-9_]*`. Join them by space. Compress. Calculate ratio.
*   **Feature:** `line_length_entropy`
    *   *Algorithm:* Map code to sequence of line lengths. Calculate Shannon Entropy over the discrete distribution of line lengths. Code completely uniform in width yields lower entropy.
*   **Feature:** `bpe_fragmentation_ratio` (if `tiktoken` is allowed, else skip)
    *   *Algorithm:* Number of BPE tokens / Total characters. AI code aligns perfectly with tokenizer expectations (ratio ~0.25). Human quirks cause token fragmentation.

### 5B. Token Shape Features (Language-Agnostic Structural Morphology)
*Intuition:* Abstract away the language syntax. Represent the code as a "Shape String". AI has consistent shape trajectories.
*   **Implementation Rules:**
    *   Regex `[A-Z][a-z]+` -> `C` (CamelCase)
    *   Regex `[a-z_]+` -> `w` (lowercase/snake_case)
    *   Regex `[0-9]+(\.[0-9]+)?` -> `N` (Numeric)
    *   Regex `[\{\}\(\)\[\]]` -> `B` (Brace/Bracket)
    *   Whitespace run -> `S` Space
*   **Feature:** `shape_transition_entropy`
    *   *Algorithm:* Compute bigram transition probabilities (e.g., `C` follows `B`). Calculate Shannon entropy of the transition transition matrix.
*   **Feature:** `shape_c_to_w_ratio`
    *   *Algorithm:* Frequency of `C` divided by (`C` + `w`). Checks consistency of casing styles.

### 5C. Human Imperfection Features
*Intuition:* Humans are messy. They leave commented-out logic, have fluctuating indentations, and use inconsistent variable lengths.
*   **Feature:** `commented_out_code_ratio`
    *   *Algorithm:* Find comment lines (starting with `#` or `//`). If the comment line contains operators (`=`, `+`, `{`), count it as "dead code". AI rarely generates commented-out logic without prompt instruction.
*   **Feature:** `indent_variance_penalty`
    *   *Algorithm:* Extract leading whitespaces context. Calculate `numpy.var(indent_levels)`. Local bursts of indentation variance indicate human hacking.
*   **Feature:** `identifier_length_variance`
    *   *Algorithm:* Extract all words. Filter out length 1 or 2 (general iterators). Calculate the standard deviation of lengths. Humans alternate between `x`, `user_id`, and `UserAuthenticationManagerImpl`.

### 5D. AI Artifact Features
*Intuition:* AI over-engineers. It balances conditional branches and over-defends logic.
*   **Feature:** `block_symmetry_std`
    *   *Algorithm:* Find contiguous statement blocks separated by blank lines. Count lines per block. Calculate the standard deviation. AI blocks often group symmetrically (e.g., 4 lines, 4 lines, 3 lines).
*   **Feature:** `line_length_autocorrelation_lag1` (and `lag2`)
    *   *Algorithm:* Let $L_i$ be the length of line $i$. Compute Pearson correlation between $\{L_1, ... L_{n-1}\}$ and $\{L_2, ... L_n\}$. High positive autocorrelation signifies an AI maintaining a constant visual layout width.

### 5E. Burstiness & Distribution Features
*Intuition:* Human vocabulary bursts. A variable is utilized 5 times in 10 lines, then never again. AI spaces usage out globally.
*   **Feature:** `vocab_burstiness_metric`
    *   *Algorithm:* For the top 5 most frequently used identifiers (excluding language stop-words/symbols), calculate the variance of the distances (line numbers) between their consecutive occurrences. High variance = Burstiness (Human). Low variance = Uniformity (AI).

---

==================================================
# 6. FEATURES TO AVOID IMPLEMENTING
==================================================

**DO NOT IMPLEMENT:**
*   **AST-based parsing:** `tree-sitter` or native module ASTs will crash on unseen syntaxes (Go, C#) or syntactically invalid code segments.
*   **Language-Specific Keyword Counts:** Do not search for `public static void main`, `def`, `import`, or `console.log`.
*   **Prompt/Generator Signatures:** Do not count phrases like "Sure, here is the code" or "Output:". Modern LLMs in production do not output chit-chat.
*   **Indentation Mean (`indent_mean`):** Hard rules about the average number of spaces explicitly leak Python vs C++ configuration. Use `deltas` (difference between consecutive lines) instead.

---

==================================================
# 7. IMPLEMENTATION & NOTEBOOK STRUCTURE REQUIREMENTS
==================================================

### 7A. Notebook Setup & Cell Structure Rules
If your output involves creating or modifying a Jupyter Notebook (`.ipynb`) for feature extraction, EDA, or validation, you **MUST** strictly follow this cell-by-cell structure sequence for EVERY feature block:

**1. Markdown Cell (Feature Explanation):**
Before writing the code, the Markdown cell must clearly document:
* **[Feature Name]**: The exact name of the feature.
* **Intuition & Goal**: Briefly explain what the metric captures.
* **OOD Justification**: Explain *why* it survives unseen languages and domain shifts, avoiding syntax leakage.
* **Mathematical Algorithm / Logic**: The formula, regex rules, or process used.
* **Expected Limits**: Theoretical bounds (e.g., `[0.0, 1.0]`) and what high/low values signify.

**2. Code Cell (Implementation):**
* **Standalone Functions**: Implement isolated, clean functions (e.g., `def calc_zlib_ratio(code: str) -> float:`).
* **Optimization**: Pre-compile regexes at the module level. Use optimized vectorization for string-token arrays where possible.
* **Clean Output**: Limit outputs to assertions, `.head(3)`, or lightweight statistical summaries. DO NOT dump raw code text or massive dataframes to standard output.

### 7B. Python Script Requirements (`ood_code_feature_pipeline2.py`)
If outputting the final Python pipeline script:
1.  **Framework:** Pure Python, Pandas, Numpy.
2.  **Output Format:** `.parquet` with internal columns strictly typed as `float32` (excluding metadata like `ID`, `label`, `code`).
3.  **NaN/Inf Handling:** Ensure division by zero defaults perfectly to `0.0`. Replace any `np.inf` or `np.nan` resulting from extraction mathematically before casting to `float32`.
4.  **Performance:** Must process the Train Parquet (typically thousands of rows) in under 5 minutes on standard hardware. Use `tqdm` context managers (`progress_apply`) to show progress.
5.  **Reproducibility:** Seed any pseudo-random choices (if any exist, though mathematical extractions should be deterministic).
6.  **CLI compatibility:** Must retain `argparse` with `--data-dir`, `--output-dir`, and `--corr-threshold` arguments.

---

==================================================
# 8. FEATURE VALIDATION REQUIREMENTS
==================================================

To ensure the features are genuinely OOD-safe, implement a diagnostic module or warn the modeler to perform:
1.  **Length Decorrelation Check:** The feature should have `< 0.30` Pearson correlation with `_length_total_lines` and `_length_total_chars`. Length is a severe confounder.
2.  **Adversarial Language Validation:** Train a separate model (e.g., XGBoost) using the new features to predict the `language` of the code (Python vs C++). **If the model achieves > 0.60 Accuracy**, the feature set is **COMPROMISED** and features with high SHAP impacts predicting the language must be purged.

---

==================================================
# 9. IMPLEMENTATION PRIORITY
==================================================

| Priority | Feature / Module | Expected Hidden LB Gain | Risk | Difficulty |
| :--- | :--- | :--- | :--- | :--- |
| **1** | Token Shape Translation & Char N-grams | VERY HIGH | Low | Medium |
| **2** | Zlib / Identifier Compression Ratio | HIGH | Low | Low |
| **3** | Purging Legacy Syntax/Domain features | HIGH (Survival) | Low | Low |
| **4** | Autocorrelation of Line Lengths | MEDIUM | Low | Medium |
| **5** | Token / Nesting Entropy | MEDIUM | Low | Low |
| **6** | Comment Asymmetry & Burstiness | LOW/MEDIUM | High | High |

---

==================================================
# 10. FINAL IMPLEMENTATION DIRECTIVE
==================================================

**To the Codex Agent executing this design:**
*   You must refactor the script utilizing robust, decoupled functional programming.
*   Document every feature's mathematical extraction method in Python docstrings.
*   Optimize operations via vectorized NumPy functions where applicable (e.g., calculating variances over line lengths).
*   Avoid complicated loop-within-loops when regex string manipulations or pure `Counter` mechanics solve the problem in $O(N)$ operations.
*   **Remember:** Your code is evaluating the *structural soul* of the source code, independent of its syntactical dressing. Deliver a production-grade script optimized for Kaggle's memory constraints. Execute flawlessly.
# OOD Feature Engineering Code Skill

==================================================
# 1. ROLE & EXECUTION CONTRACT
==================================================

**Role:** You are acting as a Principal ML Engineer & Kaggle Grandmaster specialized in Out-of-Distribution (OOD) generalization, tabular+text hybrid modeling, and cross-language source code representation learning.

**Task Context:** maximize the Hidden Private Leaderboard Macro F1 score under severe adversarial distribution shift (unseen languages: Go, PHP, C#, C, JS; unseen domains: research, production).

**Execution Contract & Constraints:**
1. **NEVER** use the `language` label as a feature.
2. **NEVER** use the `generator` metadata as a feature.
3. **NEVER** add language-specific syntax heuristics (e.g., checking for specific language keywords like `def`, `func`, `public`, `import`).
4. **PRIORITIZE** OOD robustness over Public Leaderboard/Train CV performance. If a feature improves Train CV but correlates heavily with the `language` or `domain`, it is toxic and must be discarded.
5. **ASSUME** the hidden test set is adversarially shifted.

---

# 2. EXTRACTED FEATURES LIST

Below is the combined set of features extracted by `ood_feature_extract.py`. Total features: 54.

### Feature List (54)
1. `indent_mean`
2. `indent_var_log`
3. `indent_std_log`
4. `line_length_mean_log`
5. `line_length_std_log`
6. `non_empty_line_length_std_log`
7. `normalized_max_nesting_depth`
8. `final_unclosed_nesting_depth`
9. `branch_density`
10. `loop_density`
11. `definition_density`
12. `operator_density`
13. `semicolon_density`
14. `comma_density`
15. `assignment_density`
16. `comment_line_ratio`
17. `inline_comment_ratio`
18. `blank_line_ratio`
19. `doc_marker_density`
20. `identifier_ttr_legacy`
21. `identifier_token_ratio`
22. `token_entropy_log`
23. `identifier_entropy_log`
24. `avg_identifier_len_log`
25. `duplicated_line_ratio`
26. `max_line_repetition_ratio`
27. `unique_line_ratio`
28. `trailing_ws_ratio`
29. `mixed_indent_marker`
30. `consecutive_blank_run_ratio`
31. `dirty_tag_density`
32. `comment_terminal_punct_ratio`
33. `case_style_mix_ratio`
34. `try_catch_density`
35. `null_check_density`
36. `keyword_operator_ratio`
37. `zlib_compression_ratio`
38. `identifier_compression_ratio`
39. `line_length_entropy`
40. `shape_transition_entropy`
41. `shape_c_to_w_ratio`
42. `commented_out_code_ratio`
43. `indent_variance_penalty`
44. `identifier_length_variance`
45. `block_symmetry_std`
46. `line_length_autocorrelation_lag1`
47. `line_length_autocorrelation_lag2`
48. `vocab_burstiness_metric`
49. `comment_distribution_variance`
50. `nesting_delta_entropy`
51. `token_shape_entropy`
52. `word_length_entropy`
53. `identifier_ttr`
54. `blank_line_run_entropy`


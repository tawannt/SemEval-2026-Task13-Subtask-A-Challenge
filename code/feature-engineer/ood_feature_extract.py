"""Combined code-only OOD feature extraction for SemEval 2026 Task 13 Subtask A.

Merges the legacy 36-feature set from ood_code_feature_pipeline.py with the
18-feature set from ood_code_feature_pipeline2.py. Metadata columns such as
code, generator, and language are preserved in the output parquet files.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from tqdm.auto import tqdm


# Legacy (pipeline1) regexes and vocab.
LEGACY_TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z_0-9]*\b")
LEGACY_COMMENT_LINE_RE = re.compile(r"^\s*(//|#|/\*|\*|<!--)")
LEGACY_INLINE_COMMENT_RE = re.compile(r"\S.*(//|#|/\*)")
LEGACY_DOC_MARKER_RE = re.compile(r'("""|\'\'\'|/\*\*)')
LEGACY_OPERATOR_RE = re.compile(r"==|!=|<=|>=|\+\+|--|&&|\|\||[-+*/%=&|^~<>!?:]")
LEGACY_DIRTY_TAG_RE = re.compile(r"\b(todo|fixme|hack|temp|wip|test)\b", re.IGNORECASE)
LEGACY_COMMENT_EXTRACT_RE = re.compile(r"#.*|//.*")
LEGACY_TRY_CATCH_RE = re.compile(r"\b(try|catch|except|finally)\b", re.IGNORECASE)
LEGACY_NULL_CHECK_RE = re.compile(
    r"(==\s*(null|nil)|!=\s*(null|nil)|is\s+None|is\s+not\s+None)",
    re.IGNORECASE,
)
KEYWORD_OPERATOR_WORDS = {
    "if",
    "for",
    "while",
    "return",
    "class",
    "def",
    "function",
    "func",
    "public",
    "private",
    "protected",
    "switch",
    "case",
    "try",
    "catch",
    "except",
}

RESERVED_WORDS = {
    "abstract",
    "and",
    "as",
    "assert",
    "async",
    "await",
    "base",
    "bool",
    "boolean",
    "break",
    "byte",
    "case",
    "catch",
    "char",
    "class",
    "const",
    "continue",
    "def",
    "default",
    "defer",
    "delete",
    "do",
    "double",
    "elif",
    "else",
    "enum",
    "except",
    "explicit",
    "export",
    "extends",
    "extern",
    "false",
    "final",
    "finally",
    "float",
    "for",
    "foreach",
    "func",
    "function",
    "global",
    "go",
    "goto",
    "if",
    "implements",
    "import",
    "in",
    "include",
    "int",
    "interface",
    "let",
    "long",
    "namespace",
    "new",
    "nil",
    "none",
    "not",
    "null",
    "or",
    "package",
    "pass",
    "private",
    "protected",
    "public",
    "raise",
    "return",
    "short",
    "signed",
    "sizeof",
    "static",
    "string",
    "struct",
    "super",
    "switch",
    "template",
    "this",
    "throw",
    "throws",
    "true",
    "try",
    "typedef",
    "uint",
    "ulong",
    "unsigned",
    "using",
    "var",
    "virtual",
    "void",
    "volatile",
    "while",
    "with",
    "yield",
}

BRANCH_WORDS = {"if", "else", "elif", "switch", "case", "catch", "except"}
LOOP_WORDS = {"for", "foreach", "while", "do"}
DEF_WORDS = {
    "def",
    "function",
    "func",
    "class",
    "interface",
    "struct",
    "void",
    "int",
    "float",
    "double",
    "bool",
    "boolean",
    "string",
    "char",
    "public",
    "private",
    "protected",
    "static",
}

# Robust (pipeline2) regexes.
ROBUST_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
ROBUST_COMMENT_LINE_RE = re.compile(r"^\s*(#|//|/\*|\*)")
ROBUST_COMMENT_TEXT_RE = re.compile(r"^\s*(#|//|/\*|\*)\s?(.*)$")
ROBUST_COMMENTED_CODE_MARKER_RE = re.compile(r"[=+\-*/{}()[\]<>;]|&&|\|\|")
ROBUST_SHAPE_TOKEN_RE = re.compile(
    r"[A-Z][a-z]+(?:[A-Z][a-z]+)*|[a-z_]+|[0-9]+(?:\.[0-9]+)?|[{}\()[\]]|\s+"
)
ROBUST_NESTING_CHAR_RE = re.compile(r"[{}\()[\]]")


LEGACY_FEATURE_COLUMNS = [
    "indent_mean",
    "indent_var_log",
    "indent_std_log",
    "line_length_mean_log",
    "line_length_std_log",
    "non_empty_line_length_std_log",
    "normalized_max_nesting_depth",
    "final_unclosed_nesting_depth",
    "branch_density",
    "loop_density",
    "definition_density",
    "operator_density",
    "semicolon_density",
    "comma_density",
    "assignment_density",
    "comment_line_ratio",
    "inline_comment_ratio",
    "blank_line_ratio",
    "doc_marker_density",
    "identifier_ttr_legacy",
    "identifier_token_ratio",
    "token_entropy_log",
    "identifier_entropy_log",
    "avg_identifier_len_log",
    "duplicated_line_ratio",
    "max_line_repetition_ratio",
    "unique_line_ratio",
    "trailing_ws_ratio",
    "mixed_indent_marker",
    "consecutive_blank_run_ratio",
    "dirty_tag_density",
    "comment_terminal_punct_ratio",
    "case_style_mix_ratio",
    "try_catch_density",
    "null_check_density",
    "keyword_operator_ratio",
]

ROBUST_FEATURE_COLUMNS = [
    "zlib_compression_ratio",
    "identifier_compression_ratio",
    "line_length_entropy",
    "shape_transition_entropy",
    "shape_c_to_w_ratio",
    "commented_out_code_ratio",
    "indent_variance_penalty",
    "identifier_length_variance",
    "block_symmetry_std",
    "line_length_autocorrelation_lag1",
    "line_length_autocorrelation_lag2",
    "vocab_burstiness_metric",
    "comment_distribution_variance",
    "nesting_delta_entropy",
    "token_shape_entropy",
    "word_length_entropy",
    "identifier_ttr",
    "blank_line_run_entropy",
]

FEATURE_COLUMNS = LEGACY_FEATURE_COLUMNS + ROBUST_FEATURE_COLUMNS
DIAGNOSTIC_COLUMNS = [
    "_length_total_lines",
    "_length_total_tokens",
    "_length_total_chars",
    "_length_total_word_tokens",
]


def clean_float(value: float) -> float:
    if not np.isfinite(value):
        return 0.0
    return float(value)


def safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return clean_float(float(numerator) / float(denominator))


def shannon_entropy(values: Iterable[object]) -> float:
    counts = Counter(values)
    total = sum(counts.values())
    if total == 0:
        return 0.0
    entropy = -sum((count / total) * math.log2(count / total) for count in counts.values())
    return clean_float(entropy)


def code_to_string(code: object) -> str:
    if code is None:
        return ""
    if isinstance(code, float) and np.isnan(code):
        return ""
    return str(code)


def _legacy_max_nesting_depth(code: str) -> tuple[int, int]:
    depth = 0
    max_depth = 0
    for char in code:
        if char in "{[(":
            depth += 1
            if depth > max_depth:
                max_depth = depth
        elif char in "}])":
            depth = max(depth - 1, 0)
    return max_depth, depth


def _legacy_line_repetition(non_empty_lines: list[str]) -> tuple[int, int]:
    if not non_empty_lines:
        return 0, 0
    counts = Counter(line.strip() for line in non_empty_lines)
    repeated = sum(count for count in counts.values() if count > 1)
    return repeated, max(counts.values())


def _legacy_formatting_inconsistency_features(raw_lines: list[str]) -> tuple[float, float, float]:
    if not raw_lines:
        return 0.0, 0.0, 0.0

    trailing_ws = sum(1 for line in raw_lines if line.rstrip(" \t\r") != line.rstrip("\r"))
    indent_prefixes = [
        re.match(r"^[ \t]+", line).group(0)
        for line in raw_lines
        if line.strip() and re.match(r"^[ \t]+", line)
    ]
    has_tab_indent = any("\t" in prefix for prefix in indent_prefixes)
    has_space_indent = any(" " in prefix for prefix in indent_prefixes)
    mixed_indent = float(has_tab_indent and has_space_indent)

    blank_runs: list[int] = []
    current_run = 0
    for line in raw_lines:
        if line.strip():
            if current_run:
                blank_runs.append(current_run)
            current_run = 0
        else:
            current_run += 1
    if current_run:
        blank_runs.append(current_run)
    long_blank_runs = sum(1 for run in blank_runs if run > 1)

    return (
        safe_div(trailing_ws, len(raw_lines)),
        mixed_indent,
        safe_div(long_blank_runs, len(raw_lines)),
    )


def _legacy_comment_terminal_punct_ratio(raw_code: str) -> float:
    comments = [comment.strip() for comment in LEGACY_COMMENT_EXTRACT_RE.findall(raw_code)]
    if not comments:
        return 0.0
    punctuated = sum(1 for comment in comments if comment.endswith((".", "!", "?")))
    return safe_div(punctuated, len(comments))


def _legacy_case_style_mix_ratio(identifiers: list[str]) -> float:
    if not identifiers:
        return 0.0
    snake = sum(1 for token in identifiers if "_" in token and len(token) > 1)
    camel = sum(
        1
        for token in identifiers
        if "_" not in token and any(char.islower() for char in token) and any(char.isupper() for char in token)
    )
    compact = sum(1 for token in identifiers if "_" not in token and token.islower())
    active_styles = [count for count in (snake, camel, compact) if count > 0]
    if len(active_styles) <= 1:
        return 0.0
    return safe_div(min(active_styles), len(identifiers))


def extract_legacy_features(code_norm: str, raw_code: str) -> tuple[dict[str, float], int, int, int]:
    lines = code_norm.splitlines()
    raw_lines = raw_code.splitlines()
    total_lines = len(lines)
    total_chars = len(code_norm)
    non_empty_lines = [line for line in lines if line.strip()]
    total_non_empty_lines = len(non_empty_lines)
    line_lengths = np.array([len(line) for line in lines], dtype=np.float32)
    non_empty_lengths = np.array([len(line) for line in non_empty_lines], dtype=np.float32)
    indents = np.array(
        [len(line) - len(line.lstrip(" ")) for line in non_empty_lines],
        dtype=np.float32,
    )

    raw_tokens = [match.group(0) for match in LEGACY_TOKEN_RE.finditer(code_norm)]
    tokens = [token.lower() for token in raw_tokens]
    token_count = len(tokens)
    token_counter = Counter(tokens)
    identifiers = [token for token in tokens if token not in RESERVED_WORDS]
    raw_identifiers = [
        token for token in raw_tokens if token.lower() not in RESERVED_WORDS
    ]
    identifier_count = len(identifiers)
    unique_identifier_count = len(set(identifiers))

    stripped_lines = [line.strip() for line in lines]
    comment_lines = sum(1 for line in stripped_lines if LEGACY_COMMENT_LINE_RE.match(line))
    inline_comments = sum(
        1
        for line in lines
        if LEGACY_INLINE_COMMENT_RE.search(line) and not LEGACY_COMMENT_LINE_RE.match(line)
    )
    blank_lines = total_lines - total_non_empty_lines
    doc_markers = len(LEGACY_DOC_MARKER_RE.findall(code_norm))

    max_depth, current_depth = _legacy_max_nesting_depth(code_norm)
    repeated_line_count, max_line_repetition = _legacy_line_repetition(non_empty_lines)
    operator_count = len(LEGACY_OPERATOR_RE.findall(code_norm))
    semicolon_count = code_norm.count(";")
    comma_count = code_norm.count(",")
    assignment_like_count = code_norm.count("=")

    branch_count = sum(token_counter.get(word, 0) for word in BRANCH_WORDS)
    loop_count = sum(token_counter.get(word, 0) for word in LOOP_WORDS)
    definition_count = sum(token_counter.get(word, 0) for word in DEF_WORDS)

    avg_identifier_len = (
        float(np.mean([len(token) for token in identifiers])) if identifiers else 0.0
    )

    trailing_ws_ratio, mixed_indent_marker, consecutive_blank_run_ratio = (
        _legacy_formatting_inconsistency_features(raw_lines)
    )
    dirty_tag_density = safe_div(len(LEGACY_DIRTY_TAG_RE.findall(raw_code)), max(total_lines, 1))
    comment_terminal_punct_ratio = _legacy_comment_terminal_punct_ratio(raw_code)
    case_style_mix_ratio = _legacy_case_style_mix_ratio(raw_identifiers)
    try_catch_density = safe_div(len(LEGACY_TRY_CATCH_RE.findall(raw_code)), max(total_lines, 1))
    null_check_density = safe_div(len(LEGACY_NULL_CHECK_RE.findall(raw_code)), max(total_lines, 1))
    keyword_operator_ratio = safe_div(
        sum(token_counter.get(word, 0) for word in KEYWORD_OPERATOR_WORDS),
        max(operator_count, 1),
    )

    features = {
        "indent_mean": float(np.mean(indents)) if indents.size else 0.0,
        "indent_var_log": math.log1p(float(np.var(indents))) if indents.size else 0.0,
        "indent_std_log": math.log1p(float(np.std(indents))) if indents.size else 0.0,
        "line_length_mean_log": math.log1p(float(np.mean(line_lengths))) if line_lengths.size else 0.0,
        "line_length_std_log": math.log1p(float(np.std(line_lengths))) if line_lengths.size else 0.0,
        "non_empty_line_length_std_log": math.log1p(float(np.std(non_empty_lengths)))
        if non_empty_lengths.size
        else 0.0,
        "normalized_max_nesting_depth": safe_div(max_depth, max(total_lines, 1)),
        "final_unclosed_nesting_depth": safe_div(max(current_depth, 0), max(total_lines, 1)),
        "branch_density": safe_div(branch_count, token_count),
        "loop_density": safe_div(loop_count, token_count),
        "definition_density": safe_div(definition_count, token_count),
        "operator_density": safe_div(operator_count, max(len(code_norm), 1)),
        "semicolon_density": safe_div(semicolon_count, max(len(code_norm), 1)),
        "comma_density": safe_div(comma_count, max(len(code_norm), 1)),
        "assignment_density": safe_div(assignment_like_count, max(len(code_norm), 1)),
        "comment_line_ratio": safe_div(comment_lines, total_lines),
        "inline_comment_ratio": safe_div(inline_comments, total_lines),
        "blank_line_ratio": safe_div(blank_lines, total_lines),
        "doc_marker_density": safe_div(doc_markers, total_lines),
        "identifier_ttr_legacy": safe_div(unique_identifier_count, identifier_count),
        "identifier_token_ratio": safe_div(identifier_count, token_count),
        "token_entropy_log": math.log1p(shannon_entropy(tokens)),
        "identifier_entropy_log": math.log1p(shannon_entropy(identifiers)),
        "avg_identifier_len_log": math.log1p(avg_identifier_len),
        "duplicated_line_ratio": safe_div(repeated_line_count, total_non_empty_lines),
        "max_line_repetition_ratio": safe_div(max_line_repetition, total_non_empty_lines),
        "unique_line_ratio": safe_div(len(set(non_empty_lines)), total_non_empty_lines),
        "trailing_ws_ratio": trailing_ws_ratio,
        "mixed_indent_marker": mixed_indent_marker,
        "consecutive_blank_run_ratio": consecutive_blank_run_ratio,
        "dirty_tag_density": dirty_tag_density,
        "comment_terminal_punct_ratio": comment_terminal_punct_ratio,
        "case_style_mix_ratio": case_style_mix_ratio,
        "try_catch_density": try_catch_density,
        "null_check_density": null_check_density,
        "keyword_operator_ratio": keyword_operator_ratio,
    }

    return features, token_count, total_lines, total_chars


def compression_ratio(text: str) -> float:
    raw = text.encode("utf-8", errors="ignore")
    if not raw:
        return 0.0
    compressed = zlib.compress(raw)
    return safe_div(len(compressed), len(raw))


def line_length_array(lines: Sequence[str]) -> np.ndarray:
    return np.asarray([len(line) for line in lines], dtype=np.float64)


def pearson_autocorrelation(values: np.ndarray, lag: int) -> float:
    if values.size <= lag:
        return 0.0
    left = values[:-lag]
    right = values[lag:]
    if left.size < 2 or np.std(left) == 0.0 or np.std(right) == 0.0:
        return 0.0
    corr = float(np.corrcoef(left, right)[0, 1])
    return clean_float(corr)


def bucketed_lengths_entropy(lengths: np.ndarray) -> float:
    if lengths.size == 0:
        return 0.0
    buckets = np.minimum((lengths // 4).astype(np.int32), 80)
    return shannon_entropy(buckets.tolist())


def extract_word_tokens(code: str) -> list[str]:
    return [match.group(0) for match in ROBUST_WORD_RE.finditer(code)]


def calculate_compression_metrics(code: str, tokens: Sequence[str]) -> dict[str, float]:
    token_text = " ".join(tokens)
    return {
        "zlib_compression_ratio": compression_ratio(code),
        "identifier_compression_ratio": compression_ratio(token_text),
    }


def shape_symbol(token: str) -> str:
    if token.isspace():
        return "S"
    if token[0].isdigit():
        return "N"
    if token in "{}()[]":
        return "B"
    if "_" in token or token.islower():
        return "w"
    return "C"


def calculate_token_shape_metrics(code: str) -> dict[str, float]:
    shapes = [shape_symbol(match.group(0)) for match in ROBUST_SHAPE_TOKEN_RE.finditer(code)]
    if not shapes:
        return {
            "shape_transition_entropy": 0.0,
            "shape_c_to_w_ratio": 0.0,
            "token_shape_entropy": 0.0,
        }

    transitions = list(zip(shapes, shapes[1:]))
    c_count = shapes.count("C")
    w_count = shapes.count("w")
    return {
        "shape_transition_entropy": shannon_entropy(transitions),
        "shape_c_to_w_ratio": safe_div(c_count, c_count + w_count),
        "token_shape_entropy": shannon_entropy(shapes),
    }


def calculate_comment_metrics(lines: Sequence[str]) -> dict[str, float]:
    total_lines = len(lines)
    if total_lines == 0:
        return {
            "commented_out_code_ratio": 0.0,
            "comment_distribution_variance": 0.0,
        }

    comment_flags: list[int] = []
    commented_code_count = 0
    for line in lines:
        match = ROBUST_COMMENT_TEXT_RE.match(line)
        is_comment = int(match is not None)
        comment_flags.append(is_comment)
        if match and ROBUST_COMMENTED_CODE_MARKER_RE.search(match.group(2)):
            commented_code_count += 1

    comment_count = sum(comment_flags)
    bins = np.array_split(np.asarray(comment_flags, dtype=np.float64), 8)
    densities = [float(np.mean(chunk)) if chunk.size else 0.0 for chunk in bins]
    return {
        "commented_out_code_ratio": safe_div(commented_code_count, comment_count),
        "comment_distribution_variance": clean_float(float(np.var(densities))),
    }


def calculate_indent_metrics(lines: Sequence[str]) -> dict[str, float]:
    indent_levels = [
        len(line) - len(line.lstrip(" \t"))
        for line in lines
        if line.strip()
    ]
    if len(indent_levels) < 2:
        return {"indent_variance_penalty": 0.0}
    deltas = np.diff(np.asarray(indent_levels, dtype=np.float64))
    return {"indent_variance_penalty": math.log1p(clean_float(float(np.var(deltas))))}


def calculate_identifier_metrics(tokens: Sequence[str], lines: Sequence[str]) -> dict[str, float]:
    token_count = len(tokens)
    unique_count = len(set(tokens))
    long_lengths = [len(token) for token in tokens if len(token) > 2]
    length_buckets = [min(len(token), 40) for token in tokens]

    positions: dict[str, list[int]] = defaultdict(list)
    for line_no, line in enumerate(lines):
        for match in ROBUST_WORD_RE.finditer(line):
            token = match.group(0)
            if len(token) > 2:
                positions[token].append(line_no)

    repeated = [
        (token, locs)
        for token, locs in positions.items()
        if len(locs) >= 3
    ]
    repeated.sort(key=lambda item: len(item[1]), reverse=True)

    gap_variances: list[float] = []
    for _, locs in repeated[:5]:
        gaps = np.diff(np.asarray(locs, dtype=np.float64))
        if gaps.size:
            gap_variances.append(clean_float(float(np.var(gaps))))

    return {
        "identifier_length_variance": clean_float(float(np.std(long_lengths))) if long_lengths else 0.0,
        "vocab_burstiness_metric": clean_float(float(np.mean(gap_variances))) if gap_variances else 0.0,
        "word_length_entropy": shannon_entropy(length_buckets),
        "identifier_ttr": safe_div(unique_count, token_count),
    }


def calculate_block_metrics(lines: Sequence[str]) -> dict[str, float]:
    block_sizes: list[int] = []
    current = 0
    blank_runs: list[int] = []
    current_blank = 0

    for line in lines:
        if line.strip():
            current += 1
            if current_blank:
                blank_runs.append(current_blank)
                current_blank = 0
        else:
            if current:
                block_sizes.append(current)
                current = 0
            current_blank += 1

    if current:
        block_sizes.append(current)
    if current_blank:
        blank_runs.append(current_blank)

    return {
        "block_symmetry_std": clean_float(float(np.std(block_sizes))) if block_sizes else 0.0,
        "blank_line_run_entropy": shannon_entropy(blank_runs),
    }


def calculate_line_metrics(lines: Sequence[str]) -> dict[str, float]:
    lengths = line_length_array(lines)
    return {
        "line_length_entropy": bucketed_lengths_entropy(lengths),
        "line_length_autocorrelation_lag1": pearson_autocorrelation(lengths, lag=1),
        "line_length_autocorrelation_lag2": pearson_autocorrelation(lengths, lag=2),
    }


def calculate_nesting_metrics(lines: Sequence[str]) -> dict[str, float]:
    deltas: list[int] = []
    depth = 0
    for line in lines:
        before = depth
        for match in ROBUST_NESTING_CHAR_RE.finditer(line):
            char = match.group(0)
            if char in "{[(":
                depth += 1
            else:
                depth = max(depth - 1, 0)
        deltas.append(depth - before)
    return {"nesting_delta_entropy": shannon_entropy(deltas)}


def extract_robust_features(raw_code: str) -> tuple[dict[str, float], int]:
    lines = raw_code.splitlines()
    tokens = extract_word_tokens(raw_code)

    features: dict[str, float] = {}
    features.update(calculate_compression_metrics(raw_code, tokens))
    features.update(calculate_token_shape_metrics(raw_code))
    features.update(calculate_comment_metrics(lines))
    features.update(calculate_indent_metrics(lines))
    features.update(calculate_identifier_metrics(tokens, lines))
    features.update(calculate_block_metrics(lines))
    features.update(calculate_line_metrics(lines))
    features.update(calculate_nesting_metrics(lines))

    return features, len(tokens)


def extract_combined_features(code_value: object) -> dict[str, float]:
    raw_code = code_to_string(code_value)
    code_norm = raw_code.replace("\t", "    ")

    legacy_features, legacy_token_count, total_lines, total_chars = extract_legacy_features(
        code_norm, raw_code
    )
    robust_features, robust_token_count = extract_robust_features(raw_code)

    features: dict[str, float] = {}
    features.update(legacy_features)
    features.update(robust_features)
    features.update(
        {
            "_length_total_lines": float(total_lines),
            "_length_total_tokens": float(legacy_token_count),
            "_length_total_chars": float(total_chars),
            "_length_total_word_tokens": float(robust_token_count),
        }
    )

    return {key: clean_float(value) for key, value in features.items()}


class CombinedCodeFeatureExtractor:
    """Deterministic, code-only extractor for the merged feature set."""

    def __init__(self, workers: int = 1, chunksize: int = 256) -> None:
        self.workers = max(1, int(workers))
        self.chunksize = max(1, int(chunksize))

    def extract_one(self, code_value: object) -> dict[str, float]:
        return extract_combined_features(code_value)

    def _transform_single_process(self, codes: pd.Series, desc: str) -> list[dict[str, float]]:
        tqdm.pandas(desc=desc)
        return codes.progress_apply(self.extract_one).tolist()

    def transform(self, codes: pd.Series, desc: str) -> pd.DataFrame:
        if self.workers <= 1 or len(codes) < self.chunksize * 2:
            rows = self._transform_single_process(codes, desc)
        else:
            values = codes.tolist()
            try:
                with ProcessPoolExecutor(max_workers=self.workers) as executor:
                    mapped = executor.map(
                        extract_combined_features,
                        values,
                        chunksize=self.chunksize,
                    )
                    rows = list(tqdm(mapped, total=len(values), desc=desc))
            except (OSError, RuntimeError, BrokenProcessPool) as exc:
                print(
                    f"Parallel extraction unavailable ({exc.__class__.__name__}: {exc}); "
                    "falling back to --workers 1."
                )
                rows = self._transform_single_process(codes, desc)

        features = pd.DataFrame(rows, index=codes.index)
        return sanitize_feature_frame(features)


def sanitize_feature_frame(features: pd.DataFrame) -> pd.DataFrame:
    expected_cols = FEATURE_COLUMNS + DIAGNOSTIC_COLUMNS
    for col in expected_cols:
        if col not in features.columns:
            features[col] = 0.0
    features = features[expected_cols].replace([np.inf, -np.inf], 0.0).fillna(0.0)
    for col in expected_cols:
        features[col] = features[col].astype("float32")
    return features


def select_length_stable_features(
    train_features: pd.DataFrame,
    threshold: float,
    drop_length_correlated: bool,
    min_corr_rows: int,
) -> tuple[list[str], list[str], dict[str, float]]:
    diagnostics: dict[str, float] = {}
    dropped: list[str] = []
    enough_rows = len(train_features) >= min_corr_rows

    for col in FEATURE_COLUMNS:
        max_abs_corr = 0.0
        for length_col in DIAGNOSTIC_COLUMNS:
            pair = train_features[[col, length_col]].replace([np.inf, -np.inf], np.nan).dropna()
            if pair[col].nunique(dropna=True) <= 1 or pair[length_col].nunique(dropna=True) <= 1:
                corr = 0.0
            else:
                corr = abs(float(pair[col].corr(pair[length_col], method="pearson")))
            max_abs_corr = max(max_abs_corr, clean_float(corr))
        diagnostics[col] = max_abs_corr
        if drop_length_correlated and enough_rows and max_abs_corr > threshold:
            dropped.append(col)

    kept = [col for col in FEATURE_COLUMNS if col not in dropped]
    return kept, dropped, diagnostics


def build_output_frame(
    raw_df: pd.DataFrame,
    features: pd.DataFrame,
    feature_cols: Sequence[str],
) -> pd.DataFrame:
    raw_out = raw_df.reset_index(drop=True).copy()
    feature_out = features.loc[:, list(feature_cols)].reset_index(drop=True).astype("float32")
    return pd.concat([raw_out, feature_out], axis=1)


def process_split(
    input_path: Path,
    output_path: Path,
    extractor: CombinedCodeFeatureExtractor,
    feature_cols: Sequence[str] | None,
    desc: str,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    start = time.perf_counter()
    raw_df = pd.read_parquet(input_path)
    if "code" not in raw_df.columns:
        raise ValueError(f"{input_path} does not contain required 'code' column")

    features = extractor.transform(raw_df["code"], desc=desc)
    elapsed = time.perf_counter() - start

    if feature_cols is None:
        return raw_df, features, elapsed

    output_df = build_output_frame(raw_df, features, feature_cols)
    output_df.to_parquet(output_path, index=False)
    return output_df, features, elapsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build merged code-only OOD feature parquet files."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data") / "feature-engineer",
    )
    parser.add_argument(
        "--corr-threshold",
        type=float,
        default=0.90,
        help="Maximum allowed absolute Pearson correlation against length diagnostics.",
    )
    parser.add_argument(
        "--drop-length-correlated",
        action="store_true",
        help="Drop features above --corr-threshold against length diagnostics.",
    )
    parser.add_argument(
        "--min-corr-rows",
        type=int,
        default=30,
        help="Minimum train rows required before length-correlation diagnostics can drop features.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(4, (os.cpu_count() or 2) - 1)),
        help="Parallel worker processes for extraction. Use 1 for maximum compatibility.",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=512,
        help="Rows per worker chunk when --workers is greater than 1.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    extractor = CombinedCodeFeatureExtractor(workers=args.workers, chunksize=args.chunksize)
    split_files = {
        "train": "train.parquet",
        "valid": "validation.parquet",
        "test_sample": "test_sample.parquet",
        "test": "test.parquet",
    }

    timings: dict[str, float] = {}
    shapes: dict[str, tuple[int, int]] = {}

    print("Processing train split...")
    train_raw, train_features, elapsed = process_split(
        input_path=args.data_dir / split_files["train"],
        output_path=args.output_dir / "train_features.parquet",
        extractor=extractor,
        feature_cols=None,
        desc="train features",
    )
    timings["train"] = elapsed

    feature_cols, dropped, corr_diagnostics = select_length_stable_features(
        train_features=train_features,
        threshold=args.corr_threshold,
        drop_length_correlated=args.drop_length_correlated,
        min_corr_rows=args.min_corr_rows,
    )

    train_out = build_output_frame(train_raw, train_features, feature_cols)
    train_out.to_parquet(args.output_dir / "train_features.parquet", index=False)
    shapes["train"] = train_out.shape

    for split in ("valid", "test_sample", "test"):
        input_path = args.data_dir / split_files[split]
        if not input_path.exists():
            print(f"Skipping missing split: {input_path}")
            continue

        print(f"Processing {split} split...")
        output_df, _, elapsed = process_split(
            input_path=input_path,
            output_path=args.output_dir / f"{split}_features.parquet",
            extractor=extractor,
            feature_cols=feature_cols,
            desc=f"{split} features",
        )
        timings[split] = elapsed
        shapes[split] = output_df.shape

    manifest = {
        "feature_columns": list(feature_cols),
        "legacy_feature_columns": LEGACY_FEATURE_COLUMNS,
        "robust_feature_columns": ROBUST_FEATURE_COLUMNS,
        "diagnostic_columns_not_exported": DIAGNOSTIC_COLUMNS,
        "dropped_length_correlated_features": list(dropped),
        "length_correlation_diagnostics": corr_diagnostics,
        "corr_threshold": args.corr_threshold,
        "drop_length_correlated": args.drop_length_correlated,
        "min_corr_rows": args.min_corr_rows,
        "workers": args.workers,
        "chunksize": args.chunksize,
        "output_dir": str(args.output_dir),
        "metadata_passthrough_only": ["code", "generator", "language"],
        "renamed_features": {
            "identifier_ttr_legacy": "Legacy identifier TTR (pipeline1) to avoid name clash",
        },
        "shapes": {split: list(shape) for split, shape in shapes.items()},
        "timings_seconds": timings,
    }
    (args.output_dir / "feature_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\n=== Feature Engineering Summary ===")
    print(f"Legacy features: {len(LEGACY_FEATURE_COLUMNS)}")
    print(f"Robust features: {len(ROBUST_FEATURE_COLUMNS)}")
    print(f"Exported features: {len(feature_cols)}")
    print(f"Dropped length-correlated features: {dropped if dropped else 'None'}")
    print("Shapes:")
    for split, shape in shapes.items():
        print(f"  {split}: {shape}")
    print("Timings:")
    for split, elapsed in timings.items():
        print(f"  {split}: {elapsed:.2f}s")


if __name__ == "__main__":
    main()

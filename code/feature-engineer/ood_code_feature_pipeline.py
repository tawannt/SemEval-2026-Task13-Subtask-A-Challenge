"""Code-only OOD feature extraction for SemEval 2026 Task 13 Subtask A.

The extractor intentionally avoids language and generator as model inputs. It
preserves those columns only as metadata in the saved feature matrices.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from tqdm.auto import tqdm


TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z_0-9]*\b")
COMMENT_LINE_RE = re.compile(r"^\s*(//|#|/\*|\*|<!--)")
INLINE_COMMENT_RE = re.compile(r"\S.*(//|#|/\*)")
DOC_MARKER_RE = re.compile(r'("""|\'\'\'|/\*\*)')
OPERATOR_RE = re.compile(
    r"==|!=|<=|>=|\+\+|--|&&|\|\||[-+*/%=&|^~<>!?:]"
)
DIRTY_TAG_RE = re.compile(r"\b(todo|fixme|hack|temp|wip|test)\b", re.IGNORECASE)
COMMENT_EXTRACT_RE = re.compile(r"#.*|//.*")
TRY_CATCH_RE = re.compile(r"\b(try|catch|except|finally)\b", re.IGNORECASE)
NULL_CHECK_RE = re.compile(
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


def safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator) / float(denominator)


def shannon_entropy(values: Iterable[str]) -> float:
    counts = Counter(values)
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return float(-sum((count / total) * math.log2(count / total) for count in counts.values()))


class OODCodeFeatureExtractor:
    """Language-agnostic feature extractor built from source code text only."""

    def extract_one(self, code: object) -> dict[str, float]:
        if code is None or (isinstance(code, float) and np.isnan(code)):
            code = ""
        raw_code = str(code)
        code = raw_code.replace("\t", "    ")

        lines = code.splitlines()
        raw_lines = raw_code.splitlines()
        total_lines = len(lines)
        non_empty_lines = [line for line in lines if line.strip()]
        total_non_empty_lines = len(non_empty_lines)
        line_lengths = np.array([len(line) for line in lines], dtype=np.float32)
        non_empty_lengths = np.array([len(line) for line in non_empty_lines], dtype=np.float32)
        indents = np.array(
            [len(line) - len(line.lstrip(" ")) for line in non_empty_lines],
            dtype=np.float32,
        )

        raw_tokens = [match.group(0) for match in TOKEN_RE.finditer(code)]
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
        comment_lines = sum(1 for line in stripped_lines if COMMENT_LINE_RE.match(line))
        inline_comments = sum(
            1
            for line in lines
            if INLINE_COMMENT_RE.search(line) and not COMMENT_LINE_RE.match(line)
        )
        blank_lines = total_lines - total_non_empty_lines
        doc_markers = len(DOC_MARKER_RE.findall(code))

        max_depth, current_depth = self._max_nesting_depth(code)
        repeated_line_count, max_line_repetition = self._line_repetition(non_empty_lines)
        operator_count = len(OPERATOR_RE.findall(code))
        semicolon_count = code.count(";")
        comma_count = code.count(",")
        assignment_like_count = code.count("=")

        branch_count = sum(token_counter.get(word, 0) for word in BRANCH_WORDS)
        loop_count = sum(token_counter.get(word, 0) for word in LOOP_WORDS)
        definition_count = sum(token_counter.get(word, 0) for word in DEF_WORDS)

        avg_identifier_len = (
            float(np.mean([len(token) for token in identifiers])) if identifiers else 0.0
        )

        (
            trailing_ws_ratio,
            mixed_indent_marker,
            consecutive_blank_run_ratio,
        ) = self._formatting_inconsistency_features(raw_lines)
        dirty_tag_density = safe_div(len(DIRTY_TAG_RE.findall(raw_code)), max(total_lines, 1))
        comment_terminal_punct_ratio = self._comment_terminal_punct_ratio(raw_code)
        case_style_mix_ratio = self._case_style_mix_ratio(raw_identifiers)
        try_catch_density = safe_div(len(TRY_CATCH_RE.findall(raw_code)), max(total_lines, 1))
        null_check_density = safe_div(len(NULL_CHECK_RE.findall(raw_code)), max(total_lines, 1))
        keyword_operator_ratio = safe_div(
            sum(token_counter.get(word, 0) for word in KEYWORD_OPERATOR_WORDS),
            max(operator_count, 1),
        )

        return {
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
            "operator_density": safe_div(operator_count, max(len(code), 1)),
            "semicolon_density": safe_div(semicolon_count, max(len(code), 1)),
            "comma_density": safe_div(comma_count, max(len(code), 1)),
            "assignment_density": safe_div(assignment_like_count, max(len(code), 1)),
            "comment_line_ratio": safe_div(comment_lines, total_lines),
            "inline_comment_ratio": safe_div(inline_comments, total_lines),
            "blank_line_ratio": safe_div(blank_lines, total_lines),
            "doc_marker_density": safe_div(doc_markers, total_lines),
            "identifier_ttr": safe_div(unique_identifier_count, identifier_count),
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
            "_length_total_lines": float(total_lines),
            "_length_total_tokens": float(token_count),
            "_length_total_chars": float(len(code)),
        }

    @staticmethod
    def _max_nesting_depth(code: str) -> tuple[int, int]:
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

    @staticmethod
    def _line_repetition(non_empty_lines: list[str]) -> tuple[int, int]:
        if not non_empty_lines:
            return 0, 0
        counts = Counter(line.strip() for line in non_empty_lines)
        repeated = sum(count for count in counts.values() if count > 1)
        return repeated, max(counts.values())

    @staticmethod
    def _formatting_inconsistency_features(raw_lines: list[str]) -> tuple[float, float, float]:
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

    @staticmethod
    def _comment_terminal_punct_ratio(raw_code: str) -> float:
        comments = [comment.strip() for comment in COMMENT_EXTRACT_RE.findall(raw_code)]
        if not comments:
            return 0.0
        punctuated = sum(1 for comment in comments if comment.endswith((".", "!", "?")))
        return safe_div(punctuated, len(comments))

    @staticmethod
    def _case_style_mix_ratio(identifiers: list[str]) -> float:
        if not identifiers:
            return 0.0
        snake = sum(1 for token in identifiers if "_" in token and len(token) > 1)
        camel = sum(
            1
            for token in identifiers
            if "_" not in token and any(char.islower() for char in token) and any(char.isupper() for char in token)
        )
        compact = sum(1 for token in identifiers if "_" not in token and token.islower())
        style_counts = [snake, camel, compact]
        active_styles = [count for count in style_counts if count > 0]
        if len(active_styles) <= 1:
            return 0.0
        return safe_div(min(active_styles), len(identifiers))

    def transform(self, codes: pd.Series, desc: str) -> pd.DataFrame:
        tqdm.pandas(desc=desc)
        rows = codes.progress_apply(self.extract_one)
        return pd.DataFrame(rows.tolist(), index=codes.index)


def select_length_stable_features(
    train_features: pd.DataFrame,
    threshold: float,
    drop_length_correlated: bool,
) -> tuple[list[str], list[str], dict[str, float]]:
    length_cols = ["_length_total_lines", "_length_total_tokens", "_length_total_chars"]
    candidate_cols = [col for col in train_features.columns if not col.startswith("_length_")]
    diagnostics: dict[str, float] = {}
    dropped: list[str] = []

    for col in candidate_cols:
        max_abs_corr = 0.0
        for length_col in length_cols:
            pair = train_features[[col, length_col]].replace([np.inf, -np.inf], np.nan).dropna()
            if pair[col].nunique(dropna=True) <= 1 or pair[length_col].nunique(dropna=True) <= 1:
                corr = 0.0
            else:
                corr = abs(float(pair[col].corr(pair[length_col], method="pearson")))
            max_abs_corr = max(max_abs_corr, corr)
        diagnostics[col] = max_abs_corr
        if drop_length_correlated and max_abs_corr > threshold:
            dropped.append(col)

    kept = [col for col in candidate_cols if col not in dropped]
    return kept, dropped, diagnostics


def build_output_frame(
    raw_df: pd.DataFrame,
    features: pd.DataFrame,
    feature_cols: list[str],
) -> pd.DataFrame:
    out = pd.concat([raw_df.copy(), features[feature_cols].astype("float32")], axis=1)
    return out


def process_split(
    path: Path,
    output_path: Path,
    extractor: OODCodeFeatureExtractor,
    feature_cols: list[str] | None,
    desc: str,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    start = time.perf_counter()
    raw_df = pd.read_parquet(path)
    if "code" not in raw_df.columns:
        raise ValueError(f"{path} does not contain required 'code' column")
    features = extractor.transform(raw_df["code"], desc=desc)
    elapsed = time.perf_counter() - start

    if feature_cols is None:
        return raw_df, features, elapsed

    output_df = build_output_frame(raw_df, features, feature_cols)
    output_df.to_parquet(output_path, index=True)
    return output_df, features, elapsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data") / "feature-engineer",
    )
    parser.add_argument("--corr-threshold", type=float, default=0.90)
    parser.add_argument(
        "--drop-length-correlated",
        action="store_true",
        help="Drop feature columns above --corr-threshold against length diagnostics. Off by default to keep the original 27 engineered features.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    extractor = OODCodeFeatureExtractor()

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
        args.data_dir / split_files["train"],
        args.output_dir / "train_features.parquet",
        extractor,
        feature_cols=None,
        desc="train features",
    )
    timings["train"] = elapsed

    feature_cols, dropped, corr_diagnostics = select_length_stable_features(
        train_features,
        threshold=args.corr_threshold,
        drop_length_correlated=args.drop_length_correlated,
    )

    train_out = build_output_frame(train_raw, train_features, feature_cols)
    train_out.to_parquet(args.output_dir / "train_features.parquet", index=True)
    shapes["train"] = train_out.shape

    for split in ("valid", "test_sample", "test"):
        input_path = args.data_dir / split_files[split]
        if not input_path.exists():
            continue
        print(f"Processing {split} split...")
        output_df, _, elapsed = process_split(
            input_path,
            args.output_dir / f"{split}_features.parquet",
            extractor,
            feature_cols=feature_cols,
            desc=f"{split} features",
        )
        timings[split] = elapsed
        shapes[split] = output_df.shape

    manifest = {
        "feature_columns": feature_cols,
        "dropped_length_correlated_features": dropped,
        "length_correlated_features_above_threshold": [
            col for col, corr in corr_diagnostics.items() if corr > args.corr_threshold
        ],
        "length_correlation_diagnostics": corr_diagnostics,
        "corr_threshold": args.corr_threshold,
        "drop_length_correlated": args.drop_length_correlated,
        "output_dir": str(args.output_dir),
        "raw_code_column_preserved": True,
    }
    (args.output_dir / "feature_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\n=== Feature Engineering Summary ===")
    print("Timings:")
    for split, elapsed in timings.items():
        print(f"  {split}: {elapsed:.2f}s")
    print("Shapes:")
    for split, shape in shapes.items():
        print(f"  {split}: {shape}")
    print("Dropped due to high length correlation:")
    print(f"  {dropped if dropped else 'None'}")
    print("\nTrain feature head(3):")
    print(train_out.head(3))


if __name__ == "__main__":
    main()

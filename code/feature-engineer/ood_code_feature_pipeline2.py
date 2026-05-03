"""Strict OOD-safe code feature extraction for SemEval 2026 Task 13 Subtask A.

This pipeline uses only raw source-code text at extraction time. The optional
metadata columns such as language and generator are preserved only as passthrough
columns for analysis, diagnostics, and joins; they are never read by the feature
extractor and never used to decide feature values.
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


WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
COMMENT_LINE_RE = re.compile(r"^\s*(#|//|/\*|\*)")
COMMENT_TEXT_RE = re.compile(r"^\s*(#|//|/\*|\*)\s?(.*)$")
COMMENTED_CODE_MARKER_RE = re.compile(r"[=+\-*/{}()[\]<>;]|&&|\|\|")
SHAPE_TOKEN_RE = re.compile(
    r"[A-Z][a-z]+(?:[A-Z][a-z]+)*|[a-z_]+|[0-9]+(?:\.[0-9]+)?|[{}\()[\]]|\s+"
)
NESTING_CHAR_RE = re.compile(r"[{}\()[\]]")


FEATURE_COLUMNS = [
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

DIAGNOSTIC_COLUMNS = [
    "_length_total_lines",
    "_length_total_chars",
    "_length_total_word_tokens",
]


FEATURE_DOCS = {
    "zlib_compression_ratio": (
        "Compressed byte length divided by source byte length. Lower values "
        "indicate more repetitive global structure."
    ),
    "identifier_compression_ratio": (
        "Compressed byte length of word-like tokens divided by token text length. "
        "This captures naming regularity without any language keyword list."
    ),
    "line_length_entropy": (
        "Shannon entropy of line-length buckets. Uniform visual layout produces "
        "lower entropy than irregular line widths."
    ),
    "shape_transition_entropy": (
        "Shannon entropy of adjacent abstract token-shape transitions using only "
        "camel/lower/number/bracket/space classes."
    ),
    "shape_c_to_w_ratio": (
        "Camel-like shape count divided by camel-like plus lower/snake-like shape "
        "count. This measures casing mixture rather than language syntax."
    ),
    "commented_out_code_ratio": (
        "Comment lines containing structural operators divided by all comment "
        "lines. This approximates dormant code without parsing a language."
    ),
    "indent_variance_penalty": (
        "log1p variance of consecutive non-empty indentation deltas. It avoids "
        "mean indentation because mean indentation leaks language conventions."
    ),
    "identifier_length_variance": (
        "Standard deviation of word-like token lengths after removing only very "
        "short tokens. This captures naming unevenness without keyword rules."
    ),
    "block_symmetry_std": (
        "Standard deviation of contiguous non-empty block sizes split by blank "
        "lines. Symmetric blocks often have low dispersion."
    ),
    "line_length_autocorrelation_lag1": (
        "Pearson autocorrelation between adjacent line lengths."
    ),
    "line_length_autocorrelation_lag2": (
        "Pearson autocorrelation between line lengths separated by two lines."
    ),
    "vocab_burstiness_metric": (
        "Mean variance of line-distance gaps for the top repeated word-like "
        "tokens. Bursty local reuse gives larger values."
    ),
    "comment_distribution_variance": (
        "Variance of comment-line density across eight normalized source "
        "positions, replacing raw comment ratio."
    ),
    "nesting_delta_entropy": (
        "Entropy of per-line nesting-depth changes from bracket characters, "
        "replacing maximum nesting depth."
    ),
    "token_shape_entropy": (
        "Shannon entropy of abstract token-shape classes."
    ),
    "word_length_entropy": (
        "Shannon entropy of word-like token length buckets."
    ),
    "identifier_ttr": (
        "Type-token ratio over word-like tokens with no language-specific "
        "reserved-word filter."
    ),
    "blank_line_run_entropy": (
        "Shannon entropy of blank-line run lengths."
    ),
}


def safe_div(numerator: float, denominator: float) -> float:
    """Return numerator / denominator, defaulting zero or invalid divisions to 0."""
    if denominator == 0:
        return 0.0
    value = float(numerator) / float(denominator)
    return clean_float(value)


def clean_float(value: float) -> float:
    """Convert NaN and infinite values to 0.0 for deterministic float32 export."""
    if not np.isfinite(value):
        return 0.0
    return float(value)


def shannon_entropy(values: Iterable[object]) -> float:
    """Compute Shannon entropy for a discrete iterable."""
    counts = Counter(values)
    total = sum(counts.values())
    if total == 0:
        return 0.0
    entropy = -sum((count / total) * math.log2(count / total) for count in counts.values())
    return clean_float(entropy)


def code_to_string(code: object) -> str:
    """Normalize nullable parquet values into a string without reading metadata."""
    if code is None:
        return ""
    if isinstance(code, float) and np.isnan(code):
        return ""
    return str(code)


def compression_ratio(text: str) -> float:
    """Return zlib compressed byte length divided by original byte length."""
    raw = text.encode("utf-8", errors="ignore")
    if not raw:
        return 0.0
    compressed = zlib.compress(raw)
    return safe_div(len(compressed), len(raw))


def line_length_array(lines: Sequence[str]) -> np.ndarray:
    """Return line lengths as float64 for stable vector statistics."""
    return np.asarray([len(line) for line in lines], dtype=np.float64)


def pearson_autocorrelation(values: np.ndarray, lag: int) -> float:
    """Compute Pearson autocorrelation at a fixed lag over line lengths."""
    if values.size <= lag:
        return 0.0
    left = values[:-lag]
    right = values[lag:]
    if left.size < 2 or np.std(left) == 0.0 or np.std(right) == 0.0:
        return 0.0
    corr = float(np.corrcoef(left, right)[0, 1])
    return clean_float(corr)


def bucketed_lengths_entropy(lengths: np.ndarray) -> float:
    """Compute entropy of compact line-length buckets to reduce pure length leakage."""
    if lengths.size == 0:
        return 0.0
    buckets = np.minimum((lengths // 4).astype(np.int32), 80)
    return shannon_entropy(buckets.tolist())


def extract_word_tokens(code: str) -> list[str]:
    """Extract generic word-like tokens without reserved-word or language filters."""
    return [match.group(0) for match in WORD_RE.finditer(code)]


def calculate_compression_metrics(code: str, tokens: Sequence[str]) -> dict[str, float]:
    """Calculate global and word-token zlib compression ratios.

    zlib_compression_ratio = len(zlib.compress(code_bytes)) / len(code_bytes).
    identifier_compression_ratio applies the same formula to the space-joined
    generic word-like tokens. No language labels, generator names, or keyword
    lists are consulted.
    """
    token_text = " ".join(tokens)
    return {
        "zlib_compression_ratio": compression_ratio(code),
        "identifier_compression_ratio": compression_ratio(token_text),
    }


def shape_symbol(token: str) -> str:
    """Map a regex token to an abstract morphology class."""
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
    """Calculate morphology features from abstract token shapes.

    Regex categories are intentionally syntax-agnostic: Camel-like tokens map to
    C, lower/snake-like tokens map to w, numbers to N, brackets to B, and
    whitespace runs to S. The transition feature is Shannon entropy over shape
    bigrams.
    """
    shapes = [shape_symbol(match.group(0)) for match in SHAPE_TOKEN_RE.finditer(code)]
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
    """Calculate comment distribution and commented-out-code ratios.

    A comment line is detected through common line-comment markers only. A
    commented-out-code line is a comment containing structural operators such as
    braces, assignment, arithmetic, or brackets. The distribution metric is the
    variance of comment density across eight normalized source bins.
    """
    total_lines = len(lines)
    if total_lines == 0:
        return {
            "commented_out_code_ratio": 0.0,
            "comment_distribution_variance": 0.0,
        }

    comment_flags: list[int] = []
    commented_code_count = 0
    for line in lines:
        match = COMMENT_TEXT_RE.match(line)
        is_comment = int(match is not None)
        comment_flags.append(is_comment)
        if match and COMMENTED_CODE_MARKER_RE.search(match.group(2)):
            commented_code_count += 1

    comment_count = sum(comment_flags)
    bins = np.array_split(np.asarray(comment_flags, dtype=np.float64), 8)
    densities = [float(np.mean(chunk)) if chunk.size else 0.0 for chunk in bins]
    return {
        "commented_out_code_ratio": safe_div(commented_code_count, comment_count),
        "comment_distribution_variance": clean_float(float(np.var(densities))),
    }


def calculate_indent_metrics(lines: Sequence[str]) -> dict[str, float]:
    """Calculate variance of indentation changes instead of mean indentation."""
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
    """Calculate word-token dispersion metrics without language keyword rules.

    identifier_length_variance is the standard deviation of token lengths after
    removing tokens of length one or two. vocab_burstiness_metric averages the
    variance of line-distance gaps for the five most frequent repeated tokens.
    """
    token_count = len(tokens)
    unique_count = len(set(tokens))
    long_lengths = [len(token) for token in tokens if len(token) > 2]
    length_buckets = [min(len(token), 40) for token in tokens]

    positions: dict[str, list[int]] = defaultdict(list)
    for line_no, line in enumerate(lines):
        for match in WORD_RE.finditer(line):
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
    """Calculate contiguous statement block symmetry split by blank lines."""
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
    """Calculate entropy and autocorrelation over source line lengths."""
    lengths = line_length_array(lines)
    return {
        "line_length_entropy": bucketed_lengths_entropy(lengths),
        "line_length_autocorrelation_lag1": pearson_autocorrelation(lengths, lag=1),
        "line_length_autocorrelation_lag2": pearson_autocorrelation(lengths, lag=2),
    }


def calculate_nesting_metrics(lines: Sequence[str]) -> dict[str, float]:
    """Calculate entropy of line-level nesting deltas from bracket characters."""
    deltas: list[int] = []
    depth = 0
    for line in lines:
        before = depth
        for match in NESTING_CHAR_RE.finditer(line):
            char = match.group(0)
            if char in "{[(":
                depth += 1
            else:
                depth = max(depth - 1, 0)
        deltas.append(depth - before)
    return {"nesting_delta_entropy": shannon_entropy(deltas)}


def extract_code_features(code_value: object) -> dict[str, float]:
    """Extract all features and private length diagnostics from one sample."""
    code = code_to_string(code_value)
    lines = code.splitlines()
    tokens = extract_word_tokens(code)

    features: dict[str, float] = {}
    features.update(calculate_compression_metrics(code, tokens))
    features.update(calculate_token_shape_metrics(code))
    features.update(calculate_comment_metrics(lines))
    features.update(calculate_indent_metrics(lines))
    features.update(calculate_identifier_metrics(tokens, lines))
    features.update(calculate_block_metrics(lines))
    features.update(calculate_line_metrics(lines))
    features.update(calculate_nesting_metrics(lines))
    features.update(
        {
            "_length_total_lines": float(len(lines)),
            "_length_total_chars": float(len(code)),
            "_length_total_word_tokens": float(len(tokens)),
        }
    )

    return {key: clean_float(value) for key, value in features.items()}


class RobustCodeFeatureExtractor:
    """Deterministic, code-only extractor for OOD-safe tabular features."""

    def __init__(self, workers: int = 1, chunksize: int = 256) -> None:
        self.workers = max(1, int(workers))
        self.chunksize = max(1, int(chunksize))

    def extract_one(self, code_value: object) -> dict[str, float]:
        """Extract features for one row."""
        return extract_code_features(code_value)

    def _transform_single_process(self, codes: pd.Series, desc: str) -> list[dict[str, float]]:
        """Extract features in the current process with pandas progress_apply."""
        tqdm.pandas(desc=desc)
        return codes.progress_apply(self.extract_one).tolist()

    def transform(self, codes: pd.Series, desc: str) -> pd.DataFrame:
        """Extract a feature DataFrame with tqdm progress reporting."""
        if self.workers <= 1 or len(codes) < self.chunksize * 2:
            rows = self._transform_single_process(codes, desc)
        else:
            values = codes.tolist()
            try:
                with ProcessPoolExecutor(max_workers=self.workers) as executor:
                    mapped = executor.map(
                        extract_code_features,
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
    """Replace invalid numeric values and cast features/diagnostics to float32."""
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
    """Select feature columns and record Pearson length-correlation diagnostics."""
    diagnostics: dict[str, float] = {}
    dropped: list[str] = []
    enough_rows_to_drop = len(train_features) >= min_corr_rows

    for col in FEATURE_COLUMNS:
        max_abs_corr = 0.0
        for length_col in DIAGNOSTIC_COLUMNS:
            pair = train_features[[col, length_col]].dropna()
            if pair[col].nunique(dropna=True) <= 1 or pair[length_col].nunique(dropna=True) <= 1:
                corr = 0.0
            else:
                corr = abs(float(pair[col].corr(pair[length_col], method="pearson")))
            max_abs_corr = max(max_abs_corr, clean_float(corr))
        diagnostics[col] = max_abs_corr
        if drop_length_correlated and enough_rows_to_drop and max_abs_corr > threshold:
            dropped.append(col)

    kept = [col for col in FEATURE_COLUMNS if col not in dropped]
    return kept, dropped, diagnostics


def build_output_frame(
    raw_df: pd.DataFrame,
    features: pd.DataFrame,
    feature_cols: Sequence[str],
) -> pd.DataFrame:
    """Append selected float32 features to raw passthrough columns."""
    raw_out = raw_df.reset_index(drop=True).copy()
    feature_out = features.loc[:, list(feature_cols)].reset_index(drop=True).astype("float32")
    return pd.concat([raw_out, feature_out], axis=1)


def process_split(
    input_path: Path,
    output_path: Path,
    extractor: RobustCodeFeatureExtractor,
    feature_cols: Sequence[str] | None,
    desc: str,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Read one parquet split, extract features, and optionally write output."""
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


def write_manifest(
    output_dir: Path,
    feature_cols: Sequence[str],
    dropped: Sequence[str],
    corr_diagnostics: dict[str, float],
    args: argparse.Namespace,
    shapes: dict[str, tuple[int, int]],
    timings: dict[str, float],
) -> None:
    """Write a feature manifest with OOD safety notes and diagnostics."""
    manifest = {
        "feature_columns": list(feature_cols),
        "all_candidate_feature_columns": FEATURE_COLUMNS,
        "diagnostic_columns_not_exported": DIAGNOSTIC_COLUMNS,
        "dropped_length_correlated_features": list(dropped),
        "length_correlated_features_above_threshold": [
            col for col, corr in corr_diagnostics.items() if corr > args.corr_threshold
        ],
        "length_correlation_diagnostics": corr_diagnostics,
        "feature_documentation": FEATURE_DOCS,
        "corr_threshold": args.corr_threshold,
        "min_corr_rows": args.min_corr_rows,
        "drop_length_correlated": not args.keep_length_correlated,
        "workers": args.workers,
        "chunksize": args.chunksize,
        "output_dir": str(output_dir),
        "raw_code_column_preserved": True,
        "metadata_passthrough_only": ["language", "generator"],
        "forbidden_feature_families_removed": [
            "semicolon_density",
            "comma_density",
            "keyword_operator_ratio",
            "try_catch_density",
            "null_check_density",
            "indent_mean",
            "branch_density",
            "loop_density",
            "comment_line_ratio",
            "normalized_max_nesting_depth",
        ],
        "bpe_fragmentation_ratio": "skipped: tiktoken is not required by this pure Python/Pandas/Numpy pipeline",
        "shapes": {split: list(shape) for split, shape in shapes.items()},
        "timings_seconds": timings,
    }
    (output_dir / "feature_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments while retaining compatibility with the legacy script."""
    parser = argparse.ArgumentParser(
        description="Build strict code-only OOD feature parquet files."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data") / "feature-engineer-2",
    )
    parser.add_argument(
        "--corr-threshold",
        type=float,
        default=0.30,
        help="Maximum allowed absolute Pearson correlation against length diagnostics.",
    )
    parser.add_argument(
        "--keep-length-correlated",
        action="store_true",
        help="Keep features above --corr-threshold. By default they are dropped for OOD safety.",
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

    extractor = RobustCodeFeatureExtractor(workers=args.workers, chunksize=args.chunksize)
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
        train_features=train_features,
        threshold=args.corr_threshold,
        drop_length_correlated=not args.keep_length_correlated,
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

    write_manifest(
        output_dir=args.output_dir,
        feature_cols=feature_cols,
        dropped=dropped,
        corr_diagnostics=corr_diagnostics,
        args=args,
        shapes=shapes,
        timings=timings,
    )

    print("\n=== Feature Engineering Summary ===")
    print(f"Candidate features: {len(FEATURE_COLUMNS)}")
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

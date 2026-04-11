from __future__ import annotations

from typing import Dict, List, Tuple, Optional, Any
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from scipy import stats
from sklearn.preprocessing import PolynomialFeatures, KBinsDiscretizer
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_distances
from difflib import SequenceMatcher


def extract_calendar_parts(self, frame: pd.DataFrame, datetime_columns: List[str]) -> pd.DataFrame:
    """Add year, month, day, dayofweek, hour columns for columns of type datetime."""
    transformed = frame.copy()
    for column in datetime_columns:
        dt = pd.to_datetime(transformed[column], errors="coerce")
        transformed[f"{column}__year"] = dt.dt.year
        transformed[f"{column}__month"] = dt.dt.month
        transformed[f"{column}__day"] = dt.dt.day
        transformed[f"{column}__dow"] = dt.dt.dayofweek
        transformed[f"{column}__hour"] = dt.dt.hour
    return transformed


def add_cyclic_encoding(self, frame: pd.DataFrame, datetime_columns: List[str]) -> pd.DataFrame:
    """Add cyclic sine/cosine encoding for month, day, hour for column of type datetime."""
    transformed = frame.copy()
    for column in datetime_columns:
        dt = pd.to_datetime(transformed[column], errors="coerce")
        transformed[f"{column}__month_sin"] = np.sin(2 * np.pi * dt.dt.month / 12)
        transformed[f"{column}__month_cos"] = np.cos(2 * np.pi * dt.dt.month / 12)
        transformed[f"{column}__day_sin"] = np.sin(2 * np.pi * dt.dt.day / 31)
        transformed[f"{column}__day_cos"] = np.cos(2 * np.pi * dt.dt.day / 31)
        transformed[f"{column}__hour_sin"] = np.sin(2 * np.pi * dt.dt.hour / 24)
        transformed[f"{column}__hour_cos"] = np.cos(2 * np.pi * dt.dt.hour / 24)
    return transformed


def add_time_diff_days(self, frame: pd.DataFrame, left_column: str, right_column: str) -> pd.DataFrame:
    """Create day difference between two datetime columns."""
    transformed = frame.copy()
    left_dt = pd.to_datetime(transformed[left_column], errors="coerce")
    right_dt = pd.to_datetime(transformed[right_column], errors="coerce")
    transformed[f"{left_column}__minus__{right_column}__days"] = (left_dt - right_dt).dt.days
    return transformed


def apply_log1p(self, frame: pd.DataFrame, numeric_columns: List[str]) -> pd.DataFrame:
    """Create log-scaled variants for skewed columns."""
    transformed = frame.copy()
    for column in numeric_columns:
        transformed[f"{column}__log1p"] = np.log1p(np.clip(transformed[column], a_min=0, a_max=None))
    return transformed


def add_pair_ratios(self, frame: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Create simple pairwise ratios for top numeric columns."""
    transformed = frame.copy()
    if len(columns) < 2:
        return transformed
    left, right = columns[0], columns[1]
    transformed[f"{left}__div__{right}"] = transformed[left] / (transformed[right].replace(0, np.nan))
    return transformed


def check_correlation(frame: pd.DataFrame, column1: str, column2: str) -> float:
    """Calculate Pearson correlation between two numeric columns."""
    return frame[[column1, column2]].corr().iloc[0, 1]


@dataclass(slots=True)
class CategoricalStats:
    """Train-derived statistics for category processing."""

    value_counts: Dict[str, Dict[str, int]] = field(default_factory=dict)


class CategoricalProcessor:
    """Normalize and compress categorical features before modeling."""

    def __init__(self) -> None:
        self.stats = CategoricalStats()

    def fit(self, frame: pd.DataFrame, categorical_columns: List[str]) -> "CategoricalProcessor":
        """Collect per-column frequencies for rare-category grouping."""
        for column in categorical_columns:
            counts = frame[column].astype(str).value_counts(dropna=False)
            self.stats.value_counts[column] = counts.to_dict()
        return self

    def transform(self, frame: pd.DataFrame, categorical_columns: List[str]) -> pd.DataFrame:
        """Normalize category text and apply placeholder for missing values.

        TODO:
        - Add `__RARE__` bucketing based on train-only frequencies.
        """
        transformed = frame.copy()
        for column in categorical_columns:
            transformed[column] = transformed[column].astype("string").fillna("__MISSING__")
        return transformed


class MissingValueProcessor:
    """Apply deterministic missing-value transformations.

    Rules should be fitted on train and then reused for test unchanged.
    """

    def fit(self, frame: pd.DataFrame) -> "MissingValueProcessor":
        """Learn imputation stats from train split.

        TODO:
        - Store per-column medians for numeric columns.
        - Store known categorical fill tokens.
        """
        _ = frame
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Apply missing-value strategy without leaking test information."""
        transformed = frame.copy()
        # TODO: add missing indicators and deterministic fills.
        return transformed


@dataclass(slots=True)
class DTypeReport:
    """Detected semantic groups for a dataframe."""

    numeric: List[str] = field(default_factory=list)
    categorical: List[str] = field(default_factory=list)
    datetime_like: List[str] = field(default_factory=list)
    boolean: List[str] = field(default_factory=list)


class DTypeInferer:
    """Infer semantic column groups from pandas dtypes and heuristics."""

    def infer(self, frame: pd.DataFrame) -> DTypeReport:
        """Create a semantic type report.

        TODO:
        - Add ID-like column detection (`*_id`) to avoid numeric transforms on IDs.
        - Add high-cardinality categorical split.
        """
        report = DTypeReport()
        for column in frame.columns:
            series = frame[column]
            if pd.api.types.is_bool_dtype(series):
                report.boolean.append(column)
            elif pd.api.types.is_numeric_dtype(series):
                report.numeric.append(column)
            elif pd.api.types.is_datetime64_any_dtype(series):
                report.datetime_like.append(column)
            else:
                report.categorical.append(column)
        return report

    def infer_many(self, tables: Dict[str, pd.DataFrame]) -> Dict[str, DTypeReport]:
        """Infer semantic groups for multiple tables."""
        return {name: self.infer(frame) for name, frame in tables.items()}


def downcast_numeric(frame: pd.DataFrame) -> pd.DataFrame:
    """Downcast numeric dtypes to reduce memory footprint.

    TODO:
    - Add safe integer/float bounds checks for strict no-overflow conversion.
    """
    transformed = frame.copy()
    for column in transformed.select_dtypes(include=["int64", "int32"]).columns:
        transformed[column] = pd.to_numeric(transformed[column], downcast="integer")
    for column in transformed.select_dtypes(include=["float64"]).columns:
        transformed[column] = pd.to_numeric(transformed[column], downcast="float")
    return transformed


# ============================================================================
# STATISTICAL & DIAGNOSTIC TOOLS
# ============================================================================

@dataclass(slots=True)
class OutlierReport:
    """Results from outlier detection analysis."""
    method: str
    outlier_counts: Dict[str, int] = field(default_factory=dict)
    outlier_indices: Dict[str, np.ndarray] = field(default_factory=dict)
    percentages: Dict[str, float] = field(default_factory=dict)


def detect_outliers(frame: pd.DataFrame, numeric_columns: List[str], method: str = "iqr", threshold: float = 1.5) -> OutlierReport:
    """Detect outliers using IQR, Z-score, or isolation forest heuristic.
    
    Args:
        frame: Input dataframe
        numeric_columns: Columns to analyze
        method: "iqr" (default), "zscore", or "mad" (median absolute deviation)
        threshold: IQR multiplier (1.5) or Z-score cutoff (3.0)
    
    Returns:
        OutlierReport with detected outliers per column
    """
    report = OutlierReport(method=method)
    n_rows = len(frame)
    
    for col in numeric_columns:
        if col not in frame.columns:
            continue
        series = frame[col].dropna()
        
        if method == "iqr":
            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - threshold * IQR
            upper = Q3 + threshold * IQR
            outliers = (frame[col] < lower) | (frame[col] > upper)
        elif method == "zscore":
            z_scores = np.abs((series - series.mean()) / series.std())
            outliers = pd.Series(False, index=frame.index)
            outliers.loc[series.index] = z_scores > threshold
        elif method == "mad":
            median = series.median()
            mad = (series - median).abs().median()
            outliers = pd.Series(False, index=frame.index)
            outliers.loc[series.index] = (series - median).abs() > threshold * mad
        else:
            continue
        
        n_outliers = outliers.sum()
        report.outlier_counts[col] = n_outliers
        report.outlier_indices[col] = frame[outliers].index.values
        report.percentages[col] = 100.0 * n_outliers / n_rows
    
    return report


@dataclass(slots=True)
class DistributionReport:
    """Distribution analysis results."""
    skewness: Dict[str, float] = field(default_factory=dict)
    kurtosis: Dict[str, float] = field(default_factory=dict)
    normality_pvalue: Dict[str, float] = field(default_factory=dict)
    is_normal: Dict[str, bool] = field(default_factory=dict)


def analyze_distributions(frame: pd.DataFrame, numeric_columns: List[str], alpha: float = 0.05) -> DistributionReport:
    """Analyze distribution shape: skewness, kurtosis, normality test.
    
    Args:
        frame: Input dataframe
        numeric_columns: Columns to analyze
        alpha: Significance level for Shapiro-Wilk test
    
    Returns:
        DistributionReport with statistical summaries
    """
    report = DistributionReport()
    
    for col in numeric_columns:
        if col not in frame.columns:
            continue
        series = frame[col].dropna()
        
        if len(series) < 3:
            continue
        
        # Skewness and kurtosis
        report.skewness[col] = float(series.skew())
        report.kurtosis[col] = float(series.kurtosis())
        
        # Normality test (Shapiro-Wilk for smaller samples, K-S for larger)
        try:
            if len(series) <= 5000:
                stat, pval = stats.shapiro(series)
            else:
                stat, pval = stats.kstest((series - series.mean()) / series.std(), "norm")
            report.normality_pvalue[col] = float(pval)
            report.is_normal[col] = pval > alpha
        except Exception:
            report.normality_pvalue[col] = np.nan
            report.is_normal[col] = False
    
    return report


def compute_vif(frame: pd.DataFrame, numeric_columns: List[str]) -> Dict[str, float]:
    """Compute Variance Inflation Factor (VIF) for multicollinearity detection.
    
    VIF > 5-10 indicates problematic multicollinearity.
    
    Args:
        frame: Input dataframe
        numeric_columns: Numeric features to check
    
    Returns:
        Dictionary mapping column names to VIF values
    """
    try:
        from sklearn.preprocessing import StandardScaler
        from numpy.linalg import inv
    except ImportError:
        return {}
    
    vif_dict = {}
    X = frame[numeric_columns].dropna()
    
    if X.shape[0] < 2 or X.shape[1] < 2:
        return vif_dict
    
    X_scaled = StandardScaler().fit_transform(X)
    
    try:
        correlation_matrix = np.corrcoef(X_scaled.T)
        vif_matrix = inv(correlation_matrix)
        vif_values = np.diag(vif_matrix)
        
        for col, vif in zip(numeric_columns, vif_values):
            vif_dict[col] = max(1.0, float(vif))
    except np.linalg.LinAlgError:
        return vif_dict
    
    return vif_dict


def statistical_independence_test(frame: pd.DataFrame, col1: str, col2: str) -> Dict[str, Any]:
    """Test statistical independence between two columns.
    
    Uses Chi-square for categorical, correlation for numeric, point-biserial for mixed.
    
    Args:
        frame: Input dataframe
        col1, col2: Column names to test
    
    Returns:
        Dictionary with test statistic, p-value, and effect size
    """
    result = {"col1": col1, "col2": col2, "test": None, "statistic": np.nan, "pvalue": np.nan, "effect_size": np.nan}
    
    series1 = frame[col1].fillna("__MISSING__")
    series2 = frame[col2].fillna("__MISSING__")
    
    is_num1 = pd.api.types.is_numeric_dtype(frame[col1])
    is_num2 = pd.api.types.is_numeric_dtype(frame[col2])
    
    try:
        if is_num1 and is_num2:
            # Pearson correlation
            valid_mask = frame[[col1, col2]].notna().all(axis=1)
            if valid_mask.sum() > 2:
                corr, pval = stats.pearsonr(frame.loc[valid_mask, col1], frame.loc[valid_mask, col2])
                result["test"] = "pearson"
                result["statistic"] = float(corr)
                result["pvalue"] = float(pval)
                result["effect_size"] = float(abs(corr))
        elif not is_num1 and not is_num2:
            # Chi-square test
            contingency = pd.crosstab(series1, series2)
            chi2, pval, dof, expected = stats.chi2_contingency(contingency)
            result["test"] = "chi2"
            result["statistic"] = float(chi2)
            result["pvalue"] = float(pval)
            # Cramér's V
            n = contingency.sum().sum()
            min_dim = min(contingency.shape[0] - 1, contingency.shape[1] - 1)
            cramers_v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 else 0
            result["effect_size"] = float(cramers_v)
        else:
            # Point-biserial for mixed
            numeric_col = col1 if is_num1 else col2
            cat_col = col2 if is_num1 else col1
            valid_mask = frame[[numeric_col, cat_col]].notna().all(axis=1)
            corr, pval = stats.pointbiserialr(1 * (frame.loc[valid_mask, cat_col] == frame.loc[valid_mask, cat_col].unique()[0]),
                                              frame.loc[valid_mask, numeric_col])
            result["test"] = "pointbiserial"
            result["statistic"] = float(corr)
            result["pvalue"] = float(pval)
            result["effect_size"] = float(abs(corr))
    except Exception as e:
        result["error"] = str(e)
    
    return result


# ============================================================================
# TIME SERIES & ADVANCED FEATURE ENGINEERING
# ============================================================================

def add_lag_features(frame: pd.DataFrame, numeric_columns: List[str], lags: List[int] = [1, 7, 30],
                    group_by: Optional[str] = None) -> pd.DataFrame:
    """Create lagged features for time series data.
    
    Args:
        frame: Input dataframe (assumed sorted by time)
        numeric_columns: Columns to lag
        lags: List of lag periods
        group_by: Optional column to group by (e.g., per-user or per-group lags)
    
    Returns:
        Dataframe with lag features added
    """
    transformed = frame.copy()
    
    for col in numeric_columns:
        if col not in transformed.columns:
            continue
        
        for lag in lags:
            col_name = f"{col}__lag_{lag}"
            if group_by:
                transformed[col_name] = transformed.groupby(group_by)[col].shift(lag)
            else:
                transformed[col_name] = transformed[col].shift(lag)
    
    return transformed


def add_rolling_features(frame: pd.DataFrame, numeric_columns: List[str], windows: List[int] = [7, 30],
                        group_by: Optional[str] = None) -> pd.DataFrame:
    """Create rolling statistics (mean, std, min, max).
    
    Args:
        frame: Input dataframe
        numeric_columns: Columns to compute rolling stats
        windows: Window sizes
        group_by: Optional groupby column
    
    Returns:
        Dataframe with rolling features added
    """
    transformed = frame.copy()
    
    for col in numeric_columns:
        if col not in transformed.columns:
            continue
        
        for window in windows:
            if group_by:
                rolling_mean = transformed.groupby(group_by)[col].transform(lambda x: x.rolling(window, min_periods=1).mean())
                rolling_std = transformed.groupby(group_by)[col].transform(lambda x: x.rolling(window, min_periods=1).std())
            else:
                rolling_mean = transformed[col].rolling(window, min_periods=1).mean()
                rolling_std = transformed[col].rolling(window, min_periods=1).std()
            
            transformed[f"{col}__roll_{window}_mean"] = rolling_mean
            transformed[f"{col}__roll_{window}_std"] = rolling_std.fillna(0)
    
    return transformed


def generate_polynomial_interactions(frame: pd.DataFrame, numeric_columns: List[str], degree: int = 2,
                                    include_bias: bool = False, max_features: Optional[int] = None) -> pd.DataFrame:
    """Generate polynomial and interaction features.
    
    Args:
        frame: Input dataframe
        numeric_columns: Columns to use
        degree: Polynomial degree (2 = interactions, 3 = cubic terms, etc)
        include_bias: Whether to include constant term
        max_features: Limit output features (keeps highest variance)
    
    Returns:
        Dataframe with original + polynomial features
    """
    transformed = frame.copy()
    X = frame[numeric_columns].fillna(0).values
    
    try:
        poly = PolynomialFeatures(degree=degree, include_bias=include_bias)
        X_poly = poly.fit_transform(X)
        feature_names = poly.get_feature_names_out(numeric_columns)
        
        poly_df = pd.DataFrame(X_poly[:, degree:], columns=feature_names[degree:], index=frame.index)
        
        if max_features and poly_df.shape[1] > max_features:
            variances = poly_df.var()
            top_features = variances.nlargest(max_features).index
            poly_df = poly_df[top_features]
        
        transformed = pd.concat([transformed, poly_df], axis=1)
    except Exception:
        pass
    
    return transformed


# ============================================================================
# CATEGORICAL FEATURE ENGINEERING
# ============================================================================

class TargetEncoder:
    """Target encoding with smoothing to prevent overfitting."""
    
    def __init__(self, smoothing: float = 1.0, min_samples_leaf: int = 1):
        self.smoothing = smoothing
        self.min_samples_leaf = min_samples_leaf
        self.stats = {}
        self.global_mean = None
    
    def fit(self, frame: pd.DataFrame, categorical_columns: List[str], target: pd.Series) -> "TargetEncoder":
        """Learn target encoding from training data."""
        self.global_mean = target.mean()
        
        for col in categorical_columns:
            if col not in frame.columns:
                continue
            
            group_stats = frame.groupby(col)[target.name].agg(['mean', 'count'])
            
            # Smoothing: blend with global mean based on group size
            smoothed_mean = (group_stats['count'] * group_stats['mean'] + 
                           self.smoothing * self.global_mean) / (group_stats['count'] + self.smoothing)
            
            # Mask small groups
            valid = group_stats['count'] >= self.min_samples_leaf
            smoothed_mean[~valid] = self.global_mean
            
            self.stats[col] = smoothed_mean.to_dict()
        
        return self
    
    def transform(self, frame: pd.DataFrame, categorical_columns: List[str]) -> pd.DataFrame:
        """Apply target encoding."""
        transformed = frame.copy()
        
        for col in categorical_columns:
            if col not in self.stats:
                continue
            
            mapping = self.stats[col]
            transformed[f"{col}__target_enc"] = transformed[col].map(mapping).fillna(self.global_mean)
        
        return transformed


def create_binned_features(frame: pd.DataFrame, numeric_columns: List[str], n_bins: int = 5,
                           strategy: str = "quantile") -> pd.DataFrame:
    """Discretize numeric features into bins.
    
    Args:
        frame: Input dataframe
        numeric_columns: Columns to bin
        n_bins: Number of bins
        strategy: "quantile" (equal frequency) or "uniform" (equal width)
    
    Returns:
        Dataframe with binned categorical features added
    """
    transformed = frame.copy()
    
    for col in numeric_columns:
        if col not in transformed.columns:
            continue
        
        try:
            if strategy == "quantile":
                binned = pd.qcut(transformed[col], q=n_bins, labels=False, duplicates='drop')
            else:
                binned = pd.cut(transformed[col], bins=n_bins, labels=False)
            
            transformed[f"{col}__bin_{n_bins}"] = binned
        except Exception:
            pass
    
    return transformed


# ============================================================================
# DATA QUALITY & PROFILING
# ============================================================================

@dataclass(slots=True)
class CardinalityReport:
    """Cardinality and data quality report."""
    column_stats: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    id_candidates: List[str] = field(default_factory=list)
    high_cardinality: List[str] = field(default_factory=list)


def profile_cardinality(frame: pd.DataFrame, cardinality_threshold: float = 0.95) -> CardinalityReport:
    """Profile cardinality, missing values, and unique patterns.
    
    Args:
        frame: Input dataframe
        cardinality_threshold: Ratio to flag as high-cardinality (e.g., 0.95 = 95% unique)
    
    Returns:
        CardinalityReport with detailed statistics
    """
    report = CardinalityReport()
    n_rows = len(frame)
    
    for col in frame.columns:
        n_unique = frame[col].nunique()
        n_missing = frame[col].isna().sum()
        pct_missing = 100.0 * n_missing / n_rows
        cardinality_ratio = n_unique / n_rows
        
        stats = {
            "dtype": str(frame[col].dtype),
            "unique_count": n_unique,
            "missing_count": n_missing,
            "missing_pct": pct_missing,
            "cardinality_ratio": cardinality_ratio,
        }
        
        report.column_stats[col] = stats
        
        # Detect ID-like columns
        if (n_unique == n_rows or cardinality_ratio > 0.99) and frame[col].dtype in ['int64', 'object']:
            report.id_candidates.append(col)
        
        # High cardinality flag
        if 0.5 < cardinality_ratio <= cardinality_threshold and pd.api.types.is_object_dtype(frame[col]):
            report.high_cardinality.append(col)
    
    return report


def find_duplicates(frame: pd.DataFrame, columns: Optional[List[str]] = None,
                   subset_size: Optional[int] = None) -> pd.DataFrame:
    """Find exact and near-duplicate rows.
    
    Args:
        frame: Input dataframe
        columns: Specific columns to check (None = all)
        subset_size: For fuzzy matching, character subset to compare
    
    Returns:
        Dataframe of duplicate rows with their indices
    """
    if columns is None:
        columns = frame.columns.tolist()
    
    subset = frame[columns]
    
    # Exact duplicates
    exact_dups = subset[subset.duplicated(keep=False)].copy()
    exact_dups['duplicate_type'] = 'exact'
    
    if len(exact_dups) > 0:
        return exact_dups.reset_index()
    
    return pd.DataFrame()


@dataclass(slots=True)
class ImbalanceReport:
    """Class imbalance analysis."""
    class_distribution: Dict[str, int] = field(default_factory=dict)
    class_weights: Dict[str, float] = field(default_factory=dict)
    imbalance_ratio: float = 1.0
    minority_class: Optional[str] = None
    majority_class: Optional[str] = None


def analyze_class_imbalance(frame: pd.DataFrame, target_column: str) -> ImbalanceReport:
    """Analyze target variable imbalance.
    
    Args:
        frame: Input dataframe
        target_column: Target column name
    
    Returns:
        ImbalanceReport with distribution and recommended class weights
    """
    report = ImbalanceReport()
    
    value_counts = frame[target_column].value_counts()
    report.class_distribution = value_counts.to_dict()
    
    # Class weights (inverse frequency)
    total = value_counts.sum()
    for cls, count in value_counts.items():
        report.class_weights[cls] = total / (len(value_counts) * count)
    
    # Imbalance ratio
    if len(value_counts) > 1:
        report.imbalance_ratio = float(value_counts.max() / value_counts.min())
        report.majority_class = value_counts.idxmax()
        report.minority_class = value_counts.idxmin()
    
    return report


# ============================================================================
# TEXT & ID FEATURES
# ============================================================================

def extract_text_features(frame: pd.DataFrame, text_columns: List[str]) -> pd.DataFrame:
    """Extract simple text statistics (length, word count, unique chars).
    
    Args:
        frame: Input dataframe
        text_columns: Text columns to analyze
    
    Returns:
        Dataframe with text features added
    """
    transformed = frame.copy()
    
    for col in text_columns:
        if col not in transformed.columns:
            continue
        
        transformed[f"{col}__len"] = transformed[col].fillna("").str.len()
        transformed[f"{col}__word_count"] = transformed[col].fillna("").str.split().str.len()
        transformed[f"{col}__unique_chars"] = transformed[col].fillna("").apply(lambda x: len(set(x)))
        transformed[f"{col}__has_digit"] = transformed[col].fillna("").str.contains(r'\d').astype(int)
        transformed[f"{col}__has_upper"] = transformed[col].fillna("").str.contains(r'[A-Z]').astype(int)
        transformed[f"{col}__has_special"] = transformed[col].fillna("").str.contains(r'[^a-zA-Z0-9\s]').astype(int)
    
    return transformed


# ============================================================================
# DIMENSIONALITY REDUCTION
# ============================================================================

def reduce_with_pca(frame: pd.DataFrame, numeric_columns: List[str], n_components: int = 2,
                   variance_threshold: Optional[float] = None) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Apply PCA for dimensionality reduction.
    
    Args:
        frame: Input dataframe
        numeric_columns: Features to reduce
        n_components: Number of components (overridden if variance_threshold set)
        variance_threshold: Alternatively, keep components explaining this % of variance
    
    Returns:
        Tuple of (dataframe with PCA features, variance explained per component)
    """
    transformed = frame.copy()
    X = frame[numeric_columns].fillna(0).values
    
    if variance_threshold:
        pca = PCA(n_components=variance_threshold)
    else:
        pca = PCA(n_components=min(n_components, X.shape[1]))
    
    X_pca = pca.fit_transform(X)
    
    for i, var in enumerate(pca.explained_variance_ratio_):
        transformed[f"pca_{i}_var_{var:.3f}"] = X_pca[:, i]
    
    variance_dict = {f"pc_{i}": float(var) for i, var in enumerate(pca.explained_variance_ratio_)}
    
    return transformed, variance_dict


# ============================================================================
# ADVANCED DTYPE INFERENCE
# ============================================================================

class EnhancedDTypeInferer:
    """Enhanced type inference that detects ID columns, temporal patterns, ratios."""
    
    def infer(self, frame: pd.DataFrame) -> DTypeReport:
        """Create a semantic type report with advanced heuristics."""
        report = DTypeReport()
        
        for column in frame.columns:
            series = frame[column]
            
            if pd.api.types.is_bool_dtype(series):
                report.boolean.append(column)
            elif pd.api.types.is_numeric_dtype(series):
                # Skip ID-like columns from numeric transforms
                if not self._is_id_like(series, column):
                    report.numeric.append(column)
            elif pd.api.types.is_datetime64_any_dtype(series):
                report.datetime_like.append(column)
            else:
                report.categorical.append(column)
        
        return report
    
    @staticmethod
    def _is_id_like(series: pd.Series, column_name: str) -> bool:
        """Check if column looks like an ID field."""
        # Name heuristic
        id_keywords = ['_id', 'id_', '_code', 'code_', '_key', 'key_', 'uid', 'guid']
        if any(keyword in column_name.lower() for keyword in id_keywords):
            return True
        
        # Uniqueness heuristic
        n_unique = series.nunique()
        n_total = len(series.dropna())
        if n_unique == n_total and n_total > 10:
            return True
        
        return False
    
    def infer_many(self, tables: Dict[str, pd.DataFrame]) -> Dict[str, DTypeReport]:
        """Infer semantic groups for multiple tables."""
        return {name: self.infer(frame) for name, frame in tables.items()}


def compare_feature_sets(frame_before: pd.DataFrame, frame_after: pd.DataFrame) -> Dict[str, Any]:
    """Compare feature sets to understand what was added.
    
    Args:
        frame_before: Original dataframe
        frame_after: After feature engineering
    
    Returns:
        Dictionary with comparison statistics
    """
    before_cols = set(frame_before.columns)
    after_cols = set(frame_after.columns)
    
    added = after_cols - before_cols
    removed = before_cols - after_cols
    
    return {
        "original_shape": frame_before.shape,
        "new_shape": frame_after.shape,
        "features_added": len(added),
        "features_removed": len(removed),
        "added_columns": sorted(added),
        "removed_columns": sorted(removed),
        "new_features": list(added),
    }


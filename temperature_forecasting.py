import warnings
import logging
import pickle
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass, field
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.interpolate import CubicSpline, interp1d
from scipy.signal import periodogram
from sklearn.preprocessing import StandardScaler, MinMaxScaler, PolynomialFeatures
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    mean_absolute_percentage_error, root_mean_squared_error
)
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb
import lightgbm as lgb
import optuna
from optuna.samplers import TPESampler
import shap
shap.initjs()
import lime
import lime.lime_tabular

# Suppress warnings for clean output
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('temperature_forecasting.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Set random seeds for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

# Plotting style

sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12


# =============================================================================
# DATA CONFIGURATION AND PREPROCESSING
# =============================================================================

@dataclass
class DataConfig:
    """Configuration for data loading and preprocessing."""
    target_col: str = 'LandAverageTemperature'
    date_col: str = 'dt'
    test_size: float = 0.2
    val_size: float = 0.15
    seasonality_period: int = 12
    trend_window: int = 121
    enable_synthetic_fallback: bool = False


class BerkeleyDataLoader:
    """
    Robust data loader for Berkeley Earth temperature dataset.
    Handles multiple sources with fallback mechanisms.
    """

    def __init__(self, config: DataConfig):
        self.config = config
        self.df = None
        self.raw_data = None

    def load(self) -> pd.DataFrame:
        """Load data from various sources with fallback."""
        # Try different sources in order
        loaders = [
            self._load_from_kaggle,
            self._load_from_local,
            self._load_from_url,
            self._generate_synthetic
        ]

        for loader in loaders:
            try:
                df = loader()
                if df is not None and len(df) > 0:
                  logger.info(f"Successfully loaded data")
                  self.df = df
                  return df
            except Exception as e:
                logger.warning(f"Loader {loader.__name__} failed: {e}")
                continue

        raise RuntimeError("Failed to load data from all sources")

    def _load_from_kaggle(self) -> Optional[pd.DataFrame]:
        """Load from Kaggle hub."""
        try:
            import kagglehub
            path = kagglehub.dataset_download("berkeleyearth/climate-change-earth-surface-temperature-data")
            for file in Path(path).rglob("*.csv"):
                if "GlobalTemperatures.csv" in str(file):
                    df = pd.read_csv(file, parse_dates=[self.config.date_col])
                    return df
        except ImportError:
            pass
        return None

    def _load_from_local(self) -> Optional[pd.DataFrame]:
        """Load from local file."""
        local_paths = [
            "GlobalTemperatures.csv",
            "data/GlobalTemperatures.csv",
            "../data/GlobalTemperatures.csv"
        ]
        for path in local_paths:
            if Path(path).exists():
                df = pd.read_csv(path, parse_dates=[self.config.date_col])
                return df
        return None

    def _load_from_url(self) -> Optional[pd.DataFrame]:
        """Load from direct URL."""
        try:
            url = "https://raw.githubusercontent.com/berkeleyearth/Data/master/LandTemperatures/GlobalTemperatures.csv"
            df = pd.read_csv(url, parse_dates=[self.config.date_col])
            return df
        except Exception:
            return None

    def _generate_synthetic(self) -> pd.DataFrame:
        """Generate synthetic data for demonstration when real data unavailable."""
        if not self.config.enable_synthetic_fallback:
            raise RuntimeError("Synthetic fallback disabled and real data not found")

        logger.info("Generating synthetic temperature data for demonstration")

        dates = pd.date_range(start='1850-01-01', end='2015-12-01', freq='MS')
        n_samples = len(dates)

        # Realistic temperature parameters
        base_temp = 8.5
        trend = np.linspace(0, 2.5, n_samples)  # 2.5°C warming over period
        seasonal = 5 * np.sin(2 * np.pi * np.arange(n_samples) / 12)

        # Add realistic noise with autocorrelation
        noise = np.random.normal(0, 0.3, n_samples)
        for i in range(1, len(noise)):
            noise[i] += 0.7 * noise[i-1]

        temperature = base_temp + trend + seasonal + noise

        return pd.DataFrame({
            self.config.date_col: dates,
            self.config.target_col: temperature,
            'LandAverageTemperatureUncertainty': np.random.uniform(0.05, 0.15, n_samples)
        })

    def preprocess(self, df: pd.DataFrame = None) -> pd.DataFrame:
        """Preprocess the loaded data."""
        if df is None:
            df = self.df if self.df is not None else self.load()

        # Create a copy
        df = df.copy()

        # Handle missing values
        df = df.dropna(subset=[self.config.target_col])

        # Sort by date
        df = df.sort_values(self.config.date_col).reset_index(drop=True)

        # Add time index
        df['time_idx'] = np.arange(len(df))

        # Extract time features
        df['year'] = pd.to_datetime(df[self.config.date_col]).dt.year
        df['month'] = pd.to_datetime(df[self.config.date_col]).dt.month
        df['quarter'] = pd.to_datetime(df[self.config.date_col]).dt.quarter

        logger.info(f"Preprocessed data: {len(df)} samples from {df[self.config.date_col].min()} to {df[self.config.date_col].max()}")

        return df


# =============================================================================
# TIME SERIES DECOMPOSITION AND DIAGNOSTICS
# =============================================================================

class TimeSeriesDecomposer:
    """
    Advanced time series decomposition with multiple methods and diagnostics.
    """

    def __init__(self, period: int = 12, method: str = 'additive'):
        self.period = period
        self.method = method
        self.decomposition_results = None
        self.diagnostics = {}

    def decompose(self, series: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Perform decomposition with trend, seasonal, and residual components.
        """
        # STL-like decomposition using seasonal_decompose
        try:
            result = seasonal_decompose(
                series,
                model=self.method,
                period=self.period,
                extrapolate_trend='freq'
            )
            decomposition = {
                'observed': series,
                'trend': result.trend.values if hasattr(result.trend, 'values') else result.trend,
                'seasonal': result.seasonal.values if hasattr(result.seasonal, 'values') else result.seasonal,
                'residual': result.resid.values if hasattr(result.resid, 'values') else result.resid
            }
        except Exception as e:
            logger.warning(f"Seasonal decompose failed: {e}, using manual decomposition")
            decomposition = self._manual_decomposition(series)

        # Handle NaN values
        for key in decomposition:
            if decomposition[key] is not None:
                decomposition[key] = self._fill_nans(decomposition[key])

        self.decomposition_results = decomposition
        self._compute_diagnostics(series, decomposition)

        return decomposition

    def _manual_decomposition(self, series: np.ndarray) -> Dict[str, np.ndarray]:
        """Manual decomposition using rolling windows."""
        n = len(series)

        # Trend using centered moving average
        trend = pd.Series(series).rolling(window=self.period*2, center=True, min_periods=1).mean().values
        trend = self._fill_nans(trend)

        # Detrended series
        detrended = series - trend

        # Seasonal component
        seasonal = np.zeros(n)
        for i in range(self.period):
            idx = np.arange(i, n, self.period)
            if len(idx) > 0:
                seasonal[idx] = np.mean(detrended[idx]) - np.mean(detrended)

        # Residual
        residual = series - trend - seasonal

        return {
            'observed': series,
            'trend': trend,
            'seasonal': seasonal,
            'residual': residual
        }

    def _fill_nans(self, arr: np.ndarray) -> np.ndarray:
        """Fill NaN values using interpolation."""
        mask = ~np.isnan(arr)
        if not np.all(mask):
            arr = pd.Series(arr).interpolate(method='linear').fillna(method='bfill').fillna(method='ffill').values
        return arr

    def _compute_diagnostics(self, series: np.ndarray, decomposition: Dict[str, np.ndarray]):
        """Compute diagnostic statistics for residuals."""
        residual = decomposition['residual']

        # Remove NaN
        residual = residual[~np.isnan(residual)]
        series_clean = series[~np.isnan(series)]

        # Stationarity tests
        self.diagnostics['adf_statistic'], self.diagnostics['adf_pvalue'] = adfuller(residual, autolag='AIC')[:2]
        try:
            self.diagnostics['kpss_statistic'], self.diagnostics['kpss_pvalue'] = kpss(residual, regression='c')[:2]
        except:
            self.diagnostics['kpss_statistic'], self.diagnostics['kpss_pvalue'] = np.nan, np.nan

        # Ljung-Box test for autocorrelation
        lb_result = acorr_ljungbox(residual, lags=[10, 20, 30], return_df=True)
        self.diagnostics['ljung_box_pvalues'] = lb_result['lb_pvalue'].values

        # Normality tests
        self.diagnostics['jarque_bera_stat'], self.diagnostics['jarque_bera_pvalue'] = stats.jarque_bera(residual)
        _, self.diagnostics['shapiro_pvalue'] = stats.shapiro(residual[:5000] if len(residual) > 5000 else residual)

        # Summary statistics
        self.diagnostics['residual_mean'] = np.mean(residual)
        self.diagnostics['residual_std'] = np.std(residual)
        self.diagnostics['residual_skewness'] = stats.skew(residual)
        self.diagnostics['residual_kurtosis'] = stats.kurtosis(residual)

        # Decomposition quality
        self.diagnostics['r2_trend'] = 1 - np.var(residual) / np.var(series_clean)

    def print_diagnostics(self):
        """Print diagnostic results."""
        print("\n" + "="*60)
        print("TIME SERIES DECOMPOSITION DIAGNOSTICS")
        print("="*60)

        print(f"\nStationarity Tests:")
        print(f"  ADF Statistic: {self.diagnostics['adf_statistic']:.4f} (p-value: {self.diagnostics['adf_pvalue']:.4f})")
        print(f"  KPSS Statistic: {self.diagnostics['kpss_statistic']:.4f} (p-value: {self.diagnostics['kpss_pvalue']:.4f})")

        print(f"\nNormality Tests:")
        print(f"  Jarque-Bera p-value: {self.diagnostics['jarque_bera_pvalue']:.4f}")
        print(f"  Shapiro-Wilk p-value: {self.diagnostics['shapiro_pvalue']:.4f}")

        print(f"\nResidual Statistics:")
        print(f"  Mean: {self.diagnostics['residual_mean']:.6f}")
        print(f"  Std Dev: {self.diagnostics['residual_std']:.6f}")
        print(f"  Skewness: {self.diagnostics['residual_skewness']:.4f}")
        print(f"  Kurtosis: {self.diagnostics['residual_kurtosis']:.4f}")

        print(f"\nLjung-Box Test p-values:")
        for i, pval in enumerate(self.diagnostics['ljung_box_pvalues'][:3]):
            print(f"  Lag {10*(i+1)}: {pval:.4f}")

        print(f"\nDecomposition Quality:")
        print(f"  R² (variance explained): {self.diagnostics['r2_trend']:.4f}")

        # Interpretation
        if self.diagnostics['adf_pvalue'] < 0.05:
            print("\n✓ Residuals are stationary (reject H0 of unit root)")
        else:
            print("\n✗ Residuals may be non-stationary")

        if self.diagnostics['shapiro_pvalue'] > 0.05:
            print("✓ Residuals appear normally distributed")
        else:
            print("✗ Residuals deviate from normality")


# =============================================================================
# FEATURE ENGINEERING
# =============================================================================

class FeatureEngineer:
    """
    Advanced feature engineering for time series forecasting.
    Creates lag features, rolling statistics, and calendar features.
    """

    def __init__(self, lags: List[int] = None, windows: List[int] = None):
        self.lags = lags or [1, 2, 3, 4, 5, 6, 12, 24]
        self.windows = windows or [3, 6, 12, 24]
        self.feature_names = []



    def create_features(self, df: pd.DataFrame, target_col: str) -> pd.DataFrame:
        """
        Create comprehensive feature set for time series forecasting.
        All features are computed using only PAST information (no look-ahead bias).
        """
        df = df.copy()
        series = df[target_col].values

        # Reset feature names list (avoid duplicates if called multiple times)
        self.feature_names = []

        # Create a clean dataframe for features
        features_df = pd.DataFrame(index=df.index)
        features_df['target'] = series

        # 1. Lag features (safe: use only past values)
        for lag in self.lags:
            lag_values = np.full(len(series), np.nan)
            lag_values[lag:] = series[:-lag]
            features_df[f'lag_{lag}'] = lag_values
            self.feature_names.append(f'lag_{lag}')

        # 2. Rolling statistics (safe: use past_series = shift(1))
        past_series = pd.Series(series).shift(1)
        for window in self.windows:
            roll_mean = past_series.rolling(window=window, min_periods=1).mean().values
            features_df[f'rolling_mean_{window}'] = roll_mean
            self.feature_names.append(f'rolling_mean_{window}')

            roll_std = past_series.rolling(window=window, min_periods=1).std().values
            features_df[f'rolling_std_{window}'] = roll_std
            self.feature_names.append(f'rolling_std_{window}')

            roll_min = past_series.rolling(window=window, min_periods=1).min().values
            roll_max = past_series.rolling(window=window, min_periods=1).max().values
            features_df[f'rolling_min_{window}'] = roll_min
            features_df[f'rolling_max_{window}'] = roll_max
            self.feature_names.extend([f'rolling_min_{window}', f'rolling_max_{window}'])

        # 3. Calendar features (safe: independent of target)
        if 'dt' in df.columns:
            features_df['month'] = pd.to_datetime(df['dt']).dt.month
            features_df['quarter'] = pd.to_datetime(df['dt']).dt.quarter
            features_df['year'] = pd.to_datetime(df['dt']).dt.year
            features_df['month_sin'] = np.sin(2 * np.pi * features_df['month'] / 12)
            features_df['month_cos'] = np.cos(2 * np.pi * features_df['month'] / 12)
            self.feature_names.extend(['month', 'quarter', 'year', 'month_sin', 'month_cos'])

        # 4. Difference features (FIXED: using only past values)
        # diff_lag[t] = y[t-1] - y[t-1-lag]
        # This represents the change between the previous value and the value 'lag' steps before that.
        # No information about y[t] is used.
        for lag in [1, 12]:
            # Create shifted series to avoid using current value
            y_prev = pd.Series(series).shift(1)          # y[t-1]
            y_prev_lag = pd.Series(series).shift(1 + lag) # y[t-1-lag]
            diff = (y_prev - y_prev_lag).values
            features_df[f'diff_{lag}'] = diff
            self.feature_names.append(f'diff_{lag}')

        return features_df

    def prepare_sequences(self, series: np.ndarray, seq_length: int) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare sequences for LSTM/RNN models."""
        X, y = [], []
        for i in range(len(series) - seq_length):
            X.append(series[i:i+seq_length])
            y.append(series[i+seq_length])
        return np.array(X), np.array(y)


# =============================================================================
# FUZZY TIME SERIES MODELS
# =============================================================================

class FuzzyTimeSeriesBase(ABC):
    """Base class for Fuzzy Time Series models."""

    def __init__(self, n_intervals: int = 15, order: int = 1):
        self.n_intervals = n_intervals
        self.order = order
        self.intervals = None
        self.midpoints = None
        self.rules = {}
        self.data_min = None
        self.data_max = None

    @abstractmethod
    def fuzzify(self, value: float) -> np.ndarray:
        """Convert crisp value to fuzzy membership vector."""
        pass

    @abstractmethod
    def defuzzify(self, membership: np.ndarray) -> float:
        """Convert fuzzy membership to crisp value."""
        pass

    def create_universe(self, data: np.ndarray, extension: float = 0.1):
        """Create the universe of discourse."""
        self.data_min = np.min(data)
        self.data_max = np.max(data)

        # Extend the range
        range_ext = (self.data_max - self.data_min) * extension
        self.data_min -= range_ext
        self.data_max += range_ext

        # Create intervals
        interval_length = (self.data_max - self.data_min) / self.n_intervals
        self.intervals = []
        self.midpoints = []

        for i in range(self.n_intervals):
            start = self.data_min + i * interval_length
            end = self.data_min + (i + 1) * interval_length
            self.intervals.append((start, end))
            self.midpoints.append((start + end) / 2)

        return self.intervals


class ImprovedFTS(FuzzyTimeSeriesBase):
    """
    Improved Fuzzy Time Series with triangular membership functions.
    """

    def fuzzify(self, value: float) -> np.ndarray:
        """Triangular membership function."""
        membership = np.zeros(self.n_intervals)

        for i, (start, end) in enumerate(self.intervals):
            midpoint = self.midpoints[i]

            if start <= value <= end:
                if value <= midpoint:
                    membership[i] = (value - start) / (midpoint - start) if midpoint > start else 1
                else:
                    membership[i] = (end - value) / (end - midpoint) if end > midpoint else 1
                membership[i] = max(0, min(1, membership[i]))

        # Handle edge cases
        if np.sum(membership) == 0:
            distances = [abs(value - mp) for mp in self.midpoints]
            membership[np.argmin(distances)] = 1

        return membership

    def defuzzify(self, membership: np.ndarray) -> float:
        """Weighted average defuzzification."""
        if np.sum(membership) == 0:
            return self.midpoints[np.argmax(membership)]
        return np.sum(membership * self.midpoints) / np.sum(membership)

    def get_state(self, membership: np.ndarray) -> int:
        """Get the fuzzy state (interval index)."""
        return np.argmax(membership)

    def fit(self, data: np.ndarray):
        """Fit the FTS model."""
        self.create_universe(data)

        # Create fuzzy sets for all data points
        fuzzy_sets = np.array([self.fuzzify(val) for val in data])

        # Build fuzzy logic rules (Chen method)
        self.rules = {}
        for i in range(len(fuzzy_sets) - self.order):
            current_state = self.get_state(fuzzy_sets[i])
            next_state = self.get_state(fuzzy_sets[i + self.order])

            if current_state not in self.rules:
                self.rules[current_state] = []
            if next_state not in self.rules[current_state]:
                self.rules[current_state].append(next_state)

        return self

    def predict(self, data: np.ndarray, steps: int = 1) -> np.ndarray:
        """Generate predictions."""
        if not self.rules:
            self.fit(data)

        fuzzy_sets = np.array([self.fuzzify(val) for val in data])
        current_state = self.get_state(fuzzy_sets[-1])

        predictions = []
        for _ in range(steps):
            if current_state in self.rules and self.rules[current_state]:
                next_state = int(np.mean(self.rules[current_state]))
                pred = self.midpoints[next_state]
                predictions.append(pred)
                current_state = next_state
            else:
                predictions.append(self.midpoints[current_state])

        return np.array(predictions)


class ResidualFTS:
    """
    Hybrid Residual Fuzzy Time Series with trend-seasonality decomposition.
    This is the main proposed method in the paper.
    """

    def __init__(self, n_intervals: int = 15, order: int = 1, period: int = 12,
                 trend_model: str = 'linear'):
        self.n_intervals = n_intervals
        self.order = order
        self.period = period
        self.trend_model = trend_model
        self.fts = ImprovedFTS(n_intervals=n_intervals, order=order)
        self.decomposer = TimeSeriesDecomposer(period=period)
        self.trend_model_obj = None
        self.seasonal_pattern = None
        self.decomposition = None

    def fit(self, data: np.ndarray):
        """Fit the Residual FTS model."""
        # Perform decomposition
        self.decomposition = self.decomposer.decompose(data)

        # Extract residual component
        residual = self.decomposition['residual']
        residual = residual[~np.isnan(residual)]

        # Fit FTS on residuals
        self.fts.fit(residual)

        # Store seasonal pattern: FIXED – use the last full period of seasonal component (cleaned)
        seasonal_clean = self.decomposition['seasonal'][~np.isnan(self.decomposition['seasonal'])]
        if len(seasonal_clean) >= self.period:
            self.seasonal_pattern = seasonal_clean[-self.period:]
        else:
            self.seasonal_pattern = seasonal_clean

        # Build trend model for extrapolation
        n = len(data)
        time_idx = np.arange(n)

        if self.trend_model == 'linear':
            self.trend_model_obj = LinearRegression()
            trend_clean = self.decomposition['trend'][~np.isnan(self.decomposition['trend'])]
            if len(trend_clean) > 1:
                time_clean = time_idx[~np.isnan(self.decomposition['trend'])]
                self.trend_model_obj.fit(time_clean.reshape(-1, 1), trend_clean)

        return self

    def predict(self, data: np.ndarray, steps: int = 1) -> np.ndarray:
        """
        Generate predictions using the residual approach.
        Forecast = trend_forecast + seasonal_forecast + residual_forecast
        """
        n = len(data)

        # Forecast trend
        if self.trend_model == 'linear' and self.trend_model_obj is not None:
            future_idx = np.arange(n, n + steps).reshape(-1, 1)
            trend_forecast = self.trend_model_obj.predict(future_idx)
        else:
            # Use last trend value
            last_trend = self.decomposition['trend'][~np.isnan(self.decomposition['trend'])][-1]
            trend_forecast = np.full(steps, last_trend)

        # FIXED: Use fixed seasonal pattern repeating
        seasonal_forecast = np.tile(self.seasonal_pattern, int(np.ceil(steps / len(self.seasonal_pattern))))[:steps]

        # Forecast residuals using FTS
        residual_data = self.decomposition['residual']
        residual_data = residual_data[~np.isnan(residual_data)]
        residual_forecast = self.fts.predict(residual_data, steps)

        # Combine
        full_forecast = trend_forecast + seasonal_forecast + residual_forecast

        return full_forecast

    def predict_single_step(self, data: np.ndarray) -> float:
        """Single-step ahead prediction."""
        return self.predict(data, steps=1)[0]


class FunctionalTimeSeries:
    """
    Functional Time Series using FPCA (Functional Principal Component Analysis).
    FIXED: Predict PCA scores with AR(1) instead of naive constant.
    """

    def __init__(self, n_basis: int = 12, n_components: int = 3, period: int = 12):
        self.n_basis = n_basis
        self.n_components = n_components
        self.period = period
        self.pca = None
        self.functional_objects = None
        self.eval_points = np.linspace(0, 1, 100)
        self.scores = None

    def fit(self, data: np.ndarray):
        """Fit functional time series model."""
        # Split into functional observations (by year)
        n_years = len(data) // self.period
        functional_data = []

        for year in range(n_years):
            year_data = data[year*self.period:(year+1)*self.period]
            if len(year_data) == self.period:
                # Create smooth function using cubic spline
                t = np.linspace(0, 1, self.period)
                spline = CubicSpline(t, year_data, bc_type='natural')
                functional_data.append(spline(self.eval_points))

        self.functional_objects = np.array(functional_data)

        # Apply PCA on functional data
        self.pca = PCA(n_components=self.n_components)
        self.scores = self.pca.fit_transform(self.functional_objects)

        return self

    def predict(self, data: np.ndarray, steps: int = 12) -> np.ndarray:
        """
        Generate predictions for the given number of months (steps).
        FIXED: Forecast PCA scores using AR(1) on each component, then inverse transform
        to get functional object for the next year, sample 12 monthly points.
        """
        if self.pca is None:
            self.fit(data)

        # Fit AR(1) to each score series
        n_scores = self.scores.shape[0]
        if n_scores < 2:
            # Fallback to constant
            last_scores = self.scores[-1, :] if n_scores > 0 else np.zeros(self.n_components)
            future_scores = np.tile(last_scores, (steps, 1))
        else:
            # For each component, compute AR(1) coefficients
            future_scores = []
            for i in range(self.n_components):
                score_series = self.scores[:, i]
                # AR(1) : x_t = c + phi * x_{t-1} + noise
                # We ignore noise for point forecast: forecast = c + phi * last
                X_ar = score_series[:-1].reshape(-1, 1)
                y_ar = score_series[1:]
                # Fit linear regression (with intercept)
                reg = LinearRegression()
                reg.fit(X_ar, y_ar)
                phi = reg.coef_[0]
                c = reg.intercept_
                last = score_series[-1]
                # Forecast iteratively
                comp_preds = []
                for s in range(steps):
                    pred = c + phi * last
                    comp_preds.append(pred)
                    last = pred
                future_scores.append(comp_preds)
            future_scores = np.array(future_scores).T  # shape (steps, n_components)

        # Inverse transform to functional curves (each row a curve of 100 points)
        functional_forecasts = self.pca.inverse_transform(future_scores)

        # Convert curves to monthly predictions:
        # We need to map the predicted curve to 12 monthly values per year.
        # The original year curves were created from 12 months, but we have 100 eval points.
        # We'll use interpolation: take the functional forecast and evaluate it at the 12 monthly positions.
        # However, steps can be any number; we assume we want a contiguous sequence of months.
        # Strategy: forecast one full year (12 months) per forecast row, then flatten.
        # But steps may not be multiple of 12. We'll generate for each forecast row (year) and truncate.
        n_years_forecast = int(np.ceil(steps / 12))
        # If future_scores has fewer rows than needed years, pad by repeating last forecast.
        if len(future_scores) < n_years_forecast:
            last = future_scores[-1, :]
            extra = np.tile(last, (n_years_forecast - len(future_scores), 1))
            future_scores = np.vstack([future_scores, extra])
        # Use only first n_years_forecast rows for inverse transform
        year_forecasts = self.pca.inverse_transform(future_scores[:n_years_forecast])  # (n_years, 100)

        # For each year, map 100 points to 12 months using the original spline grid mapping.
        # Original mapping: t = np.linspace(0,1,12) -> y, spline evaluated on eval_points (0..1).
        # To recover monthly values from a 100-point curve, we can fit a cubic spline again on the 100 points and evaluate at 12 equally spaced points.
        monthly_preds = []
        for curve in year_forecasts:
            # curve is length 100
            spl = CubicSpline(self.eval_points, curve, bc_type='natural')
            t_month = np.linspace(0, 1, 12)
            monthly_preds.append(spl(t_month))
        monthly_preds = np.concatenate(monthly_preds)
        return monthly_preds[:steps]

class ANFISModel(nn.Module):
    """
    Adaptive Neuro-Fuzzy Inference System – fully vectorized version.
    No loops over rules in forward, all operations are tensor-based.
    """
    def __init__(self, n_inputs: int, n_mfs: int = 5, n_rules: int = 25):
        super().__init__()
        self.n_inputs = n_inputs
        self.n_mfs = n_mfs

        # Maximum number of rules, but limited by user-defined n_rules
        max_possible = n_mfs ** n_inputs
        self.n_rules = min(n_rules, max_possible)

        # Precompute all index combinations (n_rules, n_inputs)
        import itertools
        all_combs = list(itertools.product(range(n_mfs), repeat=n_inputs))
        if len(all_combs) > self.n_rules:
            all_combs = all_combs[:self.n_rules]
        self.register_buffer('rule_combinations',
                             torch.tensor(all_combs, dtype=torch.long))

        # Membership function parameters (n_inputs, n_mfs)
        self.centers = nn.Parameter(torch.randn(n_inputs, n_mfs) * 0.1)
        self.sigmas  = nn.Parameter(torch.ones(n_inputs, n_mfs) * 0.5)

        # Consequent parameters (n_rules, n_inputs + 1)
        self.consequents = nn.Parameter(torch.randn(self.n_rules, n_inputs + 1) * 0.01)

    def gaussian_mf(self, x: torch.Tensor, center: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """Gaussian membership function, vectorized over x and parameters."""
        # x: (batch, 1)         -> expand to (batch, n_mfs)
        # center, sigma: (n_mfs) -> expand to (batch, n_mfs)
        return torch.exp(-((x - center) ** 2) / (2 * sigma ** 2 + 1e-8))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        device = x.device

        # 1. Fuzzification: membership[i] = (batch, n_mfs) for each input i
        membership = []
        for i in range(self.n_inputs):
            mf = self.gaussian_mf(x[:, i:i+1], self.centers[i], self.sigmas[i])
            membership.append(mf)                     # (batch, n_mfs)

        # 2. For each rule, collect the required membership degrees
        # rule_combinations: (n_rules, n_inputs)
        comb = self.rule_combinations.to(device)      # (R, I)
        # For each rule and input, we get a tensor (batch, R, I) – not yet created,
        # but directly compute the product via gather + prod
        # First, for each input i, select from membership[i] the required columns according to combinations
        # membership[i] shape: (batch, n_mfs). For each rule, take mf_idx = comb[rule, i]
        # Result: (batch, R, I) where I is input index
        selected = []
        for i in range(self.n_inputs):
            # indices for gather: (batch, R) – same for the whole batch
            idx = comb[:, i].unsqueeze(0).expand(batch_size, -1)  # (batch, R)
            # gather along dimension 1 (n_mfs)
            sel = torch.gather(membership[i], 1, idx)             # (batch, R)
            selected.append(sel.unsqueeze(-1))                    # (batch, R, 1)
        # Concatenate along the last axis -> (batch, R, I)
        selected_all = torch.cat(selected, dim=2)                 # (batch, R, I)
        # Firing strength of rule = product over inputs (along axis I)
        firing = torch.prod(selected_all, dim=2)                  # (batch, R)

        # 3. Normalization
        firing_sum = firing.sum(dim=1, keepdim=True) + 1e-8
        w_norm = firing / firing_sum                              # (batch, R)

        # 4. Consequents
        x_ext = torch.cat([x, torch.ones(batch_size, 1, device=device)], dim=1)  # (batch, I+1)
        # rule_outputs = (batch, R) as linear combination of x_ext with consequents
        # consequents: (R, I+1), x_ext: (batch, I+1) -> result (batch, R)
        rule_outputs = torch.einsum('ri,bi->br', self.consequents, x_ext)

        # 5. Output – weighted sum
        output = (w_norm * rule_outputs).sum(dim=1, keepdim=True)   # (batch, 1)
        return output

class ANFISTrainer:
    """Trainer for ANFIS model."""

    def __init__(self, n_inputs: int, n_mfs: int = 5, learning_rate: float = 0.01):
        self.model = ANFISModel(n_inputs, n_mfs)
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()
        self.train_losses = []
        self.val_losses = []

    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray, y_val: np.ndarray,
              epochs: int = 100, batch_size: int = 32, verbose: bool = True):
        """Train the ANFIS model."""
        X_train_t = torch.FloatTensor(X_train)
        y_train_t = torch.FloatTensor(y_train).view(-1, 1)
        X_val_t = torch.FloatTensor(X_val)
        y_val_t = torch.FloatTensor(y_val).view(-1, 1)

        dataset = TensorDataset(X_train_t, y_train_t)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        for epoch in range(epochs):
            # Training
            self.model.train()
            epoch_loss = 0
            for batch_X, batch_y in dataloader:
                self.optimizer.zero_grad()
                output = self.model(batch_X)
                loss = self.criterion(output, batch_y)
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item()

            self.train_losses.append(epoch_loss / len(dataloader))

            # Validation
            self.model.eval()
            with torch.no_grad():
                val_output = self.model(X_val_t)
                val_loss = self.criterion(val_output, y_val_t)
                self.val_losses.append(val_loss.item())

            if verbose and (epoch + 1) % 20 == 0:
                logger.info(f"Epoch {epoch+1}/{epochs} - Train Loss: {self.train_losses[-1]:.6f}, Val Loss: {self.val_losses[-1]:.6f}")

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate predictions."""
        self.model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X)
            predictions = self.model(X_t)
        return predictions.numpy().flatten()


# =============================================================================
# MODERN MACHINE LEARNING MODELS
# =============================================================================

@dataclass
class ModelConfig:
    """Configuration for ML models."""
    random_forest_params: Dict = field(default_factory=lambda: {
        'n_estimators': 200,
        'max_depth': 20,
        'min_samples_split': 5,
        'min_samples_leaf': 2,
        'random_state': RANDOM_SEED,
        'n_jobs': -1
    })
    xgboost_params: Dict = field(default_factory=lambda: {
        'n_estimators': 300,
        'max_depth': 6,
        'learning_rate': 0.05,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': RANDOM_SEED
    })
    lightgbm_params: Dict = field(default_factory=lambda: {
        'n_estimators': 300,
        'num_leaves': 50,
        'learning_rate': 0.05,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': RANDOM_SEED,
        'verbose': -1
    })


class LSTMModel(nn.Module):
    """LSTM model for time series forecasting."""

    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        dropped = self.dropout(last_output)
        output = self.fc(dropped)
        return output


class LSTMTrainer:
    """Trainer for LSTM model."""

    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2,
                 learning_rate: float = 0.001):
        self.model = LSTMModel(input_size, hidden_size, num_layers)
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()
        self.train_losses = []
        self.val_losses = []

    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray, y_val: np.ndarray,
              epochs: int = 100, batch_size: int = 32, patience: int = 10):
        """Train LSTM model with early stopping."""
        # Reshape for LSTM: (samples, timesteps, features)
        if len(X_train.shape) == 2:
            X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
            X_val = X_val.reshape(X_val.shape[0], X_val.shape[1], 1)

        X_train_t = torch.FloatTensor(X_train)
        y_train_t = torch.FloatTensor(y_train).view(-1, 1)
        X_val_t = torch.FloatTensor(X_val)
        y_val_t = torch.FloatTensor(y_val).view(-1, 1)

        dataset = TensorDataset(X_train_t, y_train_t)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        best_val_loss = float('inf')
        patience_counter = 0

        for epoch in range(epochs):
            # Training
            self.model.train()
            epoch_loss = 0
            for batch_X, batch_y in dataloader:
                self.optimizer.zero_grad()
                output = self.model(batch_X)
                loss = self.criterion(output, batch_y)
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item()

            self.train_losses.append(epoch_loss / len(dataloader))

            # Validation
            self.model.eval()
            with torch.no_grad():
                val_output = self.model(X_val_t)
                val_loss = self.criterion(val_output, y_val_t)
                self.val_losses.append(val_loss.item())

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                self.best_model_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break

            if (epoch + 1) % 20 == 0:
                logger.info(f"Epoch {epoch+1}/{epochs} - Train Loss: {self.train_losses[-1]:.6f}, Val Loss: {self.val_losses[-1]:.6f}")

        # Restore best model
        if hasattr(self, 'best_model_state'):
            self.model.load_state_dict(self.best_model_state)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate predictions."""
        self.model.eval()
        if len(X.shape) == 2:
            X = X.reshape(X.shape[0], X.shape[1], 1)
        with torch.no_grad():
            X_t = torch.FloatTensor(X)
            predictions = self.model(X_t)
        return predictions.numpy().flatten()


# =============================================================================
# HYPERPARAMETER OPTIMIZATION
# =============================================================================

class HyperparameterOptimizer:
    """
    Advanced hyperparameter optimization using Optuna and RandomizedSearchCV.
    """

    def __init__(self, cv_splits: int = 3, n_trials: int = 50, random_state: int = RANDOM_SEED):
        self.cv_splits = cv_splits
        self.n_trials = n_trials
        self.random_state = random_state
        self.best_params = {}
        self.best_models = {}
        self.optuna_studies = {}

    def optimize_xgboost(self, X: np.ndarray, y: np.ndarray, verbose: bool = True) -> Dict:
        """Optimize XGBoost hyperparameters using Optuna."""

        def objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                'max_depth': trial.suggest_int('max_depth', 3, 12),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'gamma': trial.suggest_float('gamma', 0, 0.5),
                'reg_alpha': trial.suggest_float('reg_alpha', 0, 1),
                'reg_lambda': trial.suggest_float('reg_lambda', 0, 1),
                'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
                'random_state': self.random_state
            }

            model = xgb.XGBRegressor(**params)

            # Time series cross-validation
            tscv = TimeSeriesSplit(n_splits=self.cv_splits)
            scores = []

            for train_idx, val_idx in tscv.split(X):
                X_train, X_val = X[train_idx], X[val_idx]
                y_train, y_val = y[train_idx], y[val_idx]

                model.fit(X_train, y_train)
                y_pred = model.predict(X_val)
                score = np.sqrt(mean_squared_error(y_val, y_pred))
                scores.append(score)

            return np.mean(scores)

        study = optuna.create_study(direction='minimize', sampler=TPESampler(seed=self.random_state))
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=verbose)

        self.best_params['XGBoost'] = study.best_params
        self.optuna_studies['XGBoost'] = study

        logger.info(f"Best XGBoost params: {study.best_params}")
        logger.info(f"Best XGBoost CV RMSE: {study.best_value:.6f}")
        return study.best_params

    def optimize_lightgbm(self, X: np.ndarray, y: np.ndarray, verbose: bool = True) -> Dict:
        """Optimize LightGBM hyperparameters using Optuna."""

        def objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                'num_leaves': trial.suggest_int('num_leaves', 20, 150),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'reg_alpha': trial.suggest_float('reg_alpha', 0, 1),
                'reg_lambda': trial.suggest_float('reg_lambda', 0, 1),
                'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
                'random_state': self.random_state,
                'verbose': -1
            }

            model = lgb.LGBMRegressor(**params)

            tscv = TimeSeriesSplit(n_splits=self.cv_splits)
            scores = []

            for train_idx, val_idx in tscv.split(X):
                X_train, X_val = X[train_idx], X[val_idx]
                y_train, y_val = y[train_idx], y[val_idx]

                model.fit(X_train, y_train)
                y_pred = model.predict(X_val)
                score = np.sqrt(mean_squared_error(y_val, y_pred))
                scores.append(score)

            return np.mean(scores)

        study = optuna.create_study(direction='minimize', sampler=TPESampler(seed=self.random_state))
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=verbose)

        self.best_params['LightGBM'] = study.best_params
        self.optuna_studies['LightGBM'] = study

        logger.info(f"Best LightGBM params: {study.best_params}")
        logger.info(f"Best LightGBM CV RMSE: {study.best_value:.6f}")

        return study.best_params

    def optimize_random_forest(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Optimize Random Forest using RandomizedSearchCV."""
        param_grid = {
            'n_estimators': [100, 200, 300, 400, 500],
            'max_depth': [10, 20, 30, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2', None]
        }

        model = RandomForestRegressor(random_state=self.random_state, n_jobs=-1)
        tscv = TimeSeriesSplit(n_splits=self.cv_splits)

        search = RandomizedSearchCV(
            model, param_grid, n_iter=self.n_trials, cv=tscv,
            scoring='neg_root_mean_squared_error', n_jobs=-1,
            random_state=self.random_state, verbose=0
        )

        search.fit(X, y)

        self.best_params['RandomForest'] = search.best_params_
        self.best_models['RandomForest'] = search.best_estimator_

        logger.info(f"Best Random Forest params: {search.best_params_}")
        logger.info(f"Best Random Forest CV RMSE: {-search.best_score_:.6f}")

        return search.best_params_


# =============================================================================
# MODEL INTERPRETATION (SHAP, LIME)
# =============================================================================

class ModelInterpreter:
    """
    Model interpretation using SHAP and LIME for explainable AI.
    """

    def __init__(self, feature_names: List[str]):
        self.feature_names = feature_names
        self.shap_explainer = None
        self.lime_explainer = None
        self.shap_values = None

    def explain_with_shap(self, model, X: np.ndarray, model_type: str = 'tree'):
        """
        Generate SHAP explanations for model predictions.

        Parameters:
        -----------
        model : trained model
        X : feature matrix
        model_type : 'tree', 'linear', or 'deep'
        """
        logger.info("Computing SHAP explanations...")

        if model_type == 'tree':
            self.shap_explainer = shap.TreeExplainer(model)
            self.shap_values = self.shap_explainer.shap_values(X)
        elif model_type == 'linear':
            self.shap_explainer = shap.LinearExplainer(model, X)
            self.shap_values = self.shap_explainer.shap_values(X)
        else:
            # For deep learning models
            background = X[np.random.choice(X.shape[0], 100, replace=False)]
            self.shap_explainer = shap.KernelExplainer(model.predict, background)
            self.shap_values = self.shap_explainer.shap_values(X[:100])

        return self.shap_values

    def explain_with_lime(self, model, X_train: np.ndarray, X_test: np.ndarray,
                         y_train: np.ndarray, mode: str = 'regression'):
        """Generate LIME explanations."""
        logger.info("Creating LIME explainer...")

        self.lime_explainer = lime.lime_tabular.LimeTabularExplainer(
            X_train,
            feature_names=self.feature_names,
            mode=mode,
            training_labels=y_train,
            random_state=RANDOM_SEED
        )

        return self.lime_explainer

    def plot_shap_summary(self, X: np.ndarray, max_display: int = 10):
        """Create SHAP summary plot."""
        if self.shap_values is None:
            logger.warning("No SHAP values available. Run explain_with_shap first.")
            return

        fig, axes = plt.subplots(1, 2, figsize=(14, 8))

        # Summary plot
        shap.summary_plot(self.shap_values, X, feature_names=self.feature_names,
                         show=False, max_display=max_display)
        plt.title('SHAP Summary Plot - Feature Impact')
        plt.tight_layout()

        # Bar plot
        shap.summary_plot(self.shap_values, X, feature_names=self.feature_names,
                         plot_type="bar", show=False, max_display=max_display)
        plt.title('SHAP Feature Importance (Mean Absolute)')
        plt.tight_layout()

        plt.show()

    def get_feature_importance_df(self) -> pd.DataFrame:
        """Get feature importance as DataFrame."""
        if self.shap_values is None:
            return pd.DataFrame()

        mean_abs_shap = np.mean(np.abs(self.shap_values), axis=0)
        importance_df = pd.DataFrame({
            'Feature': self.feature_names,
            'Mean_ABS_SHAP': mean_abs_shap
        }).sort_values('Mean_ABS_SHAP', ascending=False)

        return importance_df


# =============================================================================
# STATISTICAL TESTS
# =============================================================================

class StatisticalTests:
    """
    Statistical tests for model comparison and diagnostic checking.
    """

    @staticmethod
    def diebold_mariano_test(y_true: np.ndarray, y_pred1: np.ndarray,
                            y_pred2: np.ndarray, h: int = 1) -> Dict:
        """
        Diebold-Mariano test for comparing forecast accuracy.

        Parameters:
        -----------
        y_true : true values
        y_pred1 : predictions from model 1
        y_pred2 : predictions from model 2
        h : forecast horizon

        Returns:
        --------
        Dictionary with DM statistic and p-value
        """
        e1 = y_true - y_pred1
        e2 = y_true - y_pred2

        d = e1**2 - e2**2

        n = len(d)
        d_mean = np.mean(d)
        d_var = np.var(d, ddof=1)

        # DM statistic
        dm_stat = d_mean / np.sqrt(d_var / n)

        # Two-tailed p-value
        from scipy.stats import t
        p_value = 2 * (1 - t.cdf(abs(dm_stat), df=n-1))

        return {
            'DM_statistic': dm_stat,
            'p_value': p_value,
            'model1_better': dm_stat < 0,
            'significant': p_value < 0.05
        }

    @staticmethod
    def granger_causality_test(data: pd.DataFrame, max_lag: int = 12) -> pd.DataFrame:
        """
        Granger causality test for time series.
        """
        from statsmodels.tsa.stattools import grangercausalitytests

        results = []
        for lag in range(1, max_lag + 1):
            test_result = grangercausalitytests(data, maxlag=lag, verbose=False)
            for lag_key, lag_result in test_result.items():
                if 'ssr_ftest' in lag_result[0]:
                    f_stat = lag_result[0]['ssr_ftest'][0]
                    p_value = lag_result[0]['ssr_ftest'][1]
                    results.append({
                        'lag': lag,
                        'F_statistic': f_stat,
                        'p_value': p_value,
                        'causal': p_value < 0.05
                    })

        return pd.DataFrame(results)

    @staticmethod
    def mccleary_harvey_test(residuals: np.ndarray, forecast_horizon: int = 1) -> Dict:
        """
        McCleary-Harvey test for forecast bias.
        """
        n = len(residuals)
        mean_resid = np.mean(residuals)
        se_mean = np.std(residuals) / np.sqrt(n)

        t_stat = mean_resid / se_mean
        p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df=n-1))

        return {
            'bias': mean_resid,
            't_statistic': t_stat,
            'p_value': p_value,
            'unbiased': p_value > 0.05
        }


# =============================================================================
# METRICS AND EVALUATION
# =============================================================================

@dataclass
class Metrics:
    """Container for evaluation metrics."""
    mae: float
    rmse: float
    mape: float
    smape: float
    r2: float
    max_error: float
    mda: float  # Mean Directional Accuracy

    def to_dict(self) -> Dict:
        return {
            'MAE': self.mae,
            'RMSE': self.rmse,
            'MAPE': self.mape,
            'SMAPE': self.smape,
            'R2': self.r2,
            'MaxError': self.max_error,
            'MDA': self.mda
        }

    def to_table_row(self) -> List:
        return [self.mae, self.rmse, self.mape, self.r2]


class MetricsCalculator:
    """Calculate comprehensive evaluation metrics."""

    @staticmethod
    def calculate(y_true: np.ndarray, y_pred: np.ndarray) -> Metrics:
        """Calculate all metrics, with corrected MDA (stepwise directional accuracy)."""
        # Ensure same length
        min_len = min(len(y_true), len(y_pred))
        y_true = y_true[:min_len]
        y_pred = y_pred[:min_len]

        # Basic metrics
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)

        # MAPE (handling zeros)
        mask = y_true != 0
        if np.any(mask):
            mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        else:
            mape = np.nan

        # SMAPE (Symmetric MAPE)
        denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
        denominator = np.where(denominator == 0, 1e-8, denominator)
        smape = np.mean(100 * np.abs(y_pred - y_true) / denominator)

        # Max Error
        max_error = np.max(np.abs(y_true - y_pred))

        # FIXED: Mean Directional Accuracy per step
        if len(y_true) >= 2:
            true_dir = np.sign(y_true[1:] - y_true[:-1])
            pred_dir = np.sign(y_pred[1:] - y_pred[:-1])
            # ignore zero differences (treat as same direction?)
            valid = (true_dir != 0) & (pred_dir != 0)
            if valid.sum() > 0:
                mda = np.mean(true_dir[valid] == pred_dir[valid]) * 100
            else:
                mda = np.nan
        else:
            mda = np.nan

        return Metrics(
            mae=mae, rmse=rmse, mape=mape, smape=smape,
            r2=r2, max_error=max_error, mda=mda
        )

    @staticmethod
    def confidence_intervals(y_true: np.ndarray, y_pred: np.ndarray,
                            n_bootstrap: int = 1000, ci: float = 95) -> Dict:
        """Compute confidence intervals for RMSE using bootstrap."""
        from sklearn.utils import resample

        n = len(y_true)
        errors = y_true - y_pred
        rmse_scores = []

        for _ in range(n_bootstrap):
            indices = resample(range(n), n_samples=n)
            sample_errors = errors[indices]
            rmse = np.sqrt(np.mean(sample_errors ** 2))
            rmse_scores.append(rmse)

        alpha = (100 - ci) / 100
        lower = np.percentile(rmse_scores, 100 * alpha / 2)
        upper = np.percentile(rmse_scores, 100 * (1 - alpha / 2))

        return {
            'mean': np.mean(rmse_scores),
            'std': np.std(rmse_scores),
            f'ci_{ci}_lower': lower,
            f'ci_{ci}_upper': upper
        }


# =============================================================================
# VISUALIZATION
# =============================================================================

class Visualizer:
    """Comprehensive visualization tools."""

    @staticmethod
    def plot_time_series(y: np.ndarray, title: str = "Time Series",
                         ylabel: str = "Value", train_test_split: Tuple[int, int] = None):
        """Plot time series with optional train/test split."""
        fig, ax = plt.subplots(figsize=(14, 6))

        if train_test_split:
            train_end, test_end = train_test_split
            ax.plot(range(train_end), y[:train_end], 'b-', label='Training', linewidth=1.5)
            ax.plot(range(train_end, test_end), y[train_end:test_end], 'g-', label='Test', linewidth=1.5)
            ax.axvline(x=train_end, color='r', linestyle='--', alpha=0.7, label='Train/Test Split')
        else:
            ax.plot(y, 'b-', linewidth=1.5)

        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Time')
        ax.set_ylabel(ylabel)
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig

    @staticmethod
    def plot_decomposition(decomposition: Dict[str, np.ndarray],
                          title_prefix: str = "Time Series Decomposition"):
        """Plot decomposition components."""
        fig, axes = plt.subplots(4, 1, figsize=(14, 12))

        components = ['observed', 'trend', 'seasonal', 'residual']
        titles = ['Observed', 'Trend', 'Seasonal', 'Residual']
        colors = ['blue', 'red', 'green', 'purple']

        for i, (comp, title, color) in enumerate(zip(components, titles, colors)):
            if decomposition[comp] is not None:
                axes[i].plot(decomposition[comp], color=color, linewidth=1.5)
                axes[i].set_title(f'{title_prefix} - {title}', fontweight='bold')
                axes[i].set_ylabel('Value')
                axes[i].grid(True, alpha=0.3)

        axes[-1].set_xlabel('Time')
        plt.tight_layout()
        return fig

    @staticmethod
    def plot_predictions(y_true: np.ndarray, predictions: Dict[str, np.ndarray],
                        title: str = "Model Predictions Comparison"):
        """
        Plot true values vs predictions from multiple models.
        Handles predictions of different lengths by aligning to the common minimum length.
        """
        # Convert to numpy arrays and ensure 1D
        y_true = np.asarray(y_true).flatten()
        aligned_preds = {}
        for name, pred in predictions.items():
            p = np.asarray(pred).flatten()
            aligned_preds[name] = p

        # Determine common length: minimum among y_true and all predictions
        lengths = [len(y_true)] + [len(p) for p in aligned_preds.values()]
        common_len = min(lengths)

        # Trim all arrays to common length
        y_true_trimmed = y_true[:common_len]
        preds_trimmed = {name: p[:common_len] for name, p in aligned_preds.items()}

        # Create figure
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # ----- Plot 1: Time series of predictions vs true -----
        ax1 = axes[0, 0]
        ax1.plot(y_true_trimmed, 'k-', label='True', linewidth=2, alpha=0.8)
        colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']
        for i, (name, pred) in enumerate(preds_trimmed.items()):
            ax1.plot(pred, '--', color=colors[i % len(colors)],
                    label=name, alpha=0.7, linewidth=1.5)
        ax1.set_title(title, fontweight='bold')
        ax1.set_xlabel('Time')
        ax1.set_ylabel('Temperature (°C)')
        ax1.legend(loc='upper left', ncol=2)
        ax1.grid(True, alpha=0.3)

        # ----- Plot 2: Prediction errors over time -----
        ax2 = axes[0, 1]
        for i, (name, pred) in enumerate(preds_trimmed.items()):
            errors = y_true_trimmed - pred
            ax2.plot(errors, '--', color=colors[i % len(colors)],
                    label=f'{name} error', alpha=0.7)
        ax2.axhline(y=0, color='k', linestyle='-', alpha=0.5)
        ax2.set_title('Prediction Errors', fontweight='bold')
        ax2.set_xlabel('Time')
        ax2.set_ylabel('Error (°C)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # ----- Plot 3: Boxplot of error distributions -----
        ax3 = axes[1, 0]
        error_data = []
        labels = []
        for name, pred in preds_trimmed.items():
            errors = y_true_trimmed - pred
            error_data.append(errors)
            labels.append(name)
        ax3.boxplot(error_data, labels=labels, patch_artist=True)
        ax3.axhline(y=0, color='r', linestyle='--', alpha=0.5)
        ax3.set_title('Error Distribution', fontweight='bold')
        ax3.set_ylabel('Error (°C)')
        ax3.grid(True, alpha=0.3, axis='y')

        # ----- Plot 4: Scatter true vs predicted -----
        ax4 = axes[1, 1]
        for name, pred in preds_trimmed.items():
            ax4.scatter(y_true_trimmed, pred, alpha=0.5, s=20, label=name)
        # Perfect prediction line
        min_val = min(y_true_trimmed.min(), min(p.min() for p in preds_trimmed.values()))
        max_val = max(y_true_trimmed.max(), max(p.max() for p in preds_trimmed.values()))
        ax4.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5, label='Perfect Prediction')
        ax4.set_title('True vs Predicted', fontweight='bold')
        ax4.set_xlabel('True Values (°C)')
        ax4.set_ylabel('Predicted Values (°C)')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig

    @staticmethod
    def plot_training_history(histories: Dict[str, List[float]],
                             title: str = "Training History"):
        """Plot training and validation loss curves."""
        fig, ax = plt.subplots(figsize=(12, 6))

        for name, history in histories.items():
            if isinstance(history, dict):
                if 'train' in history:
                    ax.plot(history['train'], label=f'{name} - Train', alpha=0.7)
                if 'val' in history:
                    ax.plot(history['val'], label=f'{name} - Validation', alpha=0.7, linestyle='--')
            else:
                ax.plot(history, label=name, alpha=0.7)

        ax.set_title(title, fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig

    @staticmethod
    def plot_residual_diagnostics(residuals: np.ndarray, title: str = "Residual Diagnostics"):
        """Comprehensive residual diagnostics plots."""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        # 1. Residuals over time
        axes[0, 0].plot(residuals, 'b-', alpha=0.7)
        axes[0, 0].axhline(y=0, color='r', linestyle='--')
        axes[0, 0].set_title('Residuals over Time')
        axes[0, 0].set_xlabel('Time')
        axes[0, 0].set_ylabel('Residual')
        axes[0, 0].grid(True, alpha=0.3)

        # 2. Histogram with KDE
        axes[0, 1].hist(residuals, bins=50, density=True, alpha=0.7, edgecolor='black')
        x = np.linspace(residuals.min(), residuals.max(), 100)
        axes[0, 1].plot(x, stats.norm.pdf(x, np.mean(residuals), np.std(residuals)),
                       'r-', linewidth=2, label='Normal')
        axes[0, 1].set_title('Residual Distribution')
        axes[0, 1].set_xlabel('Residual')
        axes[0, 1].set_ylabel('Density')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # 3. Q-Q plot
        stats.probplot(residuals, dist="norm", plot=axes[0, 2])
        axes[0, 2].set_title('Q-Q Plot')
        axes[0, 2].grid(True, alpha=0.3)

        # 4. ACF
        plot_acf(residuals, lags=40, ax=axes[1, 0], alpha=0.05)
        axes[1, 0].set_title('Autocorrelation Function')
        axes[1, 0].grid(True, alpha=0.3)

        # 5. PACF
        plot_pacf(residuals, lags=40, ax=axes[1, 1], alpha=0.05)
        axes[1, 1].set_title('Partial Autocorrelation Function')
        axes[1, 1].grid(True, alpha=0.3)

        # 6. Boxplot by season (if applicable)
        # This requires seasonal information - simplified version
        axes[1, 2].boxplot([residuals[i::12] for i in range(12)] if len(residuals) >= 12 else [residuals])
        axes[1, 2].set_title('Residuals by Season')
        axes[1, 2].set_xlabel('Month')
        axes[1, 2].set_ylabel('Residual')
        axes[1, 2].grid(True, alpha=0.3)

        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        return fig

    @staticmethod
    def plot_model_comparison(metrics_df: pd.DataFrame, title: str = "Model Comparison"):
        """Bar plot comparing model metrics."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        metrics_to_plot = ['RMSE', 'MAE', 'R2']
        colors = ['coral', 'lightblue', 'lightgreen']

        for i, (metric, color) in enumerate(zip(metrics_to_plot, colors)):
            ax = axes[i]
            bars = ax.bar(metrics_df['Model'], metrics_df[metric], color=color, alpha=0.7)
            ax.set_title(f'{metric} Comparison', fontweight='bold')
            ax.set_ylabel(metric)
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.3, axis='y')

            # Add value labels
            for bar, val in zip(bars, metrics_df[metric]):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01 * bar.get_height(),
                       f'{val:.4f}', ha='center', va='bottom', fontsize=9)

        plt.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig


# =============================================================================
# MAIN PIPELINE
# =============================================================================

class TemperatureForecastingPipeline:
    """
    Complete production-ready pipeline for temperature forecasting.
    Integrates all methods: RFTS, FTS variants, ML models with hyperparameter
    optimization, statistical tests, and interpretability.
    """

    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.data_config = DataConfig()
        self.results = {}
        self.models = {}
        self.predictions = {}
        self.metrics = {}

        # Initialize components
        self.data_loader = BerkeleyDataLoader(self.data_config)
        self.feature_engineer = FeatureEngineer()
        self.visualizer = Visualizer()
        self.metrics_calc = MetricsCalculator()
        self.stats_tests = StatisticalTests()
        
        self.output_dir = Path(f"temperature_forecasting_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}")

    def run(self) -> Dict:
        """Run the complete forecasting pipeline."""
        logger.info("="*80)
        logger.info("STARTING TEMPERATURE FORECASTING PIPELINE")
        logger.info("="*80)

        # Step 1: Load and preprocess data
        self._step_load_data()

        # Step 2: Decompose time series
        self._step_decompose()

        # Step 3: Create features
        self._step_create_features()

        # Step 4: Train fuzzy models
        self._step_train_fuzzy_models()

        # Step 5: Train ML models with hyperparameter optimization
        self._step_train_ml_models()

        # Step 6: Train LSTM (one-step ahead mode)
        self._step_train_lstm()

        # Step 7: Train ANFIS with all features
        self._step_train_anfis()

        # Step 8: Evaluate all models
        self._step_evaluate()

        # Step 9: Statistical tests (pairwise)
        self._step_statistical_tests()

        # Step 10: Model interpretation (SHAP)
        self._step_interpret()

        # Step 11: Generate visualizations
        self._step_visualize()

        # Step 12: Save results
        self._step_save_results()

        logger.info("="*80)
        logger.info("PIPELINE COMPLETED SUCCESSFULLY")
        logger.info("="*80)

        return self.results

    def _step_load_data(self):
        """Load and prepare data."""
        logger.info("\n[1/12] Loading and preprocessing data...")

        df = self.data_loader.load()
        df = self.data_loader.preprocess(df)

        # Extract target series
        self.series = df[self.data_config.target_col].values
        self.dates = df[self.data_config.date_col].values
        self.full_df = df

        # Train/test split (time series order - no shuffling)
        n = len(self.series)
        split_idx = int(n * (1 - self.data_config.test_size))
        self.split_idx = split_idx
        self.train_series = self.series[:split_idx]
        self.test_series = self.series[split_idx:]
        self.train_dates = self.dates[:split_idx]
        self.test_dates = self.dates[split_idx:]

        logger.info(f"Total samples: {n}")
        logger.info(f"Training samples: {len(self.train_series)} ({self.train_dates[0]} to {self.train_dates[-1]})")
        logger.info(f"Test samples: {len(self.test_series)} ({self.test_dates[0]} to {self.test_dates[-1]})")
        logger.info(f"Temperature range: [{self.series.min():.2f}, {self.series.max():.2f}]°C")
        logger.info(f"Mean temperature: {self.series.mean():.2f}°C")

        self.results['data_info'] = {
            'total_samples': n,
            'train_samples': len(self.train_series),
            'test_samples': len(self.test_series),
            'temperature_min': float(self.series.min()),
            'temperature_max': float(self.series.max()),
            'temperature_mean': float(self.series.mean())
        }

    def _step_decompose(self):
        """Perform time series decomposition."""
        logger.info("\n[2/12] Performing time series decomposition...")

        self.decomposer = TimeSeriesDecomposer(period=self.data_config.seasonality_period)
        self.decomposition = self.decomposer.decompose(self.train_series)

        # Print diagnostics
        self.decomposer.print_diagnostics()

        # Visualize decomposition
        self.visualizer.plot_decomposition(self.decomposition, "Berkeley Earth Temperature")
        plt.savefig('decomposition_plot.png', dpi=300, bbox_inches='tight')
        plt.close()

        self.results['decomposition'] = {
            'trend': self.decomposition['trend'],
            'seasonal': self.decomposition['seasonal'],
            'residual': self.decomposition['residual'],
            'diagnostics': self.decomposer.diagnostics
        }


    def _step_create_features(self):
        logger.info("\n[3/12] Creating features (no look-ahead)...")

        feat_all = self.feature_engineer.create_features(self.full_df, self.data_config.target_col)
        self.feature_names = [c for c in feat_all.columns if c != 'target']
        min_valid = max(self.feature_engineer.lags + self.feature_engineer.windows)
        feat_all = feat_all.iloc[min_valid:].reset_index(drop=True)
        split_idx_adj = self.split_idx - min_valid
        self.X_train = feat_all.iloc[:split_idx_adj][self.feature_names].values
        self.y_train = feat_all.iloc[:split_idx_adj]['target'].values
        self.X_test = feat_all.iloc[split_idx_adj:][self.feature_names].values
        self.y_test = feat_all.iloc[split_idx_adj:]['target'].values

        logger.info(f"Train shape: {self.X_train.shape}, Test shape: {self.X_test.shape}")

    def _step_train_fuzzy_models(self):
        """Train fuzzy time series models."""
        logger.info("\n[4/12] Training fuzzy time series models...")

        fuzzy_models = {
            'Improved FTS': ImprovedFTS(n_intervals=15, order=1),
            'Residual FTS': ResidualFTS(n_intervals=15, order=1, period=12, trend_model='linear'),
            'Functional TS': FunctionalTimeSeries(n_basis=12, n_components=3, period=12)
        }

        self.fuzzy_predictions = {}

        for name, model in fuzzy_models.items():
            logger.info(f"  Training {name}...")
            try:
                if name == 'Functional TS':
                    model.fit(self.train_series)
                    pred = model.predict(self.train_series, steps=len(self.test_series))
                else:
                    model.fit(self.train_series)
                    pred = model.predict(self.train_series, steps=len(self.test_series))

                # Ensure correct length
                if len(pred) > len(self.test_series):
                    pred = pred[:len(self.test_series)]
                elif len(pred) < len(self.test_series):
                    pred = np.pad(pred, (0, len(self.test_series) - len(pred)),
                                 mode='edge')

                self.fuzzy_predictions[name] = pred
                self.models[name] = model

                metrics = self.metrics_calc.calculate(self.test_series, pred)
                self.metrics[name] = metrics
                logger.info(f"    {name} - RMSE: {metrics.rmse:.4f}, R²: {metrics.r2:.4f}")

            except Exception as e:
                logger.error(f"    Error training {name}: {e}")

        self.predictions.update(self.fuzzy_predictions)

    def _step_train_ml_models(self):
        """Train ML models with hyperparameter optimization."""
        logger.info("\n[5/12] Training ML models with hyperparameter optimization...")

        # Initialize optimizer
        optimizer = HyperparameterOptimizer(n_trials=30)

        # Optimize and train XGBoost
        logger.info("  Optimizing XGBoost...")
        best_xgb_params = optimizer.optimize_xgboost(self.X_train, self.y_train, verbose=False)
        xgb_model = xgb.XGBRegressor(**best_xgb_params, random_state=RANDOM_SEED, n_jobs=-1)
        xgb_model.fit(self.X_train, self.y_train)
        xgb_pred = xgb_model.predict(self.X_test)

        self.models['XGBoost'] = xgb_model
        self.predictions['XGBoost'] = xgb_pred
        self.metrics['XGBoost'] = self.metrics_calc.calculate(self.y_test, xgb_pred)
        logger.info(f"    XGBoost - RMSE: {self.metrics['XGBoost'].rmse:.4f}, R²: {self.metrics['XGBoost'].r2:.4f}")

        # Optimize and train LightGBM
        logger.info("  Optimizing LightGBM...")
        best_lgb_params = optimizer.optimize_lightgbm(self.X_train, self.y_train, verbose=False)
        lgb_model = lgb.LGBMRegressor(**best_lgb_params, random_state=RANDOM_SEED, verbose=-1)
        lgb_model.fit(self.X_train, self.y_train)
        lgb_pred = lgb_model.predict(self.X_test)

        self.models['LightGBM'] = lgb_model
        self.predictions['LightGBM'] = lgb_pred
        self.metrics['LightGBM'] = self.metrics_calc.calculate(self.y_test, lgb_pred)
        logger.info(f"    LightGBM - RMSE: {self.metrics['LightGBM'].rmse:.4f}, R²: {self.metrics['LightGBM'].r2:.4f}")

        # Optimize and train Random Forest
        logger.info("  Optimizing Random Forest...")
        best_rf_params = optimizer.optimize_random_forest(self.X_train, self.y_train)
        rf_model = RandomForestRegressor(**best_rf_params, random_state=RANDOM_SEED, n_jobs=-1)
        rf_model.fit(self.X_train, self.y_train)
        rf_pred = rf_model.predict(self.X_test)

        self.models['Random Forest'] = rf_model
        self.predictions['Random Forest'] = rf_pred
        self.metrics['Random Forest'] = self.metrics_calc.calculate(self.y_test, rf_pred)
        logger.info(f"    Random Forest - RMSE: {self.metrics['Random Forest'].rmse:.4f}, R²: {self.metrics['Random Forest'].r2:.4f}")

        self.optimizer_results = optimizer

    def _step_train_lstm(self):
        """Train LSTM model with one-step ahead evaluation (not recursive)."""
        logger.info("\n[6/12] Training LSTM model...")

        # Prepare sequences for training
        seq_length = 12
        X_seq, y_seq = self.feature_engineer.prepare_sequences(self.train_series, seq_length)

        # Split for validation
        val_size = int(len(X_seq) * 0.15)
        X_train_seq = X_seq[:-val_size].reshape(-1, seq_length, 1)
        y_train_seq = y_seq[:-val_size]
        X_val_seq = X_seq[-val_size:].reshape(-1, seq_length, 1)
        y_val_seq = y_seq[-val_size:]

        # Train LSTM
        lstm_trainer = LSTMTrainer(input_size=1, hidden_size=64, num_layers=2, learning_rate=0.001)
        lstm_trainer.train(X_train_seq, y_train_seq, X_val_seq, y_val_seq,
                          epochs=100, batch_size=32, patience=10)

        # FIXED: One-step ahead prediction using true previous values for each test point
        # Build sequences from train+test (sliding window of true values)
        full_series = np.concatenate([self.train_series, self.test_series])
        test_start = len(self.train_series) - seq_length  # first window uses last training values
        test_seq_windows = []
        for i in range(len(self.test_series)):
            window = full_series[test_start + i : test_start + i + seq_length]
            test_seq_windows.append(window)
        X_test_seq = np.array(test_seq_windows).reshape(-1, seq_length, 1)

        lstm_pred = lstm_trainer.predict(X_test_seq)

        self.models['LSTM'] = lstm_trainer.model
        self.predictions['LSTM'] = lstm_pred
        self.metrics['LSTM'] = self.metrics_calc.calculate(self.test_series, lstm_pred)
        self.lstm_history = {'train': lstm_trainer.train_losses, 'val': lstm_trainer.val_losses}

        logger.info(f"    LSTM - RMSE: {self.metrics['LSTM'].rmse:.4f}, R²: {self.metrics['LSTM'].r2:.4f}")

    def _step_train_anfis(self):
        """Train ANFIS model using all available features, with bias correction."""
        logger.info("\n[7/12] Training ANFIS model (with all features)...")
        try:
            # Scale features for better convergence
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(self.X_train)
            X_test_scaled = scaler.transform(self.X_test)

            # ---- NEW BLOCK ----
            MAX_ANFIS_FEATURES = 6
            if X_train_scaled.shape[1] > MAX_ANFIS_FEATURES:
                from sklearn.decomposition import PCA
                pca = PCA(n_components=MAX_ANFIS_FEATURES, random_state=RANDOM_SEED)
                X_train_scaled = pca.fit_transform(X_train_scaled)
                X_test_scaled = pca.transform(X_test_scaled)
                logger.info(f"ANFIS: PCA reduced features to {MAX_ANFIS_FEATURES}")

            # Split validation from training
            val_size = int(len(X_train_scaled) * 0.15)
            X_tr = X_train_scaled[:-val_size]
            y_tr = self.y_train[:-val_size]
            X_val = X_train_scaled[-val_size:]
            y_val = self.y_train[-val_size:]

            # Train ANFIS
            anfis_trainer = ANFISTrainer(n_inputs=X_tr.shape[1], n_mfs=5, learning_rate=0.01)
            anfis_trainer.train(X_tr, y_tr, X_val, y_val, epochs=80, batch_size=32, verbose=False)

            # Predict on test
            anfis_pred_raw = anfis_trainer.predict(X_test_scaled)

            # FIXED: Bias correction using validation set
            with torch.no_grad():
                val_pred = anfis_trainer.predict(X_val)
                bias = np.mean(y_val - val_pred)
                logger.info(f"    ANFIS bias (validation): {bias:.4f}")
                anfis_pred = anfis_pred_raw + bias

            self.models['ANFIS'] = anfis_trainer.model
            self.predictions['ANFIS'] = anfis_pred
            self.metrics['ANFIS'] = self.metrics_calc.calculate(self.y_test, anfis_pred)
            logger.info(f"    ANFIS - RMSE: {self.metrics['ANFIS'].rmse:.4f}, R²: {self.metrics['ANFIS'].r2:.4f}")

        except Exception as e:
            logger.error(f"    ANFIS training failed: {e}")
            # In case of failure, still add a placeholder to avoid missing key
            self.predictions['ANFIS'] = np.full_like(self.y_test, np.mean(self.y_train))
            self.metrics['ANFIS'] = self.metrics_calc.calculate(self.y_test, self.predictions['ANFIS'])

    def _step_evaluate(self):
        """Evaluate all models and compile results."""
        logger.info("\n[8/12] Evaluating all models...")

        # Create results table
        results_data = []
        for name, metrics in self.metrics.items():
            results_data.append({
                'Model': name,
                'MAE': metrics.mae,
                'RMSE': metrics.rmse,
                'MAPE': metrics.mape,
                'SMAPE': metrics.smape,
                'R2': metrics.r2,
                'MDA': metrics.mda
            })

        self.results_table = pd.DataFrame(results_data).sort_values('RMSE')

        print("\n" + "="*100)
        print("MODEL PERFORMANCE COMPARISON")
        print("="*100)
        print(self.results_table.to_string(index=False))
        print("="*100)

        # Find best model
        best_idx = self.results_table['RMSE'].idxmin()
        self.best_model_name = self.results_table.loc[best_idx, 'Model']
        self.best_model_rmse = self.results_table.loc[best_idx, 'RMSE']

        logger.info(f"\n🏆 BEST MODEL: {self.best_model_name} (RMSE: {self.best_model_rmse:.4f})")

        self.results['metrics'] = self.results_table.to_dict('records')
        self.results['best_model'] = self.best_model_name
        self.results['best_model_rmse'] = float(self.best_model_rmse)


    def _step_statistical_tests(self):
        """Perform pairwise Diebold-Mariano tests for all model pairs."""
        logger.info("\n[9/12] Performing pairwise Diebold-Mariano tests...")

        model_names = list(self.predictions.keys())
        dm_results_all = []

        # Align all predictions to the same length (minimum length across all)
        min_len = min(len(self.y_test), min(len(p) for p in self.predictions.values()))
        y_true_aligned = self.y_test[:min_len]

        for i, name1 in enumerate(model_names):
            pred1 = self.predictions[name1][:min_len]
            for j, name2 in enumerate(model_names):
                if i < j:  # only once per pair
                    pred2 = self.predictions[name2][:min_len]
                    dm = self.stats_tests.diebold_mariano_test(y_true_aligned, pred1, pred2)
                    dm_results_all.append({
                        'Model 1': name1,
                        'Model 2': name2,
                        'DM_statistic': dm['DM_statistic'],
                        'p_value': dm['p_value'],
                        'Significant (p<0.05)': dm['significant'],
                        'Better Model': name1 if dm['model1_better'] else name2
                    })

        self.dm_results = pd.DataFrame(dm_results_all)

        print("\n" + "="*80)
        print("PAIRWISE DIEBOLD-MARIANO TEST RESULTS")
        print("="*80)
        print(self.dm_results.to_string(index=False))

        # Residual diagnostics for best model
        best_pred = self.predictions[self.best_model_name][:min_len]
        best_residuals = y_true_aligned - best_pred

        # Ljung-Box test
        lb_result = acorr_ljungbox(best_residuals, lags=[10, 20, 30], return_df=True)

        # Normality test
        _, shapiro_p = stats.shapiro(best_residuals[:5000] if len(best_residuals) > 5000 else best_residuals)

        print(f"\nResidual Diagnostics for {self.best_model_name}:")
        print(f"  Ljung-Box p-values: {lb_result['lb_pvalue'].values}")
        print(f"  Shapiro-Wilk p-value: {shapiro_p:.4f}")
        print(f"  Residual mean: {np.mean(best_residuals):.6f}")
        print(f"  Residual std: {np.std(best_residuals):.6f}")

        self.results['statistical_tests'] = {
            'diebold_mariano_pairwise': dm_results_all,
            'ljung_box_pvalues': lb_result['lb_pvalue'].values.tolist(),
            'shapiro_pvalue': float(shapiro_p),
            'residual_mean': float(np.mean(best_residuals)),
            'residual_std': float(np.std(best_residuals))
        }

    def _step_interpret(self):
        """Interpret best model using SHAP."""
        logger.info("\n[10/12] Interpreting best model with SHAP...")

        if self.best_model_name in ['XGBoost', 'LightGBM', 'Random Forest']:
            best_model = self.models[self.best_model_name]

            interpreter = ModelInterpreter(self.feature_names)
            interpreter.explain_with_shap(best_model, self.X_train[:500], model_type='tree')

            # Plot SHAP summary
            interpreter.plot_shap_summary(self.X_train[:500], max_display=15)
            plt.savefig('shap_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()

            # Get feature importance
            importance_df = interpreter.get_feature_importance_df()
            print("\n" + "="*60)
            print(f"SHAP FEATURE IMPORTANCE - {self.best_model_name}")
            print("="*60)
            print(importance_df.head(15).to_string(index=False))

            self.results['shap_importance'] = importance_df.head(20).to_dict('records')
            self.results['feature_importance'] = importance_df.to_dict('records')
        else:
            logger.info(f"  SHAP analysis not available for {self.best_model_name} (not a tree-based model)")

    def _step_visualize(self):
        """Generate and save all visualizations."""
        logger.info("\n[10/12] Generating visualizations...")

        # ---------------------------------------------------
        # Create output folder
        # ---------------------------------------------------

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results["output_dir"] = str(self.output_dir)

        logger.info(f"Saving plots to: {self.output_dir}")

        # ---------------------------------------------------
        # 1. Time series
        # ---------------------------------------------------

        try:
            fig = self.visualizer.plot_time_series(
                self.y,
                title="Global Temperature Time Series"
            )

            fig.savefig(
                self.output_dir / "timeseries_plot.png",
                bbox_inches="tight",
                dpi=300
            )

            plt.close(fig)

        except Exception as e:
            logger.warning(f"Failed to save timeseries plot: {e}")

        # ---------------------------------------------------
        # 2. Decomposition
        # ---------------------------------------------------

        try:
            if hasattr(self, "decomposition"):
                fig = self.visualizer.plot_decomposition(
                    self.decomposition
                )

                fig.savefig(
                    self.output_dir / "decomposition_plot.png",
                    bbox_inches="tight",
                    dpi=300
                )

                plt.close(fig)

        except Exception as e:
            logger.warning(f"Failed to save decomposition plot: {e}")

        # ---------------------------------------------------
        # 3. Predictions comparison
        # ---------------------------------------------------

        try:
            if hasattr(self, "predictions") and self.predictions:

                fig = self.visualizer.plot_predictions(
                    self.y_test,
                    self.predictions
                )

                fig.savefig(
                    self.output_dir / "predictions_comparison.png",
                    bbox_inches="tight",
                    dpi=300
                )

                plt.close(fig)

        except Exception as e:
            logger.warning(f"Failed to save predictions plot: {e}")

        # ---------------------------------------------------
        # 4. Model comparison
        # ---------------------------------------------------

        try:
            if self.metrics:

                metrics_df = pd.DataFrame([
                    {
                        "Model": model_name,
                        **metrics.to_dict()
                    }
                    for model_name, metrics
                    in self.metrics.items()
                ])

                fig = self.visualizer.plot_model_comparison(
                    metrics_df
                )

                fig.savefig(
                    self.output_dir / "model_comparison.png",
                    bbox_inches="tight",
                    dpi=300
                )

                plt.close(fig)

        except Exception as e:
            logger.warning(f"Failed to save model comparison plot: {e}")

        # ---------------------------------------------------
        # 5. Residual diagnostics
        # ---------------------------------------------------

        try:
            if self.predictions:

                best_model = min(
                    self.metrics.items(),
                    key=lambda x: x[1].rmse
                )[0]

                residuals = (
                    self.y_test -
                    self.predictions[best_model]
                )

                fig = self.visualizer.plot_residual_diagnostics(
                    residuals
                )

                fig.savefig(
                    self.output_dir / "residual_diagnostics.png",
                    bbox_inches="tight",
                    dpi=300
                )

                plt.close(fig)

        except Exception as e:
            logger.warning(
                f"Failed to save residual diagnostics: {e}"
            )

        # ---------------------------------------------------
        # 6. Save metrics table
        # ---------------------------------------------------

        try:
            if self.metrics:
                metrics_df = pd.DataFrame([
                    {
                        "Model": model_name,
                        **metrics.to_dict()
                    }
                    for model_name, metrics
                    in self.metrics.items()
                ])

                metrics_df.to_csv(
                    self.output_dir / "model_comparison.csv",
                    index=False
                )

        except Exception as e:
            logger.warning(
                f"Failed to save metrics table: {e}"
            )

        # ---------------------------------------------------
        # 7. Save predictions
        # ---------------------------------------------------

        try:
            if self.predictions:

                pred_df = pd.DataFrame({
                    "Actual": self.y_test
                })

                for name, pred in self.predictions.items():
                    pred_df[name] = pred[:len(self.y_test)]

                pred_df.to_csv(
                    self.output_dir / "predictions.csv",
                    index=False
                )

        except Exception as e:
            logger.warning(
                f"Failed to save predictions: {e}"
            )

        # ---------------------------------------------------
        # 8. Save summary
        # ---------------------------------------------------

        try:
            if self.metrics:

                best_model = min(
                    self.metrics.items(),
                    key=lambda x: x[1].rmse
                )

                summary = {
                    "best_model": best_model[0],
                    "best_model_rmse": best_model[1].rmse,
                    "created_at": datetime.now().isoformat(),
                    "output_dir": str(self.output_dir),
                }

                with open(
                    self.output_dir / "results_summary.json",
                    "w",
                    encoding="utf-8"
                ) as f:
                    json.dump(
                        summary,
                        f,
                        indent=4,
                        ensure_ascii=False
                    )

                self.results.update(summary)

        except Exception as e:
            logger.warning(
                f"Failed to save summary: {e}"
            )

        logger.info(
            f"All results saved to {self.output_dir}"
        )

    def _step_save_results(self):
        """Save all results to disk."""
        logger.info("\n[12/12] Saving results...")

        self.output_dir.mkdir(exist_ok=True)

        # Save results table
        self.results_table.to_csv(self.output_dir / 'model_comparison.csv', index=False)

        # Save metrics
        with open(self.output_dir / 'metrics.json', 'w') as f:
            json.dump({k: v.to_dict() for k, v in self.metrics.items()}, f, indent=2)

        # Save predictions
        predictions_df = pd.DataFrame({
            'True_Values': self.y_test[:max(len(p) for p in self.predictions.values())]
        })
        for name, pred in self.predictions.items():
            predictions_df[f'Pred_{name}'] = np.pad(pred, (0, len(predictions_df) - len(pred)),
                                                   constant_values=np.nan)
        predictions_df.to_csv(self.output_dir / 'predictions.csv', index=False)

        # Save Diebold-Mariano results
        if hasattr(self, 'dm_results'):
            self.dm_results.to_csv(self.output_dir / 'diebold_mariano_results.csv', index=False)

        # Save SHAP importance
        if 'shap_importance' in self.results:
            shap_df = pd.DataFrame(self.results['shap_importance'])
            shap_df.to_csv(self.output_dir / 'shap_importance.csv', index=False)

        # Save model summaries
        with open(self.output_dir / 'results_summary.json', 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            summary = {
                'best_model': self.best_model_name,
                'best_model_rmse': float(self.best_model_rmse),
                'data_info': self.results['data_info'],
                'metrics_summary': self.results['metrics'],
                'decomposition_diagnostics': {k: float(v) if isinstance(v, (np.floating, float)) else v
                                              for k, v in self.decomposer.diagnostics.items()}
            }
            json.dump(summary, f, indent=2, default=str)

        logger.info(f"  Results saved to: {self.output_dir}")

        self.results['output_dir'] = str(self.output_dir)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Main entry point for the temperature forecasting pipeline."""

    print("="*80)
    print("HYBRID RESIDUAL FUZZY TIME SERIES FOR GLOBAL TEMPERATURE FORECASTING")
    print("Scientific Reproduction Code for VAK K1 Journal")
    print("="*80)
    print("\nBased on research by: Arabov M., Burnashev R., Lenchenko D.")
    print("Kazan Federal University - PRIORITY-2030 Program")
    print("="*80)

    # Configuration
    config = {
        'test_size': 0.2,
        'seasonality_period': 12,
        'random_seed': RANDOM_SEED
    }

    # Run pipeline
    pipeline = TemperatureForecastingPipeline(config)
    results = pipeline.run()

    print("\n" + "="*80)
    print("✅ PIPELINE COMPLETED SUCCESSFULLY")
    print("="*80)
    print(f"\n📊 BEST MODEL: {results['best_model']}")
    print(f"📈 BEST RMSE: {results['best_model_rmse']:.6f}")
    print(f"📁 Results saved to: {results['output_dir']}")
    print("\nGenerated files:")
    print("  - model_comparison.csv (performance metrics)")
    print("  - predictions.csv (all model predictions)")
    print("  - diebold_mariano_results.csv (pairwise statistical tests)")
    print("  - shap_importance.csv (feature importance)")
    print("  - timeseries_plot.png")
    print("  - decomposition_plot.png")
    print("  - predictions_comparison.png")
    print("  - model_comparison.png")
    print("  - residual_diagnostics.png")
    print("  - shap_analysis.png")
    print("  - lstm_training_history.png")
    print("  - results_summary.json")
    print("  - temperature_forecasting.log")
    print("="*80)

    return results


if __name__ == "__main__":
    results = main()
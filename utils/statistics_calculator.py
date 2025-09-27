import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, List, Any, Optional
import warnings
warnings.filterwarnings('ignore')

class StatisticsCalculator:
    """
    A comprehensive statistics calculator for descriptive statistics,
    hypothesis testing, and other statistical measures.
    """
    
    @staticmethod
    def descriptive_statistics(df: pd.DataFrame, variable_types: Dict[str, str]) -> Dict[str, Any]:
        """
        Calculate comprehensive descriptive statistics for all variables.
        
        Args:
            df (pd.DataFrame): The dataframe to analyze
            variable_types (Dict[str, str]): Variable type mapping
            
        Returns:
            Dict[str, Any]: Dictionary containing descriptive statistics
        """
        results = {}
        
        # Numerical variables
        numerical_cols = [col for col, dtype in variable_types.items() if dtype == 'numerical']
        if numerical_cols:
            results['numerical'] = StatisticsCalculator._numerical_descriptives(df[numerical_cols])
        
        # Categorical variables
        categorical_cols = [col for col, dtype in variable_types.items() if dtype == 'categorical']
        if categorical_cols:
            results['categorical'] = StatisticsCalculator._categorical_descriptives(df[categorical_cols])
        
        # Ordinal variables
        ordinal_cols = [col for col, dtype in variable_types.items() if dtype == 'ordinal']
        if ordinal_cols:
            results['ordinal'] = StatisticsCalculator._ordinal_descriptives(df[ordinal_cols])
        
        return results
    
    @staticmethod
    def _numerical_descriptives(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        """Calculate descriptive statistics for numerical variables."""
        results = {}
        
        for column in df.columns:
            series = df[column].dropna()
            if len(series) == 0:
                continue
                
            try:
                # Basic statistics
                stats_dict = {
                    'count': len(series),
                    'missing': df[column].isnull().sum(),
                    'mean': float(series.mean()),
                    'median': float(series.median()),
                    'mode': float(series.mode().iloc[0]) if not series.mode().empty else np.nan,
                    'std': float(series.std()),
                    'variance': float(series.var()),
                    'min': float(series.min()),
                    'max': float(series.max()),
                    'range': float(series.max() - series.min()),
                    'q1': float(series.quantile(0.25)),
                    'q3': float(series.quantile(0.75)),
                    'iqr': float(series.quantile(0.75) - series.quantile(0.25)),
                    'skewness': float(stats.skew(series)),
                    'kurtosis': float(stats.kurtosis(series)),
                    'coefficient_of_variation': float(series.std() / series.mean()) if series.mean() != 0 else np.nan
                }
                
                # Confidence interval for mean (95%)
                confidence_level = 0.95
                degrees_freedom = len(series) - 1
                confidence_interval = stats.t.interval(confidence_level, degrees_freedom, 
                                                     series.mean(), stats.sem(series))
                stats_dict['ci_lower'] = float(confidence_interval[0])
                stats_dict['ci_upper'] = float(confidence_interval[1])
                
                # Normality tests
                if len(series) >= 3:
                    try:
                        shapiro_stat, shapiro_p = stats.shapiro(series[:5000])  # Limit for large datasets
                        stats_dict['shapiro_statistic'] = float(shapiro_stat)
                        stats_dict['shapiro_p_value'] = float(shapiro_p)
                        stats_dict['is_normal'] = shapiro_p > 0.05
                    except:
                        stats_dict['shapiro_statistic'] = np.nan
                        stats_dict['shapiro_p_value'] = np.nan
                        stats_dict['is_normal'] = False
                
                results[column] = stats_dict
                
            except Exception as e:
                # Handle any calculation errors
                results[column] = {'error': str(e)}
        
        return results
    
    @staticmethod
    def _categorical_descriptives(df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
        """Calculate descriptive statistics for categorical variables."""
        results = {}
        
        for column in df.columns:
            series = df[column].dropna()
            if len(series) == 0:
                continue
            
            try:
                value_counts = series.value_counts()
                value_proportions = series.value_counts(normalize=True)
                
                stats_dict = {
                    'count': len(series),
                    'missing': df[column].isnull().sum(),
                    'unique_values': len(value_counts),
                    'mode': value_counts.index[0] if len(value_counts) > 0 else None,
                    'mode_frequency': int(value_counts.iloc[0]) if len(value_counts) > 0 else 0,
                    'mode_proportion': float(value_proportions.iloc[0]) if len(value_proportions) > 0 else 0,
                    'entropy': float(-np.sum(value_proportions * np.log2(value_proportions + 1e-10))),
                    'value_counts': value_counts.to_dict(),
                    'proportions': value_proportions.to_dict()
                }
                
                results[column] = stats_dict
                
            except Exception as e:
                results[column] = {'error': str(e)}
        
        return results
    
    @staticmethod
    def _ordinal_descriptives(df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
        """Calculate descriptive statistics for ordinal variables."""
        results = {}
        
        for column in df.columns:
            series = df[column].dropna()
            if len(series) == 0:
                continue
            
            try:
                value_counts = series.value_counts()
                value_proportions = series.value_counts(normalize=True)
                
                # Try to convert to numeric for additional statistics
                numeric_series = pd.to_numeric(series, errors='coerce')
                numeric_available = not numeric_series.isnull().all()
                
                stats_dict = {
                    'count': len(series),
                    'missing': df[column].isnull().sum(),
                    'unique_values': len(value_counts),
                    'mode': value_counts.index[0] if len(value_counts) > 0 else None,
                    'mode_frequency': int(value_counts.iloc[0]) if len(value_counts) > 0 else 0,
                    'mode_proportion': float(value_proportions.iloc[0]) if len(value_proportions) > 0 else 0,
                    'value_counts': value_counts.to_dict(),
                    'proportions': value_proportions.to_dict()
                }
                
                # Add numeric statistics if possible
                if numeric_available:
                    numeric_clean = numeric_series.dropna()
                    if len(numeric_clean) > 0:
                        stats_dict.update({
                            'median': float(numeric_clean.median()),
                            'q1': float(numeric_clean.quantile(0.25)),
                            'q3': float(numeric_clean.quantile(0.75)),
                            'min': float(numeric_clean.min()),
                            'max': float(numeric_clean.max())
                        })
                
                results[column] = stats_dict
                
            except Exception as e:
                results[column] = {'error': str(e)}
        
        return results
    
    @staticmethod
    def correlation_analysis(df: pd.DataFrame, variable_types: Dict[str, str]) -> Dict[str, Any]:
        """
        Perform correlation analysis between numerical variables.
        
        Args:
            df (pd.DataFrame): The dataframe to analyze
            variable_types (Dict[str, str]): Variable type mapping
            
        Returns:
            Dict[str, Any]: Correlation results
        """
        numerical_cols = [col for col, dtype in variable_types.items() if dtype == 'numerical']
        
        if len(numerical_cols) < 2:
            return {'error': 'Need at least 2 numerical variables for correlation analysis'}
        
        try:
            numerical_df = df[numerical_cols].select_dtypes(include=[np.number])
            
            # Pearson correlation
            pearson_corr = numerical_df.corr(method='pearson')
            
            # Spearman correlation
            spearman_corr = numerical_df.corr(method='spearman')
            
            # Statistical significance testing
            correlation_p_values = {}
            for i, col1 in enumerate(numerical_cols):
                correlation_p_values[col1] = {}
                for j, col2 in enumerate(numerical_cols):
                    if i != j:
                        try:
                            series1 = df[col1].dropna()
                            series2 = df[col2].dropna()
                            common_idx = series1.index.intersection(series2.index)
                            if len(common_idx) > 2:
                                _, p_value = stats.pearsonr(series1.loc[common_idx], series2.loc[common_idx])
                                correlation_p_values[col1][col2] = float(p_value)
                            else:
                                correlation_p_values[col1][col2] = np.nan
                        except:
                            correlation_p_values[col1][col2] = np.nan
                    else:
                        correlation_p_values[col1][col2] = 0.0
            
            return {
                'pearson': pearson_corr.to_dict(),
                'spearman': spearman_corr.to_dict(),
                'p_values': correlation_p_values,
                'variables': numerical_cols
            }
            
        except Exception as e:
            return {'error': str(e)}
    
    @staticmethod
    def normality_tests(df: pd.DataFrame, variable_types: Dict[str, str]) -> Dict[str, Dict[str, float]]:
        """
        Perform normality tests on numerical variables.
        
        Args:
            df (pd.DataFrame): The dataframe to analyze
            variable_types (Dict[str, str]): Variable type mapping
            
        Returns:
            Dict[str, Dict[str, float]]: Normality test results
        """
        numerical_cols = [col for col, dtype in variable_types.items() if dtype == 'numerical']
        results = {}
        
        for column in numerical_cols:
            series = df[column].dropna()
            if len(series) < 3:
                continue
            
            try:
                # Limit sample size for large datasets
                if len(series) > 5000:
                    series = series.sample(n=5000, random_state=42)
                
                # Shapiro-Wilk test
                shapiro_stat, shapiro_p = stats.shapiro(series)
                
                # Kolmogorov-Smirnov test
                ks_stat, ks_p = stats.kstest(series, 'norm', args=(series.mean(), series.std()))
                
                # Anderson-Darling test
                ad_result = stats.anderson(series, dist='norm')
                
                results[column] = {
                    'shapiro_statistic': float(shapiro_stat),
                    'shapiro_p_value': float(shapiro_p),
                    'ks_statistic': float(ks_stat),
                    'ks_p_value': float(ks_p),
                    'anderson_statistic': float(ad_result.statistic),
                    'anderson_critical_values': ad_result.critical_values.tolist(),
                    'is_normal_shapiro': shapiro_p > 0.05,
                    'is_normal_ks': ks_p > 0.05
                }
                
            except Exception as e:
                results[column] = {'error': str(e)}
        
        return results

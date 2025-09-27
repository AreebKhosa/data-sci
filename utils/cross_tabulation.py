import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency, fisher_exact
from scipy.stats.contingency import association
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, List, Tuple, Any, Optional, Union, Literal

class CrossTabulationAnalyzer:
    """
    A class to perform cross-tabulation analysis, create contingency tables,
    and analyze relationships between categorical variables.
    """
    
    @staticmethod
    def create_contingency_table(df: pd.DataFrame, var1: str, var2: str, 
                               show_margins: bool = True) -> pd.DataFrame:
        """
        Create a contingency table between two categorical variables.
        
        Args:
            df (pd.DataFrame): The dataframe containing the data
            var1 (str): First categorical variable
            var2 (str): Second categorical variable
            show_margins (bool): Whether to show row and column totals
            
        Returns:
            pd.DataFrame: Contingency table
        """
        # Create basic contingency table
        contingency_table = pd.crosstab(df[var1], df[var2], margins=show_margins)
        
        return contingency_table
    
    @staticmethod
    def create_frequency_table(df: pd.DataFrame, column: str, 
                             include_percentage: bool = True) -> pd.DataFrame:
        """
        Create a frequency table for a single categorical variable.
        
        Args:
            df (pd.DataFrame): The dataframe containing the data
            column (str): The categorical variable
            include_percentage (bool): Whether to include percentage column
            
        Returns:
            pd.DataFrame: Frequency table
        """
        # Calculate frequencies
        freq_table = df[column].value_counts().reset_index()
        freq_table.columns = [column, 'Frequency']
        
        if include_percentage:
            freq_table['Percentage'] = (freq_table['Frequency'] / freq_table['Frequency'].sum() * 100).round(2)
            freq_table['Cumulative_Frequency'] = freq_table['Frequency'].cumsum()
            freq_table['Cumulative_Percentage'] = freq_table['Percentage'].cumsum().round(2)
        
        return freq_table
    
    @staticmethod
    def chi_square_test(df: pd.DataFrame, var1: str, var2: str) -> Dict[str, Any]:
        """
        Perform chi-square test of independence between two categorical variables.
        
        Args:
            df (pd.DataFrame): The dataframe containing the data
            var1 (str): First categorical variable
            var2 (str): Second categorical variable
            
        Returns:
            Dict[str, Any]: Test results including statistic, p-value, and interpretation
        """
        try:
            # Create contingency table
            contingency_table = pd.crosstab(df[var1], df[var2])
            
            # Perform chi-square test
            chi2_stat, p_value, dof, expected = chi2_contingency(contingency_table)
            
            # Calculate effect size (Cramér's V)
            n = contingency_table.sum().sum()
            cramers_v = np.sqrt(chi2_stat / (n * (min(contingency_table.shape) - 1)))
            
            # Interpret results
            alpha = 0.05
            is_significant = p_value < alpha
            
            # Check assumptions
            expected_df = pd.DataFrame(expected, 
                                     index=contingency_table.index, 
                                     columns=contingency_table.columns)
            assumption_met = (expected_df >= 5).all().all()
            
            results = {
                'chi2_statistic': float(chi2_stat),
                'p_value': float(p_value),
                'degrees_of_freedom': int(dof),
                'cramers_v': float(cramers_v),
                'is_significant': is_significant,
                'assumption_met': assumption_met,
                'expected_frequencies': expected_df.to_dict(),
                'observed_frequencies': contingency_table.to_dict(),
                'interpretation': CrossTabulationAnalyzer._interpret_chi_square(
                    p_value, cramers_v, is_significant, assumption_met
                )
            }
            
            return results
            
        except Exception as e:
            return {'error': str(e)}
    
    @staticmethod
    def _interpret_chi_square(p_value: float, cramers_v: float, 
                            is_significant: bool, assumption_met: bool) -> str:
        """
        Provide interpretation of chi-square test results.
        
        Args:
            p_value (float): P-value from the test
            cramers_v (float): Cramér's V effect size
            is_significant (bool): Whether the result is statistically significant
            assumption_met (bool): Whether test assumptions are met
            
        Returns:
            str: Interpretation text
        """
        interpretation = []
        
        if not assumption_met:
            interpretation.append("⚠️ Warning: Expected frequencies < 5 detected. Results may not be reliable.")
        
        if is_significant:
            interpretation.append(f"✅ The relationship is statistically significant (p = {p_value:.4f}).")
        else:
            interpretation.append(f"❌ No statistically significant relationship found (p = {p_value:.4f}).")
        
        # Effect size interpretation
        if cramers_v < 0.1:
            effect_size = "negligible"
        elif cramers_v < 0.3:
            effect_size = "small"
        elif cramers_v < 0.5:
            effect_size = "medium"
        else:
            effect_size = "large"
        
        interpretation.append(f"📊 Effect size (Cramér's V = {cramers_v:.3f}): {effect_size}")
        
        return " ".join(interpretation)
    
    @staticmethod
    def create_mosaic_plot(df: pd.DataFrame, var1: str, var2: str, 
                          title: Optional[str] = None) -> go.Figure:
        """
        Create a mosaic plot to visualize the relationship between two categorical variables.
        
        Args:
            df (pd.DataFrame): The dataframe containing the data
            var1 (str): First categorical variable (x-axis)
            var2 (str): Second categorical variable (colors)
            title (Optional[str]): Custom title for the plot
            
        Returns:
            go.Figure: Plotly figure object
        """
        if title is None:
            title = f"Mosaic Plot: {var1} vs {var2}"
        
        # Create contingency table with proportions
        contingency_table = pd.crosstab(df[var1], df[var2], normalize='index')
        
        # Create stacked bar chart as mosaic plot approximation
        fig = px.bar(
            contingency_table.T,
            title=title,
            labels={'value': 'Proportion', 'index': var2}
        )
        
        fig.update_layout(
            xaxis_title=var1,
            yaxis_title='Proportion',
            height=500,
            template="plotly_white",
            barmode='stack'
        )
        
        return fig
    
    @staticmethod
    def create_heatmap_contingency(df: pd.DataFrame, var1: str, var2: str, 
                                  normalize: Optional[Literal['index', 'columns', 'all']] = None,
                                  title: Optional[str] = None) -> go.Figure:
        """
        Create a heatmap of the contingency table.
        
        Args:
            df (pd.DataFrame): The dataframe containing the data
            var1 (str): First categorical variable
            var2 (str): Second categorical variable
            normalize (Optional[str]): 'index', 'columns', 'all', or None
            title (Optional[str]): Custom title for the plot
            
        Returns:
            go.Figure: Plotly figure object
        """
        if title is None:
            title = f"Contingency Table Heatmap: {var1} vs {var2}"
        
        # Create contingency table
        if normalize:
            contingency_table = pd.crosstab(df[var1], df[var2], normalize=normalize)
            text_format = '.2%' if normalize else 'd'
        else:
            contingency_table = pd.crosstab(df[var1], df[var2])
            text_format = 'd'
        
        # Create heatmap
        fig = px.imshow(
            contingency_table.values,
            labels=dict(x=var2, y=var1, color="Count" if not normalize else "Proportion"),
            x=contingency_table.columns,
            y=contingency_table.index,
            title=title,
            text_auto=True,
            aspect="auto"
        )
        
        fig.update_layout(
            height=500,
            template="plotly_white"
        )
        
        return fig
    
    @staticmethod
    def create_grouped_bar_chart(df: pd.DataFrame, var1: str, var2: str,
                                title: Optional[str] = None) -> go.Figure:
        """
        Create a grouped bar chart for cross-tabulation.
        
        Args:
            df (pd.DataFrame): The dataframe containing the data
            var1 (str): First categorical variable (x-axis)
            var2 (str): Second categorical variable (grouping)
            title (Optional[str]): Custom title for the plot
            
        Returns:
            go.Figure: Plotly figure object
        """
        if title is None:
            title = f"Grouped Bar Chart: {var1} by {var2}"
        
        # Create contingency table
        contingency_table = pd.crosstab(df[var1], df[var2])
        
        # Create grouped bar chart
        fig = go.Figure()
        
        for col in contingency_table.columns:
            fig.add_trace(go.Bar(
                name=str(col),
                x=contingency_table.index,
                y=contingency_table[col],
                text=contingency_table[col],
                textposition='auto'
            ))
        
        fig.update_layout(
            title=title,
            xaxis_title=var1,
            yaxis_title='Count',
            barmode='group',
            height=500,
            template="plotly_white"
        )
        
        return fig
    
    @staticmethod
    def calculate_association_measures(df: pd.DataFrame, var1: str, var2: str) -> Union[Dict[str, float], Dict[str, str]]:
        """
        Calculate various association measures between two categorical variables.
        
        Args:
            df (pd.DataFrame): The dataframe containing the data
            var1 (str): First categorical variable
            var2 (str): Second categorical variable
            
        Returns:
            Dict[str, float]: Dictionary of association measures
        """
        try:
            # Create contingency table
            contingency_table = pd.crosstab(df[var1], df[var2])
            
            # Chi-square based measures
            chi2_stat, p_value, dof, expected = chi2_contingency(contingency_table)
            n = contingency_table.sum().sum()
            
            # Cramér's V
            cramers_v = np.sqrt(chi2_stat / (n * (min(contingency_table.shape) - 1)))
            
            # Phi coefficient (for 2x2 tables)
            phi = np.sqrt(chi2_stat / n) if contingency_table.shape == (2, 2) else np.nan
            
            # Contingency coefficient
            contingency_coeff = np.sqrt(chi2_stat / (chi2_stat + n))
            
            # Lambda (Goodman and Kruskal's lambda)
            lambda_asymmetric = CrossTabulationAnalyzer._calculate_lambda(contingency_table)
            
            measures = {
                'cramers_v': float(cramers_v),
                'phi_coefficient': float(phi) if not np.isnan(phi) else None,
                'contingency_coefficient': float(contingency_coeff),
                'lambda_symmetric': float(lambda_asymmetric['symmetric']),
                'lambda_var1_given_var2': float(lambda_asymmetric['var1_given_var2']),
                'lambda_var2_given_var1': float(lambda_asymmetric['var2_given_var1'])
            }
            
            return measures
            
        except Exception as e:
            return {'error': str(e)}
    
    @staticmethod
    def _calculate_lambda(contingency_table: pd.DataFrame) -> Dict[str, float]:
        """
        Calculate Goodman and Kruskal's lambda.
        
        Args:
            contingency_table (pd.DataFrame): Contingency table
            
        Returns:
            Dict[str, float]: Lambda measures
        """
        n = contingency_table.sum().sum()
        
        # Row maxima
        row_max = contingency_table.max(axis=1).sum()
        overall_row_max = contingency_table.sum(axis=1).max()
        
        # Column maxima
        col_max = contingency_table.max(axis=0).sum()
        overall_col_max = contingency_table.sum(axis=0).max()
        
        # Lambda calculations
        lambda_var1_given_var2 = (row_max - overall_row_max) / (n - overall_row_max) if n != overall_row_max else 0
        lambda_var2_given_var1 = (col_max - overall_col_max) / (n - overall_col_max) if n != overall_col_max else 0
        lambda_symmetric = (row_max + col_max - overall_row_max - overall_col_max) / (2*n - overall_row_max - overall_col_max) if 2*n != overall_row_max + overall_col_max else 0
        
        return {
            'var1_given_var2': lambda_var1_given_var2,
            'var2_given_var1': lambda_var2_given_var1,
            'symmetric': lambda_symmetric
        }
    
    @staticmethod
    def multi_way_crosstab(df: pd.DataFrame, variables: List[str], 
                          normalize: Optional[Literal['index', 'columns', 'all']] = None) -> pd.DataFrame:
        """
        Create multi-way cross-tabulation for more than two variables.
        
        Args:
            df (pd.DataFrame): The dataframe containing the data
            variables (List[str]): List of categorical variables
            normalize (Optional[str]): Normalization method
            
        Returns:
            pd.DataFrame: Multi-way contingency table
        """
        if len(variables) < 2:
            raise ValueError("Need at least 2 variables for cross-tabulation")
        
        # Create multi-dimensional contingency table
        if len(variables) == 2:
            return pd.crosstab(df[variables[0]], df[variables[1]], normalize=normalize)
        else:
            # For more than 2 variables, create hierarchical index
            return pd.crosstab(
                [df[var] for var in variables[:-1]], 
                df[variables[-1]], 
                normalize=normalize
            )

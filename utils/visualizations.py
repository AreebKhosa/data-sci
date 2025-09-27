import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
import seaborn as sns
import matplotlib.pyplot as plt

class DataVisualizer:
    """
    A class to create various data visualizations using Plotly for interactive charts.
    """
    
    @staticmethod
    def create_histogram(df: pd.DataFrame, column: str, bins: int = 30, title: Optional[str] = None) -> go.Figure:
        """
        Create an interactive histogram for a numerical variable.
        
        Args:
            df (pd.DataFrame): The dataframe containing the data
            column (str): The column to create histogram for
            bins (int): Number of bins for the histogram
            title (Optional[str]): Custom title for the plot
            
        Returns:
            go.Figure: Plotly figure object
        """
        if title is None:
            title = f"Distribution of {column}"
        
        # Remove null values
        data = df[column].dropna()
        
        fig = px.histogram(
            x=data,
            nbins=bins,
            title=title,
            labels={'x': column, 'y': 'Frequency'},
            marginal="box"  # Add box plot on top
        )
        
        # Add statistical annotations
        mean_val = data.mean()
        median_val = data.median()
        
        fig.add_vline(x=mean_val, line_dash="dash", line_color="red", 
                     annotation_text=f"Mean: {mean_val:.2f}")
        fig.add_vline(x=median_val, line_dash="dash", line_color="blue", 
                     annotation_text=f"Median: {median_val:.2f}")
        
        fig.update_layout(
            showlegend=False,
            height=500,
            template="plotly_white"
        )
        
        return fig
    
    @staticmethod
    def create_box_plot(df: pd.DataFrame, column: str, group_by: Optional[str] = None, 
                       title: Optional[str] = None) -> go.Figure:
        """
        Create an interactive box plot for a numerical variable.
        
        Args:
            df (pd.DataFrame): The dataframe containing the data
            column (str): The column to create box plot for
            group_by (Optional[str]): Column to group by (for categorical breakdown)
            title (Optional[str]): Custom title for the plot
            
        Returns:
            go.Figure: Plotly figure object
        """
        if title is None:
            title = f"Box Plot of {column}"
            if group_by:
                title += f" by {group_by}"
        
        if group_by and group_by in df.columns:
            fig = px.box(df, y=column, x=group_by, title=title, points="outliers")
        else:
            fig = px.box(df, y=column, title=title, points="outliers")
        
        fig.update_layout(
            height=500,
            template="plotly_white"
        )
        
        return fig
    
    @staticmethod
    def create_scatter_plot(df: pd.DataFrame, x_col: str, y_col: str, 
                          color_by: Optional[str] = None, size_by: Optional[str] = None,
                          title: Optional[str] = None) -> go.Figure:
        """
        Create an interactive scatter plot.
        
        Args:
            df (pd.DataFrame): The dataframe containing the data
            x_col (str): Column for x-axis
            y_col (str): Column for y-axis
            color_by (Optional[str]): Column to color points by
            size_by (Optional[str]): Column to size points by
            title (Optional[str]): Custom title for the plot
            
        Returns:
            go.Figure: Plotly figure object
        """
        if title is None:
            title = f"{y_col} vs {x_col}"
        
        # Create the scatter plot
        fig = px.scatter(
            df, 
            x=x_col, 
            y=y_col,
            color=color_by,
            size=size_by,
            title=title,
            trendline="ols" if not color_by else None  # Add trendline only if no color grouping
        )
        
        # Calculate and display correlation
        correlation = df[x_col].corr(df[y_col])
        
        fig.add_annotation(
            x=0.02, y=0.98,
            xref="paper", yref="paper",
            text=f"Correlation: {correlation:.3f}",
            showarrow=False,
            bgcolor="white",
            bordercolor="black",
            borderwidth=1
        )
        
        fig.update_layout(
            height=500,
            template="plotly_white"
        )
        
        return fig
    
    @staticmethod
    def create_bar_chart(df: pd.DataFrame, column: str, title: Optional[str] = None,
                        orientation: str = 'v') -> go.Figure:
        """
        Create an interactive bar chart for categorical variables.
        
        Args:
            df (pd.DataFrame): The dataframe containing the data
            column (str): The categorical column to create bar chart for
            title (Optional[str]): Custom title for the plot
            orientation (str): 'v' for vertical, 'h' for horizontal
            
        Returns:
            go.Figure: Plotly figure object
        """
        if title is None:
            title = f"Distribution of {column}"
        
        # Calculate value counts
        value_counts = df[column].value_counts()
        
        if orientation == 'v':
            fig = px.bar(
                x=value_counts.index,
                y=value_counts.values,
                title=title,
                labels={'x': column, 'y': 'Count'}
            )
        else:
            fig = px.bar(
                x=value_counts.values,
                y=value_counts.index,
                title=title,
                labels={'x': 'Count', 'y': column},
                orientation='h'
            )
        
        # Add value annotations on bars
        fig.update_traces(texttemplate='%{y}' if orientation == 'v' else '%{x}', 
                         textposition='outside')
        
        fig.update_layout(
            height=500,
            template="plotly_white"
        )
        
        return fig
    
    @staticmethod
    def create_correlation_heatmap(df: pd.DataFrame, variable_types: Dict[str, str],
                                  title: Optional[str] = None) -> go.Figure:
        """
        Create a correlation heatmap for numerical variables.
        
        Args:
            df (pd.DataFrame): The dataframe containing the data
            variable_types (Dict[str, str]): Variable type mapping
            title (Optional[str]): Custom title for the plot
            
        Returns:
            go.Figure: Plotly figure object
        """
        if title is None:
            title = "Correlation Heatmap"
        
        # Get numerical columns
        numerical_cols = [col for col, dtype in variable_types.items() if dtype == 'numerical']
        
        if len(numerical_cols) < 2:
            # Create empty figure with message
            fig = go.Figure()
            fig.add_annotation(
                x=0.5, y=0.5,
                xref="paper", yref="paper",
                text="Need at least 2 numerical variables for correlation analysis",
                showarrow=False,
                font=dict(size=16)
            )
            fig.update_layout(title=title, height=400)
            return fig
        
        # Calculate correlation matrix
        corr_matrix = df[numerical_cols].corr()
        
        # Create heatmap
        fig = px.imshow(
            corr_matrix,
            text_auto=True,
            aspect="auto",
            title=title,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1
        )
        
        fig.update_layout(
            height=500,
            template="plotly_white"
        )
        
        return fig
    
    @staticmethod
    def create_violin_plot(df: pd.DataFrame, column: str, group_by: Optional[str] = None,
                          title: Optional[str] = None) -> go.Figure:
        """
        Create an interactive violin plot.
        
        Args:
            df (pd.DataFrame): The dataframe containing the data
            column (str): The numerical column to create violin plot for
            group_by (Optional[str]): Column to group by
            title (Optional[str]): Custom title for the plot
            
        Returns:
            go.Figure: Plotly figure object
        """
        if title is None:
            title = f"Violin Plot of {column}"
            if group_by:
                title += f" by {group_by}"
        
        if group_by and group_by in df.columns:
            fig = px.violin(df, y=column, x=group_by, box=True, title=title)
        else:
            fig = px.violin(df, y=column, box=True, title=title)
        
        fig.update_layout(
            height=500,
            template="plotly_white"
        )
        
        return fig
    
    @staticmethod
    def create_pie_chart(df: pd.DataFrame, column: str, title: Optional[str] = None) -> go.Figure:
        """
        Create an interactive pie chart for categorical variables.
        
        Args:
            df (pd.DataFrame): The dataframe containing the data
            column (str): The categorical column to create pie chart for
            title (Optional[str]): Custom title for the plot
            
        Returns:
            go.Figure: Plotly figure object
        """
        if title is None:
            title = f"Distribution of {column}"
        
        # Calculate value counts
        value_counts = df[column].value_counts()
        
        fig = px.pie(
            values=value_counts.values,
            names=value_counts.index,
            title=title
        )
        
        fig.update_traces(textposition='inside', textinfo='percent+label')
        
        fig.update_layout(
            height=500,
            template="plotly_white"
        )
        
        return fig
    
    @staticmethod
    def create_qq_plot(df: pd.DataFrame, column: str, title: Optional[str] = None) -> go.Figure:
        """
        Create a Q-Q plot to assess normality.
        
        Args:
            df (pd.DataFrame): The dataframe containing the data
            column (str): The numerical column to create Q-Q plot for
            title (Optional[str]): Custom title for the plot
            
        Returns:
            go.Figure: Plotly figure object
        """
        if title is None:
            title = f"Q-Q Plot of {column}"
        
        # Remove null values
        data = df[column].dropna()
        
        if len(data) == 0:
            # Create empty figure with message
            fig = go.Figure()
            fig.add_annotation(
                x=0.5, y=0.5,
                xref="paper", yref="paper",
                text="No data available for Q-Q plot",
                showarrow=False,
                font=dict(size=16)
            )
            fig.update_layout(title=title, height=500)
            return fig
        
        # Create Q-Q plot manually using scipy
        from scipy import stats
        
        # Calculate theoretical quantiles (normal distribution)
        theoretical_quantiles = stats.norm.ppf(np.linspace(0.01, 0.99, len(data)))
        
        # Calculate sample quantiles
        sample_quantiles = np.sort(data)
        
        # Create scatter plot
        fig = go.Figure()
        
        # Add scatter points
        fig.add_trace(go.Scatter(
            x=theoretical_quantiles,
            y=sample_quantiles,
            mode='markers',
            name='Sample vs Theoretical Quantiles',
            marker=dict(color='blue', size=6)
        ))
        
        # Add reference line (y=x)
        min_val = min(theoretical_quantiles.min(), sample_quantiles.min())
        max_val = max(theoretical_quantiles.max(), sample_quantiles.max())
        fig.add_trace(go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode='lines',
            name='Perfect Normal',
            line=dict(color='red', dash='dash')
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Theoretical Quantiles',
            yaxis_title='Sample Quantiles',
            height=500,
            template="plotly_white",
            showlegend=True
        )
        
        return fig
    
    @staticmethod
    def create_multi_histogram(df: pd.DataFrame, columns: List[str], 
                              title: Optional[str] = None) -> go.Figure:
        """
        Create multiple histograms in subplots.
        
        Args:
            df (pd.DataFrame): The dataframe containing the data
            columns (List[str]): List of columns to create histograms for
            title (Optional[str]): Custom title for the plot
            
        Returns:
            go.Figure: Plotly figure object
        """
        if title is None:
            title = "Distribution of Multiple Variables"
        
        # Calculate number of rows and columns for subplots
        n_cols = min(3, len(columns))
        n_rows = (len(columns) + n_cols - 1) // n_cols
        
        # Create subplots
        fig = make_subplots(
            rows=n_rows, 
            cols=n_cols,
            subplot_titles=columns,
            vertical_spacing=0.1
        )
        
        for i, column in enumerate(columns):
            row = (i // n_cols) + 1
            col = (i % n_cols) + 1
            
            data = df[column].dropna()
            
            fig.add_trace(
                go.Histogram(x=data, name=column, showlegend=False),
                row=row, col=col
            )
        
        fig.update_layout(
            title=title,
            height=300 * n_rows,
            template="plotly_white"
        )
        
        return fig

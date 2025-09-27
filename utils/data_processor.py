import pandas as pd
import numpy as np
from typing import Dict, List, Any

class DataProcessor:
    """
    A class to handle data processing operations including type detection,
    cleaning, and preparation for statistical analysis.
    """
    
    def __init__(self):
        self.data = None
        self.variable_types = {}
    
    def process_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Process the uploaded dataframe by cleaning and preparing it for analysis.
        
        Args:
            df (pd.DataFrame): Raw dataframe from CSV upload
            
        Returns:
            pd.DataFrame: Processed dataframe ready for analysis
        """
        # Make a copy to avoid modifying original data
        processed_df = df.copy()
        
        # Basic cleaning
        processed_df = self._clean_data(processed_df)
        
        # Store processed data
        self.data = processed_df
        
        return processed_df
    
    def _clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Perform basic data cleaning operations.
        
        Args:
            df (pd.DataFrame): Dataframe to clean
            
        Returns:
            pd.DataFrame: Cleaned dataframe
        """
        # Remove completely empty rows and columns
        df = df.dropna(how='all').dropna(axis=1, how='all')
        
        # Strip whitespace from string columns
        string_columns = df.select_dtypes(include=['object']).columns
        for col in string_columns:
            df[col] = df[col].astype(str).str.strip()
        
        # Replace empty strings with NaN
        df = df.replace('', np.nan)
        
        # Convert numeric strings to actual numbers where possible
        for col in df.columns:
            if df[col].dtype == 'object':
                # Try to convert to numeric
                numeric_series = pd.to_numeric(df[col], errors='coerce')
                # If more than 50% of non-null values are numeric, convert the column
                if numeric_series.notna().sum() / df[col].notna().sum() > 0.5:
                    df[col] = numeric_series
        
        return df
    
    def detect_variable_types(self, df: pd.DataFrame) -> Dict[str, str]:
        """
        Automatically detect variable types (numerical, categorical, ordinal).
        
        Args:
            df (pd.DataFrame): Dataframe to analyze
            
        Returns:
            Dict[str, str]: Dictionary mapping column names to variable types
        """
        variable_types = {}
        
        for column in df.columns:
            var_type = self._classify_variable(df[column])
            variable_types[column] = var_type
        
        self.variable_types = variable_types
        return variable_types
    
    def _classify_variable(self, series: pd.Series) -> str:
        """
        Classify a single variable into numerical, categorical, or ordinal.
        
        Args:
            series (pd.Series): The series to classify
            
        Returns:
            str: Variable type ('numerical', 'categorical', or 'ordinal')
        """
        # Remove null values for analysis
        non_null_series = series.dropna()
        
        if len(non_null_series) == 0:
            return 'categorical'  # Default for empty series
        
        # Check if it's numeric
        if pd.api.types.is_numeric_dtype(series):
            # Check if it might be ordinal (small number of unique integer values)
            unique_values = non_null_series.unique()
            if (len(unique_values) <= 10 and 
                all(isinstance(x, (int, np.integer)) for x in unique_values if pd.notna(x))):
                # Could be ordinal, but default to numerical for now
                return 'numerical'
            return 'numerical'
        
        # For non-numeric data
        unique_values = non_null_series.unique()
        unique_count = len(unique_values)
        
        # Check for ordinal patterns
        ordinal_patterns = [
            ['low', 'medium', 'high'],
            ['poor', 'fair', 'good', 'excellent'],
            ['strongly disagree', 'disagree', 'neutral', 'agree', 'strongly agree'],
            ['never', 'rarely', 'sometimes', 'often', 'always'],
            ['small', 'medium', 'large'],
            ['bad', 'good', 'very good', 'excellent']
        ]
        
        # Convert to lowercase for comparison
        lower_values = [str(val).lower() for val in unique_values if pd.notna(val)]
        
        for pattern in ordinal_patterns:
            if any(all(p in lower_values for p in pattern[:i+2]) for i in range(len(pattern)-1)):
                return 'ordinal'
        
        # Check if it looks like ordinal (numbers as strings or ratings)
        if all(str(val).isdigit() for val in unique_values if pd.notna(val)) and unique_count <= 10:
            return 'ordinal'
        
        # Default to categorical
        return 'categorical'
    
    def get_numerical_columns(self) -> List[str]:
        """Get list of numerical columns."""
        return [col for col, dtype in self.variable_types.items() if dtype == 'numerical']
    
    def get_categorical_columns(self) -> List[str]:
        """Get list of categorical columns."""
        return [col for col, dtype in self.variable_types.items() if dtype == 'categorical']
    
    def get_ordinal_columns(self) -> List[str]:
        """Get list of ordinal columns."""
        return [col for col, dtype in self.variable_types.items() if dtype == 'ordinal']
    
    def filter_data(self, df: pd.DataFrame, filters: Dict[str, Any]) -> pd.DataFrame:
        """
        Apply filters to the dataframe.
        
        Args:
            df (pd.DataFrame): Dataframe to filter
            filters (Dict[str, Any]): Dictionary of filters to apply
            
        Returns:
            pd.DataFrame: Filtered dataframe
        """
        filtered_df = df.copy()
        
        for column, filter_value in filters.items():
            if column in df.columns and filter_value is not None:
                if isinstance(filter_value, (list, tuple)):
                    # Multiple values (for categorical)
                    filtered_df = filtered_df[filtered_df[column].isin(filter_value)]
                elif isinstance(filter_value, dict) and 'min' in filter_value and 'max' in filter_value:
                    # Range filter (for numerical)
                    filtered_df = filtered_df[
                        (filtered_df[column] >= filter_value['min']) & 
                        (filtered_df[column] <= filter_value['max'])
                    ]
                else:
                    # Single value
                    filtered_df = filtered_df[filtered_df[column] == filter_value]
        
        return filtered_df
    
    def get_data_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get a summary of the dataframe.
        
        Args:
            df (pd.DataFrame): Dataframe to summarize
            
        Returns:
            Dict[str, Any]: Summary statistics
        """
        summary = {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'missing_values': df.isnull().sum().sum(),
            'memory_usage': df.memory_usage(deep=True).sum(),
            'numerical_columns': len(self.get_numerical_columns()),
            'categorical_columns': len(self.get_categorical_columns()),
            'ordinal_columns': len(self.get_ordinal_columns())
        }
        
        return summary

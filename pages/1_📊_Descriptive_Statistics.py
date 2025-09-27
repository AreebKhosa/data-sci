import streamlit as st
import pandas as pd
import numpy as np
from utils.statistics_calculator import StatisticsCalculator
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io

st.set_page_config(
    page_title="Descriptive Statistics",
    page_icon="📊",
    layout="wide"
)

def main():
    st.title("📊 Descriptive Statistics")
    st.markdown("---")
    
    # Check if data is loaded
    if 'data' not in st.session_state or st.session_state.data is None:
        st.error("❌ No data loaded. Please upload a CSV file on the main page first.")
        if st.button("← Go to Main Page"):
            st.switch_page("app.py")
        return
    
    df = st.session_state.data
    variable_types = st.session_state.variable_types
    
    # Sidebar for controls
    with st.sidebar:
        st.markdown("### 🔧 Analysis Options")
        
        # Variable selection
        all_variables = list(df.columns)
        selected_variables = st.multiselect(
            "Select variables to analyze:",
            all_variables,
            default=all_variables[:10] if len(all_variables) > 10 else all_variables
        )
        
        # Filter options
        st.markdown("### 🔍 Data Filters")
        
        # Categorical filters
        categorical_cols = [col for col, dtype in variable_types.items() if dtype in ['categorical', 'ordinal']]
        filters = {}
        
        for col in categorical_cols[:5]:  # Limit to first 5 categorical variables
            unique_values = df[col].dropna().unique()
            if len(unique_values) <= 20:  # Only show filter if reasonable number of categories
                selected_values = st.multiselect(
                    f"Filter by {col}:",
                    unique_values,
                    default=unique_values
                )
                if len(selected_values) > 0 and len(selected_values) < len(unique_values):
                    filters[col] = selected_values
        
        # Apply filters
        filtered_df = df.copy()
        for col, values in filters.items():
            filtered_df = filtered_df[filtered_df[col].isin(values)]
        
        st.metric("Filtered Rows", len(filtered_df))
        
        # Download options
        st.markdown("### 💾 Download")
        
    # Main content
    if len(selected_variables) == 0:
        st.warning("⚠️ Please select at least one variable to analyze.")
        return
    
    # Calculate descriptive statistics
    with st.spinner("Calculating descriptive statistics..."):
        # Filter data to selected variables
        analysis_df = filtered_df[selected_variables]
        analysis_variable_types = {var: variable_types[var] for var in selected_variables if var in variable_types}
        
        # Calculate statistics
        stats_results = StatisticsCalculator.descriptive_statistics(analysis_df, analysis_variable_types)
    
    # Display results
    st.markdown("### 📈 Statistical Summary")
    
    # Create tabs for different variable types
    tab_names = []
    if 'numerical' in stats_results:
        tab_names.append("🔢 Numerical Variables")
    if 'categorical' in stats_results:
        tab_names.append("📋 Categorical Variables")
    if 'ordinal' in stats_results:
        tab_names.append("📊 Ordinal Variables")
    
    if tab_names:
        tabs = st.tabs(tab_names)
        tab_index = 0
        
        # Numerical variables tab
        if 'numerical' in stats_results:
            with tabs[tab_index]:
                display_numerical_statistics(stats_results['numerical'], analysis_df, analysis_variable_types)
            tab_index += 1
        
        # Categorical variables tab
        if 'categorical' in stats_results:
            with tabs[tab_index]:
                display_categorical_statistics(stats_results['categorical'], analysis_df)
            tab_index += 1
        
        # Ordinal variables tab
        if 'ordinal' in stats_results:
            with tabs[tab_index]:
                display_ordinal_statistics(stats_results['ordinal'], analysis_df)
    
    # Additional analyses
    st.markdown("---")
    st.markdown("### 🔬 Additional Analyses")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("📊 Correlation Analysis", use_container_width=True):
            show_correlation_analysis(analysis_df, analysis_variable_types)
    
    with col2:
        if st.button("📈 Normality Tests", use_container_width=True):
            show_normality_tests(analysis_df, analysis_variable_types)
    
    # Download section
    st.markdown("---")
    st.markdown("### 💾 Download Results")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Download descriptive statistics
        if st.button("📊 Download Statistics Summary", use_container_width=True):
            stats_summary = create_statistics_summary(stats_results)
            csv_buffer = io.StringIO()
            stats_summary.to_csv(csv_buffer, index=True)
            st.download_button(
                label="💾 Download CSV",
                data=csv_buffer.getvalue(),
                file_name="descriptive_statistics.csv",
                mime="text/csv"
            )
    
    with col2:
        # Download filtered data
        if st.button("📁 Download Filtered Data", use_container_width=True):
            csv_buffer = io.StringIO()
            analysis_df.to_csv(csv_buffer, index=False)
            st.download_button(
                label="💾 Download CSV",
                data=csv_buffer.getvalue(),
                file_name="filtered_data.csv",
                mime="text/csv"
            )

def display_numerical_statistics(numerical_stats, df, variable_types):
    """Display statistics for numerical variables."""
    st.markdown("#### Summary Statistics for Numerical Variables")
    
    if not numerical_stats:
        st.info("No numerical variables found in the selected data.")
        return
    
    # Create summary table
    summary_data = []
    for var, stats in numerical_stats.items():
        if 'error' not in stats:
            summary_data.append({
                'Variable': var,
                'Count': stats.get('count', 'N/A'),
                'Missing': stats.get('missing', 'N/A'),
                'Mean': f"{stats.get('mean', 0):.3f}",
                'Median': f"{stats.get('median', 0):.3f}",
                'Std Dev': f"{stats.get('std', 0):.3f}",
                'Min': f"{stats.get('min', 0):.3f}",
                'Max': f"{stats.get('max', 0):.3f}",
                'Skewness': f"{stats.get('skewness', 0):.3f}",
                'Kurtosis': f"{stats.get('kurtosis', 0):.3f}"
            })
    
    if summary_data:
        summary_df = pd.DataFrame(summary_data)
        st.dataframe(summary_df, use_container_width=True)
        
        # Detailed statistics for each variable
        st.markdown("#### Detailed Statistics")
        
        for var, stats in numerical_stats.items():
            if 'error' not in stats:
                with st.expander(f"📊 {var} - Detailed Statistics"):
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.markdown("**Central Tendency**")
                        st.metric("Mean", f"{stats.get('mean', 0):.3f}")
                        st.metric("Median", f"{stats.get('median', 0):.3f}")
                        st.metric("Mode", f"{stats.get('mode', 0):.3f}")
                    
                    with col2:
                        st.markdown("**Dispersion**")
                        st.metric("Standard Deviation", f"{stats.get('std', 0):.3f}")
                        st.metric("Variance", f"{stats.get('variance', 0):.3f}")
                        st.metric("Range", f"{stats.get('range', 0):.3f}")
                        st.metric("IQR", f"{stats.get('iqr', 0):.3f}")
                    
                    with col3:
                        st.markdown("**Shape & Distribution**")
                        st.metric("Skewness", f"{stats.get('skewness', 0):.3f}")
                        st.metric("Kurtosis", f"{stats.get('kurtosis', 0):.3f}")
                        if 'is_normal' in stats:
                            normality = "✅ Yes" if stats['is_normal'] else "❌ No"
                            st.metric("Normal Distribution", normality)
                    
                    # Confidence interval
                    if 'ci_lower' in stats and 'ci_upper' in stats:
                        st.markdown(f"**95% Confidence Interval for Mean:** [{stats['ci_lower']:.3f}, {stats['ci_upper']:.3f}]")

def display_categorical_statistics(categorical_stats, df):
    """Display statistics for categorical variables."""
    st.markdown("#### Summary Statistics for Categorical Variables")
    
    if not categorical_stats:
        st.info("No categorical variables found in the selected data.")
        return
    
    # Create summary table
    summary_data = []
    for var, stats in categorical_stats.items():
        if 'error' not in stats:
            summary_data.append({
                'Variable': var,
                'Count': stats.get('count', 'N/A'),
                'Missing': stats.get('missing', 'N/A'),
                'Unique Values': stats.get('unique_values', 'N/A'),
                'Mode': str(stats.get('mode', 'N/A')),
                'Mode Frequency': stats.get('mode_frequency', 'N/A'),
                'Mode %': f"{stats.get('mode_proportion', 0) * 100:.1f}%"
            })
    
    if summary_data:
        summary_df = pd.DataFrame(summary_data)
        st.dataframe(summary_df, use_container_width=True)
        
        # Detailed frequency tables
        st.markdown("#### Frequency Tables")
        
        for var, stats in categorical_stats.items():
            if 'error' not in stats and 'value_counts' in stats:
                with st.expander(f"📋 {var} - Frequency Distribution"):
                    # Create frequency table
                    freq_data = []
                    for value, count in stats['value_counts'].items():
                        proportion = stats['proportions'].get(value, 0)
                        freq_data.append({
                            'Value': str(value),
                            'Frequency': count,
                            'Percentage': f"{proportion * 100:.2f}%"
                        })
                    
                    freq_df = pd.DataFrame(freq_data)
                    st.dataframe(freq_df, use_container_width=True)
                    
                    # Show entropy measure
                    if 'entropy' in stats:
                        st.metric("Information Entropy", f"{stats['entropy']:.3f}")

def display_ordinal_statistics(ordinal_stats, df):
    """Display statistics for ordinal variables."""
    st.markdown("#### Summary Statistics for Ordinal Variables")
    
    if not ordinal_stats:
        st.info("No ordinal variables found in the selected data.")
        return
    
    # Create summary table
    summary_data = []
    for var, stats in ordinal_stats.items():
        if 'error' not in stats:
            summary_data.append({
                'Variable': var,
                'Count': stats.get('count', 'N/A'),
                'Missing': stats.get('missing', 'N/A'),
                'Unique Values': stats.get('unique_values', 'N/A'),
                'Mode': str(stats.get('mode', 'N/A')),
                'Median': stats.get('median', 'N/A') if 'median' in stats else 'N/A'
            })
    
    if summary_data:
        summary_df = pd.DataFrame(summary_data)
        st.dataframe(summary_df, use_container_width=True)
        
        # Detailed distributions
        st.markdown("#### Distribution Tables")
        
        for var, stats in ordinal_stats.items():
            if 'error' not in stats and 'value_counts' in stats:
                with st.expander(f"📊 {var} - Distribution"):
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Frequency table
                        freq_data = []
                        for value, count in stats['value_counts'].items():
                            proportion = stats['proportions'].get(value, 0)
                            freq_data.append({
                                'Value': str(value),
                                'Frequency': count,
                                'Percentage': f"{proportion * 100:.2f}%"
                            })
                        
                        freq_df = pd.DataFrame(freq_data)
                        st.dataframe(freq_df, use_container_width=True)
                    
                    with col2:
                        # Additional statistics if available
                        if 'median' in stats:
                            st.metric("Median", str(stats['median']))
                        if 'q1' in stats:
                            st.metric("Q1", str(stats['q1']))
                        if 'q3' in stats:
                            st.metric("Q3", str(stats['q3']))

def show_correlation_analysis(df, variable_types):
    """Show correlation analysis results."""
    st.markdown("#### 🔗 Correlation Analysis")
    
    correlation_results = StatisticsCalculator.correlation_analysis(df, variable_types)
    
    if 'error' in correlation_results:
        st.error(f"Error in correlation analysis: {correlation_results['error']}")
        return
    
    # Display correlation matrix
    if 'pearson' in correlation_results:
        st.markdown("**Pearson Correlation Matrix**")
        corr_df = pd.DataFrame(correlation_results['pearson'])
        st.dataframe(corr_df.style.background_gradient(cmap='RdBu_r', center=0), use_container_width=True)
        
        # Significance testing
        if 'p_values' in correlation_results:
            st.markdown("**Statistical Significance (p-values)**")
            p_values_df = pd.DataFrame(correlation_results['p_values'])
            st.dataframe(p_values_df.style.apply(lambda x: ['background-color: lightgreen' if v < 0.05 else '' for v in x]), use_container_width=True)
            st.caption("Green cells indicate significant correlations (p < 0.05)")

def show_normality_tests(df, variable_types):
    """Show normality test results."""
    st.markdown("#### 📊 Normality Tests")
    
    normality_results = StatisticsCalculator.normality_tests(df, variable_types)
    
    if not normality_results:
        st.info("No numerical variables available for normality testing.")
        return
    
    # Create summary table
    summary_data = []
    for var, tests in normality_results.items():
        if 'error' not in tests:
            summary_data.append({
                'Variable': var,
                'Shapiro-Wilk p-value': f"{tests.get('shapiro_p_value', 0):.4f}",
                'K-S p-value': f"{tests.get('ks_p_value', 0):.4f}",
                'Normal (Shapiro)': "✅ Yes" if tests.get('is_normal_shapiro', False) else "❌ No",
                'Normal (K-S)': "✅ Yes" if tests.get('is_normal_ks', False) else "❌ No"
            })
    
    if summary_data:
        summary_df = pd.DataFrame(summary_data)
        st.dataframe(summary_df, use_container_width=True)
        st.caption("Variables are considered normally distributed if p-value > 0.05")

def create_statistics_summary(stats_results):
    """Create a comprehensive statistics summary for download."""
    summary_data = []
    
    # Process numerical variables
    if 'numerical' in stats_results:
        for var, stats in stats_results['numerical'].items():
            if 'error' not in stats:
                row = {
                    'Variable': var,
                    'Type': 'Numerical',
                    'Count': stats.get('count', ''),
                    'Missing': stats.get('missing', ''),
                    'Mean': stats.get('mean', ''),
                    'Median': stats.get('median', ''),
                    'Mode': stats.get('mode', ''),
                    'Std_Dev': stats.get('std', ''),
                    'Variance': stats.get('variance', ''),
                    'Min': stats.get('min', ''),
                    'Max': stats.get('max', ''),
                    'Q1': stats.get('q1', ''),
                    'Q3': stats.get('q3', ''),
                    'IQR': stats.get('iqr', ''),
                    'Skewness': stats.get('skewness', ''),
                    'Kurtosis': stats.get('kurtosis', ''),
                    'Is_Normal': stats.get('is_normal', '')
                }
                summary_data.append(row)
    
    # Process categorical variables
    if 'categorical' in stats_results:
        for var, stats in stats_results['categorical'].items():
            if 'error' not in stats:
                row = {
                    'Variable': var,
                    'Type': 'Categorical',
                    'Count': stats.get('count', ''),
                    'Missing': stats.get('missing', ''),
                    'Unique_Values': stats.get('unique_values', ''),
                    'Mode': stats.get('mode', ''),
                    'Mode_Frequency': stats.get('mode_frequency', ''),
                    'Mode_Proportion': stats.get('mode_proportion', ''),
                    'Entropy': stats.get('entropy', '')
                }
                summary_data.append(row)
    
    # Process ordinal variables
    if 'ordinal' in stats_results:
        for var, stats in stats_results['ordinal'].items():
            if 'error' not in stats:
                row = {
                    'Variable': var,
                    'Type': 'Ordinal',
                    'Count': stats.get('count', ''),
                    'Missing': stats.get('missing', ''),
                    'Unique_Values': stats.get('unique_values', ''),
                    'Mode': stats.get('mode', ''),
                    'Median': stats.get('median', ''),
                    'Q1': stats.get('q1', ''),
                    'Q3': stats.get('q3', '')
                }
                summary_data.append(row)
    
    return pd.DataFrame(summary_data)

if __name__ == "__main__":
    main()

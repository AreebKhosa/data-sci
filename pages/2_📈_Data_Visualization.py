import streamlit as st
import pandas as pd
import numpy as np
from utils.visualizations import DataVisualizer
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff

st.set_page_config(
    page_title="Data Visualization",
    page_icon="📈",
    layout="wide"
)

def main():
    st.title("📈 Data Visualization")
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
        st.markdown("### 🎨 Visualization Options")
        
        # Chart type selection
        chart_type = st.selectbox(
            "Select Chart Type:",
            [
                "📊 Histogram",
                "📦 Box Plot", 
                "🔗 Scatter Plot",
                "📋 Bar Chart",
                "🥧 Pie Chart",
                "🎵 Violin Plot",
                "🔥 Correlation Heatmap",
                "📈 Q-Q Plot",
                "📊 Multiple Histograms"
            ]
        )
        
        # Get variable lists by type
        numerical_vars = [col for col, dtype in variable_types.items() if dtype == 'numerical']
        categorical_vars = [col for col, dtype in variable_types.items() if dtype in ['categorical', 'ordinal']]
        all_vars = list(df.columns)
        
        st.markdown("### 🔧 Chart Configuration")
        
        # Variable selection based on chart type
        if chart_type in ["📊 Histogram", "📦 Box Plot", "🎵 Violin Plot", "📈 Q-Q Plot"]:
            if not numerical_vars:
                st.error("No numerical variables available for this chart type.")
                return
            
            selected_var = st.selectbox("Select Variable:", numerical_vars)
            
            # Optional grouping variable for box plot and violin plot
            if chart_type in ["📦 Box Plot", "🎵 Violin Plot"]:
                group_var = st.selectbox(
                    "Group by (optional):", 
                    [None] + categorical_vars,
                    index=0
                )
            else:
                group_var = None
                
        elif chart_type == "🔗 Scatter Plot":
            if len(numerical_vars) < 2:
                st.error("Need at least 2 numerical variables for scatter plot.")
                return
            
            x_var = st.selectbox("X-axis Variable:", numerical_vars)
            y_var = st.selectbox("Y-axis Variable:", [var for var in numerical_vars if var != x_var])
            color_var = st.selectbox("Color by (optional):", [None] + categorical_vars, index=0)
            size_var = st.selectbox("Size by (optional):", [None] + numerical_vars, index=0)
            
        elif chart_type in ["📋 Bar Chart", "🥧 Pie Chart"]:
            if not categorical_vars:
                st.error("No categorical variables available for this chart type.")
                return
            
            selected_var = st.selectbox("Select Variable:", categorical_vars)
            
        elif chart_type == "🔥 Correlation Heatmap":
            if len(numerical_vars) < 2:
                st.error("Need at least 2 numerical variables for correlation heatmap.")
                return
            
            selected_vars = st.multiselect(
                "Select Variables:",
                numerical_vars,
                default=numerical_vars[:10] if len(numerical_vars) > 10 else numerical_vars
            )
            
        elif chart_type == "📊 Multiple Histograms":
            if not numerical_vars:
                st.error("No numerical variables available for histograms.")
                return
            
            selected_vars = st.multiselect(
                "Select Variables:",
                numerical_vars,
                default=numerical_vars[:6] if len(numerical_vars) > 6 else numerical_vars
            )
        
        # Additional options
        st.markdown("### ⚙️ Additional Options")
        
        # Chart customization
        chart_title = st.text_input("Custom Title (optional):", "")
        chart_height = st.slider("Chart Height:", 400, 800, 500)
        
        # Data filtering
        st.markdown("### 🔍 Data Filters")
        apply_filters = st.checkbox("Apply Filters")
        
        filtered_df = df.copy()
        
        if apply_filters:
            # Categorical filters
            for col in categorical_vars[:3]:  # Limit to first 3 categorical variables
                unique_values = df[col].dropna().unique()
                if len(unique_values) <= 20:  # Only show filter if reasonable number of categories
                    selected_values = st.multiselect(
                        f"Filter by {col}:",
                        unique_values,
                        default=unique_values
                    )
                    if len(selected_values) > 0 and len(selected_values) < len(unique_values):
                        filtered_df = filtered_df[filtered_df[col].isin(selected_values)]
            
            # Numerical filters
            for col in numerical_vars[:2]:  # Limit to first 2 numerical variables
                min_val, max_val = float(df[col].min()), float(df[col].max())
                selected_range = st.slider(
                    f"Filter {col} range:",
                    min_val, max_val, (min_val, max_val)
                )
                filtered_df = filtered_df[
                    (filtered_df[col] >= selected_range[0]) & 
                    (filtered_df[col] <= selected_range[1])
                ]
            
            st.metric("Filtered Rows", len(filtered_df))
    
    # Main content area
    if len(filtered_df) == 0:
        st.error("❌ No data remaining after filtering. Please adjust your filters.")
        return
    
    # Generate visualization based on selection
    try:
        if chart_type == "📊 Histogram":
            fig = DataVisualizer.create_histogram(
                filtered_df, 
                selected_var, 
                title=chart_title if chart_title else None
            )
            fig.update_layout(height=chart_height)
            st.plotly_chart(fig, use_container_width=True)
            
            # Show summary statistics
            show_variable_summary(filtered_df, selected_var, variable_types[selected_var])
            
        elif chart_type == "📦 Box Plot":
            fig = DataVisualizer.create_box_plot(
                filtered_df, 
                selected_var, 
                group_by=group_var,
                title=chart_title if chart_title else None
            )
            fig.update_layout(height=chart_height)
            st.plotly_chart(fig, use_container_width=True)
            
            # Show summary statistics
            show_variable_summary(filtered_df, selected_var, variable_types[selected_var])
            
        elif chart_type == "🔗 Scatter Plot":
            fig = DataVisualizer.create_scatter_plot(
                filtered_df, 
                x_var, 
                y_var, 
                color_by=color_var,
                size_by=size_var,
                title=chart_title if chart_title else None
            )
            fig.update_layout(height=chart_height)
            st.plotly_chart(fig, use_container_width=True)
            
            # Show correlation coefficient
            correlation = filtered_df[x_var].corr(filtered_df[y_var])
            st.metric("Correlation Coefficient", f"{correlation:.4f}")
            
        elif chart_type == "📋 Bar Chart":
            fig = DataVisualizer.create_bar_chart(
                filtered_df, 
                selected_var,
                title=chart_title if chart_title else None
            )
            fig.update_layout(height=chart_height)
            st.plotly_chart(fig, use_container_width=True)
            
            # Show frequency table
            show_frequency_table(filtered_df, selected_var)
            
        elif chart_type == "🥧 Pie Chart":
            fig = DataVisualizer.create_pie_chart(
                filtered_df, 
                selected_var,
                title=chart_title if chart_title else None
            )
            fig.update_layout(height=chart_height)
            st.plotly_chart(fig, use_container_width=True)
            
            # Show frequency table
            show_frequency_table(filtered_df, selected_var)
            
        elif chart_type == "🎵 Violin Plot":
            fig = DataVisualizer.create_violin_plot(
                filtered_df, 
                selected_var, 
                group_by=group_var,
                title=chart_title if chart_title else None
            )
            fig.update_layout(height=chart_height)
            st.plotly_chart(fig, use_container_width=True)
            
            # Show summary statistics
            show_variable_summary(filtered_df, selected_var, variable_types[selected_var])
            
        elif chart_type == "🔥 Correlation Heatmap":
            if not selected_vars or len(selected_vars) < 2:
                st.warning("⚠️ Please select at least 2 variables for correlation heatmap.")
            else:
                selected_types = {var: variable_types[var] for var in selected_vars}
                fig = DataVisualizer.create_correlation_heatmap(
                    filtered_df, 
                    selected_types,
                    title=chart_title if chart_title else None
                )
                fig.update_layout(height=chart_height)
                st.plotly_chart(fig, use_container_width=True)
                
                # Show correlation table
                show_correlation_table(filtered_df, selected_vars)
                
        elif chart_type == "📈 Q-Q Plot":
            fig = DataVisualizer.create_qq_plot(
                filtered_df, 
                selected_var,
                title=chart_title if chart_title else None
            )
            fig.update_layout(height=chart_height)
            st.plotly_chart(fig, use_container_width=True)
            
            # Show normality information
            show_normality_info(filtered_df, selected_var)
            
        elif chart_type == "📊 Multiple Histograms":
            if not selected_vars:
                st.warning("⚠️ Please select variables for multiple histograms.")
            else:
                fig = DataVisualizer.create_multi_histogram(
                    filtered_df, 
                    selected_vars,
                    title=chart_title if chart_title else None
                )
                fig.update_layout(height=chart_height)
                st.plotly_chart(fig, use_container_width=True)
                
                # Show summary for all variables
                show_multiple_variable_summary(filtered_df, selected_vars, variable_types)
        
    except Exception as e:
        st.error(f"❌ Error creating visualization: {str(e)}")
    
    # Additional insights
    st.markdown("---")
    st.markdown("### 💡 Quick Insights")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🔍 Data Overview", use_container_width=True):
            show_data_overview(filtered_df, variable_types)
    
    with col2:
        if st.button("📊 Generate Report", use_container_width=True):
            generate_visualization_report(filtered_df, variable_types)

def show_variable_summary(df, variable, var_type):
    """Show summary statistics for a variable."""
    st.markdown(f"#### 📊 Summary Statistics for {variable}")
    
    if var_type == 'numerical':
        col1, col2, col3, col4 = st.columns(4)
        series = df[variable].dropna()
        
        with col1:
            st.metric("Count", len(series))
            st.metric("Mean", f"{series.mean():.3f}")
        with col2:
            st.metric("Missing", df[variable].isnull().sum())
            st.metric("Median", f"{series.median():.3f}")
        with col3:
            st.metric("Std Dev", f"{series.std():.3f}")
            st.metric("Min", f"{series.min():.3f}")
        with col4:
            st.metric("Range", f"{series.max() - series.min():.3f}")
            st.metric("Max", f"{series.max():.3f}")

def show_frequency_table(df, variable):
    """Show frequency table for categorical variable."""
    st.markdown(f"#### 📋 Frequency Table for {variable}")
    
    freq_table = df[variable].value_counts().reset_index()
    freq_table.columns = [variable, 'Frequency']
    freq_table['Percentage'] = (freq_table['Frequency'] / freq_table['Frequency'].sum() * 100).round(2)
    
    st.dataframe(freq_table, use_container_width=True)

def show_correlation_table(df, variables):
    """Show correlation matrix for selected variables."""
    st.markdown("#### 🔗 Correlation Matrix")
    
    corr_matrix = df[variables].corr()
    st.dataframe(corr_matrix.style.background_gradient(cmap='RdBu_r', center=0), use_container_width=True)

def show_normality_info(df, variable):
    """Show normality test information."""
    st.markdown(f"#### 📈 Normality Assessment for {variable}")
    
    from scipy import stats
    
    series = df[variable].dropna()
    
    if len(series) >= 3:
        # Shapiro-Wilk test
        shapiro_stat, shapiro_p = stats.shapiro(series[:5000])  # Limit for large datasets
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Shapiro-Wilk Statistic", f"{shapiro_stat:.4f}")
        with col2:
            st.metric("P-value", f"{shapiro_p:.4f}")
        
        if shapiro_p > 0.05:
            st.success("✅ Data appears to be normally distributed (p > 0.05)")
        else:
            st.warning("⚠️ Data does not appear to be normally distributed (p ≤ 0.05)")
    else:
        st.info("Not enough data points for normality testing (need at least 3).")

def show_multiple_variable_summary(df, variables, variable_types):
    """Show summary for multiple variables."""
    st.markdown("#### 📊 Summary Statistics")
    
    summary_data = []
    for var in variables:
        if variable_types[var] == 'numerical':
            series = df[var].dropna()
            summary_data.append({
                'Variable': var,
                'Count': len(series),
                'Missing': df[var].isnull().sum(),
                'Mean': f"{series.mean():.3f}",
                'Std Dev': f"{series.std():.3f}",
                'Min': f"{series.min():.3f}",
                'Max': f"{series.max():.3f}"
            })
    
    if summary_data:
        summary_df = pd.DataFrame(summary_data)
        st.dataframe(summary_df, use_container_width=True)

def show_data_overview(df, variable_types):
    """Show general data overview."""
    st.markdown("#### 🔍 Data Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Rows", len(df))
    with col2:
        st.metric("Total Columns", len(df.columns))
    with col3:
        st.metric("Missing Values", df.isnull().sum().sum())
    with col4:
        numeric_cols = len([col for col, dtype in variable_types.items() if dtype == 'numerical'])
        st.metric("Numeric Variables", numeric_cols)
    
    # Variable type breakdown
    st.markdown("**Variable Types:**")
    type_counts = pd.Series(variable_types).value_counts()
    for var_type, count in type_counts.items():
        st.write(f"• {var_type.title()}: {count} variables")

def generate_visualization_report(df, variable_types):
    """Generate a comprehensive visualization report."""
    st.markdown("#### 📊 Visualization Report")
    
    numerical_vars = [col for col, dtype in variable_types.items() if dtype == 'numerical']
    categorical_vars = [col for col, dtype in variable_types.items() if dtype in ['categorical', 'ordinal']]
    
    st.markdown("**Recommended Visualizations:**")
    
    # For numerical variables
    if numerical_vars:
        st.markdown("**Numerical Variables:**")
        for var in numerical_vars[:5]:  # Limit to first 5
            st.write(f"• {var}: Histogram, Box Plot, Q-Q Plot")
    
    # For categorical variables
    if categorical_vars:
        st.markdown("**Categorical Variables:**")
        for var in categorical_vars[:5]:  # Limit to first 5
            st.write(f"• {var}: Bar Chart, Pie Chart")
    
    # Relationships
    if len(numerical_vars) >= 2:
        st.markdown("**Relationships:**")
        st.write(f"• Scatter plots between numerical variables")
        st.write(f"• Correlation heatmap for all numerical variables")
    
    if categorical_vars and numerical_vars:
        st.markdown("**Group Comparisons:**")
        st.write(f"• Box plots of numerical variables grouped by categorical variables")
        st.write(f"• Violin plots for distribution comparisons")

if __name__ == "__main__":
    main()

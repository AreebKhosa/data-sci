import streamlit as st
import pandas as pd
import numpy as np
from utils.cross_tabulation import CrossTabulationAnalyzer
import plotly.express as px
import plotly.graph_objects as go
import io

st.set_page_config(
    page_title="Cross Tabulation Analysis",
    page_icon="🔗",
    layout="wide"
)

def main():
    st.title("🔗 Cross Tabulation Analysis")
    st.markdown("---")
    
    # Check if data is loaded
    if 'data' not in st.session_state or st.session_state.data is None:
        st.error("❌ No data loaded. Please upload a CSV file on the main page first.")
        if st.button("← Go to Main Page"):
            st.switch_page("app.py")
        return
    
    df = st.session_state.data
    variable_types = st.session_state.variable_types
    
    # Get categorical and ordinal variables
    categorical_vars = [col for col, dtype in variable_types.items() if dtype in ['categorical', 'ordinal']]
    
    if len(categorical_vars) < 1:
        st.error("❌ No categorical or ordinal variables found in the data. Cross-tabulation requires categorical variables.")
        return
    
    # Sidebar for controls
    with st.sidebar:
        st.markdown("### 🔧 Analysis Options")
        
        # Analysis type selection
        analysis_type = st.selectbox(
            "Select Analysis Type:",
            [
                "📋 Frequency Table (Single Variable)",
                "🔗 Contingency Table (Two Variables)",
                "📊 Chi-Square Test",
                "📈 Association Measures",
                "🎯 Multi-way Cross-tabulation"
            ]
        )
        
        st.markdown("### 🔍 Variable Selection")
        
        if analysis_type == "📋 Frequency Table (Single Variable)":
            selected_var = st.selectbox("Select Variable:", categorical_vars)
            include_percentage = st.checkbox("Include Percentages", value=True)
            
        elif analysis_type in ["🔗 Contingency Table (Two Variables)", "📊 Chi-Square Test", "📈 Association Measures"]:
            if len(categorical_vars) < 2:
                st.error("Need at least 2 categorical variables for this analysis.")
                return
            
            var1 = st.selectbox("Select First Variable:", categorical_vars)
            var2 = st.selectbox("Select Second Variable:", [var for var in categorical_vars if var != var1])
            
            if analysis_type == "🔗 Contingency Table (Two Variables)":
                show_margins = st.checkbox("Show Margins (Totals)", value=True)
                normalize_option = st.selectbox(
                    "Normalize By:",
                    [None, "index", "columns", "all"],
                    format_func=lambda x: "None" if x is None else x.title()
                )
        
        elif analysis_type == "🎯 Multi-way Cross-tabulation":
            if len(categorical_vars) < 2:
                st.error("Need at least 2 categorical variables for multi-way analysis.")
                return
            
            selected_vars = st.multiselect(
                "Select Variables (2-4 recommended):",
                categorical_vars,
                default=categorical_vars[:3] if len(categorical_vars) >= 3 else categorical_vars
            )
            
            if len(selected_vars) < 2:
                st.warning("Please select at least 2 variables.")
                return
        
        # Data filtering
        st.markdown("### 🔍 Data Filters")
        apply_filters = st.checkbox("Apply Filters")
        
        filtered_df = df.copy()
        
        if apply_filters:
            for col in categorical_vars[:3]:  # Limit to first 3 variables for filtering
                unique_values = df[col].dropna().unique()
                if len(unique_values) <= 20:  # Only show filter if reasonable number of categories
                    selected_values = st.multiselect(
                        f"Filter by {col}:",
                        unique_values,
                        default=unique_values
                    )
                    if len(selected_values) > 0 and len(selected_values) < len(unique_values):
                        filtered_df = filtered_df[filtered_df[col].isin(selected_values)]
            
            st.metric("Filtered Rows", len(filtered_df))
    
    # Main content area
    if len(filtered_df) == 0:
        st.error("❌ No data remaining after filtering. Please adjust your filters.")
        return
    
    # Generate analysis based on selection
    try:
        if analysis_type == "📋 Frequency Table (Single Variable)":
            show_frequency_analysis(filtered_df, selected_var, include_percentage)
            
        elif analysis_type == "🔗 Contingency Table (Two Variables)":
            show_contingency_analysis(filtered_df, var1, var2, show_margins, normalize_option)
            
        elif analysis_type == "📊 Chi-Square Test":
            show_chi_square_analysis(filtered_df, var1, var2)
            
        elif analysis_type == "📈 Association Measures":
            show_association_analysis(filtered_df, var1, var2)
            
        elif analysis_type == "🎯 Multi-way Cross-tabulation":
            show_multiway_analysis(filtered_df, selected_vars)
            
    except Exception as e:
        st.error(f"❌ Error in analysis: {str(e)}")
    
    # Additional tools
    st.markdown("---")
    st.markdown("### 🛠️ Additional Tools")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("📊 Generate Summary Report", use_container_width=True):
            generate_summary_report(filtered_df, categorical_vars)
    
    with col2:
        if st.button("🎯 Automated Analysis", use_container_width=True):
            automated_analysis(filtered_df, categorical_vars)
    
    with col3:
        if st.button("💾 Export Results", use_container_width=True):
            export_results(filtered_df, categorical_vars)

def show_frequency_analysis(df, variable, include_percentage):
    """Show frequency table analysis for a single variable."""
    st.markdown(f"### 📋 Frequency Analysis: {variable}")
    
    # Create frequency table
    freq_table = CrossTabulationAnalyzer.create_frequency_table(df, variable, include_percentage)
    
    # Display table
    st.dataframe(freq_table, use_container_width=True)
    
    # Create visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        # Bar chart
        fig_bar = px.bar(
            freq_table, 
            x=variable, 
            y='Frequency',
            title=f"Bar Chart of {variable}",
            text='Frequency'
        )
        fig_bar.update_traces(textposition='outside')
        fig_bar.update_layout(height=400)
        st.plotly_chart(fig_bar, use_container_width=True)
    
    with col2:
        # Pie chart
        fig_pie = px.pie(
            freq_table, 
            values='Frequency', 
            names=variable,
            title=f"Distribution of {variable}"
        )
        fig_pie.update_layout(height=400)
        st.plotly_chart(fig_pie, use_container_width=True)
    
    # Summary statistics
    st.markdown("#### 📊 Summary Statistics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Count", freq_table['Frequency'].sum())
    with col2:
        st.metric("Unique Categories", len(freq_table))
    with col3:
        most_common = freq_table.iloc[0]
        st.metric("Most Common", f"{most_common[variable]} ({most_common['Frequency']})")
    with col4:
        if include_percentage:
            st.metric("Mode Percentage", f"{most_common['Percentage']:.1f}%")

def show_contingency_analysis(df, var1, var2, show_margins, normalize_option):
    """Show contingency table analysis between two variables."""
    st.markdown(f"### 🔗 Contingency Analysis: {var1} × {var2}")
    
    # Create contingency table
    contingency_table = CrossTabulationAnalyzer.create_contingency_table(df, var1, var2, show_margins)
    
    # Display table
    st.markdown("#### 📊 Contingency Table")
    if normalize_option:
        # Show normalized table
        normalized_table = pd.crosstab(df[var1], df[var2], normalize=normalize_option)
        st.dataframe(normalized_table.style.format('{:.3f}'), use_container_width=True)
        st.caption(f"Values normalized by {normalize_option}")
    else:
        st.dataframe(contingency_table, use_container_width=True)
    
    # Create visualizations
    st.markdown("#### 📈 Visualizations")
    
    tab1, tab2, tab3 = st.tabs(["📊 Grouped Bar Chart", "🔥 Heatmap", "📊 Mosaic Plot"])
    
    with tab1:
        fig_bar = CrossTabulationAnalyzer.create_grouped_bar_chart(df, var1, var2)
        st.plotly_chart(fig_bar, use_container_width=True)
    
    with tab2:
        fig_heatmap = CrossTabulationAnalyzer.create_heatmap_contingency(df, var1, var2, normalize_option)
        st.plotly_chart(fig_heatmap, use_container_width=True)
    
    with tab3:
        fig_mosaic = CrossTabulationAnalyzer.create_mosaic_plot(df, var1, var2)
        st.plotly_chart(fig_mosaic, use_container_width=True)
    
    # Summary information
    st.markdown("#### 📋 Summary Information")
    col1, col2, col3 = st.columns(3)
    
    basic_table = pd.crosstab(df[var1], df[var2])
    
    with col1:
        st.metric("Total Observations", basic_table.sum().sum())
    with col2:
        st.metric(f"{var1} Categories", len(basic_table.index))
    with col3:
        st.metric(f"{var2} Categories", len(basic_table.columns))

def show_chi_square_analysis(df, var1, var2):
    """Show chi-square test analysis."""
    st.markdown(f"### 📊 Chi-Square Test: {var1} × {var2}")
    
    # Perform chi-square test
    chi_square_results = CrossTabulationAnalyzer.chi_square_test(df, var1, var2)
    
    if 'error' in chi_square_results:
        st.error(f"Error in chi-square test: {chi_square_results['error']}")
        return
    
    # Display results
    st.markdown("#### 🔬 Test Results")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Chi-Square Statistic", f"{chi_square_results['chi2_statistic']:.4f}")
    with col2:
        st.metric("P-value", f"{chi_square_results['p_value']:.6f}")
    with col3:
        st.metric("Degrees of Freedom", chi_square_results['degrees_of_freedom'])
    with col4:
        st.metric("Cramér's V", f"{chi_square_results['cramers_v']:.4f}")
    
    # Interpretation
    st.markdown("#### 💡 Interpretation")
    st.info(chi_square_results['interpretation'])
    
    # Expected vs Observed frequencies
    st.markdown("#### 📊 Expected vs Observed Frequencies")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Observed Frequencies**")
        observed_df = pd.DataFrame(chi_square_results['observed_frequencies'])
        st.dataframe(observed_df, use_container_width=True)
    
    with col2:
        st.markdown("**Expected Frequencies**")
        expected_df = pd.DataFrame(chi_square_results['expected_frequencies'])
        st.dataframe(expected_df.style.format('{:.2f}'), use_container_width=True)
    
    # Residuals analysis
    st.markdown("#### 🔍 Residuals Analysis")
    
    observed_array = np.array(list(observed_df.values))
    expected_array = np.array(list(expected_df.values))
    residuals = (observed_array - expected_array) / np.sqrt(expected_array)
    
    residuals_df = pd.DataFrame(residuals, index=observed_df.index, columns=observed_df.columns)
    
    fig_residuals = px.imshow(
        residuals_df.values,
        labels=dict(x=var2, y=var1, color="Standardized Residual"),
        x=residuals_df.columns,
        y=residuals_df.index,
        title="Standardized Residuals Heatmap",
        color_continuous_scale="RdBu_r",
        text_auto=True
    )
    st.plotly_chart(fig_residuals, use_container_width=True)
    
    st.caption("Standardized residuals > |2| suggest significant deviation from expected frequencies")

def show_association_analysis(df, var1, var2):
    """Show association measures analysis."""
    st.markdown(f"### 📈 Association Measures: {var1} × {var2}")
    
    # Calculate association measures
    association_measures = CrossTabulationAnalyzer.calculate_association_measures(df, var1, var2)
    
    if 'error' in association_measures:
        st.error(f"Error calculating association measures: {association_measures['error']}")
        return
    
    # Display measures
    st.markdown("#### 📊 Association Strength Measures")
    
    measures_data = []
    
    if association_measures.get('cramers_v') is not None:
        measures_data.append({
            'Measure': "Cramér's V",
            'Value': f"{association_measures['cramers_v']:.4f}",
            'Range': "0 to 1",
            'Interpretation': interpret_cramers_v(association_measures['cramers_v'])
        })
    
    if association_measures.get('phi_coefficient') is not None:
        measures_data.append({
            'Measure': "Phi Coefficient",
            'Value': f"{association_measures['phi_coefficient']:.4f}",
            'Range': "-1 to 1",
            'Interpretation': interpret_phi(association_measures['phi_coefficient'])
        })
    
    if association_measures.get('contingency_coefficient') is not None:
        measures_data.append({
            'Measure': "Contingency Coefficient",
            'Value': f"{association_measures['contingency_coefficient']:.4f}",
            'Range': "0 to <1",
            'Interpretation': interpret_contingency_coefficient(association_measures['contingency_coefficient'])
        })
    
    if measures_data:
        measures_df = pd.DataFrame(measures_data)
        st.dataframe(measures_df, use_container_width=True)
    
    # Lambda measures
    st.markdown("#### 🔗 Lambda Measures (Predictive Association)")
    
    lambda_data = [
        {
            'Measure': f"Lambda ({var1} given {var2})",
            'Value': f"{association_measures['lambda_var1_given_var2']:.4f}",
            'Interpretation': f"Knowing {var2} reduces error in predicting {var1} by {association_measures['lambda_var1_given_var2']*100:.1f}%"
        },
        {
            'Measure': f"Lambda ({var2} given {var1})",
            'Value': f"{association_measures['lambda_var2_given_var1']:.4f}",
            'Interpretation': f"Knowing {var1} reduces error in predicting {var2} by {association_measures['lambda_var2_given_var1']*100:.1f}%"
        },
        {
            'Measure': "Lambda (Symmetric)",
            'Value': f"{association_measures['lambda_symmetric']:.4f}",
            'Interpretation': f"Overall predictive association: {association_measures['lambda_symmetric']*100:.1f}%"
        }
    ]
    
    lambda_df = pd.DataFrame(lambda_data)
    st.dataframe(lambda_df, use_container_width=True)

def show_multiway_analysis(df, variables):
    """Show multi-way cross-tabulation analysis."""
    st.markdown(f"### 🎯 Multi-way Cross-tabulation")
    st.markdown(f"**Variables:** {', '.join(variables)}")
    
    if len(variables) < 2:
        st.warning("Please select at least 2 variables for multi-way analysis.")
        return
    
    # Create multi-way table
    try:
        multiway_table = CrossTabulationAnalyzer.multi_way_crosstab(df, variables)
        
        st.markdown("#### 📊 Multi-way Contingency Table")
        st.dataframe(multiway_table, use_container_width=True)
        
        # Show proportions
        if st.checkbox("Show Proportions"):
            prop_table = CrossTabulationAnalyzer.multi_way_crosstab(df, variables, normalize='all')
            st.dataframe(prop_table.style.format('{:.4f}'), use_container_width=True)
        
        # Summary statistics
        st.markdown("#### 📈 Summary")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Observations", multiway_table.sum().sum())
        with col2:
            st.metric("Total Combinations", len(multiway_table.index) * len(multiway_table.columns))
        with col3:
            st.metric("Non-zero Combinations", (multiway_table > 0).sum().sum())
        
    except Exception as e:
        st.error(f"Error creating multi-way table: {str(e)}")

def interpret_cramers_v(value):
    """Interpret Cramér's V value."""
    if value < 0.1:
        return "Negligible association"
    elif value < 0.3:
        return "Small association"
    elif value < 0.5:
        return "Medium association"
    else:
        return "Large association"

def interpret_phi(value):
    """Interpret Phi coefficient value."""
    abs_value = abs(value)
    if abs_value < 0.1:
        return "Negligible association"
    elif abs_value < 0.3:
        return "Small association"
    elif abs_value < 0.5:
        return "Medium association"
    else:
        return "Large association"

def interpret_contingency_coefficient(value):
    """Interpret Contingency coefficient value."""
    if value < 0.1:
        return "Negligible association"
    elif value < 0.3:
        return "Small association"
    elif value < 0.5:
        return "Medium association"
    else:
        return "Large association"

def generate_summary_report(df, categorical_vars):
    """Generate a comprehensive summary report."""
    st.markdown("#### 📊 Cross-Tabulation Summary Report")
    
    st.markdown("**Available Categorical Variables:**")
    for var in categorical_vars:
        unique_count = df[var].nunique()
        missing_count = df[var].isnull().sum()
        st.write(f"• **{var}**: {unique_count} categories, {missing_count} missing values")
    
    st.markdown("**Recommended Analyses:**")
    
    if len(categorical_vars) >= 2:
        st.write("✅ Two-way contingency tables and chi-square tests")
        st.write("✅ Association measures (Cramér's V, Lambda)")
        
        if len(categorical_vars) >= 3:
            st.write("✅ Multi-way cross-tabulation")
    
    # Data quality assessment
    st.markdown("**Data Quality Assessment:**")
    
    for var in categorical_vars:
        category_counts = df[var].value_counts()
        min_count = category_counts.min()
        max_count = category_counts.max()
        
        if min_count < 5:
            st.warning(f"⚠️ {var}: Some categories have < 5 observations (min: {min_count})")
        else:
            st.success(f"✅ {var}: All categories have adequate sample sizes")

def automated_analysis(df, categorical_vars):
    """Perform automated analysis of all variable pairs."""
    st.markdown("#### 🎯 Automated Cross-Tabulation Analysis")
    
    if len(categorical_vars) < 2:
        st.warning("Need at least 2 categorical variables for automated analysis.")
        return
    
    # Analyze all pairs
    results = []
    
    for i, var1 in enumerate(categorical_vars):
        for j, var2 in enumerate(categorical_vars):
            if i < j:  # Avoid duplicate pairs
                try:
                    chi_square_results = CrossTabulationAnalyzer.chi_square_test(df, var1, var2)
                    
                    if 'error' not in chi_square_results:
                        results.append({
                            'Variable 1': var1,
                            'Variable 2': var2,
                            'Chi-Square': f"{chi_square_results['chi2_statistic']:.4f}",
                            'P-value': f"{chi_square_results['p_value']:.6f}",
                            'Cramers V': f"{chi_square_results['cramers_v']:.4f}",
                            'Significant': "✅ Yes" if chi_square_results['is_significant'] else "❌ No",
                            'Effect Size': interpret_cramers_v(chi_square_results['cramers_v'])
                        })
                except:
                    continue
    
    if results:
        results_df = pd.DataFrame(results)
        st.dataframe(results_df, use_container_width=True)
        
        # Summary
        significant_count = len([r for r in results if "✅" in r['Significant']])
        st.metric("Significant Associations", f"{significant_count}/{len(results)}")
    else:
        st.info("No valid pairs found for analysis.")

def export_results(df, categorical_vars):
    """Export cross-tabulation results."""
    st.markdown("#### 💾 Export Options")
    
    export_type = st.selectbox(
        "Select Export Type:",
        ["Frequency Tables", "All Contingency Tables", "Chi-Square Results"]
    )
    
    if st.button("Generate Export"):
        if export_type == "Frequency Tables":
            # Export frequency tables for all categorical variables
            export_data = {}
            for var in categorical_vars:
                freq_table = CrossTabulationAnalyzer.create_frequency_table(df, var, True)
                export_data[var] = freq_table
            
            # Create downloadable file
            buffer = io.StringIO()
            for var, table in export_data.items():
                buffer.write(f"\n\nFrequency Table for {var}\n")
                buffer.write("=" * 50 + "\n")
                table.to_csv(buffer, index=False)
            
            st.download_button(
                label="💾 Download Frequency Tables",
                data=buffer.getvalue(),
                file_name="frequency_tables.csv",
                mime="text/csv"
            )

if __name__ == "__main__":
    main()

import streamlit as st
import pandas as pd
import numpy as np
from utils.hypothesis_tests import HypothesisTests
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io

st.set_page_config(
    page_title="Hypothesis Testing",
    page_icon="🔬",
    layout="wide"
)

def main():
    st.title("🔬 Hypothesis Testing Suite")
    st.markdown("---")
    
    # Check if data is loaded
    if 'data' not in st.session_state or st.session_state.data is None:
        st.error("❌ No data loaded. Please upload a CSV file on the main page first.")
        if st.button("← Go to Main Page"):
            st.switch_page("app.py")
        return
    
    df = st.session_state.data
    variable_types = st.session_state.variable_types
    
    # Get numerical variables for testing
    numerical_vars = [col for col, dtype in variable_types.items() if dtype == 'numerical']
    categorical_vars = [col for col, dtype in variable_types.items() if dtype in ['categorical', 'ordinal']]
    
    if len(numerical_vars) == 0:
        st.error("❌ No numerical variables found. Hypothesis tests require numerical data.")
        return
    
    # Sidebar for test selection and configuration
    with st.sidebar:
        st.markdown("### 🔬 Test Selection")
        
        test_type = st.selectbox(
            "Choose Hypothesis Test:",
            [
                "📊 One-Sample t-test",
                "📈 Two-Sample t-test", 
                "🔗 Paired t-test",
                "📋 One-Way ANOVA",
                "📐 Two-Way ANOVA",
                "🔄 Wilcoxon Signed-Rank",
                "⚖️ Mann-Whitney U Test"
            ]
        )
        
        st.markdown("### ⚙️ Test Configuration")
        
        # Configure test based on selection
        if test_type == "📊 One-Sample t-test":
            selected_var = st.selectbox("Select Variable:", numerical_vars)
            null_hypothesis = st.number_input("Null Hypothesis Value:", value=0.0)
            alternative = st.selectbox("Alternative Hypothesis:", 
                                     ['two-sided', 'greater', 'less'])
            
        elif test_type == "📈 Two-Sample t-test":
            selected_var = st.selectbox("Select Variable:", numerical_vars)
            grouping_var = st.selectbox("Grouping Variable:", categorical_vars)
            
            if grouping_var:
                unique_groups = df[grouping_var].dropna().unique()
                if len(unique_groups) < 2:
                    st.error("Grouping variable must have at least 2 categories")
                    return
                elif len(unique_groups) > 2:
                    st.warning(f"Grouping variable has {len(unique_groups)} categories. Only first 2 will be used.")
                    selected_groups = st.multiselect("Select 2 groups:", unique_groups, 
                                                   default=unique_groups[:2], max_selections=2)
                    if len(selected_groups) != 2:
                        st.warning("Please select exactly 2 groups.")
                        return
                else:
                    selected_groups = unique_groups
            
            equal_var = st.checkbox("Assume Equal Variances", value=True)
            alternative = st.selectbox("Alternative Hypothesis:", 
                                     ['two-sided', 'greater', 'less'])
            
        elif test_type == "🔗 Paired t-test":
            if len(numerical_vars) < 2:
                st.error("Need at least 2 numerical variables for paired t-test")
                return
            before_var = st.selectbox("Before Variable:", numerical_vars)
            after_var = st.selectbox("After Variable:", 
                                   [var for var in numerical_vars if var != before_var])
            alternative = st.selectbox("Alternative Hypothesis:", 
                                     ['two-sided', 'greater', 'less'])
            
        elif test_type == "📋 One-Way ANOVA":
            selected_var = st.selectbox("Select Variable:", numerical_vars)
            grouping_var = st.selectbox("Grouping Variable:", categorical_vars)
            
            if grouping_var:
                unique_groups = df[grouping_var].dropna().unique()
                if len(unique_groups) < 2:
                    st.error("Grouping variable must have at least 2 categories")
                    return
                st.info(f"ANOVA will compare {len(unique_groups)} groups")
        
        elif test_type == "📐 Two-Way ANOVA":
            selected_var = st.selectbox("Select Dependent Variable:", numerical_vars)
            if len(categorical_vars) < 2:
                st.error("Need at least 2 categorical variables for two-way ANOVA")
                return
            
            factor1 = st.selectbox("Select First Factor:", categorical_vars)
            factor2 = st.selectbox("Select Second Factor:", 
                                 [var for var in categorical_vars if var != factor1])
            
            # Show factor information
            if factor1 and factor2:
                factor1_levels = df[factor1].dropna().nunique()
                factor2_levels = df[factor2].dropna().nunique()
                st.info(f"Factor 1 ({factor1}): {factor1_levels} levels, Factor 2 ({factor2}): {factor2_levels} levels")
                st.info(f"Total combinations: {factor1_levels} × {factor2_levels} = {factor1_levels * factor2_levels}")
            
        elif test_type == "🔄 Wilcoxon Signed-Rank":
            test_mode = st.radio("Test Mode:", 
                               ["One-sample (against zero)", "Paired samples"])
            
            if test_mode == "One-sample (against zero)":
                selected_var = st.selectbox("Select Variable:", numerical_vars)
                alternative = st.selectbox("Alternative Hypothesis:", 
                                         ['two-sided', 'greater', 'less'])
            else:
                if len(numerical_vars) < 2:
                    st.error("Need at least 2 numerical variables for paired test")
                    return
                before_var = st.selectbox("Before Variable:", numerical_vars)
                after_var = st.selectbox("After Variable:", 
                                       [var for var in numerical_vars if var != before_var])
                alternative = st.selectbox("Alternative Hypothesis:", 
                                         ['two-sided', 'greater', 'less'])
        
        elif test_type == "⚖️ Mann-Whitney U Test":
            selected_var = st.selectbox("Select Variable:", numerical_vars)
            grouping_var = st.selectbox("Grouping Variable:", categorical_vars)
            
            if grouping_var:
                unique_groups = df[grouping_var].dropna().unique()
                if len(unique_groups) < 2:
                    st.error("Grouping variable must have at least 2 categories")
                    return
                elif len(unique_groups) > 2:
                    st.warning(f"Grouping variable has {len(unique_groups)} categories. Only first 2 will be used.")
                    selected_groups = st.multiselect("Select 2 groups:", unique_groups, 
                                                   default=unique_groups[:2], max_selections=2)
                    if len(selected_groups) != 2:
                        st.warning("Please select exactly 2 groups.")
                        return
                else:
                    selected_groups = unique_groups
            
            alternative = st.selectbox("Alternative Hypothesis:", 
                                     ['two-sided', 'greater', 'less'])
        
        # Data filtering
        st.markdown("### 🔍 Data Filters")
        apply_filters = st.checkbox("Apply Filters")
        
        filtered_df = df.copy()
        
        if apply_filters:
            for col in categorical_vars[:3]:  # Limit to first 3 categorical variables
                unique_values = df[col].dropna().unique()
                if len(unique_values) <= 10:  # Only show filter if reasonable number of categories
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
    
    # Perform selected test
    try:
        st.markdown("### 📊 Test Results")
        
        results = None
        
        if test_type == "📊 One-Sample t-test":
            results = HypothesisTests.one_sample_ttest(
                filtered_df[selected_var], null_hypothesis, alternative
            )
            
        elif test_type == "📈 Two-Sample t-test":
            group1_data = filtered_df[filtered_df[grouping_var] == selected_groups[0]][selected_var]
            group2_data = filtered_df[filtered_df[grouping_var] == selected_groups[1]][selected_var]
            results = HypothesisTests.two_sample_ttest(
                group1_data, group2_data, equal_var, alternative
            )
            
        elif test_type == "🔗 Paired t-test":
            results = HypothesisTests.paired_ttest(
                filtered_df[before_var], filtered_df[after_var], alternative
            )
            
        elif test_type == "📋 One-Way ANOVA":
            groups = []
            group_names = []
            for group_name in filtered_df[grouping_var].dropna().unique():
                group_data = filtered_df[filtered_df[grouping_var] == group_name][selected_var]
                groups.append(group_data)
                group_names.append(str(group_name))
            results = HypothesisTests.one_way_anova(groups, group_names)
            
        elif test_type == "📐 Two-Way ANOVA":
            results = HypothesisTests.two_way_anova(
                filtered_df, selected_var, factor1, factor2
            )
            
        elif test_type == "🔄 Wilcoxon Signed-Rank":
            if test_mode == "One-sample (against zero)":
                results = HypothesisTests.wilcoxon_signed_rank(
                    filtered_df[selected_var], alternative=alternative
                )
            else:
                results = HypothesisTests.wilcoxon_signed_rank(
                    filtered_df[before_var], filtered_df[after_var], alternative
                )
                
        elif test_type == "⚖️ Mann-Whitney U Test":
            group1_data = filtered_df[filtered_df[grouping_var] == selected_groups[0]][selected_var]
            group2_data = filtered_df[filtered_df[grouping_var] == selected_groups[1]][selected_var]
            results = HypothesisTests.mann_whitney_u(
                group1_data, group2_data, alternative
            )
        
        # Display results
        if results and 'error' not in results:
            display_test_results(results, test_type, filtered_df, locals())
        elif 'error' in results:
            st.error(f"❌ Error in analysis: {results['error']}")
        else:
            st.error("❌ No results generated")
            
    except Exception as e:
        st.error(f"❌ Error performing test: {str(e)}")
    
    # Additional tools
    st.markdown("---")
    st.markdown("### 🛠️ Additional Tools")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("📊 Power Analysis", use_container_width=True):
            show_power_analysis(filtered_df, numerical_vars)
    
    with col2:
        if st.button("📈 Effect Size Guide", use_container_width=True):
            show_effect_size_guide()
    
    with col3:
        if st.button("💾 Export Results", use_container_width=True):
            if 'results' in locals() and results:
                export_test_results(results, test_type)

def display_test_results(results: dict, test_type: str, df: pd.DataFrame, test_vars: dict):
    """Display test results in a formatted way."""
    
    # Key statistics
    st.markdown("#### 🔢 Key Statistics")
    
    if test_type == "📊 One-Sample t-test":
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Sample Size", results['sample_size'])
        with col2:
            st.metric("t-statistic", f"{results['t_statistic']:.4f}")
        with col3:
            st.metric("p-value", f"{results['p_value']:.6f}")
        with col4:
            st.metric("Cohen's d", f"{results['cohens_d']:.4f}")
    
    elif test_type == "📈 Two-Sample t-test":
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Group 1 Size", results['group1_size'])
            st.metric("Group 2 Size", results['group2_size'])
        with col2:
            st.metric("Group 1 Mean", f"{results['group1_mean']:.3f}")
            st.metric("Group 2 Mean", f"{results['group2_mean']:.3f}")
        with col3:
            st.metric("t-statistic", f"{results['t_statistic']:.4f}")
            st.metric("p-value", f"{results['p_value']:.6f}")
        with col4:
            st.metric("Cohen's d", f"{results['cohens_d']:.4f}")
            st.metric("Mean Difference", f"{results['mean_difference']:.3f}")
    
    elif test_type == "🔗 Paired t-test":
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Sample Size", results['sample_size'])
        with col2:
            st.metric("Before Mean", f"{results['before_mean']:.3f}")
            st.metric("After Mean", f"{results['after_mean']:.3f}")
        with col3:
            st.metric("t-statistic", f"{results['t_statistic']:.4f}")
            st.metric("p-value", f"{results['p_value']:.6f}")
        with col4:
            st.metric("Cohen's d", f"{results['cohens_d']:.4f}")
            st.metric("Mean Difference", f"{results['mean_difference']:.3f}")
    
    elif test_type == "📋 One-Way ANOVA":
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Groups", results['number_of_groups'])
            st.metric("Total N", results['total_sample_size'])
        with col2:
            st.metric("F-statistic", f"{results['f_statistic']:.4f}")
            st.metric("p-value", f"{results['p_value']:.6f}")
        with col3:
            st.metric("df Between", results['df_between'])
            st.metric("df Within", results['df_within'])
        with col4:
            st.metric("η² (eta-squared)", f"{results['eta_squared']:.4f}")
    
    elif test_type == "📐 Two-Way ANOVA":
        st.markdown("##### Main Effects")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f"**{results['factor1']} (Factor 1)**")
            st.metric("F-statistic", f"{results['f_factor1']:.4f}")
            st.metric("p-value", f"{results['p_factor1']:.6f}")
            st.metric("η² (partial)", f"{results['eta2_factor1']:.4f}")
        
        with col2:
            st.markdown(f"**{results['factor2']} (Factor 2)**")
            st.metric("F-statistic", f"{results['f_factor2']:.4f}")
            st.metric("p-value", f"{results['p_factor2']:.6f}")
            st.metric("η² (partial)", f"{results['eta2_factor2']:.4f}")
        
        st.markdown("##### Interaction Effect")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("F-statistic", f"{results['f_interaction']:.4f}")
        with col2:
            st.metric("p-value", f"{results['p_interaction']:.6f}")
        with col3:
            st.metric("η² (partial)", f"{results['eta2_interaction']:.4f}")
    
    # Interpretation
    st.markdown("#### 💡 Interpretation")
    st.info(results['interpretation'])
    
    # Visualizations
    st.markdown("#### 📈 Visualizations")
    
    if test_type in ["📊 One-Sample t-test"]:
        show_one_sample_plots(df, test_vars, results)
    elif test_type in ["📈 Two-Sample t-test", "⚖️ Mann-Whitney U Test"]:
        show_two_sample_plots(df, test_vars, results)
    elif test_type == "🔗 Paired t-test":
        show_paired_test_plots(df, test_vars, results)
    elif test_type == "📋 One-Way ANOVA":
        show_anova_plots(df, test_vars, results)
    elif test_type == "📐 Two-Way ANOVA":
        show_two_way_anova_plots(df, test_vars, results)
    
    # Additional details
    if test_type == "📋 One-Way ANOVA" and 'group_statistics' in results:
        st.markdown("#### 📊 Group Statistics")
        group_stats_df = pd.DataFrame(results['group_statistics'])
        st.dataframe(group_stats_df, use_container_width=True)
        
        # Post-hoc tests
        if 'posthoc_tests' in results:
            st.markdown("#### 🔍 Post-hoc Tests (Tukey HSD)")
            posthoc_df = pd.DataFrame(results['posthoc_tests'])
            st.dataframe(posthoc_df, use_container_width=True)
    
    elif test_type == "📐 Two-Way ANOVA" and 'descriptive_statistics' in results:
        st.markdown("#### 📊 Cell Statistics")
        cell_stats_df = pd.DataFrame(results['descriptive_statistics'])
        st.dataframe(cell_stats_df, use_container_width=True)

def show_one_sample_plots(df, test_vars, results):
    """Show plots for one-sample t-test."""
    col1, col2 = st.columns(2)
    
    with col1:
        # Histogram with null hypothesis line
        fig = go.Figure()
        data = df[test_vars['selected_var']].dropna()
        
        fig.add_trace(go.Histogram(x=data, name="Data Distribution", opacity=0.7))
        fig.add_vline(x=results['sample_mean'], line_dash="solid", line_color="blue",
                     annotation_text=f"Sample Mean: {results['sample_mean']:.3f}")
        fig.add_vline(x=test_vars['null_hypothesis'], line_dash="dash", line_color="red",
                     annotation_text=f"Null Hypothesis: {test_vars['null_hypothesis']}")
        
        fig.update_layout(title="Sample Distribution vs Null Hypothesis", 
                         xaxis_title=test_vars['selected_var'], yaxis_title="Frequency")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Box plot
        fig = go.Figure()
        fig.add_trace(go.Box(y=data, name="Sample Data"))
        fig.add_hline(y=test_vars['null_hypothesis'], line_dash="dash", line_color="red",
                     annotation_text=f"Null: {test_vars['null_hypothesis']}")
        
        fig.update_layout(title="Box Plot with Null Hypothesis", 
                         yaxis_title=test_vars['selected_var'])
        st.plotly_chart(fig, use_container_width=True)

def show_two_sample_plots(df, test_vars, results):
    """Show plots for two-sample tests."""
    col1, col2 = st.columns(2)
    
    with col1:
        # Box plots by group
        fig = go.Figure()
        
        for group in test_vars['selected_groups']:
            group_data = df[df[test_vars['grouping_var']] == group][test_vars['selected_var']]
            fig.add_trace(go.Box(y=group_data, name=str(group)))
        
        fig.update_layout(title="Distribution by Group", 
                         yaxis_title=test_vars['selected_var'])
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Violin plots by group
        fig = go.Figure()
        
        for group in test_vars['selected_groups']:
            group_data = df[df[test_vars['grouping_var']] == group][test_vars['selected_var']]
            fig.add_trace(go.Violin(y=group_data, name=str(group), box_visible=True))
        
        fig.update_layout(title="Violin Plot by Group", 
                         yaxis_title=test_vars['selected_var'])
        st.plotly_chart(fig, use_container_width=True)

def show_paired_test_plots(df, test_vars, results):
    """Show plots for paired t-test."""
    col1, col2 = st.columns(2)
    
    # Calculate differences
    aligned_data = pd.DataFrame({
        'before': df[test_vars['before_var']], 
        'after': df[test_vars['after_var']]
    }).dropna()
    differences = aligned_data['after'] - aligned_data['before']
    
    with col1:
        # Before vs After scatter plot
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=aligned_data['before'], y=aligned_data['after'], 
                               mode='markers', name='Data Points'))
        
        # Add diagonal line (no change)
        min_val = min(aligned_data.min())
        max_val = max(aligned_data.max())
        fig.add_trace(go.Scatter(x=[min_val, max_val], y=[min_val, max_val],
                               mode='lines', name='No Change Line', line=dict(dash='dash')))
        
        fig.update_layout(title="Before vs After", 
                         xaxis_title=test_vars['before_var'],
                         yaxis_title=test_vars['after_var'])
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Histogram of differences
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=differences, name="Differences"))
        fig.add_vline(x=0, line_dash="dash", line_color="red",
                     annotation_text="No Change")
        fig.add_vline(x=differences.mean(), line_dash="solid", line_color="blue",
                     annotation_text=f"Mean Diff: {differences.mean():.3f}")
        
        fig.update_layout(title="Distribution of Differences", 
                         xaxis_title="Difference (After - Before)")
        st.plotly_chart(fig, use_container_width=True)

def show_anova_plots(df, test_vars, results):
    """Show plots for ANOVA."""
    col1, col2 = st.columns(2)
    
    with col1:
        # Box plot by group
        fig = px.box(df, x=test_vars['grouping_var'], y=test_vars['selected_var'],
                    title="Distribution by Group")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Violin plot by group
        fig = px.violin(df, x=test_vars['grouping_var'], y=test_vars['selected_var'],
                       box=True, title="Violin Plot by Group")
        st.plotly_chart(fig, use_container_width=True)

def show_two_way_anova_plots(df, test_vars, results):
    """Show plots for two-way ANOVA."""
    col1, col2 = st.columns(2)
    
    with col1:
        # Interaction plot
        fig = px.box(df, x=test_vars['factor1'], y=test_vars['selected_var'], 
                    color=test_vars['factor2'], 
                    title=f"Distribution by {test_vars['factor1']} and {test_vars['factor2']}")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Mean plots by groups
        # Calculate means for each combination
        means_data = df.groupby([test_vars['factor1'], test_vars['factor2']])[test_vars['selected_var']].mean().reset_index()
        
        fig = px.line(means_data, x=test_vars['factor1'], y=test_vars['selected_var'], 
                     color=test_vars['factor2'], markers=True,
                     title=f"Interaction Plot: Means by {test_vars['factor1']} and {test_vars['factor2']}")
        st.plotly_chart(fig, use_container_width=True)
    
    # Add a heatmap of cell means
    st.markdown("#### Cell Means Heatmap")
    pivot_means = df.pivot_table(values=test_vars['selected_var'], 
                                index=test_vars['factor1'], 
                                columns=test_vars['factor2'], 
                                aggfunc='mean')
    
    fig = px.imshow(pivot_means.values, 
                   labels=dict(x=test_vars['factor2'], y=test_vars['factor1'], color="Mean"),
                   x=pivot_means.columns, 
                   y=pivot_means.index,
                   title="Cell Means Heatmap",
                   text_auto=True)
    st.plotly_chart(fig, use_container_width=True)

def show_power_analysis(df, numerical_vars):
    """Show power analysis information."""
    st.markdown("#### ⚡ Statistical Power Analysis")
    
    st.info("""
    **Statistical Power** is the probability of correctly detecting an effect when it truly exists.
    
    **Key Factors:**
    - **Effect Size**: Larger effects are easier to detect
    - **Sample Size**: Larger samples increase power
    - **Alpha Level**: Lower alpha (stricter) reduces power
    - **Variability**: Less variability increases power
    
    **Rules of Thumb:**
    - Power ≥ 0.80 is generally considered adequate
    - Cohen's conventions for effect sizes:
      - Small: d = 0.2, η² = 0.01
      - Medium: d = 0.5, η² = 0.06  
      - Large: d = 0.8, η² = 0.14
    """)

def show_effect_size_guide():
    """Show effect size interpretation guide."""
    st.markdown("#### 📏 Effect Size Interpretation Guide")
    
    # Create effect size reference table
    effect_size_data = [
        {"Test", "Small", "Medium", "Large"},
        ["t-test (Cohen's d)", "0.2", "0.5", "0.8"],
        ["ANOVA (η²)", "0.01", "0.06", "0.14"],
        ["Correlation (r)", "0.1", "0.3", "0.5"],
        ["Non-parametric (r)", "0.1", "0.3", "0.5"]
    ]
    
    st.table(effect_size_data)
    
    st.info("""
    **Effect Size Interpretations:**
    
    **Cohen's d (t-tests):**
    - Small (0.2): Difference of 0.2 standard deviations
    - Medium (0.5): Difference of 0.5 standard deviations
    - Large (0.8): Difference of 0.8 standard deviations
    
    **η² (ANOVA):**
    - Small (0.01): 1% of variance explained
    - Medium (0.06): 6% of variance explained
    - Large (0.14): 14% of variance explained
    """)

def export_test_results(results, test_type):
    """Export test results to CSV."""
    st.markdown("#### 💾 Export Test Results")
    
    # Flatten results for CSV export
    export_data = {}
    for key, value in results.items():
        if isinstance(value, (list, dict)):
            export_data[key] = str(value)
        else:
            export_data[key] = value
    
    # Create DataFrame
    results_df = pd.DataFrame([export_data])
    
    # Create CSV buffer
    csv_buffer = io.StringIO()
    results_df.to_csv(csv_buffer, index=False)
    
    st.download_button(
        label="💾 Download Results CSV",
        data=csv_buffer.getvalue(),
        file_name=f"hypothesis_test_results_{test_type.replace(' ', '_')}.csv",
        mime="text/csv"
    )

if __name__ == "__main__":
    main()
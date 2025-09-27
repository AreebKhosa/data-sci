import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, List, Any, Optional, Tuple, Union
import warnings
warnings.filterwarnings('ignore')

class HypothesisTests:
    """
    A comprehensive class for performing various hypothesis tests including
    t-tests, ANOVA, non-parametric tests, and providing detailed results.
    """
    
    @staticmethod
    def one_sample_ttest(data: pd.Series, null_hypothesis: float, 
                        alternative: str = 'two-sided') -> Dict[str, Any]:
        """
        Perform one-sample t-test.
        
        Args:
            data (pd.Series): Sample data
            null_hypothesis (float): Hypothesized population mean
            alternative (str): 'two-sided', 'less', 'greater'
            
        Returns:
            Dict[str, Any]: Test results
        """
        try:
            # Remove null values
            clean_data = data.dropna()
            
            if len(clean_data) < 2:
                return {'error': 'Insufficient data (need at least 2 observations)'}
            
            # Perform test
            t_stat, p_value = stats.ttest_1samp(clean_data, null_hypothesis, 
                                              alternative=alternative)
            
            # Calculate effect size (Cohen's d)
            cohens_d = (clean_data.mean() - null_hypothesis) / clean_data.std()
            
            # Calculate confidence interval for mean
            confidence_level = 0.95
            degrees_freedom = len(clean_data) - 1
            confidence_interval = stats.t.interval(confidence_level, degrees_freedom,
                                                  clean_data.mean(), stats.sem(clean_data))
            
            # Determine significance
            alpha = 0.05
            is_significant = p_value < alpha
            
            results = {
                'test_type': 'One-Sample t-test',
                'sample_size': len(clean_data),
                'sample_mean': float(clean_data.mean()),
                'sample_std': float(clean_data.std()),
                'null_hypothesis': null_hypothesis,
                'alternative': alternative,
                't_statistic': float(t_stat),
                'p_value': float(p_value),
                'degrees_freedom': degrees_freedom,
                'cohens_d': float(cohens_d),
                'confidence_interval': [float(confidence_interval[0]), float(confidence_interval[1])],
                'is_significant': is_significant,
                'interpretation': HypothesisTests._interpret_ttest_results(
                    p_value, t_stat, is_significant, alternative, 'one_sample'
                )
            }
            
            return results
            
        except Exception as e:
            return {'error': str(e)}
    
    @staticmethod
    def two_sample_ttest(group1: pd.Series, group2: pd.Series, 
                        equal_variances: bool = True,
                        alternative: str = 'two-sided') -> Dict[str, Any]:
        """
        Perform two-sample t-test (independent samples).
        
        Args:
            group1 (pd.Series): First group data
            group2 (pd.Series): Second group data
            equal_variances (bool): Assume equal variances (Student's t) or not (Welch's t)
            alternative (str): 'two-sided', 'less', 'greater'
            
        Returns:
            Dict[str, Any]: Test results
        """
        try:
            # Remove null values
            clean_group1 = group1.dropna()
            clean_group2 = group2.dropna()
            
            if len(clean_group1) < 2 or len(clean_group2) < 2:
                return {'error': 'Insufficient data (need at least 2 observations in each group)'}
            
            # Perform test
            t_stat, p_value = stats.ttest_ind(clean_group1, clean_group2, 
                                            equal_var=equal_variances,
                                            alternative=alternative)
            
            # Calculate effect size (Cohen's d)
            pooled_std = np.sqrt(((len(clean_group1) - 1) * clean_group1.var() + 
                                (len(clean_group2) - 1) * clean_group2.var()) / 
                               (len(clean_group1) + len(clean_group2) - 2))
            cohens_d = (clean_group1.mean() - clean_group2.mean()) / pooled_std
            
            # Test for equal variances (Levene's test)
            levene_stat, levene_p = stats.levene(clean_group1, clean_group2)
            
            # Determine significance
            alpha = 0.05
            is_significant = p_value < alpha
            
            results = {
                'test_type': 'Two-Sample t-test (Independent)',
                'equal_variances_assumed': equal_variances,
                'group1_size': len(clean_group1),
                'group2_size': len(clean_group2),
                'group1_mean': float(clean_group1.mean()),
                'group2_mean': float(clean_group2.mean()),
                'group1_std': float(clean_group1.std()),
                'group2_std': float(clean_group2.std()),
                'mean_difference': float(clean_group1.mean() - clean_group2.mean()),
                'alternative': alternative,
                't_statistic': float(t_stat),
                'p_value': float(p_value),
                'cohens_d': float(cohens_d),
                'levene_statistic': float(levene_stat),
                'levene_p_value': float(levene_p),
                'equal_variances_test': levene_p > 0.05,
                'is_significant': is_significant,
                'interpretation': HypothesisTests._interpret_ttest_results(
                    p_value, t_stat, is_significant, alternative, 'two_sample'
                )
            }
            
            return results
            
        except Exception as e:
            return {'error': str(e)}
    
    @staticmethod
    def paired_ttest(before: pd.Series, after: pd.Series, 
                    alternative: str = 'two-sided') -> Dict[str, Any]:
        """
        Perform paired t-test (dependent samples).
        
        Args:
            before (pd.Series): Before measurements
            after (pd.Series): After measurements
            alternative (str): 'two-sided', 'less', 'greater'
            
        Returns:
            Dict[str, Any]: Test results
        """
        try:
            # Align data and remove null pairs
            aligned_data = pd.DataFrame({'before': before, 'after': after}).dropna()
            
            if len(aligned_data) < 2:
                return {'error': 'Insufficient paired data (need at least 2 complete pairs)'}
            
            before_clean = aligned_data['before']
            after_clean = aligned_data['after']
            differences = after_clean - before_clean
            
            # Perform test
            t_stat, p_value = stats.ttest_rel(before_clean, after_clean, alternative=alternative)
            
            # Calculate effect size (Cohen's d for paired samples)
            cohens_d = differences.mean() / differences.std()
            
            # Confidence interval for mean difference
            confidence_level = 0.95
            degrees_freedom = len(differences) - 1
            confidence_interval = stats.t.interval(confidence_level, degrees_freedom,
                                                  differences.mean(), stats.sem(differences))
            
            # Determine significance
            alpha = 0.05
            is_significant = p_value < alpha
            
            results = {
                'test_type': 'Paired t-test (Dependent Samples)',
                'sample_size': len(aligned_data),
                'before_mean': float(before_clean.mean()),
                'after_mean': float(after_clean.mean()),
                'before_std': float(before_clean.std()),
                'after_std': float(after_clean.std()),
                'mean_difference': float(differences.mean()),
                'difference_std': float(differences.std()),
                'alternative': alternative,
                't_statistic': float(t_stat),
                'p_value': float(p_value),
                'degrees_freedom': degrees_freedom,
                'cohens_d': float(cohens_d),
                'confidence_interval': [float(confidence_interval[0]), float(confidence_interval[1])],
                'is_significant': is_significant,
                'interpretation': HypothesisTests._interpret_ttest_results(
                    p_value, t_stat, is_significant, alternative, 'paired'
                )
            }
            
            return results
            
        except Exception as e:
            return {'error': str(e)}
    
    @staticmethod
    def one_way_anova(groups: List[pd.Series], group_names: List[str] = None) -> Dict[str, Any]:
        """
        Perform one-way ANOVA.
        
        Args:
            groups (List[pd.Series]): List of group data
            group_names (List[str]): Optional group names
            
        Returns:
            Dict[str, Any]: ANOVA results
        """
        try:
            if len(groups) < 2:
                return {'error': 'Need at least 2 groups for ANOVA'}
            
            # Clean data
            clean_groups = [group.dropna() for group in groups]
            
            if any(len(group) < 2 for group in clean_groups):
                return {'error': 'All groups must have at least 2 observations'}
            
            # Perform ANOVA
            f_stat, p_value = stats.f_oneway(*clean_groups)
            
            # Calculate group statistics
            group_stats = []
            for i, group in enumerate(clean_groups):
                name = group_names[i] if group_names else f'Group {i+1}'
                group_stats.append({
                    'name': name,
                    'size': len(group),
                    'mean': float(group.mean()),
                    'std': float(group.std()),
                    'min': float(group.min()),
                    'max': float(group.max())
                })
            
            # Calculate effect size (eta-squared)
            total_data = pd.concat(clean_groups)
            ss_between = sum(len(group) * (group.mean() - total_data.mean())**2 
                           for group in clean_groups)
            ss_total = sum((total_data - total_data.mean())**2)
            eta_squared = ss_between / ss_total if ss_total != 0 else 0
            
            # Degrees of freedom
            df_between = len(clean_groups) - 1
            df_within = sum(len(group) for group in clean_groups) - len(clean_groups)
            
            # Determine significance
            alpha = 0.05
            is_significant = p_value < alpha
            
            results = {
                'test_type': 'One-way ANOVA',
                'number_of_groups': len(clean_groups),
                'total_sample_size': sum(len(group) for group in clean_groups),
                'f_statistic': float(f_stat),
                'p_value': float(p_value),
                'df_between': df_between,
                'df_within': df_within,
                'eta_squared': float(eta_squared),
                'group_statistics': group_stats,
                'is_significant': is_significant,
                'interpretation': HypothesisTests._interpret_anova_results(
                    p_value, f_stat, is_significant, eta_squared
                )
            }
            
            # Post-hoc tests if significant
            if is_significant and len(clean_groups) > 2:
                posthoc_results = HypothesisTests._tukey_hsd_posthoc(clean_groups, group_names)
                results['posthoc_tests'] = posthoc_results
            
            return results
            
        except Exception as e:
            return {'error': str(e)}
    
    @staticmethod
    def wilcoxon_signed_rank(data1: pd.Series, data2: pd.Series = None,
                           alternative: str = 'two-sided') -> Dict[str, Any]:
        """
        Perform Wilcoxon signed-rank test.
        
        Args:
            data1 (pd.Series): First dataset or differences
            data2 (pd.Series): Second dataset (for paired comparison) or None
            alternative (str): 'two-sided', 'less', 'greater'
            
        Returns:
            Dict[str, Any]: Test results
        """
        try:
            if data2 is not None:
                # Paired comparison
                aligned_data = pd.DataFrame({'data1': data1, 'data2': data2}).dropna()
                if len(aligned_data) < 5:
                    return {'error': 'Insufficient paired data (need at least 5 complete pairs)'}
                
                differences = aligned_data['data2'] - aligned_data['data1']
                test_data = differences[differences != 0]  # Remove ties (zero differences)
                test_type = 'Wilcoxon Signed-Rank Test (Paired)'
            else:
                # One-sample test against zero
                test_data = data1.dropna()
                if len(test_data) < 5:
                    return {'error': 'Insufficient data (need at least 5 observations)'}
                test_type = 'Wilcoxon Signed-Rank Test (One-sample)'
            
            if len(test_data) == 0:
                return {'error': 'No non-zero differences found'}
            
            # Perform test
            w_stat, p_value = stats.wilcoxon(test_data, alternative=alternative)
            
            # Calculate effect size (r = Z / sqrt(N))
            n = len(test_data)
            z_score = stats.norm.ppf(1 - p_value/2) if alternative == 'two-sided' else stats.norm.ppf(1 - p_value)
            effect_size_r = abs(z_score) / np.sqrt(n)
            
            # Determine significance
            alpha = 0.05
            is_significant = p_value < alpha
            
            results = {
                'test_type': test_type,
                'sample_size': len(test_data),
                'w_statistic': float(w_stat),
                'p_value': float(p_value),
                'alternative': alternative,
                'effect_size_r': float(effect_size_r),
                'median': float(test_data.median()),
                'is_significant': is_significant,
                'interpretation': HypothesisTests._interpret_wilcoxon_results(
                    p_value, is_significant, alternative
                )
            }
            
            return results
            
        except Exception as e:
            return {'error': str(e)}
    
    @staticmethod
    def mann_whitney_u(group1: pd.Series, group2: pd.Series,
                      alternative: str = 'two-sided') -> Dict[str, Any]:
        """
        Perform Mann-Whitney U test (independent samples).
        
        Args:
            group1 (pd.Series): First group data
            group2 (pd.Series): Second group data
            alternative (str): 'two-sided', 'less', 'greater'
            
        Returns:
            Dict[str, Any]: Test results
        """
        try:
            # Remove null values
            clean_group1 = group1.dropna()
            clean_group2 = group2.dropna()
            
            if len(clean_group1) < 3 or len(clean_group2) < 3:
                return {'error': 'Insufficient data (need at least 3 observations in each group)'}
            
            # Perform test
            u_stat, p_value = stats.mannwhitneyu(clean_group1, clean_group2, 
                                               alternative=alternative)
            
            # Calculate effect size (r = Z / sqrt(N))
            n1, n2 = len(clean_group1), len(clean_group2)
            z_score = stats.norm.ppf(1 - p_value/2) if alternative == 'two-sided' else stats.norm.ppf(1 - p_value)
            effect_size_r = abs(z_score) / np.sqrt(n1 + n2)
            
            # Determine significance
            alpha = 0.05
            is_significant = p_value < alpha
            
            results = {
                'test_type': 'Mann-Whitney U Test',
                'group1_size': n1,
                'group2_size': n2,
                'group1_median': float(clean_group1.median()),
                'group2_median': float(clean_group2.median()),
                'u_statistic': float(u_stat),
                'p_value': float(p_value),
                'alternative': alternative,
                'effect_size_r': float(effect_size_r),
                'is_significant': is_significant,
                'interpretation': HypothesisTests._interpret_mann_whitney_results(
                    p_value, is_significant, alternative
                )
            }
            
            return results
            
        except Exception as e:
            return {'error': str(e)}
    
    @staticmethod
    def _interpret_ttest_results(p_value: float, t_stat: float, is_significant: bool,
                               alternative: str, test_type: str) -> str:
        """Generate interpretation for t-test results."""
        interpretation = []
        
        if is_significant:
            interpretation.append(f"✅ Statistically significant result (p = {p_value:.4f})")
        else:
            interpretation.append(f"❌ No statistically significant difference found (p = {p_value:.4f})")
        
        # Effect size interpretation for Cohen's d
        # This will be added by the calling function
        
        # Direction interpretation
        if alternative == 'two-sided':
            direction = "differs from" if test_type == 'one_sample' else "different from each other"
        elif alternative == 'greater':
            direction = "is greater than" if test_type == 'one_sample' else "Group 1 is greater than Group 2"
        else:
            direction = "is less than" if test_type == 'one_sample' else "Group 1 is less than Group 2"
        
        interpretation.append(f"📊 Test direction: {direction}")
        
        return " ".join(interpretation)
    
    @staticmethod
    def _interpret_anova_results(p_value: float, f_stat: float, is_significant: bool,
                               eta_squared: float) -> str:
        """Generate interpretation for ANOVA results."""
        interpretation = []
        
        if is_significant:
            interpretation.append(f"✅ Statistically significant group differences (p = {p_value:.4f})")
            interpretation.append("📊 At least one group mean differs significantly from the others")
        else:
            interpretation.append(f"❌ No statistically significant group differences (p = {p_value:.4f})")
        
        # Effect size interpretation
        if eta_squared < 0.01:
            effect_size = "negligible"
        elif eta_squared < 0.06:
            effect_size = "small"
        elif eta_squared < 0.14:
            effect_size = "medium"
        else:
            effect_size = "large"
        
        interpretation.append(f"📈 Effect size (η² = {eta_squared:.3f}): {effect_size}")
        
        return " ".join(interpretation)
    
    @staticmethod
    def _interpret_wilcoxon_results(p_value: float, is_significant: bool, alternative: str) -> str:
        """Generate interpretation for Wilcoxon test results."""
        interpretation = []
        
        if is_significant:
            interpretation.append(f"✅ Statistically significant result (p = {p_value:.4f})")
        else:
            interpretation.append(f"❌ No statistically significant difference found (p = {p_value:.4f})")
        
        interpretation.append("📊 Non-parametric test suitable when normality assumptions are violated")
        
        return " ".join(interpretation)
    
    @staticmethod
    def _interpret_mann_whitney_results(p_value: float, is_significant: bool, alternative: str) -> str:
        """Generate interpretation for Mann-Whitney U test results."""
        interpretation = []
        
        if is_significant:
            interpretation.append(f"✅ Statistically significant difference between groups (p = {p_value:.4f})")
        else:
            interpretation.append(f"❌ No statistically significant difference between groups (p = {p_value:.4f})")
        
        interpretation.append("📊 Non-parametric alternative to two-sample t-test")
        
        return " ".join(interpretation)
    
    @staticmethod
    def _tukey_hsd_posthoc(groups: List[pd.Series], group_names: List[str] = None) -> List[Dict[str, Any]]:
        """
        Perform Tukey HSD post-hoc test.
        Note: This is a simplified implementation. For production use, consider using statsmodels.
        """
        try:
            from itertools import combinations
            
            results = []
            n_groups = len(groups)
            
            # Calculate MSE (Mean Square Error) from ANOVA
            all_data = pd.concat(groups)
            grand_mean = all_data.mean()
            
            # Within-group sum of squares
            ss_within = sum(sum((group - group.mean())**2) for group in groups)
            df_within = sum(len(group) for group in groups) - n_groups
            mse = ss_within / df_within
            
            # Pairwise comparisons
            for i, j in combinations(range(n_groups), 2):
                group1, group2 = groups[i], groups[j]
                name1 = group_names[i] if group_names else f'Group {i+1}'
                name2 = group_names[j] if group_names else f'Group {j+1}'
                
                # Calculate Tukey HSD statistic
                mean_diff = group1.mean() - group2.mean()
                n1, n2 = len(group1), len(group2)
                
                # Standard error
                se = np.sqrt(mse * (1/n1 + 1/n2))
                
                # Q statistic (simplified - would need Studentized range distribution for exact p-values)
                q_stat = abs(mean_diff) / se
                
                results.append({
                    'comparison': f'{name1} vs {name2}',
                    'mean_difference': float(mean_diff),
                    'q_statistic': float(q_stat),
                    'significant': q_stat > 3.0  # Rough approximation
                })
            
            return results
            
        except Exception:
            return [{'error': 'Could not perform post-hoc analysis'}]
    
    @staticmethod
    def two_way_anova(df: pd.DataFrame, dependent_var: str, factor1: str, factor2: str) -> Dict[str, Any]:
        """
        Perform two-way ANOVA.
        
        Args:
            df (pd.DataFrame): The dataframe containing the data
            dependent_var (str): The dependent (numerical) variable
            factor1 (str): First categorical factor
            factor2 (str): Second categorical factor
            
        Returns:
            Dict[str, Any]: Two-way ANOVA results
        """
        try:
            # Clean data - remove rows with missing values in any of the variables
            clean_df = df[[dependent_var, factor1, factor2]].dropna()
            
            if len(clean_df) < 4:
                return {'error': 'Insufficient data (need at least 4 observations)'}
            
            # Check that we have at least 2 levels in each factor
            factor1_levels = clean_df[factor1].nunique()
            factor2_levels = clean_df[factor2].nunique()
            
            if factor1_levels < 2 or factor2_levels < 2:
                return {'error': 'Each factor must have at least 2 levels'}
            
            # Calculate group means and overall statistics
            overall_mean = clean_df[dependent_var].mean()
            n_total = len(clean_df)
            
            # Group by factors
            factor1_groups = clean_df.groupby(factor1)[dependent_var]
            factor2_groups = clean_df.groupby(factor2)[dependent_var]
            interaction_groups = clean_df.groupby([factor1, factor2])[dependent_var]
            
            # Calculate sum of squares
            # Total sum of squares
            ss_total = ((clean_df[dependent_var] - overall_mean) ** 2).sum()
            
            # Sum of squares for factor 1
            ss_factor1 = 0
            for name, group in factor1_groups:
                group_mean = group.mean()
                group_size = len(group)
                ss_factor1 += group_size * (group_mean - overall_mean) ** 2
            
            # Sum of squares for factor 2
            ss_factor2 = 0
            for name, group in factor2_groups:
                group_mean = group.mean()
                group_size = len(group)
                ss_factor2 += group_size * (group_mean - overall_mean) ** 2
            
            # Sum of squares for interaction
            ss_interaction = 0
            for (f1_level, f2_level), group in interaction_groups:
                if len(group) > 0:
                    group_mean = group.mean()
                    group_size = len(group)
                    
                    # Expected mean under no interaction
                    f1_mean = factor1_groups.get_group(f1_level).mean()
                    f2_mean = factor2_groups.get_group(f2_level).mean()
                    expected_mean = f1_mean + f2_mean - overall_mean
                    
                    ss_interaction += group_size * (group_mean - expected_mean) ** 2
            
            # Sum of squares error (within groups)
            ss_error = 0
            for (f1_level, f2_level), group in interaction_groups:
                if len(group) > 1:
                    group_mean = group.mean()
                    ss_error += ((group - group_mean) ** 2).sum()
            
            # Degrees of freedom
            df_factor1 = factor1_levels - 1
            df_factor2 = factor2_levels - 1
            df_interaction = df_factor1 * df_factor2
            df_error = n_total - factor1_levels * factor2_levels
            df_total = n_total - 1
            
            # Mean squares
            ms_factor1 = ss_factor1 / df_factor1 if df_factor1 > 0 else 0
            ms_factor2 = ss_factor2 / df_factor2 if df_factor2 > 0 else 0
            ms_interaction = ss_interaction / df_interaction if df_interaction > 0 else 0
            ms_error = ss_error / df_error if df_error > 0 else 1e-10  # Avoid division by zero
            
            # F-statistics
            f_factor1 = ms_factor1 / ms_error if ms_error > 0 else 0
            f_factor2 = ms_factor2 / ms_error if ms_error > 0 else 0
            f_interaction = ms_interaction / ms_error if ms_error > 0 else 0
            
            # P-values
            from scipy.stats import f as f_dist
            p_factor1 = 1 - f_dist.cdf(f_factor1, df_factor1, df_error) if f_factor1 > 0 else 1.0
            p_factor2 = 1 - f_dist.cdf(f_factor2, df_factor2, df_error) if f_factor2 > 0 else 1.0
            p_interaction = 1 - f_dist.cdf(f_interaction, df_interaction, df_error) if f_interaction > 0 else 1.0
            
            # Effect sizes (partial eta-squared)
            eta2_factor1 = ss_factor1 / (ss_factor1 + ss_error) if (ss_factor1 + ss_error) > 0 else 0
            eta2_factor2 = ss_factor2 / (ss_factor2 + ss_error) if (ss_factor2 + ss_error) > 0 else 0
            eta2_interaction = ss_interaction / (ss_interaction + ss_error) if (ss_interaction + ss_error) > 0 else 0
            
            # Determine significance
            alpha = 0.05
            is_significant_factor1 = p_factor1 < alpha
            is_significant_factor2 = p_factor2 < alpha
            is_significant_interaction = p_interaction < alpha
            
            # Create descriptive statistics
            descriptive_stats = []
            for (f1_level, f2_level), group in interaction_groups:
                if len(group) > 0:
                    descriptive_stats.append({
                        factor1: str(f1_level),
                        factor2: str(f2_level),
                        'n': len(group),
                        'mean': float(group.mean()),
                        'std': float(group.std()),
                        'min': float(group.min()),
                        'max': float(group.max())
                    })
            
            results = {
                'test_type': 'Two-Way ANOVA',
                'dependent_variable': dependent_var,
                'factor1': factor1,
                'factor2': factor2,
                'sample_size': n_total,
                'factor1_levels': factor1_levels,
                'factor2_levels': factor2_levels,
                
                # Factor 1 results
                'f_factor1': float(f_factor1),
                'p_factor1': float(p_factor1),
                'df_factor1': df_factor1,
                'eta2_factor1': float(eta2_factor1),
                'is_significant_factor1': is_significant_factor1,
                
                # Factor 2 results
                'f_factor2': float(f_factor2),
                'p_factor2': float(p_factor2),
                'df_factor2': df_factor2,
                'eta2_factor2': float(eta2_factor2),
                'is_significant_factor2': is_significant_factor2,
                
                # Interaction results
                'f_interaction': float(f_interaction),
                'p_interaction': float(p_interaction),
                'df_interaction': df_interaction,
                'eta2_interaction': float(eta2_interaction),
                'is_significant_interaction': is_significant_interaction,
                
                # Error term
                'df_error': df_error,
                'ms_error': float(ms_error),
                
                # Descriptive statistics
                'descriptive_statistics': descriptive_stats,
                
                'interpretation': HypothesisTests._interpret_two_way_anova_results(
                    p_factor1, p_factor2, p_interaction,
                    is_significant_factor1, is_significant_factor2, is_significant_interaction,
                    eta2_factor1, eta2_factor2, eta2_interaction,
                    factor1, factor2
                )
            }
            
            return results
            
        except Exception as e:
            return {'error': str(e)}
    
    @staticmethod
    def _interpret_two_way_anova_results(p_factor1: float, p_factor2: float, p_interaction: float,
                                       sig_factor1: bool, sig_factor2: bool, sig_interaction: bool,
                                       eta2_factor1: float, eta2_factor2: float, eta2_interaction: float,
                                       factor1_name: str, factor2_name: str) -> str:
        """Generate interpretation for two-way ANOVA results."""
        interpretation = []
        
        # Main effects
        if sig_factor1:
            interpretation.append(f"✅ Significant main effect for {factor1_name} (p = {p_factor1:.4f})")
        else:
            interpretation.append(f"❌ No significant main effect for {factor1_name} (p = {p_factor1:.4f})")
        
        if sig_factor2:
            interpretation.append(f"✅ Significant main effect for {factor2_name} (p = {p_factor2:.4f})")
        else:
            interpretation.append(f"❌ No significant main effect for {factor2_name} (p = {p_factor2:.4f})")
        
        # Interaction effect
        if sig_interaction:
            interpretation.append(f"✅ Significant interaction effect between {factor1_name} and {factor2_name} (p = {p_interaction:.4f})")
            interpretation.append(f"🔄 The effect of {factor1_name} depends on the level of {factor2_name}")
        else:
            interpretation.append(f"❌ No significant interaction effect (p = {p_interaction:.4f})")
        
        # Effect sizes
        def interpret_eta_squared(eta2):
            if eta2 < 0.01:
                return "negligible"
            elif eta2 < 0.06:
                return "small"
            elif eta2 < 0.14:
                return "medium"
            else:
                return "large"
        
        interpretation.append(f"📈 Effect sizes: {factor1_name} (η² = {eta2_factor1:.3f}, {interpret_eta_squared(eta2_factor1)}), {factor2_name} (η² = {eta2_factor2:.3f}, {interpret_eta_squared(eta2_factor2)}), Interaction (η² = {eta2_interaction:.3f}, {interpret_eta_squared(eta2_interaction)})")
        
        return " ".join(interpretation)
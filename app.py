import streamlit as st
import pandas as pd
import numpy as np
from utils.data_processor import DataProcessor
from utils.statistics_calculator import StatisticsCalculator
import io

# Configure page
st.set_page_config(
    page_title="Statistical Analysis App",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 3rem;
    }
    .feature-box {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
        margin: 1rem 0;
    }
    .upload-section {
        background: #ffffff;
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        margin: 2rem 0;
    }
</style>
""", unsafe_allow_html=True)

def main():
    # Header
    st.markdown('<h1 class="main-header">📊 Statistical Analysis App</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Professional Statistical Analysis - Upload CSV, Analyze Data, Generate Insights</p>', unsafe_allow_html=True)
    
    # Initialize session state
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'data_processor' not in st.session_state:
        st.session_state.data_processor = None
    if 'variable_types' not in st.session_state:
        st.session_state.variable_types = {}
    
    # Sidebar
    with st.sidebar:
        st.markdown("### 🔧 Navigation")
        st.markdown("Upload your CSV file to get started with statistical analysis.")
        
        if st.session_state.data is not None:
            st.success(f"✅ Data loaded: {st.session_state.data.shape[0]} rows, {st.session_state.data.shape[1]} columns")
            
            st.markdown("### 📋 Quick Stats")
            st.metric("Total Rows", st.session_state.data.shape[0])
            st.metric("Total Columns", st.session_state.data.shape[1])
            st.metric("Missing Values", st.session_state.data.isnull().sum().sum())

    # Main content area
    if st.session_state.data is None:
        # File upload section
        st.markdown('<div class="upload-section">', unsafe_allow_html=True)
        st.markdown("### 📁 Upload Your Data")
        
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type=['csv'],
            help="Upload a CSV file to begin statistical analysis"
        )
        
        if uploaded_file is not None:
            try:
                # Read the CSV file
                df = pd.read_csv(uploaded_file)
                
                # Initialize data processor
                data_processor = DataProcessor()
                processed_data = data_processor.process_data(df)
                
                # Store in session state
                st.session_state.data = processed_data
                st.session_state.data_processor = data_processor
                st.session_state.variable_types = data_processor.detect_variable_types(processed_data)
                
                st.success("✅ File uploaded successfully!")
                st.rerun()
                
            except Exception as e:
                st.error(f"❌ Error reading file: {str(e)}")
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Features overview
        st.markdown("### 🚀 Features")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            <div class="feature-box">
                <h4>📊 Descriptive Statistics</h4>
                <p>Complete statistical summary including mean, median, mode, standard deviation, variance, quartiles, skewness, and kurtosis.</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="feature-box">
                <h4>📈 Data Visualization</h4>
                <p>Interactive charts including histograms, box plots, scatter plots, bar charts, and correlation heatmaps.</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="feature-box">
                <h4>🔗 Cross Tabulation</h4>
                <p>Frequency tables, contingency tables, and cross-tabulation analysis for categorical variables.</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Sample data option
        st.markdown("### 🎯 Try with Sample Data")
        if st.button("Load Sample Dataset"):
            # Create sample data
            np.random.seed(42)
            sample_data = pd.DataFrame({
                'Age': np.random.normal(35, 10, 100).astype(int),
                'Income': np.random.normal(50000, 15000, 100),
                'Gender': np.random.choice(['Male', 'Female'], 100),
                'Education': np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], 100),
                'Satisfaction': np.random.choice(['Low', 'Medium', 'High'], 100),
                'Score': np.random.normal(75, 15, 100)
            })
            
            # Process sample data
            data_processor = DataProcessor()
            processed_data = data_processor.process_data(sample_data)
            
            # Store in session state
            st.session_state.data = processed_data
            st.session_state.data_processor = data_processor
            st.session_state.variable_types = data_processor.detect_variable_types(processed_data)
            
            st.success("✅ Sample data loaded!")
            st.rerun()
    
    else:
        # Data overview section
        st.markdown("### 📋 Data Overview")
        
        # Data preview
        with st.expander("🔍 Data Preview", expanded=True):
            st.dataframe(st.session_state.data.head(10), use_container_width=True)
        
        # Variable types section
        st.markdown("### 🔧 Variable Type Detection")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("**Detected Variable Types:**")
            for var, var_type in st.session_state.variable_types.items():
                color = {"numerical": "🔢", "categorical": "📋", "ordinal": "📊"}
                st.write(f"{color.get(var_type, '❓')} **{var}**: {var_type}")
        
        with col2:
            st.markdown("**Manual Override:**")
            selected_var = st.selectbox("Select variable to modify:", list(st.session_state.variable_types.keys()))
            new_type = st.selectbox("New type:", ["numerical", "categorical", "ordinal"])
            
            if st.button("Update Variable Type"):
                st.session_state.variable_types[selected_var] = new_type
                st.success(f"✅ Updated {selected_var} to {new_type}")
                st.rerun()
        
        # Data summary
        st.markdown("### 📊 Data Summary")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Rows", st.session_state.data.shape[0])
        with col2:
            st.metric("Total Columns", st.session_state.data.shape[1])
        with col3:
            st.metric("Missing Values", st.session_state.data.isnull().sum().sum())
        with col4:
            numeric_cols = len([col for col, dtype in st.session_state.variable_types.items() if dtype == 'numerical'])
            st.metric("Numeric Variables", numeric_cols)
        
        # Quick actions
        st.markdown("### ⚡ Quick Actions")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            if st.button("📊 View Descriptive Statistics", use_container_width=True):
                st.switch_page("pages/1_📊_Descriptive_Statistics.py")
        
        with col2:
            if st.button("📈 Create Visualizations", use_container_width=True):
                st.switch_page("pages/2_📈_Data_Visualization.py")
        
        with col3:
            if st.button("🔗 Cross Tabulation", use_container_width=True):
                st.switch_page("pages/3_🔗_Cross_Tabulation.py")
        
        with col4:
            # Download processed data
            csv_buffer = io.StringIO()
            st.session_state.data.to_csv(csv_buffer, index=False)
            st.download_button(
                label="💾 Download Data",
                data=csv_buffer.getvalue(),
                file_name="processed_data.csv",
                mime="text/csv",
                use_container_width=True
            )
        
        # Reset option
        if st.button("🔄 Upload New Data"):
            for key in ['data', 'data_processor', 'variable_types']:
                if key in st.session_state:
                    del st.session_state[key]
            st.rerun()

if __name__ == "__main__":
    main()

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sdv.single_table import CTGANSynthesizer
from sdv.metadata import SingleTableMetadata
from sdv.evaluation.single_table import evaluate_quality
import logging
from scipy.stats import ks_2samp
import numpy as np
from faker import Faker
import warnings

# Suppress warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Fallback Jensen-Shannon divergence implementation
try:
    from scipy.stats import jensenshannon
except ImportError:
    logger.warning("jensenshannon not found in scipy.stats. Using custom implementation.")
    def jensenshannon(p, q):
        p = np.asarray(p)
        q = np.asarray(q)
        p = p / np.sum(p)
        q = q / np.sum(q)
        m = (p + q) / 2
        left = np.where(p > 0, p * np.log(p / m), 0)
        right = np.where(q > 0, q * np.log(q / m), 0)
        return np.sqrt(np.sum(left + right) / 2)

def load_data(file):
    """Load Excel or CSV file from a Streamlit file uploader."""
    try:
        ext = Path(file.name).suffix.lower()
        if ext == '.csv':
            df = pd.read_csv(file)
        elif ext in ['.xls', '.xlsx']:
            df = pd.read_excel(file)
        else:
            st.error("Unsupported file format. Please upload a .csv, .xls, or .xlsx file.")
            return None

        if 'Cost of Goods Sold (COGS)' in df.columns:
            df['Cost of Goods Sold (COGS)'] = df['Cost of Goods Sold (COGS)'].apply(clean_cogs)
            df['Cost of Goods Sold (COGS)'] = pd.to_numeric(df['Cost of Goods Sold (COGS)'], errors='coerce')

        return df
    except Exception as e:
        st.error(f"Error loading file: {e}")
        return None

def clean_cogs(value):
    """Convert COGS string to numeric, handling edge cases."""
    try:
        if pd.isna(value):
            return pd.NA
        if isinstance(value, (int, float)):
            return float(value)
        value = str(value).strip().replace('$', '').replace(',', '')
        if '$' in value[1:]:
            value = value.split('$')[1]
        if 'B' in value.upper():
            return float(value.upper().replace('B', '')) * 1e9
        elif 'M' in value.upper():
            return float(value.upper().replace('M', '')) * 1e6
        elif 'K' in value.upper():
            return float(value.upper().replace('K', '')) * 1e3
        else:
            return float(value)
    except (ValueError, TypeError) as e:
        return pd.NA

def preprocess_extreme_values(df, columns=['Supplier Count', 'Cost of Goods Sold (COGS)', 'Total Implementation Cost']):
    """Apply log-transformation and cap outliers for skewed numerical columns."""
    df_transformed = df.copy()
    transforms = {}
    for col in columns:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            if df[col].min() < 0:
                continue
            cap = df[col].quantile(0.99)
            df_transformed[col] = df[col].clip(upper=cap)
            df_transformed[col] = np.log1p(df_transformed[col])
            transforms[col] = 'log1p'
    return df_transformed, transforms

def reverse_transform(df, transforms):
    """Reverse log-transformation for specified columns."""
    df_transformed = df.copy()
    for col, transform in transforms.items():
        if transform == 'log1p':
            df_transformed[col] = np.expm1(df_transformed[col])
    return df_transformed

def clean_data(df, missing_threshold=0.5):
    """Clean data: impute missing values, drop invariant columns."""
    df = df.replace(['', 'N/A', 'None'], pd.NA)
    for col in df.columns:
        if df[col].isna().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].mean())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])
    df = df.dropna()
    original_columns = df.columns.tolist()
    df = df.loc[:, df.isna().mean() < missing_threshold]
    invariant_cols = [col for col in df.columns if df[col].nunique() <= 1 and col != 'Company Name']
    dropped_data = df[invariant_cols].copy() if invariant_cols else pd.DataFrame()
    df_cleaned = df.drop(columns=invariant_cols)
    df_cleaned, transforms = preprocess_extreme_values(df_cleaned)
    return df_cleaned, dropped_data, transforms

def infer_industry(df):
    """Infer Industry column from Company Name with robust rules."""
    def infer(company):
        company = company.lower()
        mappings = {
            'Auto Services': ['tire', 'auto', 'pep boys', 'jiffy lube', 'mavis', 'les schwab'],
            'Agriculture/Fertilizer': ['fertilizer', 'agro', 'bayer', 'novozymes', 'crop'],
            'Steel/Metals': ['steel', 'iron', 'metals', 'stainless'],
            'Automotive': ['ford', 'volvo', 'rivian', 'bugatti', 'motorcycles'],
            'Tech/Software': ['microsoft', 'nvidia', 'zoom', 'openai', 'snowflake'],
            'Pharma/Healthcare': ['novartis', 'medtronic', 'illumina', 'health'],
            'Tire Manufacturing': ['michelin', 'pirelli', 'maxxis', 'yokohama']
        }
        for industry, keywords in mappings.items():
            if any(keyword in company for keyword in keywords):
                return industry
        return 'Other'
    df['Industry'] = df['Company Name'].apply(infer)
    return df

def synthesize_data(df, n_synthetic_rows, ctgan_params, invariant_cols):
    """Synthesize data using CTGAN with progress bar."""
    existing_invariant_cols = [col for col in invariant_cols if col in df.columns]
    df_for_synthesis = df.drop(columns=['Company Name'] + existing_invariant_cols, errors='ignore')
    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(df_for_synthesis)
    categorical_columns = ['SCM Practices', 'Technology Utilized', 'Supply Chain Agility',
                          'Supply Chain Integration Level', 'Industry']
    for col in categorical_columns:
        if col in df_for_synthesis.columns:
            metadata.update_column(column_name=col, sdtype='categorical')
    try:
        synthesizer = CTGANSynthesizer(metadata, **ctgan_params)
        synthesizer.fit(df_for_synthesis)
        synthetic_data = synthesizer.sample(num_rows=n_synthetic_rows)
    except Exception as e:
        st.error(f"CTGAN synthesis failed: {e}")
        return None, None

    fake = Faker()
    synthetic_data['Company Name'] = [fake.company() for _ in range(n_synthetic_rows)]
    return synthetic_data, metadata

def combine_data(synthetic_data, dropped_data, original_columns, transforms):
    """Combine synthetic data with dropped invariant columns and reverse transformations."""
    synthetic_data = synthetic_data.copy()
    synthetic_data = reverse_transform(synthetic_data, transforms)
    if not dropped_data.empty:
        constants = dropped_data.iloc[0]
        for col in dropped_data.columns:
            synthetic_data[col] = constants[col]
    synthetic_data = synthetic_data.reindex(columns=original_columns)
    if set(synthetic_data.columns) != set(original_columns):
        synthetic_data = synthetic_data.reindex(columns=original_columns)
    return synthetic_data

def compare_data(original_df, synthetic_data, metadata):
    """Compare original and synthetic data with statistical calculations."""
    st.subheader("Statistical Summary Comparison")
    eval_metadata = SingleTableMetadata()
    eval_metadata.detect_from_dataframe(original_df.drop(columns=['Company Name']))
    
    categorical_columns = ['SCM Practices', 'Technology Utilized', 'Supply Chain Agility',
                          'Supply Chain Integration Level', 'Industry']
    for col in categorical_columns:
        if col in original_df.columns:
            eval_metadata.update_column(column_name=col, sdtype='categorical')

    def get_summary_df(df, label):
        numeric_summary = df.describe().transpose()[['mean', 'std', 'min', 'max']]
        st.write(f"**{label}**")
        st.dataframe(numeric_summary)

    get_summary_df(original_df, "Original Data")
    get_summary_df(synthetic_data, "Synthetic Data")

    st.subheader("Visual Data Comparison")
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    sns.kdeplot(data=original_df, x='Lead Time (days)', ax=axes[0], label='Original', color='blue', fill=True)
    sns.kdeplot(data=synthetic_data, x='Lead Time (days)', ax=axes[0], label='Synthetic', color='red', fill=True)
    axes[0].set_title('Distribution of Lead Time (days)')
    axes[0].legend()
    
    original_counts = original_df['Supply Chain Agility'].value_counts(normalize=True).reset_index()
    synthetic_counts = synthetic_data['Supply Chain Agility'].value_counts(normalize=True).reset_index()
    
    sns.barplot(data=original_counts, x='Supply Chain Agility', y='proportion', ax=axes[1], color='blue', label='Original')
    sns.barplot(data=synthetic_counts, x='Supply Chain Agility', y='proportion', ax=axes[1], color='red', label='Synthetic', alpha=0.6)
    axes[1].set_title('Distribution of Supply Chain Agility')
    axes[1].legend()

    st.pyplot(fig)


st.title("Data Synthesis with CTGAN")
st.write("This app synthesizes a new dataset based on an uploaded original dataset.")

uploaded_file = st.file_uploader("Upload your data file (CSV or Excel)", type=["csv", "xlsx", "xls"])

if uploaded_file is not None:
    original_df = load_data(uploaded_file)
    if original_df is not None:
        st.subheader("Original Data")
        st.dataframe(original_df.head())
        
        st.write("Data cleaning and preprocessing...")
        df_cleaned, dropped_data, transforms = clean_data(original_df)
        df_cleaned = infer_industry(df_cleaned)
        
        n_synthetic_rows = st.slider("Number of synthetic rows to generate", min_value=10, max_value=1000, value=len(original_df) * 10)

        if st.button("Synthesize Data"):
            with st.spinner("Training CTGAN and synthesizing data..."):
                ctgan_params = {'epochs': 10}
                synthetic_data, metadata = synthesize_data(df_cleaned, n_synthetic_rows, ctgan_params, dropped_data.columns)
                
                if synthetic_data is not None:
                    synthetic_data_final = combine_data(synthetic_data, dropped_data, original_df.columns, transforms)
                    
                    st.success("Data synthesis complete!")
                    st.subheader("Synthetic Data")
                    st.dataframe(synthetic_data_final.head())
                    
                    csv = synthetic_data_final.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="Download Synthetic Data as CSV",
                        data=csv,
                        file_name='synthetic_data.csv',
                        mime='text/csv'
                    )
                    
                    compare_data(original_df, synthetic_data_final, metadata)
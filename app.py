"""
Customer Support Ticket Classification System - Streamlit App
Professional ticket classifier with NLP and priority assignment
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import os

# Import custom modules
from text_processing import TextPreprocessor, prepare_data_for_training, extract_keywords, calculate_text_stats
from models import (
    get_available_models,
    train_and_evaluate_model,
    compare_models,
    PRIORITY_MAP
)

# Page configuration
st.set_page_config(
    page_title="Ticket Classification System",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional Custom CSS
st.markdown("""
<style>
    /* Clean white background */
    .main {
        background-color: #ffffff;
    }
    
    /* Professional Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e40af 0%, #1e3a8a 100%);
        padding-top: 2rem;
    }
    
    [data-testid="stSidebar"] > div:first-child {
        background: linear-gradient(180deg, #1e40af 0%, #1e3a8a 100%);
    }
    
    /* All text in sidebar white */
    [data-testid="stSidebar"] * {
        color: white !important;
    }
    
    [data-testid="stSidebar"] h1 {
        color: white !important;
        font-size: 1.5rem !important;
        font-weight: 700 !important;
        padding: 1rem;
        text-align: center;
        border-bottom: 2px solid rgba(255,255,255,0.2);
        margin-bottom: 1.5rem;
    }
    
    [data-testid="stSidebar"] h2 {
        color: white !important;
        font-size: 1.1rem !important;
        font-weight: 600 !important;
        margin-top: 1.5rem;
        padding: 0.5rem 1rem;
        background: rgba(255,255,255,0.1);
        border-radius: 8px;
    }
    
    [data-testid="stSidebar"] h3 {
        color: white !important;
    }
    
    [data-testid="stSidebar"] p {
        color: white !important;
    }
    
    [data-testid="stSidebar"] label {
        color: white !important;
        font-weight: 500 !important;
    }
    
    [data-testid="stSidebar"] span {
        color: white !important;
    }
    
    [data-testid="stSidebar"] div {
        color: white !important;
    }
    
    [data-testid="stSidebar"] .stRadio label {
        color: white !important;
    }
    
    [data-testid="stSidebar"] .stSelectbox label {
        color: white !important;
    }
    
    /* Selectbox - selected value and dropdown black text */
    [data-testid="stSidebar"] .stSelectbox {
        color: white !important;
    }
    
    /* Force all text inside selectbox to be black */
    [data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] {
        background-color: white !important;
        color: black !important;
        border: 1px solid rgba(255,255,255,0.3);
    }
    
    [data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] * {
        color: black !important;
    }
    
    [data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] > div {
        background-color: white !important;
        color: black !important;
    }
    
    [data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] div {
        color: black !important;
    }
    
    [data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] span {
        color: black !important;
    }
    
    [data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] svg {
        color: black !important;
        fill: black !important;
    }
    
    [data-testid="stSidebar"] .stSelectbox [data-baseweb="select"] [role="button"] {
        color: black !important;
        background-color: white !important;
    }
    
    [data-testid="stSidebar"] .stSelectbox [data-baseweb="select"] [role="button"] * {
        color: black !important;
    }
    
    [data-testid="stSidebar"] .stSelectbox [data-baseweb="select"] [role="button"] > div {
        color: black !important;
    }
    
    [data-testid="stSidebar"] .stSelectbox input {
        color: black !important;
    }
    
    [data-testid="stSidebar"] .stSelectbox option {
        color: black !important;
        background-color: white !important;
    }
    
    [data-testid="stSidebar"] [role="option"] {
        color: black !important;
        background-color: white !important;
    }
    
    [data-testid="stSidebar"] [role="listbox"] {
        background-color: white !important;
    }
    
    [data-testid="stSidebar"] [data-baseweb="popover"] {
        background-color: white !important;
    }
    
    [data-testid="stSidebar"] [data-baseweb="popover"] * {
        color: black !important;
    }
    
    [data-testid="stSidebar"] .stMarkdown {
        color: white !important;
    }
    
    /* Main content area */
    .block-container {
        padding: 2rem 3rem;
        max-width: 1200px;
    }
    
    /* Headers */
    h1 {
        color: #1e40af;
        font-weight: 700;
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
        padding-bottom: 1rem;
        border-bottom: 3px solid #3b82f6;
    }
    
    h2 {
        color: #1e3a8a;
        font-weight: 600;
        font-size: 1.8rem;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    
    h3 {
        color: #1e40af;
        font-weight: 600;
        font-size: 1.3rem;
        margin-top: 1.5rem;
    }
    
    /* Metric cards */
    div[data-testid="metric-container"] {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        border-left: 4px solid #3b82f6;
        transition: transform 0.2s;
    }
    
    div[data-testid="metric-container"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
    
    div[data-testid="metric-container"] label {
        color: #64748b;
        font-size: 0.9rem;
        font-weight: 600;
    }
    
    div[data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: #1e40af;
        font-size: 2rem;
        font-weight: 700;
    }
    
    /* Priority badges - clean solid colors */
    .priority-critical {
        background-color: #dc2626;
        color: white;
        padding: 6px 16px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.9rem;
        display: inline-block;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        animation: pulse 2s infinite;
    }
    
    .priority-high {
        background-color: #ea580c;
        color: white;
        padding: 6px 16px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.9rem;
        display: inline-block;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .priority-medium {
        background-color: #f59e0b;
        color: white;
        padding: 6px 16px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.9rem;
        display: inline-block;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .priority-low {
        background-color: #059669;
        color: white;
        padding: 6px 16px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.9rem;
        display: inline-block;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.8; }
    }
    
    /* Buttons */
    .stButton > button {
        background-color: #3b82f6;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s;
        box-shadow: 0 2px 4px rgba(59,130,246,0.3);
    }
    
    .stButton > button:hover {
        background-color: #2563eb;
        box-shadow: 0 4px 8px rgba(59,130,246,0.4);
        transform: translateY(-1px);
    }
    
    .stButton > button[kind="primary"] {
        background-color: #1e40af;
    }
    
    .stButton > button[kind="primary"]:hover {
        background-color: #1e3a8a;
    }
    
    /* Text areas */
    .stTextArea textarea {
        border: 2px solid #e5e7eb;
        border-radius: 8px;
        padding: 1rem;
        font-size: 1rem;
        transition: border-color 0.3s;
    }
    
    .stTextArea textarea:focus {
        border-color: #3b82f6;
        box-shadow: 0 0 0 3px rgba(59,130,246,0.1);
    }
    
    /* Expanders */
    div[data-testid="stExpander"] {
        background-color: #f8fafc;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        margin-bottom: 1rem;
    }
    
    div[data-testid="stExpander"] summary {
        font-weight: 600;
        color: #1e40af;
    }
    
    /* DataFrames */
    .dataframe {
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        overflow: hidden;
    }
    
    .dataframe thead tr th {
        background-color: #f1f5f9 !important;
        color: #1e40af !important;
        font-weight: 600 !important;
        padding: 12px !important;
    }
    
    .dataframe tbody tr:hover {
        background-color: #f8fafc !important;
    }
    
    /* File uploader */
    [data-testid="stFileUploader"] {
        background-color: #f8fafc;
        border: 2px dashed #cbd5e1;
        border-radius: 8px;
        padding: 2rem;
    }
    
    /* Success/Info messages */
    .stSuccess {
        background-color: #d1fae5;
        color: #065f46;
        border-left: 4px solid #059669;
        border-radius: 4px;
        padding: 1rem;
    }
    
    .stInfo {
        background-color: #dbeafe;
        color: #1e3a8a;
        border-left: 4px solid #3b82f6;
        border-radius: 4px;
        padding: 1rem;
    }
    
    .stWarning {
        background-color: #fef3c7;
        color: #92400e;
        border-left: 4px solid #f59e0b;
        border-radius: 4px;
        padding: 1rem;
    }
    
    /* Remove default streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Divider */
    hr {
        margin: 2rem 0;
        border: none;
        border-top: 2px solid #e5e7eb;
    }
</style>
""", unsafe_allow_html=True)


def load_data():
    """Load training data"""
    data_path = os.path.join(os.path.dirname(__file__), 'data', 'tickets_dataset_large.csv')
    if not os.path.exists(data_path):
        # Fallback to small dataset
        data_path = os.path.join(os.path.dirname(__file__), 'data', 'tickets_dataset.csv')
    df = pd.read_csv(data_path)
    return df


def train_model(model_class, df):
    """Train selected model"""
    from sklearn.model_selection import train_test_split
    
    X, y, preprocessor = prepare_data_for_training(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    model, metrics = train_and_evaluate_model(
        model_class, X_train, X_test, y_train, y_test
    )
    
    return model, metrics, X_test, y_test


def plot_category_distribution(df):
    """Plot category distribution"""
    category_counts = df['category'].value_counts()
    
    fig = go.Figure(data=[
        go.Bar(x=category_counts.index, y=category_counts.values,
               marker_color='#1f77b4')
    ])
    
    fig.update_layout(
        title='Ticket Category Distribution',
        xaxis_title='Category',
        yaxis_title='Count',
        template='plotly_white',
        height=400
    )
    
    return fig


def plot_priority_distribution(predictions):
    """Plot priority distribution"""
    priorities = [PRIORITY_MAP.get(cat, 'low') for cat in predictions]
    priority_counts = pd.Series(priorities).value_counts()
    
    colors = {
        'critical': '#cc0000',
        'high': '#ff4444',
        'medium': '#ffaa00',
        'low': '#00C851'
    }
    
    fig = go.Figure(data=[
        go.Pie(labels=priority_counts.index, values=priority_counts.values,
               marker=dict(colors=[colors.get(p, '#999') for p in priority_counts.index]))
    ])
    
    fig.update_layout(
        title='Priority Distribution',
        template='plotly_white',
        height=400
    )
    
    return fig


def plot_confusion_matrix(model, X_test, y_test):
    """Plot confusion matrix"""
    cm = model.get_confusion_matrix(X_test, y_test)
    classes = model.classes_
    
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=classes,
        y=classes,
        colorscale='Blues',
        text=cm,
        texttemplate='%{text}',
        textfont={"size": 10}
    ))
    
    fig.update_layout(
        title='Confusion Matrix',
        xaxis_title='Predicted',
        yaxis_title='Actual',
        template='plotly_white',
        height=500
    )
    
    return fig


def main():
    # Header
    st.title("🎫 Support Ticket Classification System")
    st.markdown("### Automated ticket categorization with priority assignment")
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Mode selection
        mode = st.radio(
            "Select Mode:",
            ["Single Ticket Classification", "Batch Processing", "Model Training & Evaluation"]
        )
        
        st.markdown("---")
        
        # Model selection
        st.subheader("Model Selection")
        models = get_available_models()
        selected_model_name = st.selectbox(
            "Choose classifier:",
            list(models.keys())
        )
        
        model_class = models[selected_model_name]
        
        st.markdown("---")
        st.info("💡 **Tip**: Train the model first before classifying tickets!")
    
    # Load data
    try:
        df = load_data()
        
        # Data overview
        with st.expander("📊 View Training Data"):
            st.dataframe(df.head(20), use_container_width=True)
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Total Tickets", len(df))
            with col2:
                st.metric("Categories", df['category'].nunique())
            
            st.plotly_chart(plot_category_distribution(df), use_container_width=True)
        
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return
    
    # Mode: Single Ticket Classification
    if mode == "Single Ticket Classification":
        st.header("🎯 Classify Single Ticket")
        
        # Train model if not in session state
        if 'model' not in st.session_state or st.session_state.get('model_name') != selected_model_name:
            with st.spinner('Training model...'):
                model, metrics, _, _ = train_model(model_class, df)
                st.session_state['model'] = model
                st.session_state['model_name'] = selected_model_name
                st.session_state['metrics'] = metrics
                st.success(f"✅ {selected_model_name} trained successfully!")
        
        model = st.session_state['model']
        
        # Ticket input
        ticket_text = st.text_area(
            "Enter support ticket:",
            height=150,
            placeholder="Example: I can't log into my account. Password reset is not working..."
        )
        
        col1, col2 = st.columns([1, 3])
        with col1:
            classify_btn = st.button("🔍 Classify Ticket", type="primary", use_container_width=True)
        
        if classify_btn and ticket_text:
            with st.spinner('Analyzing ticket...'):
                result = model.classify_ticket(ticket_text)
                
                st.markdown("---")
                st.subheader("📋 Classification Results")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Category", result['category'].replace('_', ' ').title())
                
                with col2:
                    priority = result['priority']
                    priority_html = f'<span class="priority-{priority}">{priority.upper()}</span>'
                    st.markdown(f"**Priority:** {priority_html}", unsafe_allow_html=True)
                
                with col3:
                    if result['confidence']:
                        st.metric("Confidence", f"{result['confidence']*100:.1f}%")
                
                # Additional analysis
                st.subheader("📊 Ticket Analysis")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**Keywords:**")
                    keywords = extract_keywords(ticket_text)
                    st.write(", ".join(keywords) if keywords else "No keywords detected")
                
                with col2:
                    stats = calculate_text_stats(ticket_text)
                    st.markdown("**Statistics:**")
                    st.write(f"- Words: {stats['word_count']}")
                    st.write(f"- Characters: {stats['char_count']}")
                    st.write(f"- Avg word length: {stats['avg_word_length']:.1f}")
        
        elif classify_btn:
            st.warning("⚠️ Please enter a ticket to classify")
    
    # Mode: Batch Processing
    elif mode == "Batch Processing":
        st.header("📦 Batch Ticket Processing")
        
        # Train model
        if 'model' not in st.session_state or st.session_state.get('model_name') != selected_model_name:
            with st.spinner('Training model...'):
                model, metrics, _, _ = train_model(model_class, df)
                st.session_state['model'] = model
                st.session_state['model_name'] = selected_model_name
                st.success(f"✅ {selected_model_name} trained!")
        
        model = st.session_state['model']
        
        # File upload
        uploaded_file = st.file_uploader(
            "Upload CSV file with tickets (must have 'text' column):",
            type=['csv']
        )
        
        if uploaded_file:
            batch_df = pd.read_csv(uploaded_file)
            
            if 'text' not in batch_df.columns:
                st.error("❌ CSV must contain a 'text' column")
                return
            
            st.success(f"✅ Loaded {len(batch_df)} tickets")
            
            if st.button("🚀 Process All Tickets", type="primary"):
                with st.spinner('Processing tickets...'):
                    # Classify all tickets
                    results = []
                    for text in batch_df['text']:
                        result = model.classify_ticket(text)
                        results.append(result)
                    
                    # Add results to dataframe
                    batch_df['predicted_category'] = [r['category'] for r in results]
                    batch_df['priority'] = [r['priority'] for r in results]
                    batch_df['confidence'] = [r['confidence'] for r in results]
                    
                    st.success("✅ Processing complete!")
                    
                    # Display results
                    st.subheader("📊 Results")
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total Processed", len(batch_df))
                    with col2:
                        st.metric("High Priority", sum(batch_df['priority'].isin(['high', 'critical'])))
                    with col3:
                        st.metric("Avg Confidence", f"{batch_df['confidence'].mean()*100:.1f}%")
                    
                    # Priority distribution
                    st.plotly_chart(plot_priority_distribution(batch_df['predicted_category']), use_container_width=True)
                    
                    # Results table
                    st.dataframe(batch_df, use_container_width=True)
                    
                    # Download results
                    csv = batch_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results (CSV)",
                        data=csv,
                        file_name=f"classified_tickets_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
    
    # Mode: Model Training & Evaluation
    elif mode == "Model Training & Evaluation":
        st.header("🧠 Model Training & Evaluation")
        
        if st.button("🚀 Train Model", type="primary"):
            with st.spinner(f'Training {selected_model_name}...'):
                model, metrics, X_test, y_test = train_model(model_class, df)
                st.session_state['model'] = model
                st.session_state['model_name'] = selected_model_name
                st.session_state['metrics'] = metrics
                st.session_state['X_test'] = X_test
                st.session_state['y_test'] = y_test
                
                st.success(f"✅ {selected_model_name} trained successfully!")
        
        # Display metrics if available
        if 'metrics' in st.session_state:
            metrics = st.session_state['metrics']
            
            st.subheader("📈 Performance Metrics")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%")
            with col2:
                st.metric("Precision", f"{metrics['precision']*100:.2f}%")
            with col3:
                st.metric("Recall", f"{metrics['recall']*100:.2f}%")
            with col4:
                st.metric("F1 Score", f"{metrics['f1_score']*100:.2f}%")
            
            # Confusion matrix
            if 'X_test' in st.session_state:
                model = st.session_state['model']
                X_test = st.session_state['X_test']
                y_test = st.session_state['y_test']
                
                st.subheader("🎯 Confusion Matrix")
                st.plotly_chart(plot_confusion_matrix(model, X_test, y_test), use_container_width=True)
                
                # Classification report
                with st.expander("📄 Detailed Classification Report"):
                    report = model.get_classification_report(X_test, y_test)
                    st.text(report)


if __name__ == "__main__":
    main()

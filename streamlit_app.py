"""
Streamlit UI for Modern Text Generation
Interactive web interface for text generation models
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import os
from datetime import datetime
import time

# Import our custom modules
from text_generator_modern import TextDataProcessor, ModernTextGenerator, TextDatabase

# Page configuration
st.set_page_config(
    page_title="🤖 Modern Text Generator",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        margin: 0.5rem 0;
    }
    .generated-text {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 20px;
        padding: 0.5rem 2rem;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_sample_texts():
    """Load sample texts for demonstration"""
    return {
        "Alice in Wonderland": "https://www.gutenberg.org/files/11/11-0.txt",
        "Pride and Prejudice": "https://www.gutenberg.org/files/1342/1342-0.txt",
        "The Great Gatsby": "https://www.gutenberg.org/files/64317/64317-0.txt",
        "Sherlock Holmes": "https://www.gutenberg.org/files/1661/1661-0.txt"
    }

@st.cache_resource
def initialize_components():
    """Initialize processor and database"""
    processor = TextDataProcessor(seq_length=100)
    database = TextDatabase()
    return processor, database

def main():
    # Header
    st.markdown('<h1 class="main-header">🤖 Modern Text Generator</h1>', unsafe_allow_html=True)
    st.markdown("### Generate creative text using advanced RNN architectures")
    
    # Initialize components
    processor, database = initialize_components()
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Model selection
        model_type = st.selectbox(
            "Select Model Architecture",
            ["char_lstm", "char_gru", "word_lstm", "word_gru"],
            help="Choose between character-level and word-level models"
        )
        
        # Model parameters
        st.subheader("Model Parameters")
        seq_length = st.slider("Sequence Length", 50, 200, 100)
        num_layers = st.slider("Number of Layers", 1, 4, 2)
        units = st.slider("Hidden Units", 128, 512, 256)
        dropout = st.slider("Dropout Rate", 0.1, 0.5, 0.3)
        
        # Training parameters
        st.subheader("Training Parameters")
        epochs = st.slider("Epochs", 5, 50, 20)
        batch_size = st.selectbox("Batch Size", [32, 64, 128, 256], index=1)
        
        # Generation parameters
        st.subheader("Generation Parameters")
        gen_length = st.slider("Generation Length", 100, 1000, 500)
        temperature = st.slider("Temperature", 0.1, 2.0, 0.7, 0.1)
    
    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["📝 Generate Text", "🧠 Train Model", "📊 Analytics", "💾 Database"])
    
    with tab1:
        st.header("Text Generation")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Text input options
            input_method = st.radio("Input Method", ["Upload File", "Select Sample", "Enter Text"])
            
            text_content = ""
            if input_method == "Upload File":
                uploaded_file = st.file_uploader("Choose a text file", type=['txt'])
                if uploaded_file:
                    text_content = str(uploaded_file.read(), "utf-8")
                    st.success(f"Loaded {len(text_content):,} characters")
            
            elif input_method == "Select Sample":
                sample_texts = load_sample_texts()
                selected_sample = st.selectbox("Choose a sample text", list(sample_texts.keys()))
                if st.button("Load Sample"):
                    with st.spinner("Loading sample text..."):
                        text_content = processor.load_text_data(url=sample_texts[selected_sample])
                        st.success(f"Loaded {len(text_content):,} characters")
            
            else:
                text_content = st.text_area("Enter your text", height=200)
            
            # Seed text for generation
            seed_text = st.text_area("Seed Text (for generation)", 
                                   value="Once upon a time", height=100)
        
        with col2:
            st.subheader("Quick Stats")
            if text_content:
                chars = len(text_content)
                words = len(text_content.split())
                unique_chars = len(set(text_content))
                
                st.metric("Characters", f"{chars:,}")
                st.metric("Words", f"{words:,}")
                st.metric("Unique Characters", unique_chars)
        
        # Training and generation
        if text_content and st.button("🚀 Train & Generate", type="primary"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            try:
                # Update processor
                processor.seq_length = seq_length
                
                # Prepare data
                status_text.text("Preparing data...")
                progress_bar.progress(20)
                
                if 'char' in model_type:
                    X, y, vocab_size = processor.prepare_char_sequences(text_content[:100000])
                else:
                    X, y, vocab_size = processor.prepare_word_sequences(text_content[:100000])
                
                # Initialize model
                status_text.text("Initializing model...")
                progress_bar.progress(40)
                
                generator = ModernTextGenerator(model_type, vocab_size, seq_length)
                
                # Train model
                status_text.text("Training model...")
                progress_bar.progress(60)
                
                history = generator.compile_and_train(
                    X, y, epochs=epochs, batch_size=batch_size
                )
                
                # Generate text
                status_text.text("Generating text...")
                progress_bar.progress(80)
                
                generated = generator.generate_text(
                    seed_text, gen_length, temperature, processor
                )
                
                progress_bar.progress(100)
                status_text.text("Complete!")
                
                # Display results
                st.success("✅ Training and generation complete!")
                
                st.subheader("Generated Text")
                st.markdown(f'<div class="generated-text">{generated}</div>', 
                          unsafe_allow_html=True)
                
                # Save to database
                database.add_generated_sample(
                    model_type, seed_text, generated, temperature, gen_length
                )
                
                # Store in session state for analytics
                st.session_state['last_history'] = history
                st.session_state['last_generated'] = generated
                
            except Exception as e:
                st.error(f"Error: {str(e)}")
    
    with tab2:
        st.header("Model Training Details")
        
        if 'last_history' in st.session_state:
            history = st.session_state['last_history']
            
            # Training metrics
            col1, col2 = st.columns(2)
            
            with col1:
                # Loss plot
                fig_loss = go.Figure()
                fig_loss.add_trace(go.Scatter(
                    y=history.history['loss'],
                    mode='lines',
                    name='Training Loss',
                    line=dict(color='#1f77b4')
                ))
                fig_loss.add_trace(go.Scatter(
                    y=history.history['val_loss'],
                    mode='lines',
                    name='Validation Loss',
                    line=dict(color='#ff7f0e')
                ))
                fig_loss.update_layout(title="Training Loss", xaxis_title="Epoch", yaxis_title="Loss")
                st.plotly_chart(fig_loss, use_container_width=True)
            
            with col2:
                # Accuracy plot
                fig_acc = go.Figure()
                fig_acc.add_trace(go.Scatter(
                    y=history.history['accuracy'],
                    mode='lines',
                    name='Training Accuracy',
                    line=dict(color='#2ca02c')
                ))
                fig_acc.add_trace(go.Scatter(
                    y=history.history['val_accuracy'],
                    mode='lines',
                    name='Validation Accuracy',
                    line=dict(color='#d62728')
                ))
                fig_acc.update_layout(title="Training Accuracy", xaxis_title="Epoch", yaxis_title="Accuracy")
                st.plotly_chart(fig_acc, use_container_width=True)
            
            # Training summary
            st.subheader("Training Summary")
            final_loss = history.history['loss'][-1]
            final_val_loss = history.history['val_loss'][-1]
            final_acc = history.history['accuracy'][-1]
            final_val_acc = history.history['val_accuracy'][-1]
            
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Final Loss", f"{final_loss:.4f}")
            col2.metric("Final Val Loss", f"{final_val_loss:.4f}")
            col3.metric("Final Accuracy", f"{final_acc:.4f}")
            col4.metric("Final Val Accuracy", f"{final_val_acc:.4f}")
        
        else:
            st.info("Train a model first to see training details")
    
    with tab3:
        st.header("Analytics Dashboard")
        
        # Database statistics
        texts = database.get_texts()
        samples = database.get_generated_samples()
        
        if texts or samples:
            col1, col2, col3 = st.columns(3)
            col1.metric("Stored Texts", len(texts))
            col2.metric("Generated Samples", len(samples))
            col3.metric("Total Characters", sum(len(t['content']) for t in texts))
            
            if samples:
                # Generation statistics
                df_samples = pd.DataFrame(samples)
                
                # Temperature distribution
                fig_temp = px.histogram(df_samples, x='temperature', 
                                      title="Temperature Distribution",
                                      nbins=20)
                st.plotly_chart(fig_temp, use_container_width=True)
                
                # Model type usage
                fig_model = px.pie(df_samples, names='model_type', 
                                 title="Model Type Usage")
                st.plotly_chart(fig_model, use_container_width=True)
                
                # Generation length over time
                df_samples['timestamp'] = pd.to_datetime(df_samples['timestamp'])
                fig_time = px.scatter(df_samples, x='timestamp', y='length',
                                    color='model_type',
                                    title="Generation Length Over Time")
                st.plotly_chart(fig_time, use_container_width=True)
        
        else:
            st.info("No data available yet. Generate some text first!")
    
    with tab4:
        st.header("Text Database")
        
        # Database management
        col1, col2 = st.columns([3, 1])
        
        with col1:
            st.subheader("Stored Texts")
            texts = database.get_texts()
            if texts:
                for text in texts:
                    with st.expander(f"📄 {text['title']} ({text['length']:,} chars)"):
                        st.write(f"**Source:** {text['source']}")
                        st.write(f"**Added:** {text['timestamp']}")
                        st.text_area("Content Preview", text['content'][:500] + "...", 
                                   height=100, disabled=True)
            else:
                st.info("No texts stored yet")
            
            st.subheader("Generated Samples")
            samples = database.get_generated_samples()
            if samples:
                for sample in samples[-5:]:  # Show last 5
                    with st.expander(f"🤖 {sample['model_type']} - {sample['timestamp'][:10]}"):
                        st.write(f"**Model:** {sample['model_type']}")
                        st.write(f"**Temperature:** {sample['temperature']}")
                        st.write(f"**Length:** {sample['length']}")
                        st.text_area("Seed", sample['seed'], height=50, disabled=True)
                        st.text_area("Generated", sample['generated'][:500] + "...", 
                                   height=100, disabled=True)
            else:
                st.info("No generated samples yet")
        
        with col2:
            st.subheader("Database Actions")
            
            if st.button("📊 Export Database"):
                db_json = json.dumps(database.data, indent=2)
                st.download_button(
                    label="Download JSON",
                    data=db_json,
                    file_name=f"text_database_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json"
                )
            
            if st.button("🗑️ Clear Database"):
                if st.checkbox("Confirm deletion"):
                    database.data = {'texts': [], 'generated_samples': [], 'models': [], 'metadata': {}}
                    database.save_database()
                    st.success("Database cleared!")
                    st.experimental_rerun()
    
    # Footer
    st.markdown("---")
    st.markdown("🚀 **Modern Text Generation** | Built with Streamlit, TensorFlow, and ❤️")

if __name__ == "__main__":
    main()

# Modern Text Generation with RNNs

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.15+](https://img.shields.io/badge/TensorFlow-2.15+-orange.svg)](https://tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A comprehensive text generation project using advanced Recurrent Neural Networks (RNNs) with multiple architectures including LSTM, GRU, and modern techniques. Features both character-level and word-level text generation with interactive web interfaces.

## Features

### Core Functionality
- **Multiple Architectures**: LSTM, GRU with character-level and word-level processing
- **Advanced Training**: Layer normalization, dropout, early stopping, learning rate scheduling
- **Temperature Control**: Adjustable creativity in text generation
- **Mock Database**: JSON-based storage for texts and generated samples
- **Modern UI**: Streamlit web interface with analytics dashboard
- **REST API**: FastAPI backend with async support and comprehensive endpoints

### Latest Improvements
- **Updated Dependencies**: Latest TensorFlow 2.15+, modern Python packages
- **Enhanced Data Processing**: Better text preprocessing and sequence handling
- **Advanced Callbacks**: Model checkpointing, early stopping, learning rate reduction
- **Interactive Analytics**: Real-time training visualization and generation statistics
- **Production Ready**: FastAPI with background training and model management

## 📁 Project Structure

```
0091_Text_generation_with_RNNs/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── 0091.py                     # Original implementation
├── text_generator_modern.py    # Modern implementation with multiple architectures
├── streamlit_app.py            # Interactive web UI
├── fastapi_app.py              # REST API backend
├── docker-compose.yml          # Docker deployment
├── .gitignore                  # Git ignore file
└── docs/                       # Documentation
    ├── API.md                  # API documentation
    ├── USAGE.md               # Usage examples
    └── ARCHITECTURE.md        # Technical architecture
```

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager
- (Optional) CUDA-compatible GPU for faster training

### Quick Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd 0091_Text_generation_with_RNNs
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

### Docker Setup (Alternative)

```bash
docker-compose up -d
```

## Usage

### 1. Command Line Interface

**Basic text generation:**
```bash
python text_generator_modern.py
```

**Custom configuration:**
```python
from text_generator_modern import TextDataProcessor, ModernTextGenerator

# Initialize components
processor = TextDataProcessor(seq_length=128)
generator = ModernTextGenerator('char_lstm', vocab_size=100, seq_length=128)

# Load and process text
text = processor.load_text_data(url='your-text-url')
X, y, vocab_size = processor.prepare_char_sequences(text)

# Train model
history = generator.compile_and_train(X, y, epochs=30)

# Generate text
generated = generator.generate_text("Once upon a time", length=500, temperature=0.8, processor=processor)
print(generated)
```

### 2. Web Interface (Streamlit)

Launch the interactive web interface:

```bash
streamlit run streamlit_app.py
```

Features:
- **Text Input**: Upload files, select samples, or enter custom text
- **Model Configuration**: Choose architecture, adjust parameters
- **Real-time Training**: Watch training progress with live plots
- **Text Generation**: Interactive generation with temperature control
- **Analytics Dashboard**: Comprehensive statistics and visualizations
- **Database Management**: View and manage stored texts and samples

### 3. REST API (FastAPI)

Start the API server:

```bash
python fastapi_app.py
```

Or with uvicorn:
```bash
uvicorn fastapi_app:app --host 0.0.0.0 --port 8000 --reload
```

**API Endpoints:**

- `GET /` - API information
- `POST /texts/` - Add text to database
- `POST /models/train` - Train new model
- `POST /generate` - Generate text
- `GET /models/` - List active models
- `GET /stats` - Get statistics

**Example API usage:**
```python
import requests

# Add text
response = requests.post("http://localhost:8000/texts/", 
                        json={"content": "Your text here", "title": "Sample"})

# Train model
response = requests.post("http://localhost:8000/models/train",
                        json={"model_type": "char_lstm", "epochs": 20})

# Generate text
response = requests.post("http://localhost:8000/generate",
                        json={"model_id": "model_id", "seed_text": "Once upon", "length": 300})
```

## Architecture

### Model Types

1. **Character-level LSTM** (`char_lstm`)
   - Processes text character by character
   - Good for learning writing style and patterns
   - Smaller vocabulary, more detailed generation

2. **Character-level GRU** (`char_gru`)
   - Similar to LSTM but computationally lighter
   - Faster training, comparable results

3. **Word-level LSTM** (`word_lstm`)
   - Processes text word by word
   - Better semantic understanding
   - Faster generation, larger vocabulary

4. **Word-level GRU** (`word_gru`)
   - Word-level processing with GRU architecture
   - Balance of speed and quality

### Key Components

- **TextDataProcessor**: Handles text loading, preprocessing, and sequence preparation
- **ModernTextGenerator**: Core model training and text generation
- **TextDatabase**: JSON-based storage for texts and generated samples
- **Web Interfaces**: Streamlit UI and FastAPI backend

## Performance

### Training Metrics
- **Loss Tracking**: Categorical crossentropy with validation
- **Accuracy Monitoring**: Training and validation accuracy
- **Early Stopping**: Prevents overfitting
- **Learning Rate Scheduling**: Adaptive learning rate reduction

### Generation Quality
- **Temperature Control**: 0.1 (conservative) to 2.0 (creative)
- **Seed Text**: Starting prompt for generation
- **Length Control**: Configurable output length
- **Sampling Strategy**: Probability-based character/word selection

## 🔧 Configuration

### Model Parameters
```python
config = {
    'model_type': 'char_lstm',      # Architecture type
    'seq_length': 128,              # Input sequence length
    'num_layers': 2,                # Number of RNN layers
    'units': 256,                   # Hidden units per layer
    'dropout': 0.3,                 # Dropout rate
    'embedding_dim': 256,           # Embedding dimension (word models)
}
```

### Training Parameters
```python
training_config = {
    'epochs': 30,                   # Training epochs
    'batch_size': 64,               # Batch size
    'validation_split': 0.2,        # Validation data split
    'learning_rate': 0.001,         # Initial learning rate
}
```

## Examples

### Sample Outputs

**Character-level LSTM (Temperature 0.7):**
```
"Once upon a time there was a little girl who lived in a small cottage by the forest. 
She had long golden hair and bright blue eyes that sparkled like stars in the night sky..."
```

**Word-level LSTM (Temperature 0.5):**
```
"The ancient castle stood majestically on the hilltop, its towers reaching toward the 
cloudy sky. Knights in shining armor patrolled the walls while merchants gathered 
in the courtyard below..."
```

## Troubleshooting

### Common Issues

1. **Memory Errors**
   - Reduce batch size or sequence length
   - Use smaller text samples for training
   - Enable GPU memory growth

2. **Slow Training**
   - Use GPU acceleration if available
   - Reduce model complexity
   - Use word-level models for faster training

3. **Poor Generation Quality**
   - Increase training epochs
   - Adjust temperature parameter
   - Use larger, higher-quality training data

### Performance Tips

- **GPU Usage**: Ensure CUDA is properly configured
- **Data Size**: Start with smaller datasets for experimentation
- **Model Selection**: Character-level for style, word-level for speed
- **Temperature**: Lower values for coherent text, higher for creativity

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- **TensorFlow Team** for the deep learning framework
- **Streamlit** for the interactive web interface
- **FastAPI** for the modern API framework
- **Project Gutenberg** for providing free text samples
- **Open Source Community** for inspiration and tools

## References

- [Understanding LSTM Networks](http://colah.github.io/posts/2015-08-Understanding-LSTMs/)
- [The Unreasonable Effectiveness of Recurrent Neural Networks](http://karpathy.github.io/2015/05/21/rnn-effectiveness/)
- [TensorFlow Text Generation Tutorial](https://www.tensorflow.org/text/tutorials/text_generation)


# Text-Generation-with-RNNs

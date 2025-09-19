"""
Modern Text Generation with Multiple Architectures
Supports LSTM, GRU, and Transformer models with advanced features
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# Deep Learning Frameworks
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, GRU, Dense, Embedding, Dropout, LayerNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel, GPT2Tokenizer, TrainingArguments, Trainer
from datasets import Dataset

# Data handling
from sklearn.model_selection import train_test_split
import pickle

class TextDataProcessor:
    """Advanced text data processing with multiple encoding strategies"""
    
    def __init__(self, seq_length: int = 128, vocab_size: int = 10000):
        self.seq_length = seq_length
        self.vocab_size = vocab_size
        self.char2idx = {}
        self.idx2char = {}
        self.word2idx = {}
        self.idx2word = {}
        self.tokenizer = None
        
    def load_text_data(self, file_path: str = None, url: str = None) -> str:
        """Load text from file or URL"""
        if url:
            path = tf.keras.utils.get_file('text_data.txt', origin=url)
            with open(path, 'r', encoding='utf-8') as f:
                text = f.read()
        elif file_path and os.path.exists(file_path):
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
        else:
            # Default to Alice in Wonderland
            path = tf.keras.utils.get_file('alice.txt', 
                                         origin='https://www.gutenberg.org/files/11/11-0.txt')
            with open(path, 'r', encoding='utf-8') as f:
                text = f.read()
        
        # Clean text
        text = text.lower()
        # Remove excessive whitespace
        text = ' '.join(text.split())
        return text
    
    def create_char_mappings(self, text: str):
        """Create character-level mappings"""
        chars = sorted(set(text))
        self.char2idx = {ch: i for i, ch in enumerate(chars)}
        self.idx2char = {i: ch for i, ch in enumerate(chars)}
        return len(chars)
    
    def create_word_mappings(self, text: str):
        """Create word-level mappings"""
        words = text.split()
        word_counts = pd.Series(words).value_counts()
        top_words = word_counts.head(self.vocab_size - 2).index.tolist()
        
        self.word2idx = {'<UNK>': 0, '<PAD>': 1}
        self.word2idx.update({word: i + 2 for i, word in enumerate(top_words)})
        self.idx2word = {i: word for word, i in self.word2idx.items()}
        return len(self.word2idx)
    
    def prepare_char_sequences(self, text: str, step: int = 1):
        """Prepare character-level sequences"""
        vocab_size = self.create_char_mappings(text)
        
        sequences = []
        next_chars = []
        
        for i in range(0, len(text) - self.seq_length, step):
            sequences.append(text[i:i + self.seq_length])
            next_chars.append(text[i + self.seq_length])
        
        # One-hot encoding
        X = np.zeros((len(sequences), self.seq_length, vocab_size), dtype=np.float32)
        y = np.zeros((len(sequences), vocab_size), dtype=np.float32)
        
        for i, seq in enumerate(sequences):
            for t, char in enumerate(seq):
                if char in self.char2idx:
                    X[i, t, self.char2idx[char]] = 1
            if next_chars[i] in self.char2idx:
                y[i, self.char2idx[next_chars[i]]] = 1
        
        return X, y, vocab_size
    
    def prepare_word_sequences(self, text: str):
        """Prepare word-level sequences"""
        vocab_size = self.create_word_mappings(text)
        words = text.split()
        
        sequences = []
        next_words = []
        
        for i in range(0, len(words) - self.seq_length):
            sequences.append(words[i:i + self.seq_length])
            next_words.append(words[i + self.seq_length])
        
        # Convert to indices
        X = np.zeros((len(sequences), self.seq_length), dtype=np.int32)
        y = np.zeros((len(sequences), vocab_size), dtype=np.float32)
        
        for i, seq in enumerate(sequences):
            for t, word in enumerate(seq):
                X[i, t] = self.word2idx.get(word, 0)  # UNK token
            next_word_idx = self.word2idx.get(next_words[i], 0)
            y[i, next_word_idx] = 1
        
        return X, y, vocab_size

class ModernTextGenerator:
    """Modern text generation with multiple architectures"""
    
    def __init__(self, model_type: str = 'lstm', vocab_size: int = 1000, 
                 seq_length: int = 128, embedding_dim: int = 256):
        self.model_type = model_type.lower()
        self.vocab_size = vocab_size
        self.seq_length = seq_length
        self.embedding_dim = embedding_dim
        self.model = None
        self.history = None
        
    def build_lstm_model(self, num_layers: int = 2, units: int = 256, dropout: float = 0.3):
        """Build advanced LSTM model"""
        model = Sequential()
        
        # Embedding layer for word-level models
        if self.model_type == 'word_lstm':
            model.add(Embedding(self.vocab_size, self.embedding_dim, 
                              input_length=self.seq_length))
        
        # LSTM layers
        for i in range(num_layers):
            return_sequences = i < num_layers - 1
            model.add(LSTM(units, return_sequences=return_sequences, dropout=dropout))
            if i < num_layers - 1:
                model.add(LayerNormalization())
        
        model.add(Dropout(dropout))
        model.add(Dense(self.vocab_size, activation='softmax'))
        
        return model
    
    def build_gru_model(self, num_layers: int = 2, units: int = 256, dropout: float = 0.3):
        """Build GRU model"""
        model = Sequential()
        
        if self.model_type == 'word_gru':
            model.add(Embedding(self.vocab_size, self.embedding_dim, 
                              input_length=self.seq_length))
        
        for i in range(num_layers):
            return_sequences = i < num_layers - 1
            model.add(GRU(units, return_sequences=return_sequences, dropout=dropout))
            if i < num_layers - 1:
                model.add(LayerNormalization())
        
        model.add(Dropout(dropout))
        model.add(Dense(self.vocab_size, activation='softmax'))
        
        return model
    
    def compile_and_train(self, X, y, validation_split: float = 0.2, 
                         epochs: int = 50, batch_size: int = 64):
        """Compile and train the model with advanced callbacks"""
        
        # Build model based on type
        if 'lstm' in self.model_type:
            self.model = self.build_lstm_model()
        elif 'gru' in self.model_type:
            self.model = self.build_gru_model()
        
        # Compile with advanced optimizer
        optimizer = Adam(learning_rate=0.001, clipnorm=1.0)
        self.model.compile(optimizer=optimizer, 
                          loss='categorical_crossentropy',
                          metrics=['accuracy'])
        
        # Advanced callbacks
        callbacks = [
            EarlyStopping(patience=10, restore_best_weights=True),
            ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-7),
            ModelCheckpoint('best_model.h5', save_best_only=True)
        ]
        
        # Train model
        self.history = self.model.fit(
            X, y,
            validation_split=validation_split,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history
    
    def generate_text(self, seed: str, length: int = 500, temperature: float = 0.7,
                     processor: TextDataProcessor = None):
        """Generate text with improved sampling"""
        if not self.model or not processor:
            return "Model not trained or processor not provided"
        
        generated = seed
        
        if 'char' in self.model_type:
            return self._generate_char_text(seed, length, temperature, processor)
        else:
            return self._generate_word_text(seed, length, temperature, processor)
    
    def _generate_char_text(self, seed: str, length: int, temperature: float, 
                           processor: TextDataProcessor):
        """Generate character-level text"""
        generated = seed
        input_seq = np.zeros((1, self.seq_length, self.vocab_size))
        
        # Initialize with seed
        for i, char in enumerate(seed[-self.seq_length:]):
            if char in processor.char2idx:
                input_seq[0, i, processor.char2idx[char]] = 1
        
        for _ in range(length):
            preds = self.model.predict(input_seq, verbose=0)[0]
            next_idx = self._sample_with_temperature(preds, temperature)
            next_char = processor.idx2char.get(next_idx, '')
            generated += next_char
            
            # Update input sequence
            input_seq = np.roll(input_seq, -1, axis=1)
            input_seq[0, -1, :] = 0
            input_seq[0, -1, next_idx] = 1
        
        return generated
    
    def _generate_word_text(self, seed: str, length: int, temperature: float,
                           processor: TextDataProcessor):
        """Generate word-level text"""
        words = seed.split()
        generated_words = words.copy()
        
        input_seq = np.zeros((1, self.seq_length))
        seed_words = words[-self.seq_length:]
        
        for i, word in enumerate(seed_words):
            input_seq[0, i] = processor.word2idx.get(word, 0)
        
        for _ in range(length):
            preds = self.model.predict(input_seq, verbose=0)[0]
            next_idx = self._sample_with_temperature(preds, temperature)
            next_word = processor.idx2word.get(next_idx, '<UNK>')
            
            if next_word != '<UNK>' and next_word != '<PAD>':
                generated_words.append(next_word)
            
            # Update input sequence
            input_seq = np.roll(input_seq, -1, axis=1)
            input_seq[0, -1] = next_idx
        
        return ' '.join(generated_words)
    
    def _sample_with_temperature(self, preds: np.ndarray, temperature: float):
        """Sample with temperature for controlled randomness"""
        preds = np.asarray(preds).astype('float64')
        preds = np.log(preds + 1e-8) / temperature
        exp_preds = np.exp(preds)
        preds = exp_preds / np.sum(exp_preds)
        return np.random.choice(len(preds), p=preds)
    
    def plot_training_history(self):
        """Plot training history"""
        if not self.history:
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss plot
        ax1.plot(self.history.history['loss'], label='Training Loss')
        ax1.plot(self.history.history['val_loss'], label='Validation Loss')
        ax1.set_title('Model Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        
        # Accuracy plot
        ax2.plot(self.history.history['accuracy'], label='Training Accuracy')
        ax2.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        ax2.set_title('Model Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        plt.show()

class TextDatabase:
    """Mock database for storing and retrieving text samples"""
    
    def __init__(self, db_path: str = 'text_database.json'):
        self.db_path = db_path
        self.data = self._load_database()
    
    def _load_database(self) -> Dict:
        """Load database from file"""
        if os.path.exists(self.db_path):
            with open(self.db_path, 'r') as f:
                return json.load(f)
        return {
            'texts': [],
            'generated_samples': [],
            'models': [],
            'metadata': {}
        }
    
    def save_database(self):
        """Save database to file"""
        with open(self.db_path, 'w') as f:
            json.dump(self.data, f, indent=2)
    
    def add_text(self, title: str, content: str, source: str = 'unknown'):
        """Add text to database"""
        text_entry = {
            'id': len(self.data['texts']),
            'title': title,
            'content': content,
            'source': source,
            'length': len(content),
            'timestamp': pd.Timestamp.now().isoformat()
        }
        self.data['texts'].append(text_entry)
        self.save_database()
        return text_entry['id']
    
    def add_generated_sample(self, model_type: str, seed: str, generated: str, 
                           temperature: float, length: int):
        """Add generated text sample"""
        sample = {
            'id': len(self.data['generated_samples']),
            'model_type': model_type,
            'seed': seed,
            'generated': generated,
            'temperature': temperature,
            'length': length,
            'timestamp': pd.Timestamp.now().isoformat()
        }
        self.data['generated_samples'].append(sample)
        self.save_database()
        return sample['id']
    
    def get_texts(self) -> List[Dict]:
        """Get all texts"""
        return self.data['texts']
    
    def get_generated_samples(self) -> List[Dict]:
        """Get all generated samples"""
        return self.data['generated_samples']
    
    def search_texts(self, query: str) -> List[Dict]:
        """Search texts by title or content"""
        results = []
        query_lower = query.lower()
        for text in self.data['texts']:
            if (query_lower in text['title'].lower() or 
                query_lower in text['content'].lower()):
                results.append(text)
        return results

def main():
    """Main execution function"""
    print("🚀 Modern Text Generation with RNNs")
    print("=" * 50)
    
    # Initialize components
    processor = TextDataProcessor(seq_length=100)
    database = TextDatabase()
    
    # Load and process text
    print("📚 Loading text data...")
    text = processor.load_text_data(url='https://www.gutenberg.org/files/11/11-0.txt')
    text = text[:200000]  # Use more data than original
    
    # Add to database
    database.add_text("Alice in Wonderland", text, "Project Gutenberg")
    
    print(f"Text length: {len(text):,} characters")
    
    # Prepare data for character-level model
    print("🔤 Preparing character-level sequences...")
    X_char, y_char, vocab_size_char = processor.prepare_char_sequences(text, step=3)
    print(f"Character sequences: {X_char.shape}, Vocab size: {vocab_size_char}")
    
    # Train character-level LSTM
    print("🧠 Training character-level LSTM...")
    char_generator = ModernTextGenerator('char_lstm', vocab_size_char, 100)
    history = char_generator.compile_and_train(X_char, y_char, epochs=20, batch_size=128)
    
    # Generate text
    print("✨ Generating text...")
    seed_text = text[:100]
    generated_text = char_generator.generate_text(
        seed_text, length=500, temperature=0.7, processor=processor
    )
    
    # Save generated sample
    database.add_generated_sample(
        'char_lstm', seed_text, generated_text, 0.7, 500
    )
    
    print("\n" + "="*50)
    print("Generated Text:")
    print("="*50)
    print(generated_text)
    
    # Plot training history
    char_generator.plot_training_history()
    
    # Display database stats
    print(f"\n📊 Database Stats:")
    print(f"Texts stored: {len(database.get_texts())}")
    print(f"Generated samples: {len(database.get_generated_samples())}")

if __name__ == "__main__":
    main()

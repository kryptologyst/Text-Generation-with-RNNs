"""
Test script for the modern text generator
Validates functionality and provides usage examples
"""

import pytest
import numpy as np
from text_generator_modern import TextDataProcessor, ModernTextGenerator, TextDatabase

def test_text_processor():
    """Test text data processor functionality"""
    processor = TextDataProcessor(seq_length=50)
    
    # Test text loading
    sample_text = "This is a sample text for testing purposes. It contains multiple sentences."
    
    # Test character mappings
    vocab_size = processor.create_char_mappings(sample_text)
    assert vocab_size > 0
    assert len(processor.char2idx) == vocab_size
    assert len(processor.idx2char) == vocab_size
    
    # Test sequence preparation
    X, y, vocab_size_seq = processor.prepare_char_sequences(sample_text, step=1)
    assert X.shape[1] == processor.seq_length
    assert X.shape[2] == vocab_size
    assert y.shape[1] == vocab_size
    assert vocab_size_seq == vocab_size
    
    print("✅ Text processor tests passed")

def test_model_creation():
    """Test model creation and compilation"""
    generator = ModernTextGenerator('char_lstm', vocab_size=50, seq_length=30)
    
    # Test LSTM model
    model = generator.build_lstm_model(num_layers=1, units=64)
    assert model is not None
    assert len(model.layers) > 0
    
    # Test GRU model
    generator.model_type = 'char_gru'
    model = generator.build_gru_model(num_layers=1, units=64)
    assert model is not None
    assert len(model.layers) > 0
    
    print("✅ Model creation tests passed")

def test_database():
    """Test database functionality"""
    db = TextDatabase('test_db.json')
    
    # Test adding text
    text_id = db.add_text("Test Title", "Test content", "Test source")
    assert text_id == 0
    
    # Test retrieving texts
    texts = db.get_texts()
    assert len(texts) == 1
    assert texts[0]['title'] == "Test Title"
    
    # Test adding generated sample
    sample_id = db.add_generated_sample("char_lstm", "seed", "generated", 0.7, 100)
    assert sample_id == 0
    
    # Test retrieving samples
    samples = db.get_generated_samples()
    assert len(samples) == 1
    
    print("✅ Database tests passed")

def test_integration():
    """Test full integration workflow"""
    # Initialize components
    processor = TextDataProcessor(seq_length=20)
    generator = ModernTextGenerator('char_lstm', vocab_size=30, seq_length=20)
    
    # Sample text
    text = "Hello world! This is a test text for integration testing."
    
    # Prepare data
    X, y, vocab_size = processor.prepare_char_sequences(text)
    
    # Update generator vocab size
    generator.vocab_size = vocab_size
    
    # Build and compile model (minimal training for testing)
    generator.model = generator.build_lstm_model(num_layers=1, units=32)
    generator.model.compile(optimizer='adam', loss='categorical_crossentropy')
    
    # Quick training (1 epoch for testing)
    history = generator.model.fit(X, y, epochs=1, verbose=0)
    assert history is not None
    
    # Test generation
    generated = generator.generate_text("Hello", length=50, temperature=1.0, processor=processor)
    assert len(generated) > len("Hello")
    
    print("✅ Integration tests passed")

def run_demo():
    """Run a demonstration of the text generator"""
    print("\n🚀 Running Text Generator Demo")
    print("=" * 50)
    
    # Initialize components
    processor = TextDataProcessor(seq_length=50)
    database = TextDatabase('demo_db.json')
    
    # Sample text
    sample_text = """
    Once upon a time, in a land far away, there lived a wise old wizard who possessed great magical powers.
    He lived in a tall tower surrounded by enchanted forests where magical creatures roamed freely.
    The wizard spent his days studying ancient spells and brewing mysterious potions.
    """
    
    print(f"📚 Sample text length: {len(sample_text)} characters")
    
    # Add to database
    text_id = database.add_text("Demo Story", sample_text, "Demo")
    print(f"💾 Added text to database with ID: {text_id}")
    
    # Prepare data
    print("🔤 Preparing character sequences...")
    X, y, vocab_size = processor.prepare_char_sequences(sample_text)
    print(f"📊 Sequences shape: {X.shape}, Vocab size: {vocab_size}")
    
    # Train model
    print("🧠 Training character-level LSTM...")
    generator = ModernTextGenerator('char_lstm', vocab_size, 50)
    history = generator.compile_and_train(X, y, epochs=5, batch_size=32)
    
    # Generate text
    print("✨ Generating text...")
    seed = "Once upon a time"
    generated = generator.generate_text(seed, length=200, temperature=0.8, processor=processor)
    
    # Save generated sample
    sample_id = database.add_generated_sample('char_lstm', seed, generated, 0.8, 200)
    
    print("\n" + "="*50)
    print("Generated Text:")
    print("="*50)
    print(generated)
    print("="*50)
    
    # Database stats
    print(f"\n📊 Database Stats:")
    print(f"Texts: {len(database.get_texts())}")
    print(f"Samples: {len(database.get_generated_samples())}")
    
    print("\n✅ Demo completed successfully!")

if __name__ == "__main__":
    # Run tests
    print("🧪 Running Tests...")
    test_text_processor()
    test_model_creation()
    test_database()
    test_integration()
    print("\n✅ All tests passed!")
    
    # Run demo
    run_demo()

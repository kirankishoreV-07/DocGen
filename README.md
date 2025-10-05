# 🚀 DocGen - AI-Powered API Documentation Generator

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Active-brightgreen.svg)]()
[![GitHub](https://img.shields.io/badge/GitHub-DocGen-blue.svg)](https://github.com/kirankishoreV-07/DocGen)

> **Transform your Python code into beautiful, human-readable documentation using AI**

An intelligent documentation generator that uses Large Language Models (LLMs) and semantic embeddings to create comprehensive, context-aware API documentation for Python codebases.

## ✨ Features

- 🤖 **AI-Powered Generation**: Uses StarCoder2-3B LLM for natural language documentation
- 🔍 **Context-Aware**: Semantic embeddings provide relevant context for better documentation
- ⚡ **Fast Processing**: Optimized pipeline processes large codebases efficiently
- 🎨 **Beautiful Web UI**: Modern, responsive interface for easy file uploads
- 📁 **Multiple Input Methods**: Support for local files, directories, and URLs
- 📊 **Quality Metrics**: Built-in validation and confidence scoring
- 🔒 **Privacy-First**: All processing happens locally, no data leaves your machine

## 🎯 Demo

### Web Interface
![Web Interface](assets/web-demo.gif)

### CLI Usage
```bash
# Generate docs for a single file
python file_doc_generator.py --file ./my_code.py --output ./docs.md

# Generate docs for entire project
python doc_generator.py --input ./my_project --output ./documentation
```

## 🏗️ Architecture

```mermaid
graph TD
    A[Python Code] --> B[AST Parser]
    B --> C[Symbol Extraction]
    C --> D[Semantic Embeddings]
    D --> E[FAISS Index]
    E --> F[Context Retrieval]
    F --> G[LLM Generator]
    G --> H[Documentation Output]
```

### Core Components

- **AST Parser**: Extracts functions, classes, and metadata from Python code
- **Embedding System**: Creates semantic representations using BGE-small-en-v1.5
- **LLM Generator**: Uses StarCoder2-3B for natural language generation
- **Quality Validator**: Ensures documentation completeness and accuracy

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- [Ollama](https://ollama.ai/) installed with StarCoder2-3B model

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/kirankishoreV-07/DocGen.git
   cd DocGen
   ```

2. **Set up virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Install Ollama and StarCoder2-3B**
   ```bash
   # Install Ollama (macOS)
   brew install ollama
   
   # Pull the model
   ollama pull starcoder2:3b
   ```

### Usage Options

#### 🌐 Web Interface (Recommended)

1. **Start the web application**
   ```bash
   cd web_app
   python app.py
   ```

2. **Open your browser**
   ```
   http://localhost:5001
   ```

3. **Upload Python file and get documentation!**

#### 💻 Command Line Interface

1. **Single file documentation**
   ```bash
   python file_doc_generator.py --file path/to/your/file.py --output documentation.md
   ```

2. **Full project documentation**
   ```bash
   python doc_generator.py --input ./project_directory --output ./docs --batch-size 5
   ```

3. **From URL**
   ```bash
   python file_doc_generator.py --url https://raw.githubusercontent.com/user/repo/file.py
   ```

## 📖 Example Output

### Input Code
```python
def train_solar_model(self, df):
    """Train LSTM model for solar power forecasting"""
    solar_features = ['ALLSKY_SFC_SW_DWN', 'solar_elevation', 'cloud_coverage']
    # ... implementation
```

### Generated Documentation
```markdown
## train_solar_model

**Purpose**: Trains a specialized LSTM neural network for predicting solar power generation using meteorological data.

**How it works**: Creates sequences from historical solar irradiance and weather data, builds an LSTM architecture optimized for time-series forecasting, and trains the model with early stopping and learning rate reduction.

**Parameters**:
- `df` (DataFrame): Historical solar and weather data with columns for irradiance, elevation, and cloud coverage

**Returns**: Dictionary containing training metrics, test predictions, and model performance scores

**Example usage**:
```python
forecaster = RenewableEnergyLSTMForecaster()
results = forecaster.train_solar_model(solar_data)
print(f"Model R² Score: {results['test_r2']:.3f}")
```
```

## 🎯 Use Cases

- **📚 API Documentation**: Generate comprehensive docs for public APIs
- **👥 Team Onboarding**: Help new developers understand existing codebases  
- **🔧 Legacy Code**: Document undocumented systems quickly
- **📖 Open Source**: Improve project accessibility with clear documentation
- **🎓 Education**: Generate explanations for learning complex algorithms

## 🔧 Advanced Configuration

### Model Selection
```bash
# Use different models
python file_doc_generator.py --file code.py --model codellama:7b
python file_doc_generator.py --file code.py --model deepseek-coder:6.7b
```

### Quality Control
```bash
# Enable quality validation
python file_doc_generator.py --file code.py --quality-check

# Verbose output
python file_doc_generator.py --file code.py --verbose
```

## 📊 Performance

| Metric | Value |
|--------|-------|
| **Processing Speed** | ~7 seconds per function |
| **Memory Usage** | ~450MB for large projects |
| **Accuracy** | 80%+ confidence scores |
| **Scalability** | 1000+ functions supported |

## 🛠️ Development

### Project Structure
```
DocGen/
├── src/                    # Core modules
│   ├── parser.py          # AST parsing
│   ├── embeddings.py      # Semantic embeddings
│   ├── fast_llm.py        # LLM integration
│   └── output_writer.py   # Documentation formatting
├── web_app/               # Web interface
│   ├── app.py            # Flask application
│   ├── templates/        # HTML templates
│   └── static/           # CSS, JS, assets
├── doc_generator.py       # CLI for projects
├── file_doc_generator.py  # CLI for single files
└── requirements.txt       # Dependencies
```

### Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make your changes and add tests
4. Commit your changes: `git commit -m 'Add feature'`
5. Push to the branch: `git push origin feature-name`
6. Submit a pull request

## 📋 Requirements

### Python Dependencies
- `torch>=1.9.0` - Deep learning framework
- `transformers>=4.21.0` - HuggingFace models
- `sentence-transformers>=2.2.0` - Embedding models
- `faiss-cpu>=1.7.0` - Vector similarity search
- `pydantic>=2.0.0` - Data validation
- `flask>=2.3.0` - Web framework
- `requests>=2.28.0` - HTTP requests

### System Requirements
- **RAM**: 4GB minimum, 8GB recommended
- **Storage**: 2GB for models and dependencies
- **OS**: macOS, Linux, Windows (WSL recommended)

## 🤝 Support

- 📧 **Email**: [your-email@example.com]
- 💬 **Issues**: [GitHub Issues](https://github.com/kirankishoreV-07/DocGen/issues)
- 📖 **Docs**: [Wiki](https://github.com/kirankishoreV-07/DocGen/wiki)

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [StarCoder2](https://huggingface.co/collections/bigcode/starcoder2-65de6da6e87db3383572be1a) for the code-specific language model
- [BGE](https://huggingface.co/BAAI/bge-small-en-v1.5) for semantic embeddings
- [FAISS](https://github.com/facebookresearch/faiss) for efficient similarity search
- [Ollama](https://ollama.ai/) for local LLM inference

---

**⭐ Star this repo if you find it helpful!**

[🚀 Get Started](#-quick-start) | [📖 Documentation](https://github.com/kirankishoreV-07/DocGen/wiki) | [🐛 Report Bug](https://github.com/kirankishoreV-07/DocGen/issues) | [✨ Request Feature](https://github.com/kirankishoreV-07/DocGen/issues)

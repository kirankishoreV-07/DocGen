# 🌐 API Documentation Generator Web Interface

A beautiful, modern web interface for generating Python API documentation using AI.

## 🚀 Quick Start

### 1. Start the Web Application
```bash
cd web_app
./start_web_app.sh
```
Or manually:
```bash
cd /Users/kirankishore/DL_SEM%/api-doc-generator
source venv/bin/activate
cd web_app
python app.py
```

### 2. Open in Browser
Navigate to: **http://localhost:5001**

### 3. Upload Your Python File
- Drag and drop your `.py` file onto the upload area
- Or click "Choose File" to browse and select
- Maximum file size: 16MB

### 4. Watch the Magic Happen
The AI will:
1. 📝 Parse your code structure (functions, classes, methods)
2. 🔍 Build semantic embeddings for context understanding
3. 🤖 Generate human-readable documentation using StarCoder2-3B
4. ✨ Create beautiful, professional output

### 5. Explore Your Documentation
- **Interactive Navigation**: Click through functions and classes
- **Search**: Find specific functions quickly
- **Quality Scores**: See confidence ratings for each section
- **Download**: Export as markdown file

## ✨ Features

### 🎨 Beautiful User Interface
- **Modern Design**: Clean, professional appearance
- **Responsive Layout**: Works on desktop, tablet, and mobile
- **Smooth Animations**: Delightful user experience
- **Dark Code Themes**: Syntax-highlighted examples

### 🧠 AI-Powered Analysis
- **Context-Aware**: Understands relationships between functions
- **Human-Readable**: Natural language explanations, not just technical specs
- **Comprehensive**: Covers purpose, parameters, returns, and examples
- **Quality Validation**: Automatic confidence scoring

### 🛡️ Privacy & Security
- **Local Processing**: All AI runs on your machine
- **No External Calls**: Your code never leaves your environment
- **Temporary Storage**: Uploaded files are automatically cleaned up
- **No Tracking**: No analytics or data collection

### ⚡ Performance Optimized
- **Fast Generation**: ~15 seconds per function
- **Parallel Processing**: Multiple functions processed simultaneously
- **Smart Caching**: Embeddings cached for repeated use
- **Memory Efficient**: Handles large codebases without issues

## 🎯 Perfect For

### 📚 Documentation Teams
- Generate comprehensive API references
- Maintain up-to-date documentation
- Standardize documentation format across projects
- Reduce manual documentation overhead

### 👥 Development Teams
- Onboard new team members faster
- Understand legacy code quickly
- Create code review documentation
- Document complex algorithms and functions

### 🎓 Educational Use
- Help students understand code
- Create teaching materials
- Document research implementations
- Generate code explanations for assignments

### 🌍 Open Source Projects
- Lower barriers for contributors
- Improve project accessibility
- Generate user-friendly documentation
- Maintain documentation consistency

## 🔧 Technical Details

### AI Models Used
- **Code Parser**: Python AST (Abstract Syntax Tree)
- **Embeddings**: BGE-small-en-v1.5 (384 dimensions)
- **LLM**: StarCoder2-3B via Ollama
- **Vector Search**: FAISS (Facebook AI Similarity Search)

### System Requirements
- **RAM**: 2GB+ recommended
- **Storage**: 3GB for models and dependencies
- **Network**: Internet for initial model download only
- **OS**: macOS, Linux, Windows

### File Support
- **Format**: Python (.py) files only
- **Size**: Up to 16MB per file
- **Content**: Functions, classes, methods, modules
- **Encoding**: UTF-8 text files

## 📊 Quality Metrics

The system provides quality scores for each generated documentation section:

- **80%+**: High quality, comprehensive documentation
- **60-79%**: Good quality, minor improvements possible
- **40-59%**: Moderate quality, may need manual review
- **<40%**: Lower quality, significant manual editing recommended

## 🐛 Troubleshooting

### Common Issues

**Port Already in Use**
```bash
# Change port in app.py line ~290
app.run(debug=True, host='0.0.0.0', port=5002)  # Use different port
```

**Models Not Found**
```bash
# Ensure Ollama is installed and models are available
ollama list
ollama pull starcoder2:3b  # If not present
```

**Import Errors**
```bash
# Ensure all dependencies are installed
pip install -r requirements.txt
pip install -r ../requirements.txt  # Core system dependencies
```

**File Upload Fails**
- Check file size (max 16MB)
- Ensure file has .py extension
- Verify file contains valid Python code

### Performance Tips

1. **Smaller Files**: Break large files into smaller modules for faster processing
2. **Clear Cache**: Restart the app if memory usage becomes high
3. **Model Optimization**: Use quantized models for faster inference
4. **Batch Processing**: Process multiple related files together

## 📝 Example Usage

### Input: LSTM Neural Network Code
```python
class RenewableEnergyLSTMForecaster:
    def __init__(self, sequence_length=24, forecast_horizon=24):
        self.sequence_length = sequence_length
        self.forecast_horizon = forecast_horizon
        # ... more code
```

### Output: Beautiful Documentation
**Purpose**: Initializes the LSTM forecasting system for renewable energy prediction with configurable sequence length and forecast horizon.

**Parameters**:
- `sequence_length` (int, default: 24): Number of historical hours to use for prediction
- `forecast_horizon` (int, default: 24): Number of hours to forecast ahead

**How it works**: Sets up the neural network architecture by storing configuration parameters and initializing placeholders for solar and wind models along with their respective data scalers.

**Example Usage**:
```python
# Create forecaster for 48-hour sequences, 12-hour forecasts
forecaster = RenewableEnergyLSTMForecaster(
    sequence_length=48, 
    forecast_horizon=12
)
```

## 🔮 Future Enhancements

- **Multi-language Support**: Java, JavaScript, TypeScript, Go
- **Batch Upload**: Process multiple files simultaneously
- **API Integration**: RESTful API for programmatic access
- **Custom Templates**: User-defined documentation formats
- **Git Integration**: Auto-generate docs for repositories
- **IDE Plugins**: Direct integration with VS Code, PyCharm

## 📞 Support

For issues, suggestions, or contributions:
1. Check the troubleshooting section above
2. Review the main project documentation
3. Ensure all dependencies are properly installed
4. Try with a smaller, simpler Python file first

---

**Built with ❤️ using Flask, AI, and modern web technologies**

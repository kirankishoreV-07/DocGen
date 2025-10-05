#!/usr/bin/env python3
"""
API Documentation Generator Web Application
A beautiful web interface for generating Python API documentation using AI.
"""

import os
import sys
import time
import json
import hashlib
from pathlib import Path
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_file, flash, redirect, url_for
from werkzeug.utils import secure_filename
import tempfile
import shutil

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent / 'src'))

# Try to import AI components, fall back to mock if not available
try:
    from parser import PythonParser
    from embeddings import EmbeddingSystem  
    from fast_llm import FastLLMGenerator
    from output_writer import DocumentationWriter
    from models import GeneratedDoc, DocSection
    AI_AVAILABLE = True
except ImportError as e:
    print(f"⚠️  AI components not available: {e}")
    AI_AVAILABLE = False
    # Mock classes for demo mode
    class MockParser:
        def parse_file(self, file_path): return []
    class MockEmbeddings:
        def create_chunks(self, symbols): return []
        def build_embeddings(self, chunks): pass
        def build_index(self): pass
        def retrieve_context(self, symbol, k=3): return []
    class MockLLM:
        def generate_documentation(self, symbol, context): 
            return {"symbol_id": symbol.get("id", ""), "sections": [], "overall_confidence": 0.5}
    class MockWriter:
        def __init__(self): self.output_dir = None
        def write_documentation(self, docs): pass
    
    PythonParser = MockParser
    EmbeddingSystem = MockEmbeddings
    FastLLMGenerator = MockLLM
    DocumentationWriter = MockWriter

app = Flask(__name__)
app.secret_key = 'api_doc_generator_secret_key_2025'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = Path(__file__).parent / 'uploads'

# Global components (initialized on first use)
parser = None
embeddings = None
llm = None
writer = None

def init_components():
    """Initialize AI components (lazy loading)."""
    global parser, embeddings, llm, writer
    
    if parser is None:
        print("🔧 Initializing components...")
        parser = PythonParser()
        embeddings = EmbeddingSystem()
        
        if AI_AVAILABLE:
            llm = FastLLMGenerator(model_name='starcoder2:3b')
            print("✅ Full AI components ready!")
        else:
            llm = FastLLMGenerator()  # Mock version
            print("⚠️  Running in demo mode (AI components mocked)")
            
        writer = DocumentationWriter()
        print("✅ Components initialized!")

def allowed_file(filename):
    """Check if file is allowed Python file."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() == 'py'

def get_file_hash(file_path):
    """Generate hash for file caching."""
    with open(file_path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()

@app.route('/')
def index():
    """Main page with upload interface."""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload and redirect to processing."""
    if 'file' not in request.files:
        flash('No file selected', 'error')
        return redirect(request.url)
    
    file = request.files['file']
    if file.filename == '':
        flash('No file selected', 'error')
        return redirect(request.url)
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        timestamp = int(time.time())
        unique_filename = f"{timestamp}_{filename}"
        file_path = app.config['UPLOAD_FOLDER'] / unique_filename
        
        file.save(file_path)
        
        # Get file info for display
        file_size = file_path.stat().st_size
        
        return render_template('processing.html', 
                             filename=filename,
                             unique_filename=unique_filename,
                             file_size=file_size)
    else:
        flash('Please upload a valid Python (.py) file', 'error')
        return redirect(request.url)

@app.route('/process/<filename>')
def process_file(filename):
    """Process uploaded file and generate documentation."""
    try:
        # Initialize components
        init_components()
        
        file_path = app.config['UPLOAD_FOLDER'] / filename
        if not file_path.exists():
            return jsonify({'error': 'File not found'}), 404
        
        # Parse the file
        print(f"📝 Parsing {filename}...")
        symbols = parser.parse_file(file_path)
        
        if not symbols:
            return jsonify({'error': 'No functions or classes found in the file'}), 400
        
        # Create embeddings
        print("🔍 Building context embeddings...")
        chunks = embeddings.create_chunks(symbols)
        embeddings.build_embeddings(chunks)
        embeddings.build_index()
        
        # Generate documentation for each symbol
        print("🤖 Generating documentation...")
        generated_docs = []
        
        for i, symbol in enumerate(symbols):
            try:
                # Get context
                context_results = embeddings.retrieve_context(symbol, k=3)
                
                # Generate docs
                doc = llm.generate_documentation(symbol, context_results)
                
                if hasattr(doc, 'symbol_id'):
                    generated_docs.append(doc)
                else:
                    # Fallback doc
                    fallback_doc = GeneratedDoc(
                        symbol_id=symbol.id,
                        symbol=symbol,
                        sections=[DocSection(
                            name="description",
                            content=f"Documentation for {symbol.name}",
                            confidence=0.5
                        )],
                        overall_confidence=0.5,
                        model_used=llm.model_name,
                        generated_at=datetime.now().isoformat()
                    )
                    generated_docs.append(fallback_doc)
                    
            except Exception as e:
                print(f"Error processing {symbol.name}: {e}")
                continue
        
        # Convert to web-friendly format
        web_docs = []
        for doc in generated_docs:
            symbol = doc.symbol
            
            # Clean and format content
            content = ""
            for section in doc.sections:
                content += section.content
            
            # Extract key information
            purpose = extract_purpose(content)
            parameters = extract_parameters(symbol, content)
            returns = extract_returns(content)
            example = extract_example(content)
            
            web_doc = {
                'id': symbol.id.replace('.', '_'),
                'name': symbol.name,
                'type': symbol.kind.value,
                'signature': symbol.signature,
                'purpose': purpose,
                'parameters': parameters,
                'returns': returns,
                'example': example,
                'confidence': doc.overall_confidence,
                'file_path': symbol.path,
                'line_start': symbol.line_start,
                'line_end': symbol.line_end
            }
            web_docs.append(web_doc)
        
        # Calculate summary stats
        stats = {
            'total_symbols': len(web_docs),
            'functions': len([d for d in web_docs if d['type'] == 'function']),
            'classes': len([d for d in web_docs if d['type'] == 'class']),
            'methods': len([d for d in web_docs if d['type'] == 'method']),
            'avg_confidence': sum(d['confidence'] for d in web_docs) / len(web_docs) if web_docs else 0,
            'filename': filename.replace(f"{int(time.time())}_", "").replace(f"{int(time.time()-1)}_", "").replace(f"{int(time.time()-2)}_", ""),
            'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        return jsonify({
            'success': True,
            'docs': web_docs,
            'stats': stats
        })
        
    except Exception as e:
        print(f"Processing error: {e}")
        return jsonify({'error': f'Error processing file: {str(e)}'}), 500

def extract_purpose(content):
    """Extract purpose/description from generated content."""
    lines = content.split('\n')
    for line in lines:
        if 'Purpose:' in line or 'purpose:' in line:
            return line.split('Purpose:', 1)[-1].split('purpose:', 1)[-1].strip()
        elif line.strip() and not line.startswith('**') and len(line.strip()) > 20:
            return line.strip()[:200] + '...' if len(line.strip()) > 200 else line.strip()
    return "No description available"

def extract_parameters(symbol, content):
    """Extract parameter information."""
    params = []
    for param in symbol.parameters:
        param_info = {
            'name': param.name,
            'type': param.type_hint or param.type_guess or 'Any',
            'default': param.default,
            'description': f"Parameter {param.name}"
        }
        
        # Try to find description in content
        lines = content.split('\n')
        for line in lines:
            if param.name in line and ('param' in line.lower() or 'arg' in line.lower()):
                param_info['description'] = line.strip()
                break
        
        params.append(param_info)
    
    return params

def extract_returns(content):
    """Extract return information from content."""
    lines = content.split('\n')
    for line in lines:
        if 'Returns:' in line or 'returns:' in line or 'Return:' in line:
            return line.split('Returns:', 1)[-1].split('returns:', 1)[-1].split('Return:', 1)[-1].strip()
    return "No return information available"

def extract_example(content):
    """Extract code example from content."""
    lines = content.split('\n')
    example_lines = []
    in_example = False
    
    for line in lines:
        if 'example' in line.lower() and ('usage' in line.lower() or 'Example:' in line):
            in_example = True
            continue
        elif in_example:
            if line.strip().startswith('```') or line.strip().startswith('python'):
                continue
            elif line.strip() and not line.startswith('**'):
                example_lines.append(line)
            elif line.strip() == '' and example_lines:
                break
    
    return '\n'.join(example_lines[:5]) if example_lines else "# No example available"

@app.route('/results')
def results():
    """Results page for displaying generated documentation."""
    return render_template('results.html')

@app.route('/download/<filename>')
def download_file(filename):
    """Download generated documentation as markdown."""
    try:
        # Generate markdown file
        file_path = app.config['UPLOAD_FOLDER'] / filename
        if not file_path.exists():
            return jsonify({'error': 'File not found'}), 404
        
        # Create temporary markdown file
        temp_dir = tempfile.mkdtemp()
        markdown_path = Path(temp_dir) / f"{filename.replace('.py', '')}_documentation.md"
        
        # Re-generate and save as markdown
        init_components()
        symbols = parser.parse_file(file_path)
        
        if symbols:
            chunks = embeddings.create_chunks(symbols)
            embeddings.build_embeddings(chunks)
            embeddings.build_index()
            
            generated_docs = []
            for symbol in symbols:
                try:
                    context_results = embeddings.retrieve_context(symbol, k=3)
                    doc = llm.generate_documentation(symbol, context_results)
                    generated_docs.append(doc)
                except:
                    continue
            
            # Write markdown
            writer.output_dir = Path(temp_dir)
            writer.write_documentation(generated_docs)
            
            # Find the generated markdown file
            markdown_files = list(Path(temp_dir).glob("*.md"))
            if markdown_files:
                return send_file(markdown_files[0], as_attachment=True, 
                               download_name=f"{filename.replace('.py', '')}_documentation.md")
        
        return jsonify({'error': 'Could not generate documentation'}), 500
        
    except Exception as e:
        return jsonify({'error': f'Download failed: {str(e)}'}), 500

@app.route('/api/status')
def api_status():
    """API endpoint to check system status."""
    return jsonify({
        'status': 'online',
        'timestamp': datetime.now().isoformat(),
        'components': {
            'parser': parser is not None,
            'embeddings': embeddings is not None,
            'llm': llm is not None,
            'writer': writer is not None
        }
    })

if __name__ == '__main__':
    # Ensure upload directory exists
    app.config['UPLOAD_FOLDER'].mkdir(exist_ok=True)
    
    print("🚀 Starting API Documentation Generator Web App")
    print("📍 Open your browser to: http://localhost:5001")
    
    app.run(debug=True, host='0.0.0.0', port=5001)

# Vercel serverless function handler
def handler(request, context=None):
    """Vercel serverless function entry point."""
    return app(request.environ, lambda *args: None)

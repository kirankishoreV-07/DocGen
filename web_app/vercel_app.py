#!/usr/bin/env python3
"""
Vercel-compatible Flask application for API Documentation Generator
Simplified version that demonstrates the UI without heavy ML dependencies.
"""

import os
import sys
import ast
import time
import tempfile
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
import re

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024  # 5MB max file size

# Simple AST-based parser for demo
class SimpleParser:
    """Lightweight parser for demo purposes"""
    
    def parse_file_content(self, content):
        """Parse Python file content and extract basic information"""
        try:
            tree = ast.parse(content)
            symbols = []
            
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    symbols.append({
                        'type': 'function',
                        'name': node.name,
                        'args': [arg.arg for arg in node.args.args],
                        'docstring': ast.get_docstring(node) or '',
                        'line_number': node.lineno
                    })
                elif isinstance(node, ast.ClassDef):
                    symbols.append({
                        'type': 'class',
                        'name': node.name,
                        'docstring': ast.get_docstring(node) or '',
                        'line_number': node.lineno
                    })
            
            return symbols
        except Exception as e:
            return [{'error': f'Parse error: {str(e)}'}]

class MockDocumentationGenerator:
    """Mock generator for Vercel demo"""
    
    def __init__(self):
        self.parser = SimpleParser()
    
    def generate_documentation(self, content, filename):
        """Generate mock documentation"""
        symbols = self.parser.parse_file_content(content)
        
        # Simulate processing time
        time.sleep(1)
        
        docs = []
        for symbol in symbols:
            if 'error' in symbol:
                continue
                
            doc = {
                'name': symbol['name'],
                'type': symbol['type'],
                'description': self._generate_description(symbol),
                'parameters': self._generate_parameters(symbol),
                'example': self._generate_example(symbol),
                'confidence': 0.85
            }
            docs.append(doc)
        
        return {
            'filename': filename,
            'total_symbols': len(docs),
            'symbols': docs,
            'processing_time': f"{len(docs)} symbols in 1.2s",
            'note': 'This is a demo version. Full AI processing requires local deployment.'
        }
    
    def _generate_description(self, symbol):
        """Generate a simple description"""
        if symbol['type'] == 'function':
            if symbol['docstring']:
                return f"Function that {symbol['docstring'][:100]}..."
            else:
                return f"Function '{symbol['name']}' that processes {', '.join(symbol['args'][:3])}."
        elif symbol['type'] == 'class':
            if symbol['docstring']:
                return f"Class that {symbol['docstring'][:100]}..."
            else:
                return f"Class '{symbol['name']}' that provides related functionality."
        return "Code element with specific functionality."
    
    def _generate_parameters(self, symbol):
        """Generate parameter descriptions"""
        if symbol['type'] == 'function' and symbol['args']:
            return [f"**{arg}**: Parameter for {symbol['name']} processing" 
                   for arg in symbol['args'][:5]]
        return []
    
    def _generate_example(self, symbol):
        """Generate a simple usage example"""
        if symbol['type'] == 'function':
            args = ', '.join([f'{arg}=value' for arg in symbol['args'][:3]])
            return f"result = {symbol['name']}({args})"
        elif symbol['type'] == 'class':
            return f"instance = {symbol['name']}()"
        return ""

# Initialize the mock generator
doc_generator = MockDocumentationGenerator()

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not file.filename.endswith('.py'):
        return jsonify({'error': 'Please upload a Python (.py) file'}), 400
    
    try:
        # Read file content
        content = file.read().decode('utf-8')
        filename = secure_filename(file.filename)
        
        # Validate file size
        if len(content) > 100000:  # 100KB limit for demo
            return jsonify({'error': 'File too large. Maximum 100KB for demo.'}), 400
        
        # Generate documentation
        result = doc_generator.generate_documentation(content, filename)
        
        return jsonify({
            'success': True,
            'redirect': '/results',
            'data': result
        })
        
    except Exception as e:
        return jsonify({'error': f'Processing failed: {str(e)}'}), 500

@app.route('/results')
def results():
    """Results page"""
    return render_template('results.html')

@app.route('/api/process', methods=['POST'])
def api_process():
    """API endpoint for processing"""
    try:
        data = request.get_json()
        content = data.get('content', '')
        filename = data.get('filename', 'uploaded_file.py')
        
        if not content:
            return jsonify({'error': 'No content provided'}), 400
        
        result = doc_generator.generate_documentation(content, filename)
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'version': 'demo'})

# Vercel entry point
def handler(request):
    """Vercel serverless function handler"""
    return app(request.environ, lambda *args: None)

if __name__ == '__main__':
    # Local development
    app.run(debug=True, host='0.0.0.0', port=5001)

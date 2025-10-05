#!/usr/bin/env python3
"""
Vercel serverless function entry point for API Documentation Generator
Optimized for Vercel's Python runtime with proper WSGI handling.
"""

import os
import sys
import ast
import json
import tempfile
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

# Add web_app to Python path for template access
current_dir = Path(__file__).parent.parent
web_app_dir = current_dir / "web_app"
sys.path.insert(0, str(web_app_dir))

app = Flask(__name__, 
            template_folder=str(web_app_dir / "templates"),
            static_folder=str(web_app_dir / "static"))

app.config['MAX_CONTENT_LENGTH'] = 2 * 1024 * 1024  # 2MB for Vercel

class VercelParser:
    """Lightweight parser optimized for Vercel"""
    
    def parse_content(self, content):
        """Parse Python content and extract symbols"""
        try:
            tree = ast.parse(content)
            symbols = []
            
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    symbols.append({
                        'type': 'function',
                        'name': node.name,
                        'args': [arg.arg for arg in node.args.args],
                        'docstring': ast.get_docstring(node) or '',
                        'line': node.lineno,
                        'async': isinstance(node, ast.AsyncFunctionDef)
                    })
                elif isinstance(node, ast.ClassDef):
                    methods = []
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            methods.append(item.name)
                    
                    symbols.append({
                        'type': 'class',
                        'name': node.name,
                        'docstring': ast.get_docstring(node) or '',
                        'line': node.lineno,
                        'methods': methods[:5]  # Limit for demo
                    })
            
            return symbols[:20]  # Limit symbols for Vercel
            
        except SyntaxError as e:
            return [{'error': f'Syntax error: {str(e)}'}]
        except Exception as e:
            return [{'error': f'Parse error: {str(e)}'}]

class VercelDocGenerator:
    """Optimized doc generator for Vercel"""
    
    def __init__(self):
        self.parser = VercelParser()
    
    def generate(self, content, filename):
        """Generate documentation quickly"""
        symbols = self.parser.parse_content(content)
        
        if not symbols or (len(symbols) == 1 and 'error' in symbols[0]):
            return {
                'filename': filename,
                'error': symbols[0].get('error', 'No symbols found'),
                'symbols': [],
                'total_symbols': 0
            }
        
        docs = []
        for symbol in symbols:
            if 'error' in symbol:
                continue
                
            doc = {
                'name': symbol['name'],
                'type': symbol['type'],
                'line': symbol.get('line', 0),
                'description': self._create_description(symbol),
                'parameters': self._create_parameters(symbol),
                'example': self._create_example(symbol),
                'confidence': 0.75
            }
            docs.append(doc)
        
        return {
            'filename': filename,
            'total_symbols': len(docs),
            'symbols': docs,
            'processing_time': f"Processed {len(docs)} symbols",
            'demo_note': 'Demo version - for full AI processing, use local installation'
        }
    
    def _create_description(self, symbol):
        """Create description"""
        name = symbol['name']
        if symbol['type'] == 'function':
            if symbol['docstring']:
                return f"Function `{name}`: {symbol['docstring'][:150]}..."
            elif symbol.get('async'):
                return f"Async function `{name}` that performs asynchronous operations"
            else:
                return f"Function `{name}` that processes data and returns results"
        elif symbol['type'] == 'class':
            if symbol['docstring']:
                return f"Class `{name}`: {symbol['docstring'][:150]}..."
            else:
                methods = symbol.get('methods', [])
                method_text = f" with methods: {', '.join(methods[:3])}" if methods else ""
                return f"Class `{name}` that provides functionality{method_text}"
        return f"Code element `{name}`"
    
    def _create_parameters(self, symbol):
        """Create parameter list"""
        if symbol['type'] == 'function' and symbol.get('args'):
            return [f"**{arg}**: Parameter for {symbol['name']}" for arg in symbol['args'][:5]]
        return []
    
    def _create_example(self, symbol):
        """Create usage example"""
        name = symbol['name']
        if symbol['type'] == 'function':
            args = symbol.get('args', [])
            if args:
                arg_str = ', '.join([f'{arg}=value' for arg in args[:3]])
                return f"result = {name}({arg_str})"
            else:
                return f"result = {name}()"
        elif symbol['type'] == 'class':
            return f"instance = {name}()"
        return f"# Usage: {name}"

# Initialize generator
doc_gen = VercelDocGenerator()

@app.route('/')
def index():
    """Main page"""
    try:
        return render_template('index.html')
    except Exception as e:
        return jsonify({'error': f'Template error: {str(e)}'}), 500

@app.route('/upload', methods=['POST'])
def upload():
    """Handle file upload"""
    try:
        # Handle JSON uploads
        if request.is_json:
            data = request.get_json()
            content = data.get('content', '')
            filename = data.get('filename', 'uploaded.py')
            
            if not content:
                return jsonify({'error': 'No content provided'}), 400
            
            if len(content) > 50000:
                return jsonify({'error': 'Content too large (max 50KB for demo)'}), 400
            
            result = doc_gen.generate(content, filename)
            
            if 'error' in result:
                return jsonify({'error': result['error']}), 400
            
            return jsonify({
                'success': True,
                'data': result
            })
        
        # Handle file uploads
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if not file or file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not file.filename.lower().endswith('.py'):
            return jsonify({'error': 'Only Python (.py) files are supported'}), 400
        
        # Read and validate content
        content = file.read().decode('utf-8', errors='ignore')
        if len(content) > 50000:  # 50KB limit for Vercel
            return jsonify({'error': 'File too large (max 50KB for demo)'}), 400
        
        filename = secure_filename(file.filename)
        result = doc_gen.generate(content, filename)
        
        if 'error' in result:
            return jsonify({'error': result['error']}), 400
        
        return jsonify({
            'success': True,
            'data': result
        })
        
    except Exception as e:
        return jsonify({'error': f'Processing failed: {str(e)}'}), 500

@app.route('/api/process', methods=['POST'])
def api_process():
    """API endpoint"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400
        
        content = data.get('content', '')
        filename = data.get('filename', 'code.py')
        
        if not content:
            return jsonify({'error': 'No content provided'}), 400
        
        result = doc_gen.generate(content, filename)
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health():
    """Health check"""
    return jsonify({
        'status': 'healthy',
        'version': 'vercel-demo',
        'features': ['basic-parsing', 'mock-generation']
    })

@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Not found'}), 404

@app.errorhandler(500)
def server_error(e):
    return jsonify({'error': 'Server error'}), 500

# Vercel handler function
def handler(event, context):
    """Vercel serverless function handler"""
    return app(event, context)

# For local testing
if __name__ == '__main__':
    app.run(debug=True)

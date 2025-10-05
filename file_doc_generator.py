#!/usr/bin/env python3
"""
File-Based Documentation Generator
Generates comprehensive API documentation from user-provided file links/paths.

Usage:
    python file_doc_generator.py --file /path/to/your/file.py
    python file_doc_generator.py --url https://raw.githubusercontent.com/user/repo/file.py
    python file_doc_generator.py --file ./check.py --output ./my_docs
"""

import os
import sys
import argparse
import time
import requests
import shutil
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from parser import PythonParser
from embeddings import EmbeddingSystem  
from fast_llm import FastLLMGenerator
from output_writer import DocumentationWriter
from quality_validator import BatchValidator

class FileDocumentationGenerator:
    """Documentation generator for individual files from links or local paths."""
    
    def __init__(self):
        self.parser = None
        self.embeddings = None
        self.llm = None
        self.writer = None
        self.temp_dir = None
        
    def setup_argparse(self):
        """Setup command line argument parsing."""
        parser = argparse.ArgumentParser(
            description='Generate API documentation from a single Python file',
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog='''
Examples:
  # Generate docs from local file
  python file_doc_generator.py --file ./my_code.py
  
  # Generate docs from URL
  python file_doc_generator.py --url https://raw.githubusercontent.com/user/repo/file.py
  
  # Generate docs with custom output location
  python file_doc_generator.py --file ./check.py --output ./lstm_documentation
  
  # Generate docs with specific model
  python file_doc_generator.py --file ./code.py --model starcoder2:3b
            '''
        )
        
        # Input source (mutually exclusive)
        input_group = parser.add_mutually_exclusive_group(required=True)
        input_group.add_argument(
            '--file', '-f',
            type=str,
            help='Local Python file path to document'
        )
        input_group.add_argument(
            '--url', '-u',
            type=str,
            help='URL to Python file (e.g., GitHub raw URL)'
        )
        
        # Optional arguments
        parser.add_argument(
            '--output', '-o',
            type=str,
            help='Output location for documentation (default: ./documentation.md)'
        )
        
        parser.add_argument(
            '--model', '-m',
            type=str,
            default='starcoder2:3b',
            help='LLM model to use (default: starcoder2:3b)'
        )
        
        parser.add_argument(
            '--format',
            type=str,
            choices=['markdown', 'html', 'both'],
            default='markdown',
            help='Output format (default: markdown)'
        )
        
        parser.add_argument(
            '--verbose', '-v',
            action='store_true',
            help='Enable verbose output'
        )
        
        parser.add_argument(
            '--quality-check',
            action='store_true',
            help='Run quality validation on generated documentation'
        )
        
        return parser
    
    def download_file_from_url(self, url: str, verbose: bool = False) -> Optional[str]:
        """Download Python file from URL."""
        try:
            if verbose:
                print(f"🌐 Downloading file from: {url}")
            
            # Validate URL
            parsed_url = urlparse(url)
            if not parsed_url.scheme or not parsed_url.netloc:
                raise ValueError("Invalid URL format")
            
            # Download file
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            # Check if it's likely a Python file
            content = response.text
            if not (content.strip().startswith('#') or 'def ' in content or 'class ' in content or 'import ' in content):
                print("⚠️  Warning: File doesn't appear to contain Python code")
            
            # Create temporary file
            self.temp_dir = Path("./temp_file_docs")
            self.temp_dir.mkdir(exist_ok=True)
            
            # Extract filename from URL or use default
            filename = Path(parsed_url.path).name
            if not filename or not filename.endswith('.py'):
                filename = "downloaded_file.py"
            
            temp_file_path = self.temp_dir / filename
            
            # Save file
            with open(temp_file_path, 'w', encoding='utf-8') as f:
                f.write(content)
            
            if verbose:
                print(f"✅ Downloaded and saved as: {temp_file_path}")
                print(f"   File size: {len(content)} characters")
            
            return str(temp_file_path)
            
        except requests.RequestException as e:
            print(f"❌ Error downloading file: {e}")
            return None
        except Exception as e:
            print(f"❌ Error processing URL: {e}")
            return None
    
    def validate_local_file(self, file_path: str, verbose: bool = False) -> Optional[str]:
        """Validate and prepare local file."""
        try:
            file_path = Path(file_path).resolve()
            
            if not file_path.exists():
                print(f"❌ File not found: {file_path}")
                return None
            
            if not file_path.is_file():
                print(f"❌ Path is not a file: {file_path}")
                return None
            
            if not file_path.suffix == '.py':
                print(f"⚠️  Warning: File doesn't have .py extension: {file_path}")
            
            # Check if file is readable and contains Python code
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                if not content.strip():
                    print(f"❌ File is empty: {file_path}")
                    return None
                
                if verbose:
                    print(f"✅ Local file validated: {file_path}")
                    print(f"   File size: {len(content)} characters")
                
                return str(file_path)
                
            except UnicodeDecodeError:
                print(f"❌ Cannot read file (encoding issue): {file_path}")
                return None
                
        except Exception as e:
            print(f"❌ Error validating file: {e}")
            return None
    
    def initialize_components(self, model_name: str, verbose: bool = False):
        """Initialize all documentation generation components."""
        if verbose:
            print("🔧 Initializing documentation components...")
            
        try:
            # Initialize parser
            self.parser = PythonParser()
            if verbose:
                print("   ✅ Python parser initialized")
            
            # Initialize embeddings
            self.embeddings = EmbeddingSystem()
            if verbose:
                print("   ✅ Embedding system initialized")
            
            # Initialize LLM
            self.llm = FastLLMGenerator(model_name=model_name)
            if verbose:
                print(f"   ✅ LLM generator initialized ({model_name})")
            
            # Initialize writer
            self.writer = DocumentationWriter()
            if verbose:
                print("   ✅ Documentation writer initialized")
                
        except Exception as e:
            print(f"❌ Error initializing components: {e}")
            sys.exit(1)
    
    def generate_documentation(self, file_path: str, output_path: str, verbose: bool = False, quality_check: bool = False):
        """Generate documentation for the file."""
        try:
            if verbose:
                print(f"📝 Parsing file: {file_path}")
            
            # Parse the file
            symbols = self.parser.parse_file(file_path)
            
            if not symbols:
                print("❌ No symbols (functions/classes) found in the file")
                return False
            
            if verbose:
                print(f"   Found {len(symbols)} symbols:")
                for symbol in symbols[:5]:  # Show first 5
                    print(f"     • {symbol.kind}: {symbol.name}")
                if len(symbols) > 5:
                    print(f"     ... and {len(symbols) - 5} more")
            
            # Initialize embeddings with the symbols
            if verbose:
                print("🔍 Building embeddings for context-aware documentation...")
            
            # Create chunks from symbols
            chunks = self.embeddings.create_chunks(symbols)
            
            # Build embeddings and index
            self.embeddings.build_embeddings(chunks)
            self.embeddings.build_index()
            
            # Generate documentation for each symbol
            if verbose:
                print("🤖 Generating documentation with LLM...")
            
            start_time = time.time()
            generated_docs = []
            
            for i, symbol in enumerate(symbols, 1):
                if verbose:
                    print(f"   Processing {i}/{len(symbols)}: {symbol.name}")
                
                try:
                    # Get relevant context
                    context_results = self.embeddings.retrieve_context(symbol, k=3)
                    # Keep the tuples with scores as expected by LLM generator
                    
                    # Generate documentation
                    doc = self.llm.generate_documentation(symbol, context_results)
                    
                    # Ensure the doc has all required fields
                    if hasattr(doc, 'symbol_id'):
                        generated_docs.append(doc)
                    else:
                        # Create a minimal doc if validation fails
                        from models import GeneratedDoc, DocSection
                        from datetime import datetime
                        
                        fallback_doc = GeneratedDoc(
                            symbol_id=symbol.id,
                            symbol=symbol,
                            sections=[DocSection(
                                name="description",
                                content=f"Documentation for {symbol.name}",
                                confidence=0.5
                            )],
                            overall_confidence=0.5,
                            model_used=self.llm.model_name,
                            generated_at=datetime.now().isoformat()
                        )
                        generated_docs.append(fallback_doc)
                        
                except Exception as e:
                    if verbose:
                        print(f"     Warning: Error processing {symbol.name}: {e}")
                    continue
                
                if verbose and i % 5 == 0:
                    elapsed = time.time() - start_time
                    avg_time = elapsed / i
                    remaining = (len(symbols) - i) * avg_time
                    print(f"     Progress: {i}/{len(symbols)} ({i/len(symbols)*100:.1f}%) - ETA: {remaining:.1f}s")
            
            total_time = time.time() - start_time
            
            if verbose:
                print(f"✅ Documentation generated in {total_time:.1f}s")
                print(f"   Average: {total_time/len(symbols):.1f}s per symbol")
            
            # Quality check if requested
            if quality_check:
                if verbose:
                    print("🔍 Running quality validation...")
                
                validator = BatchValidator()
                metrics = validator.validate_batch(generated_docs)
                
                print(f"📊 Quality Metrics:")
                print(f"   Average Quality Score: {metrics['avg_quality']:.3f}")
                print(f"   Documentation Coverage: {metrics['coverage']:.3f}")
                print(f"   Content Completeness: {metrics['completeness']:.3f}")
            
            # Write documentation
            if verbose:
                print(f"📄 Writing documentation to: {output_path}")
            
            # Create output directory if needed
            output_path = Path(output_path)
            if output_path.suffix:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                self.writer.output_dir = output_path.parent
                actual_output = output_path
            else:
                output_path.mkdir(parents=True, exist_ok=True)
                self.writer.output_dir = output_path
                actual_output = output_path / "API_Documentation.md"
            
            # Write unified documentation
            file_paths = self.writer.write_documentation(generated_docs)
            if "unified" in file_paths:
                actual_output = Path(file_paths["unified"])
            
            # Display results
            if actual_output.exists():
                file_size = actual_output.stat().st_size
            else:
                file_size = 0
            
            print("\n🎉 Documentation Generated Successfully!")
            print("=" * 50)
            print(f"📁 Output: {actual_output}")
            print(f"📏 Size: {file_size:,} bytes")
            print(f"📊 Symbols documented: {len(generated_docs)}")
            print(f"⏱️  Total time: {total_time:.1f}s")
            
            return True
            
        except Exception as e:
            print(f"❌ Error generating documentation: {e}")
            return False
    
    def cleanup(self):
        """Clean up temporary files."""
        if self.temp_dir and self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)
    
    def run(self):
        """Main execution."""
        parser = self.setup_argparse()
        args = parser.parse_args()
        
        print("🚀 File Documentation Generator")
        print("=" * 50)
        
        try:
            # Determine source file
            source_file = None
            
            if args.file:
                print(f"📁 Processing local file: {args.file}")
                source_file = self.validate_local_file(args.file, args.verbose)
            elif args.url:
                print(f"🌐 Processing file from URL: {args.url}")
                source_file = self.download_file_from_url(args.url, args.verbose)
            
            if not source_file:
                print("❌ Could not access source file")
                sys.exit(1)
            
            # Determine output path
            if args.output:
                output_path = args.output
            else:
                source_name = Path(source_file).stem
                output_path = f"./{source_name}_documentation.md"
            
            # Initialize components
            self.initialize_components(args.model, args.verbose)
            
            # Generate documentation
            success = self.generate_documentation(
                source_file, 
                output_path, 
                args.verbose, 
                args.quality_check
            )
            
            if success:
                print(f"\n✨ Open your documentation: {output_path}")
            else:
                sys.exit(1)
                
        except KeyboardInterrupt:
            print("\n⚠️  Documentation generation cancelled by user")
            sys.exit(1)
        except Exception as e:
            print(f"❌ Unexpected error: {e}")
            sys.exit(1)
        finally:
            self.cleanup()

def main():
    """Main entry point."""
    generator = FileDocumentationGenerator()
    generator.run()

if __name__ == "__main__":
    main()

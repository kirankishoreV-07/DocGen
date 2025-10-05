#!/usr/bin/env python3
"""
API Documentation Generator CLI Tool
Generates comprehensive API documentation for Python codebases using LLMs.

Usage:
    python doc_generator.py --input /path/to/code --output /path/to/docs
    python doc_generator.py --input . --model starcoder2:3b --batch-size 10
"""

import argparse
import sys
import os
import time
from pathlib import Path
from typing import List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from parser import PythonParser
from embeddings import EmbeddingSystem  
from fast_llm import FastLLMGenerator
from output_writer import DocumentationWriter, save_and_display_results
from quality_validator import BatchValidator
import json


class DocumentationGeneratorCLI:
    """Command line interface for the documentation generator."""
    
    def __init__(self):
        self.parser = None
        self.embeddings = None
        self.llm = None
        self.writer = None
        self.validator = None
        
    def setup_argparse(self):
        """Setup command line argument parsing."""
        parser = argparse.ArgumentParser(
            description='Generate API documentation for Python codebases using LLMs',
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog='''
Examples:
  # Generate docs for current directory
  python doc_generator.py --input . --output ./docs
  
  # Generate docs with specific model and batch size  
  python doc_generator.py --input /my/project --model starcoder2:3b --batch-size 5
  
  # Generate docs with quality validation
  python doc_generator.py --input . --validate --min-quality 0.7
  
  # Dry run to see what would be processed
  python doc_generator.py --input . --dry-run
            '''
        )
        
        # Required arguments
        parser.add_argument(
            '--input', '-i',
            type=str,
            required=True,
            help='Input directory containing Python code to document'
        )
        
        # Optional arguments
        parser.add_argument(
            '--output', '-o',
            type=str,
            default='./generated_docs',
            help='Output directory for generated documentation (default: ./generated_docs)'
        )
        
        parser.add_argument(
            '--model', '-m',
            type=str,
            default='starcoder2:3b',
            help='LLM model to use for documentation generation (default: starcoder2:3b)'
        )
        
        parser.add_argument(
            '--batch-size', '-b',
            type=int,
            default=5,
            help='Number of symbols to process in each batch (default: 5)'
        )
        
        parser.add_argument(
            '--include-patterns',
            type=str,
            nargs='+',
            default=['*.py'],
            help='File patterns to include (default: *.py)'
        )
        
        parser.add_argument(
            '--exclude-patterns',
            type=str,
            nargs='+',
            default=['test_*.py', '*_test.py', 'tests/*', '__pycache__/*'],
            help='File patterns to exclude (default: test files and cache)'
        )
        
        parser.add_argument(
            '--validate',
            action='store_true',
            help='Run quality validation on generated documentation'
        )
        
        parser.add_argument(
            '--min-quality',
            type=float,
            default=0.6,
            help='Minimum quality score required (0.0-1.0, default: 0.6)'
        )
        
        parser.add_argument(
            '--dry-run',
            action='store_true',
            help='Show what would be processed without generating documentation'
        )
        
        parser.add_argument(
            '--verbose', '-v',
            action='store_true',
            help='Enable verbose output'
        )
        
        parser.add_argument(
            '--force',
            action='store_true',
            help='Overwrite existing documentation'
        )
        
        return parser
    
    def find_python_files(self, input_dir: str, include_patterns: List[str], exclude_patterns: List[str]) -> List[str]:
        """Find Python files to process."""
        import glob
        
        input_path = Path(input_dir)
        python_files = []
        
        # Find files matching include patterns
        for pattern in include_patterns:
            pattern_path = input_path / '**' / pattern
            files = glob.glob(str(pattern_path), recursive=True)
            python_files.extend(files)
        
        # Remove duplicates
        python_files = list(set(python_files))
        
        # Filter out excluded patterns
        filtered_files = []
        for file_path in python_files:
            relative_path = os.path.relpath(file_path, input_dir)
            
            # Check if file matches any exclude pattern
            exclude = False
            for pattern in exclude_patterns:
                if glob.fnmatch.fnmatch(relative_path, pattern):
                    exclude = True
                    break
            
            if not exclude:
                filtered_files.append(file_path)
        
        return sorted(filtered_files)
    
    def initialize_components(self, model_name: str, verbose: bool = False):
        """Initialize all components."""
        if verbose:
            print("🔧 Initializing components...")
            
        try:
            # Initialize parser
            self.parser = PythonParser()
            if verbose:
                print("   ✅ Parser initialized")
            
            # Initialize embeddings
            self.embeddings = EmbeddingSystem()
            if verbose:
                print("   ✅ Embedding system initialized")
            
            # Initialize LLM
            self.llm = FastLLMGenerator(model_name=model_name)
            if verbose:
                print(f"   ✅ LLM initialized: {model_name}")
            
            # Initialize writer
            self.writer = DocumentationWriter()
            if verbose:
                print("   ✅ Documentation writer initialized")
                
            # Initialize validator
            self.validator = BatchValidator()
            if verbose:
                print("   ✅ Quality validator initialized")
                
        except Exception as e:
            print(f"❌ Error initializing components: {e}")
            sys.exit(1)
    
    def run(self):
        """Main CLI execution."""
        parser = self.setup_argparse()
        args = parser.parse_args()
        
        print("🚀 API Documentation Generator")
        print("=" * 50)
        
        # Validate input directory
        if not os.path.exists(args.input):
            print(f"❌ Error: Input directory '{args.input}' does not exist")
            sys.exit(1)
        
        if not os.path.isdir(args.input):
            print(f"❌ Error: '{args.input}' is not a directory")
            sys.exit(1)
        
        # Find Python files
        print(f"📁 Finding Python files in: {args.input}")
        python_files = self.find_python_files(args.input, args.include_patterns, args.exclude_patterns)
        
        if not python_files:
            print("❌ No Python files found matching the criteria")
            sys.exit(1)
        
        print(f"   Found {len(python_files)} Python files")
        
        if args.verbose:
            for file in python_files[:10]:  # Show first 10
                print(f"     - {os.path.relpath(file, args.input)}")
            if len(python_files) > 10:
                print(f"     ... and {len(python_files) - 10} more")
        
        # Parse all files to get symbols
        print("📝 Parsing Python files...")
        all_symbols = []
        file_errors = []
        
        for file_path in python_files:
            try:
                if args.verbose:
                    print(f"   Parsing: {os.path.relpath(file_path, args.input)}")
                
                # Initialize parser for each run to avoid state issues
                file_parser = PythonParser()
                symbols = file_parser.parse_file(file_path)
                
                # Debug: check what we got
                if args.verbose and symbols:
                    print(f"     Found {len(symbols)} symbols")
                    for symbol in symbols[:2]:  # Show first 2
                        print(f"       - {symbol.name} (type: {type(symbol)})")
                
                all_symbols.extend(symbols)
                    
            except Exception as e:
                error_msg = f"Error parsing {file_path}: {e}"
                file_errors.append(error_msg)
                if args.verbose:
                    print(f"     ❌ {error_msg}")
        
        if file_errors:
            print(f"⚠️  {len(file_errors)} files had parsing errors")
            if args.verbose:
                for error in file_errors:
                    print(f"     {error}")
        
        if not all_symbols:
            print("❌ No symbols found to document")
            sys.exit(1)
        
        print(f"   Total symbols found: {len(all_symbols)}")
        
        # Show symbol breakdown
        symbol_types = {}
        for symbol in all_symbols:
            symbol_types[symbol.kind] = symbol_types.get(symbol.kind, 0) + 1
        
        print("   Symbol breakdown:")
        for kind, count in symbol_types.items():
            print(f"     - {kind}: {count}")
        
        # Dry run mode
        if args.dry_run:
            print("\\n🧪 DRY RUN MODE - No documentation will be generated")
            print(f"Would process {len(all_symbols)} symbols")
            print(f"Would save to: {args.output}")
            
            # Show sample symbols
            print("\\nSample symbols that would be documented:")
            for symbol in all_symbols[:5]:
                print(f"   - {symbol.name} ({symbol.kind}) in {symbol.path}")
            
            if len(all_symbols) > 5:
                print(f"   ... and {len(all_symbols) - 5} more")
            
            return
        
        # Check output directory
        if os.path.exists(args.output) and not args.force:
            response = input(f"Output directory '{args.output}' exists. Overwrite? (y/N): ")
            if response.lower() != 'y':
                print("Operation cancelled")
                sys.exit(0)
        
        # Initialize components
        self.initialize_components(args.model, args.verbose)
        
        # Generate documentation
        start_time = time.time()
        
        print(f"\\n📚 Generating documentation...")
        print(f"   Model: {args.model}")
        print(f"   Batch size: {args.batch_size}")
        print(f"   Output: {args.output}")
        
        try:
            # Build embeddings
            print("🔍 Building embeddings...")
            
            # Debug: check all_symbols before creating chunks
            if args.verbose:
                print(f"   Debug: all_symbols has {len(all_symbols)} items")
                for i, symbol in enumerate(all_symbols[:2]):
                    print(f"     Symbol {i}: {type(symbol)} - {getattr(symbol, 'name', 'NO_NAME')}")
            
            # Create chunks from symbols (pass all symbols at once)
            all_chunks = self.embeddings.create_chunks(all_symbols)
            
            self.embeddings.build_embeddings(all_chunks)
            self.embeddings.build_index()
            
            # Generate documentation in batches with parallel processing
            all_docs = []
            total_batches = (len(all_symbols) + args.batch_size - 1) // args.batch_size
            
            for i in range(0, len(all_symbols), args.batch_size):
                batch_symbols = all_symbols[i:i + args.batch_size]
                batch_num = (i // args.batch_size) + 1
                
                print(f"⚡ Processing batch {batch_num}/{total_batches} ({len(batch_symbols)} symbols)...")
                
                # Process symbols in parallel within each batch
                batch_docs = self._process_batch_parallel(batch_symbols, args.verbose)
                all_docs.extend(batch_docs)
            
            # Save documentation
            print(f"\\n💾 Saving documentation to {args.output}...")
            save_and_display_results(all_docs, args.output)
            
            # Quality validation
            if args.validate:
                print("\\n🔍 Running quality validation...")
                try:
                    results = self.validator.validate_batch(all_docs, all_symbols)
                    
                    print(f"   Overall quality score: {results['batch_score']:.2f}")
                    
                    # Check if quality meets minimum threshold
                    if results['batch_score'] < args.min_quality:
                        print(f"⚠️  Quality score {results['batch_score']:.2f} below minimum {args.min_quality}")
                        print("   Consider regenerating with a different model or settings")
                    else:
                        print(f"✅ Quality score meets minimum threshold ({args.min_quality})")
                    
                    # Save validation results
                    validation_path = os.path.join(args.output, 'reports', 'quality_validation.json')
                    self.validator.save_validation_report(results, validation_path)
                    print(f"   Validation report saved: {validation_path}")
                    
                except Exception as e:
                    print(f"⚠️  Validation failed: {e}")
            
            # Summary
            total_time = time.time() - start_time
            print(f"\\n✅ Documentation generation complete!")
            print(f"   Processed: {len(all_symbols)} symbols")
            print(f"   Generated: {len(all_docs)} documents")
            print(f"   Time taken: {total_time:.1f} seconds")
            print(f"   Average: {total_time / len(all_symbols):.1f}s per symbol")
            print(f"   Output directory: {args.output}")
            
        except KeyboardInterrupt:
            print("\\n⚠️  Operation interrupted by user")
            sys.exit(1)
        except Exception as e:
            print(f"\\n❌ Error during documentation generation: {e}")
            if args.verbose:
                import traceback
                traceback.print_exc()
            sys.exit(1)
    
    def _process_batch_parallel(self, symbols: List, verbose: bool = False) -> List:
        """Process a batch of symbols in parallel for faster generation."""
        batch_docs = []
        
        # Use ThreadPoolExecutor for parallel processing
        with ThreadPoolExecutor(max_workers=2) as executor:  # Limit to 2 concurrent requests
            # Submit all tasks
            future_to_symbol = {
                executor.submit(self._process_single_symbol, symbol): symbol 
                for symbol in symbols
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_symbol):
                symbol = future_to_symbol[future]
                try:
                    doc = future.result()
                    if doc:
                        batch_docs.append(doc)
                        if verbose:
                            print(f"     ✅ {symbol.name}: {doc.overall_confidence:.2f} confidence")
                except Exception as e:
                    print(f"     ❌ Error generating docs for {symbol.name}: {e}")
        
        return batch_docs
    
    def _process_single_symbol(self, symbol):
        """Process a single symbol to generate documentation."""
        try:
            # Get context for this symbol
            context_chunks = self.embeddings.retrieve_context(symbol, k=3)  # Reduced for speed
            doc = self.llm.generate_documentation(symbol, context_chunks)
            return doc
        except Exception as e:
            raise Exception(f"Failed to process {symbol.name}: {e}")


def main():
    """Main entry point."""
    cli = DocumentationGeneratorCLI()
    cli.run()


if __name__ == "__main__":
    main()

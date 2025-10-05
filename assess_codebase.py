"""
Codebase size assessment tool.
Analyzes project size to recommend embedding system configuration.
"""

import os
import sys
from pathlib import Path
from typing import Dict, List

def analyze_codebase(project_path: str) -> Dict:
    """Analyze codebase size and complexity."""
    project_path = Path(project_path)
    
    if not project_path.exists():
        return {"error": f"Path {project_path} does not exist"}
    
    stats = {
        "total_files": 0,
        "python_files": 0,
        "total_lines": 0,
        "estimated_functions": 0,
        "largest_files": [],
        "file_size_distribution": {"small": 0, "medium": 0, "large": 0},
        "recommendation": ""
    }
    
    # Walk through all Python files
    for py_file in project_path.rglob("*.py"):
        if any(part.startswith('.') for part in py_file.parts):
            continue  # Skip hidden directories
        
        try:
            with open(py_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            line_count = len(lines)
            stats["total_files"] += 1
            stats["python_files"] += 1
            stats["total_lines"] += line_count
            
            # Estimate functions (rough count of 'def ' lines)
            func_count = sum(1 for line in lines if line.strip().startswith('def '))
            stats["estimated_functions"] += func_count
            
            # Track file sizes
            if line_count < 100:
                stats["file_size_distribution"]["small"] += 1
            elif line_count < 500:
                stats["file_size_distribution"]["medium"] += 1
            else:
                stats["file_size_distribution"]["large"] += 1
            
            # Track largest files
            stats["largest_files"].append((str(py_file), line_count, func_count))
            
        except Exception as e:
            print(f"Error reading {py_file}: {e}")
    
    # Sort largest files
    stats["largest_files"].sort(key=lambda x: x[1], reverse=True)
    stats["largest_files"] = stats["largest_files"][:10]  # Top 10
    
    # Generate recommendation
    stats["recommendation"] = generate_recommendation(stats)
    
    return stats

def generate_recommendation(stats: Dict) -> str:
    """Generate configuration recommendation based on stats."""
    files = stats["python_files"]
    functions = stats["estimated_functions"]
    lines = stats["total_lines"]
    
    if files < 50 and functions < 500:
        return """
🟢 SMALL PROJECT - Current setup is PERFECT
- Embedding Model: Keep BAAI/bge-small-en-v1.5
- Index: Current FAISS Flat index is fine
- Context: Current k=6 retrieval is sufficient
- Performance: Fast processing expected
"""
    
    elif files < 200 and functions < 2000:
        return """
🟡 MEDIUM PROJECT - Current setup is GOOD, minor optimizations recommended
- Embedding Model: Consider jinaai/jina-embeddings-v2-base-code for better code understanding
- Index: Current setup works, but consider IVF index for faster search
- Context: Current k=6 retrieval is sufficient
- Performance: May need 1-2 minutes for full embedding
"""
    
    elif files < 1000 and functions < 10000:
        return """
🟠 LARGE PROJECT - Upgrades RECOMMENDED
- Embedding Model: Upgrade to jinaai/jina-embeddings-v2-base-code (better quality)
- Index: Use FAISS IVF index with clustering
- Context: Increase to k=8-10 for better context
- Processing: Implement incremental embedding (only changed files)
- Memory: May need 8GB+ RAM for full index
"""
    
    else:
        return """
🔴 ENTERPRISE PROJECT - Major optimizations REQUIRED
- Embedding Model: Use large model (jinaai/jina-embeddings-v2-base-code)
- Index: Hierarchical chunking + FAISS IVF with multiple clusters
- Context: Adaptive context retrieval (k=10-15)
- Processing: Incremental + parallel processing
- Memory: 16GB+ RAM recommended
- Alternative: Consider API-based models (OpenAI/Claude) for quality
"""

def print_analysis(stats: Dict):
    """Print formatted analysis results."""
    print("=" * 60)
    print("CODEBASE SIZE ANALYSIS")
    print("=" * 60)
    
    if "error" in stats:
        print(f"❌ Error: {stats['error']}")
        return
    
    print(f"📁 Python Files: {stats['python_files']:,}")
    print(f"📄 Total Lines: {stats['total_lines']:,}")
    print(f"🔧 Estimated Functions: {stats['estimated_functions']:,}")
    print(f"📊 File Size Distribution:")
    print(f"   Small (<100 lines): {stats['file_size_distribution']['small']}")
    print(f"   Medium (100-500 lines): {stats['file_size_distribution']['medium']}")
    print(f"   Large (>500 lines): {stats['file_size_distribution']['large']}")
    
    print("\\n📈 Largest Files:")
    for i, (filepath, lines, funcs) in enumerate(stats['largest_files'][:5], 1):
        filename = Path(filepath).name
        print(f"   {i}. {filename}: {lines:,} lines, ~{funcs} functions")
    
    print("\\n" + "=" * 60)
    print("RECOMMENDATION")
    print("=" * 60)
    print(stats['recommendation'])

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python assess_codebase.py <project_path>")
        print("Example: python assess_codebase.py /path/to/your/project")
        sys.exit(1)
    
    project_path = sys.argv[1]
    stats = analyze_codebase(project_path)
    print_analysis(stats)

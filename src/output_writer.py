"""
Documentation output formatter and file writer.
Saves generated documentation to markdown files and creates index.
"""

import json
from pathlib import Path
from typing import List, Dict
from datetime import datetime

from models import GeneratedDoc, Symbol, DocSection


class DocumentationWriter:
    """Writes generated documentation to markdown files."""
    
    def __init__(self, output_dir: str = "generated_docs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Create subdirectories
        (self.output_dir / "api").mkdir(exist_ok=True)
        (self.output_dir / "reports").mkdir(exist_ok=True)
        
        print(f"📁 Output directory: {self.output_dir.absolute()}")
    
    def write_documentation(self, docs: List[GeneratedDoc]) -> Dict[str, str]:
        """Write all documentation to files and return file paths."""
        file_paths = {}
        
        # Write unified documentation file
        unified_path = self._write_unified_documentation(docs)
        file_paths["unified"] = str(unified_path)
        
        # Write metrics report
        metrics_path = self._write_metrics_report(docs)
        file_paths["metrics"] = str(metrics_path)
        
        print(f"✅ Documentation written to unified file: {unified_path}")
        return file_paths
    
    def _write_single_doc(self, doc: GeneratedDoc) -> Path:
        """Write documentation for a single symbol."""
        symbol = doc.symbol
        
        # Create clean filename
        clean_name = symbol.name.replace("__", "_").replace("<", "_").replace(">", "_")
        filename = f"{clean_name}.md"
        file_path = self.output_dir / "api" / filename
        
        # Build markdown content
        markdown = self._build_markdown(doc)
        
        # Write to file
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(markdown)
        
        return file_path
    
    def _build_markdown(self, doc: GeneratedDoc) -> str:
        """Build markdown content for a documentation object."""
        symbol = doc.symbol
        lines = []
        
        # Header with metadata
        lines.append(f"# {symbol.name}")
        lines.append("")
        lines.append("---")
        lines.append(f"**File:** `{symbol.path}`")
        lines.append(f"**Signature:** `{symbol.signature}`")
        lines.append(f"**Confidence:** {doc.overall_confidence:.2f}")
        lines.append(f"**Generated:** {datetime.fromtimestamp(int(doc.generated_at)).strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"**Model:** {doc.model_used}")
        lines.append("---")
        lines.append("")
        
        # Documentation sections
        for section in doc.sections:
            lines.append(f"## {section.name.title()}")
            lines.append("")
            
            # Format content based on section type
            if section.name == "examples":
                if not section.content.startswith("```"):
                    lines.append("```python")
                    lines.append(section.content)
                    lines.append("```")
                else:
                    lines.append(section.content)
            else:
                lines.append(section.content)
            
            lines.append("")
            lines.append(f"*Confidence: {section.confidence:.2f}*")
            lines.append("")
        
        # Technical details (collapsible)
        lines.append("<details>")
        lines.append("<summary>Technical Details</summary>")
        lines.append("")
        lines.append("### Parameters (Raw)")
        if symbol.parameters:
            for param in symbol.parameters:
                lines.append(f"- `{param.name}`: {param.type_guess or 'Unknown'}")
                if param.default:
                    lines[-1] += f" (default: `{param.default}`)"
        else:
            lines.append("None")
        lines.append("")
        
        lines.append("### Return Type")
        lines.append(f"`{symbol.return_guess or 'Unknown'}`")
        lines.append("")
        
        lines.append("### Exceptions")
        if symbol.raises:
            for exc in symbol.raises:
                lines.append(f"- `{exc}`")
        else:
            lines.append("None detected")
        lines.append("")
        
        lines.append("### Function Calls")
        if symbol.calls:
            calls_preview = symbol.calls[:10]
            for call in calls_preview:
                lines.append(f"- `{call}`")
            if len(symbol.calls) > 10:
                lines.append(f"- ... and {len(symbol.calls) - 10} more")
        else:
            lines.append("None")
        lines.append("")
        
        lines.append("</details>")
        lines.append("")
        
        return "\n".join(lines)
    
    def _write_index(self, docs: List[GeneratedDoc]) -> Path:
        """Write an index of all generated documentation."""
        index_path = self.output_dir / "README.md"
        
        lines = []
        lines.append("# API Documentation Index")
        lines.append("")
        lines.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"Total functions/classes: {len(docs)}")
        lines.append("")
        
        # Summary stats
        if docs:
            avg_confidence = sum(doc.overall_confidence for doc in docs) / len(docs)
            total_sections = sum(len(doc.sections) for doc in docs)
        else:
            avg_confidence = 0.0
            total_sections = 0
        
        lines.append("## Summary")
        lines.append(f"- **Average Confidence:** {avg_confidence:.2f}")
        lines.append(f"- **Total Sections:** {total_sections}")
        lines.append(f"- **Sections per Symbol:** {total_sections / len(docs):.1f}")
        lines.append("")
        
        # Group by file
        by_file = {}
        for doc in docs:
            file_path = doc.symbol.path
            if file_path not in by_file:
                by_file[file_path] = []
            by_file[file_path].append(doc)
        
        lines.append("## Documentation by File")
        lines.append("")
        
        for file_path, file_docs in sorted(by_file.items()):
            lines.append(f"### {file_path}")
            lines.append("")
            
            for doc in sorted(file_docs, key=lambda d: d.symbol.name):
                symbol = doc.symbol
                clean_name = symbol.name.replace("__", "_").replace("<", "_").replace(">", "_")
                doc_link = f"api/{clean_name}.md"
                
                confidence_emoji = "🟢" if doc.overall_confidence > 0.8 else "🟡" if doc.overall_confidence > 0.6 else "🔴"
                
                lines.append(f"- {confidence_emoji} [{symbol.name}]({doc_link}) `{symbol.signature[:60]}{'...' if len(symbol.signature) > 60 else ''}`")
            
            lines.append("")
        
        # Write index
        with open(index_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines))
        
        return index_path
    
    def _write_unified_documentation(self, docs: List[GeneratedDoc]) -> Path:
        """Write all documentation to a single comprehensive file."""
        unified_path = self.output_dir / "API_Documentation.md"
        
        lines = []
        
        # Header
        lines.append("# 📚 API Documentation")
        lines.append("")
        lines.append(f"**Generated on:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"**Total Functions/Classes:** {len(docs)}")
        lines.append("")
        
        # Table of Contents
        lines.append("## 📋 Table of Contents")
        lines.append("")
        
        # Group by file
        by_file = {}
        for doc in docs:
            file_name = doc.symbol.path.split('/')[-1] if '/' in doc.symbol.path else doc.symbol.path
            if file_name not in by_file:
                by_file[file_name] = []
            by_file[file_name].append(doc)
        
        # TOC entries
        for file_name, file_docs in by_file.items():
            lines.append(f"### {file_name}")
            for doc in sorted(file_docs, key=lambda d: d.symbol.name):
                symbol_name = doc.symbol.name
                anchor = symbol_name.lower().replace('_', '-')
                lines.append(f"- [{symbol_name}](#{anchor})")
            lines.append("")
        
        lines.append("---")
        lines.append("")
        
        # Documentation sections
        for file_name, file_docs in by_file.items():
            lines.append(f"# 📁 {file_name}")
            lines.append("")
            
            for doc in sorted(file_docs, key=lambda d: d.symbol.name):
                symbol = doc.symbol
                
                # Symbol header
                lines.append(f"## {symbol.name}")
                lines.append("")
                
                # Basic info
                lines.append(f"**Type:** {symbol.kind.value}")
                lines.append(f"**File:** `{symbol.path}`")
                if symbol.signature:
                    lines.append(f"**Signature:** `{symbol.signature}`")
                lines.append("")
                
                # Documentation content
                for section in doc.sections:
                    if section.content and section.content.strip():
                        lines.append("### Description")
                        lines.append("")
                        lines.append(section.content.strip())
                        lines.append("")
                
                # Parameters if available
                if symbol.parameters:
                    lines.append("### Parameters")
                    lines.append("")
                    for param in symbol.parameters:
                        param_line = f"- **`{param.name}`**"
                        if param.type_hint:
                            param_line += f" ({param.type_hint})"
                        if param.default:
                            param_line += f" - Default: `{param.default}`"
                        lines.append(param_line)
                    lines.append("")
                
                # Return type
                if hasattr(symbol, 'return_type') and symbol.return_type:
                    lines.append("### Returns")
                    lines.append("")
                    lines.append(f"`{symbol.return_type}`")
                    lines.append("")
                
                # Confidence and metadata
                lines.append("### 📊 Metadata")
                lines.append("")
                lines.append(f"- **Confidence Score:** {doc.overall_confidence:.2f}")
                lines.append(f"- **Generated by:** {doc.model_used}")
                lines.append("")
                
                lines.append("---")
                lines.append("")
        
        # Summary statistics
        if docs:
            avg_confidence = sum(doc.overall_confidence for doc in docs) / len(docs)
            total_sections = sum(len(doc.sections) for doc in docs)
            
            lines.append("## 📈 Documentation Statistics")
            lines.append("")
            lines.append(f"- **Total Items Documented:** {len(docs)}")
            lines.append(f"- **Average Confidence Score:** {avg_confidence:.2f}")
            lines.append(f"- **Total Documentation Sections:** {total_sections}")
            lines.append(f"- **Files Covered:** {len(by_file)}")
            lines.append("")
        
        # Write file
        unified_path.write_text('\n'.join(lines), encoding='utf-8')
        return unified_path
    
    def _write_metrics_report(self, docs: List[GeneratedDoc]) -> Path:
        """Write detailed metrics report."""
        metrics_path = self.output_dir / "reports" / "metrics.json"
        
        # Ensure reports directory exists
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Calculate metrics
        metrics = {
            "timestamp": datetime.now().isoformat(),
            "total_symbols": len(docs),
            "average_confidence": sum(doc.overall_confidence for doc in docs) / len(docs),
            "total_sections": sum(len(doc.sections) for doc in docs),
            "sections_per_symbol": sum(len(doc.sections) for doc in docs) / len(docs),
            "confidence_distribution": {
                "high": len([d for d in docs if d.overall_confidence > 0.8]),
                "medium": len([d for d in docs if 0.6 < d.overall_confidence <= 0.8]),
                "low": len([d for d in docs if d.overall_confidence <= 0.6])
            },
            "section_types": {},
            "models_used": {},
            "symbols": []
        }
        
        # Section type distribution
        for doc in docs:
            for section in doc.sections:
                section_type = section.name
                metrics["section_types"][section_type] = metrics["section_types"].get(section_type, 0) + 1
        
        # Model usage
        for doc in docs:
            model = doc.model_used
            metrics["models_used"][model] = metrics["models_used"].get(model, 0) + 1
        
        # Individual symbol details
        for doc in docs:
            symbol_data = {
                "id": doc.symbol_id,
                "name": doc.symbol.name,
                "path": doc.symbol.path,
                "confidence": doc.overall_confidence,
                "sections": len(doc.sections),
                "section_types": [s.name for s in doc.sections],
                "model": doc.model_used
            }
            metrics["symbols"].append(symbol_data)
        
        # Write metrics
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2)
        
        return metrics_path
    
    def open_documentation(self):
        """Open the generated documentation in the default browser/viewer."""
        index_path = self.output_dir / "README.md"
        if index_path.exists():
            import subprocess
            import sys
            
            if sys.platform == "darwin":  # macOS
                subprocess.run(["open", str(index_path)])
            elif sys.platform == "linux":
                subprocess.run(["xdg-open", str(index_path)])
            elif sys.platform == "win32":
                subprocess.run(["start", str(index_path)], shell=True)
            
            print(f"📖 Opened documentation: {index_path}")
        else:
            print("❌ No documentation found to open")


def save_and_display_results(docs: List[GeneratedDoc], output_dir: str = None) -> str:
    """Save documentation and return the output directory path."""
    writer = DocumentationWriter(output_dir=output_dir)
    file_paths = writer.write_documentation(docs)
    
    print("\n" + "="*60)
    print("� UNIFIED DOCUMENTATION GENERATED")
    print("="*60)
    
    if "unified" in file_paths:
        print(f"📖 **Main Documentation:** {file_paths['unified']}")
    
    if "metrics" in file_paths:
        print(f"📊 **Metrics Report:** {file_paths['metrics']}")
    
    print(f"\n🎯 **View your complete API documentation at:**")
    print(f"📖 {writer.output_dir.absolute() / 'API_Documentation.md'}")
    
    return str(writer.output_dir.absolute())

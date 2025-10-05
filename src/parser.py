"""
AST-based Python code parser for extracting symbols and metadata.
"""

import ast
import inspect
from typing import List, Optional, Dict, Any, Set
from pathlib import Path
import re

from models import Symbol, Parameter, SymbolKind


class PythonParser:
    """Extracts functions, classes, and their metadata from Python source code."""
    
    def __init__(self):
        self.current_file = None
        self.current_module = None
    
    def parse_file(self, file_path) -> List[Symbol]:
        """Parse a Python file and extract all symbols."""
        # Convert string to Path if needed
        if isinstance(file_path, str):
            file_path = Path(file_path)
            
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                source = f.read()
            
            self.current_file = str(file_path)
            self.current_module = self._get_module_name(file_path)
            
            tree = ast.parse(source)
            symbols = []
            
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    symbol = self._extract_function(node, source)
                    if symbol:
                        symbols.append(symbol)
                elif isinstance(node, ast.ClassDef):
                    symbol = self._extract_class(node, source)
                    if symbol:
                        symbols.append(symbol)
            
            return symbols
            
        except Exception as e:
            print(f"Error parsing {file_path}: {e}")
            return []
    
    def _get_module_name(self, file_path) -> str:
        """Extract module name from file path."""
        # Convert string to Path if needed
        if isinstance(file_path, str):
            file_path = Path(file_path)
            
        return file_path.stem
    
    def _extract_function(self, node: ast.FunctionDef, source: str) -> Optional[Symbol]:
        """Extract function information."""
        try:
            # Get function signature
            signature = self._get_function_signature(node)
            
            # Extract parameters
            parameters = self._extract_parameters(node)
            
            # Extract return type hint
            return_type = self._extract_return_type(node)
            
            # Extract exceptions
            exceptions = self._extract_exceptions(node)
            
            # Extract existing docstring
            docstring = ast.get_docstring(node)
            
            # Get function body tokens (for embeddings later)
            body_tokens = self._get_body_tokens(node, source)
            
            # Detect function calls within this function
            calls = self._extract_function_calls(node)
            
            return Symbol(
                id=f"{self.current_module}.{node.name}",
                path=self.current_file,
                kind=SymbolKind.FUNCTION,
                language="python",
                name=node.name,
                signature=signature,
                parameters=parameters,
                return_guess=return_type,
                raises=list(exceptions),
                body_tokens=body_tokens,
                calls=calls,
                doc_existing=docstring,
                line_start=node.lineno,
                line_end=getattr(node, 'end_lineno', node.lineno)
            )
            
        except Exception as e:
            print(f"Error extracting function {node.name}: {e}")
            return None
    
    def _extract_class(self, node: ast.ClassDef, source: str) -> Optional[Symbol]:
        """Extract class information."""
        try:
            # Get class signature (with inheritance)
            signature = self._get_class_signature(node)
            
            # Extract class docstring
            docstring = ast.get_docstring(node)
            
            # Get class body tokens
            body_tokens = self._get_body_tokens(node, source)
            
            # Extract method names
            methods = []
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    methods.append(item.name)
            
            return Symbol(
                id=f"{self.current_module}.{node.name}",
                path=self.current_file,
                kind=SymbolKind.CLASS,
                language="python",
                name=node.name,
                signature=signature,
                parameters=[],  # Classes don't have parameters directly
                return_guess=None,
                raises=[],
                body_tokens=body_tokens,
                calls=methods,  # Store methods in calls field
                doc_existing=docstring,
                line_start=node.lineno,
                line_end=getattr(node, 'end_lineno', node.lineno)
            )
            
        except Exception as e:
            print(f"Error extracting class {node.name}: {e}")
            return None
    
    def _extract_parameters(self, node: ast.FunctionDef) -> List[Parameter]:
        """Extract function parameters with type hints and defaults."""
        parameters = []
        
        # Regular arguments
        for i, arg in enumerate(node.args.args):
            # Skip 'self' and 'cls'
            if arg.arg in ('self', 'cls'):
                continue
                
            param_type = "Unknown"
            if arg.annotation:
                param_type = self._annotation_to_string(arg.annotation)
            
            default_value = None
            # Check if this parameter has a default value
            defaults_offset = len(node.args.args) - len(node.args.defaults)
            if i >= defaults_offset:
                default_idx = i - defaults_offset
                default_value = self._ast_to_string(node.args.defaults[default_idx])
            
            parameters.append(Parameter(
                name=arg.arg,
                type_guess=param_type,
                default=default_value,
                description=None  # Will be filled by LLM
            ))
        
        # *args
        if node.args.vararg:
            param_type = "Unknown"
            if node.args.vararg.annotation:
                param_type = self._annotation_to_string(node.args.vararg.annotation)
            
            parameters.append(Parameter(
                name=f"*{node.args.vararg.arg}",
                type_guess=param_type,
                default=None,
                description=None
            ))
        
        # **kwargs
        if node.args.kwarg:
            param_type = "Unknown"
            if node.args.kwarg.annotation:
                param_type = self._annotation_to_string(node.args.kwarg.annotation)
            
            parameters.append(Parameter(
                name=f"**{node.args.kwarg.arg}",
                type_guess=param_type,
                default=None,
                description=None
            ))
        
        return parameters
    
    def _extract_return_type(self, node: ast.FunctionDef) -> Optional[str]:
        """Extract return type annotation."""
        if node.returns:
            return self._annotation_to_string(node.returns)
        return None
    
    def _extract_exceptions(self, node: ast.FunctionDef) -> Set[str]:
        """Extract exceptions that might be raised."""
        exceptions = set()
        
        for child in ast.walk(node):
            # Direct raise statements
            if isinstance(child, ast.Raise):
                if child.exc:
                    exc_name = self._get_exception_name(child.exc)
                    if exc_name:
                        exceptions.add(exc_name)
            
            # Function calls that might raise (common ones)
            elif isinstance(child, ast.Call):
                if isinstance(child.func, ast.Name):
                    if child.func.id in ('open', 'int', 'float', 'dict', 'list'):
                        # These built-ins can raise common exceptions
                        common_exceptions = {
                            'open': 'FileNotFoundError',
                            'int': 'ValueError',
                            'float': 'ValueError',
                            'dict': 'KeyError',
                            'list': 'IndexError'
                        }
                        exceptions.add(common_exceptions.get(child.func.id, 'Exception'))
        
        return exceptions
    
    def _extract_function_calls(self, node: ast.FunctionDef) -> List[str]:
        """Extract function calls within this function."""
        calls = []
        
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                call_name = self._get_call_name(child)
                if call_name:
                    calls.append(call_name)
        
        return calls
    
    def _get_function_signature(self, node: ast.FunctionDef) -> str:
        """Get function signature as string."""
        args = []
        
        # Regular arguments
        for i, arg in enumerate(node.args.args):
            arg_str = arg.arg
            if arg.annotation:
                arg_str += f": {self._annotation_to_string(arg.annotation)}"
            
            # Add default value
            defaults_offset = len(node.args.args) - len(node.args.defaults)
            if i >= defaults_offset:
                default_idx = i - defaults_offset
                default_val = self._ast_to_string(node.args.defaults[default_idx])
                arg_str += f" = {default_val}"
            
            args.append(arg_str)
        
        # *args
        if node.args.vararg:
            vararg_str = f"*{node.args.vararg.arg}"
            if node.args.vararg.annotation:
                vararg_str += f": {self._annotation_to_string(node.args.vararg.annotation)}"
            args.append(vararg_str)
        
        # **kwargs
        if node.args.kwarg:
            kwarg_str = f"**{node.args.kwarg.arg}"
            if node.args.kwarg.annotation:
                kwarg_str += f": {self._annotation_to_string(node.args.kwarg.annotation)}"
            args.append(kwarg_str)
        
        signature = f"{node.name}({', '.join(args)})"
        
        # Add return type
        if node.returns:
            signature += f" -> {self._annotation_to_string(node.returns)}"
        
        return signature
    
    def _get_class_signature(self, node: ast.ClassDef) -> str:
        """Get class signature with inheritance."""
        bases = []
        for base in node.bases:
            bases.append(self._ast_to_string(base))
        
        if bases:
            return f"class {node.name}({', '.join(bases)})"
        else:
            return f"class {node.name}"
    
    def _get_body_tokens(self, node: ast.AST, source: str) -> List[str]:
        """Extract tokens from function/class body for embeddings."""
        try:
            # Get the source code for this node
            lines = source.split('\n')
            start_line = node.lineno - 1
            
            # Find end line (approximate)
            if hasattr(node, 'end_lineno') and node.end_lineno:
                end_line = node.end_lineno
            else:
                # Fallback: find next function/class or end of file
                end_line = len(lines)
                for i in range(start_line + 1, len(lines)):
                    line = lines[i].strip()
                    if line.startswith(('def ', 'class ', '@')) and not line.startswith('    '):
                        end_line = i
                        break
            
            # Extract body lines (skip the definition line)
            body_lines = lines[start_line + 1:end_line]
            body_text = '\n'.join(body_lines)
            
            # Simple tokenization (split by whitespace and common delimiters)
            tokens = re.findall(r'\w+|[^\w\s]', body_text)
            return tokens[:200]  # Limit tokens to avoid huge embeddings
            
        except Exception:
            return []
    
    def _annotation_to_string(self, annotation: ast.AST) -> str:
        """Convert type annotation to string."""
        return self._ast_to_string(annotation)
    
    def _ast_to_string(self, node: ast.AST) -> str:
        """Convert AST node to string representation."""
        try:
            if isinstance(node, ast.Name):
                return node.id
            elif isinstance(node, ast.Constant):
                return repr(node.value)
            elif isinstance(node, ast.Attribute):
                return f"{self._ast_to_string(node.value)}.{node.attr}"
            elif isinstance(node, ast.Subscript):
                return f"{self._ast_to_string(node.value)}[{self._ast_to_string(node.slice)}]"
            elif isinstance(node, ast.List):
                elements = [self._ast_to_string(el) for el in node.elts]
                return f"[{', '.join(elements)}]"
            elif isinstance(node, ast.Tuple):
                elements = [self._ast_to_string(el) for el in node.elts]
                return f"({', '.join(elements)})"
            else:
                # Fallback to try to unparse if available (Python 3.9+)
                try:
                    return ast.unparse(node)
                except AttributeError:
                    return "Unknown"
        except Exception:
            return "Unknown"
    
    def _get_exception_name(self, exc_node: ast.AST) -> Optional[str]:
        """Extract exception name from raise statement."""
        if isinstance(exc_node, ast.Call):
            return self._ast_to_string(exc_node.func)
        elif isinstance(exc_node, ast.Name):
            return exc_node.id
        elif isinstance(exc_node, ast.Attribute):
            return self._ast_to_string(exc_node)
        return None
    
    def _get_call_name(self, call_node: ast.Call) -> Optional[str]:
        """Extract function call name."""
        if isinstance(call_node.func, ast.Name):
            return call_node.func.id
        elif isinstance(call_node.func, ast.Attribute):
            return self._ast_to_string(call_node.func)
        return None

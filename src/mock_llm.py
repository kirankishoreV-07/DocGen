"""
Mock LLM generator for testing the documentation pipeline.
This simulates LLM responses to test the full pipeline without model loading issues.
"""

import time
from typing import List, Dict, Optional
from models import Symbol, DocSection, GeneratedDoc


class MockLLMGenerator:
    """Mock LLM generator that simulates realistic documentation output."""
    
    def __init__(self):
        """Initialize mock generator."""
        self.model_name = "mock-llm-v1"
        self.model_type = "mock"
        print("Mock LLM Generator initialized successfully!")
    
    def generate_text(self, prompt: str, max_length: int = 512) -> str:
        """Generate mock text based on prompt content."""
        prompt_lower = prompt.lower()
        
        # Simulate generation based on prompt keywords
        if "description" in prompt_lower:
            if "calculate" in prompt_lower and "statistics" in prompt_lower:
                return "Computes basic statistical measures including mean, median, and optionally standard deviation for a list of numeric values."
            elif "format" in prompt_lower and "results" in prompt_lower:
                return "Formats statistical results into a human-readable string with specified decimal precision."
            elif "analyze" in prompt_lower and "dataset" in prompt_lower:
                return "Analyzes multiple data series and returns comprehensive statistics for each series with optional labeling."
            else:
                return "Performs the specified operation based on the provided inputs and configuration."
        
        elif "parameter" in prompt_lower:
            if "numbers" in prompt_lower:
                return """- numbers (List[float]): List of numeric values to analyze
- include_std (bool): Whether to include standard deviation in calculations (default: True)"""
            elif "stats" in prompt_lower:
                return """- stats (Dict[str, float]): Dictionary containing statistical measures from calculate_statistics
- precision (int): Number of decimal places to display (default: 2)"""
            elif "data" in prompt_lower and "labels" in prompt_lower:
                return """- data (List[List[float]]): List of data series where each series is a list of numeric values
- labels (Optional[List[str]]): Optional labels for each data series (default: None)"""
            else:
                return """- param (type): Description of the parameter"""
        
        elif "return" in prompt_lower:
            if "dict" in prompt_lower and "statistics" in prompt_lower:
                return "Dict[str, float]: Dictionary containing statistical measures with keys 'mean', 'median', 'count', and optionally 'std'"
            elif "string" in prompt_lower or "str" in prompt_lower:
                return "str: Formatted string representation of the statistical results"
            elif "analysis" in prompt_lower:
                return "Dict[str, Any]: Analysis results for each data series with statistics and formatted output"
            else:
                return "type: Description of the return value"
        
        elif "raise" in prompt_lower or "exception" in prompt_lower:
            exceptions = []
            if "valueerror" in prompt_lower:
                exceptions.append("- ValueError: Raised when input data is empty or invalid")
            if "typeerror" in prompt_lower:
                exceptions.append("- TypeError: Raised when non-numeric values are provided")
            return "\n".join(exceptions) if exceptions else "- Exception: May be raised under certain conditions"
        
        elif "example" in prompt_lower:
            if "calculate_statistics" in prompt_lower:
                return """```python
# Calculate statistics for a list of numbers
numbers = [1.5, 2.0, 3.5, 4.0, 5.5]
stats = calculate_statistics(numbers)
print(stats)  # {'mean': 3.3, 'median': 3.5, 'count': 5, 'std': 1.58}
```"""
            elif "format_results" in prompt_lower:
                return """```python
# Format statistical results
stats = {'mean': 3.3, 'median': 3.5, 'count': 5, 'std': 1.58}
formatted = format_results(stats, precision=1)
print(formatted)  # "mean: 3.3, median: 3.5, count: 5, std: 1.6"
```"""
            else:
                return """```python
# Example usage
result = function_name(param1, param2)
print(result)
```"""
        
        else:
            return "Generated content based on the provided prompt."


class MockDocumentationGenerator:
    """Mock documentation generator using the mock LLM."""
    
    def __init__(self, embedding_system):
        """Initialize with embedding system for context retrieval."""
        self.llm = MockLLMGenerator()
        self.embedding_system = embedding_system
    
    def generate_documentation(self, symbol: Symbol) -> GeneratedDoc:
        """Generate mock documentation for a symbol."""
        print(f"Generating documentation for: {symbol.name}")
        
        # Retrieve context (this part is real)
        context_chunks = self.embedding_system.retrieve_context(symbol, k=6)
        
        # Generate sections using mock LLM
        sections = []
        
        # Description
        desc_prompt = f"Generate description for {symbol.signature}"
        description = self.llm.generate_text(desc_prompt)
        sections.append(DocSection(name="description", content=description, confidence=0.85))
        
        # Parameters
        if symbol.parameters:
            param_prompt = f"Generate parameters for {symbol.signature}"
            parameters = self.llm.generate_text(param_prompt)
            sections.append(DocSection(name="parameters", content=parameters, confidence=0.90))
        
        # Returns
        if symbol.return_guess:
            return_prompt = f"Generate returns for {symbol.signature}"
            returns = self.llm.generate_text(return_prompt)
            sections.append(DocSection(name="returns", content=returns, confidence=0.88))
        
        # Raises
        if symbol.raises:
            raises_prompt = f"Generate exceptions for {symbol.signature}"
            raises = self.llm.generate_text(raises_prompt)
            sections.append(DocSection(name="raises", content=raises, confidence=0.82))
        
        # Examples
        example_prompt = f"Generate example for {symbol.signature}"
        examples = self.llm.generate_text(example_prompt)
        sections.append(DocSection(name="examples", content=examples, confidence=0.75))
        
        return GeneratedDoc(
            symbol_id=symbol.id,
            symbol=symbol,
            sections=sections,
            overall_confidence=sum(s.confidence for s in sections) / len(sections),
            model_used=self.llm.model_name,
            generated_at=str(int(time.time())),
            validation_results={
                "context_chunks": len(context_chunks),
                "is_mock": True
            }
        )
    
    def batch_generate(self, symbols: List[Symbol]) -> List[GeneratedDoc]:
        """Generate documentation for multiple symbols."""
        results = []
        
        for symbol in symbols:
            try:
                doc = self.generate_documentation(symbol)
                results.append(doc)
            except Exception as e:
                print(f"Error generating docs for {symbol.name}: {e}")
                error_doc = GeneratedDoc(
                    symbol_id=symbol.id,
                    symbol=symbol,
                    sections=[DocSection(name="error", content=f"Generation failed: {e}")],
                    overall_confidence=0.0,
                    model_used="mock-error",
                    generated_at=str(int(time.time())),
                    validation_results={"error": True}
                )
                results.append(error_doc)
        
        return results

"""
Fast LLM integration using StarCoder2-3B for API documentation generation.
Optimized for speed and efficiency.
"""

import json
import time
from typing import List, Dict, Optional, Tuple
import ollama

from models import Symbol, GeneratedDoc, DocSection
from embeddings import CodeChunk


class FastLLMGenerator:
    """Fast LLM generator using StarCoder2-3B for quick documentation."""
    
    def __init__(self, model_name: str = "starcoder2:3b"):
        self.model_name = model_name
        self.client = ollama.Client()
        
        # Test if model is available
        try:
            available_models = self.client.list()
            model_names = [model.get('name', 'unknown') for model in available_models.get('models', [])]
            if model_name not in model_names:
                print(f"Available models: {model_names}")
                # Don't fail, just warn
                print(f"⚠️  Model {model_name} not in list, but trying anyway...")
            print(f"⚡ Fast LLM ready: {model_name}")
        except Exception as e:
            print(f"⚠️  LLM not ready: {e}")
            self.client = None
    
    def generate_documentation(self, 
                             symbol: Symbol, 
                             context_chunks: List[Tuple[CodeChunk, float]]) -> GeneratedDoc:
        """Generate documentation quickly using StarCoder2."""
        
        if not self.client:
            return self._fallback_generation(symbol)
        
        try:
            start_time = time.time()
            
            # Build compact, focused prompt for speed
            prompt = self._build_fast_prompt(symbol, context_chunks)
            
            # Generate with settings optimized for quality documentation
            response = self.client.generate(
                model=self.model_name,
                prompt=prompt,
                options={
                    'temperature': 0.2,  # More focused and consistent
                    'top_p': 0.9,
                    'num_predict': 400,  # Longer for more detailed explanations
                    'stop': ['###END###', '\n\n\n\n'],  # Stop at natural breaks
                    'num_ctx': 2048,  # Larger context for better understanding
                    'repeat_penalty': 1.1
                }
            )
            
            generation_time = time.time() - start_time
            
            # Parse response quickly
            sections = self._parse_fast_response(response['response'], symbol)
            
            # Quick confidence calculation
            confidence = self._quick_confidence(symbol, sections)
            
            print(f"⚡ Generated docs for {symbol.name} in {generation_time:.2f}s")
            
            return GeneratedDoc(
                symbol_id=symbol.id,
                symbol=symbol,
                sections=sections,
                overall_confidence=confidence,
                model_used=self.model_name,
                generated_at=str(int(time.time())),
                validation_results={
                    "fast_mode": True,
                    "generation_time": generation_time
                }
            )
            
        except Exception as e:
            print(f"❌ Fast generation failed for {symbol.name}: {e}")
            return self._fallback_generation(symbol)
    
    def _build_fast_prompt(self, symbol: Symbol, context_chunks: List[Tuple[CodeChunk, float]]) -> str:
        """Build compact prompt optimized for speed."""
        
        # Get the actual source code for this symbol from the chunks
        source_code = ""
        for chunk, score in context_chunks:
            if chunk.symbol.name == symbol.name:
                source_code = chunk.content[:400]  # First 400 chars
                break
        
        # Enhanced prompt for better human-readable documentation
        prompt = f"""You are a technical documentation expert. Write clear, comprehensive documentation for this Python code:

```python
{source_code or symbol.signature}
```

Write documentation that is:
1. CLEAR and EASY TO UNDERSTAND for developers
2. SPECIFIC about what this code does (not generic)
3. PRACTICAL with real use cases
4. COMPLETE with parameter explanations

Format your response as:
**Purpose:** What this code does in simple terms
**How it works:** Brief explanation of the approach
**Parameters:** Explain each parameter clearly
**Returns:** What it gives back
**Example usage:** Show a practical example"""
        
        return prompt
        
        return prompt
    
    def _parse_fast_response(self, response_text: str, symbol: Symbol) -> List[DocSection]:
        """Quick parsing of LLM response."""
        sections = []
        
        # For conversational responses, just extract the main content
        response_text = response_text.strip()
        
        if response_text and len(response_text) > 20:
            # Create a single description section with the full response
            sections.append(DocSection(
                name="description",
                content=response_text,
                confidence=0.85
            ))
        else:
            # Fallback
            sections.append(DocSection(
                name="description", 
                content=f"Function {symbol.name} with signature {symbol.signature}",
                confidence=0.5
            ))
        
        return sections
    
    def _create_section(self, section_type: str, content_lines: List[str]) -> DocSection:
        """Create a documentation section."""
        content = '\n'.join(content_lines).strip()
        confidence = 0.8 if len(content) > 10 else 0.5
        
        return DocSection(
            name=section_type,
            content=content,
            confidence=confidence
        )
    
    def _quick_confidence(self, symbol: Symbol, sections: List[DocSection]) -> float:
        """Quick confidence calculation."""
        base_score = 0.7  # Base confidence for fast mode
        
        # Bonus for having key sections
        section_types = {s.name for s in sections}
        if "description" in section_types:
            base_score += 0.1
        if "parameters" in section_types and symbol.parameters:
            base_score += 0.1
        if "examples" in section_types:
            base_score += 0.1
        
        return min(0.95, base_score)
    
    def _fallback_generation(self, symbol: Symbol) -> GeneratedDoc:
        """Fast fallback when LLM fails."""
        sections = [
            DocSection(
                name="description",
                content=f"{symbol.name}: {symbol.signature}",
                confidence=0.4
            )
        ]
        
        if symbol.parameters:
            param_list = [f"- {p.name}: {p.type_guess or 'Any'}" for p in symbol.parameters]
            sections.append(DocSection(
                name="parameters",
                content='\n'.join(param_list),
                confidence=0.5
            ))
        
        return GeneratedDoc(
            symbol_id=symbol.id,
            sections=sections,
            confidence=0.4,
            model_used="fallback",
            context_used=0,
            generation_time=0.1,
            metadata={"fallback": True}
        )
    
    def generate_batch_fast(self, 
                           symbols_with_context: List[Tuple[Symbol, List[Tuple[CodeChunk, float]]]]) -> List[GeneratedDoc]:
        """Fast batch generation with progress tracking."""
        docs = []
        total_start = time.time()
        
        print(f"🚀 Fast batch generation starting for {len(symbols_with_context)} symbols...")
        
        for i, (symbol, context) in enumerate(symbols_with_context):
            if i % 5 == 0:  # Progress every 5 symbols
                elapsed = time.time() - total_start
                avg_time = elapsed / max(1, i)
                remaining = (len(symbols_with_context) - i) * avg_time
                print(f"   Progress: {i}/{len(symbols_with_context)} ({elapsed:.1f}s elapsed, ~{remaining:.1f}s remaining)")
            
            doc = self.generate_documentation(symbol, context)
            docs.append(doc)
        
        total_time = time.time() - total_start
        avg_per_symbol = total_time / len(symbols_with_context)
        print(f"✅ Batch complete! {len(docs)} docs in {total_time:.1f}s (avg: {avg_per_symbol:.2f}s/symbol)")
        
        return docs


def test_fast_llm():
    """Test the fast LLM integration."""
    try:
        print("Testing StarCoder2-3B speed...")
        generator = FastLLMGenerator("starcoder2:3b")
        
        # Quick test
        start_time = time.time()
        response = generator.client.generate(
            model="starcoder2:3b",
            prompt="def add(a, b):",
            options={'num_predict': 50}
        )
        test_time = time.time() - start_time
        
        print(f"⚡ Test response in {test_time:.2f}s: {response['response'][:50]}...")
        print("✅ Fast LLM ready!")
        return True
        
    except Exception as e:
        print(f"❌ Fast LLM test failed: {e}")
        return False


if __name__ == "__main__":
    test_fast_llm()

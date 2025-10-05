"""
LLM integration and prompt-based documentation generation.
Supports both local models and API-based models with structured prompts.
"""

import json
import time
from typing import List, Dict, Optional, Tuple, Any
from pathlib import Path
from dataclasses import dataclass
from enum import Enum

# Try importing transformers for local models
try:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

from models import Symbol, Parameter, DocSection, GeneratedDoc
from embeddings import EmbeddingSystem, CodeChunk


class ModelType(str, Enum):
    """Supported model types."""
    LOCAL_STARCODER = "local_starcoder"
    LOCAL_CODELLAMA = "local_codellama" 
    LOCAL_DEEPSEEK = "local_deepseek"
    API_OPENAI = "api_openai"
    API_ANTHROPIC = "api_anthropic"


@dataclass
class GenerationConfig:
    """Configuration for text generation."""
    max_length: int = 1024
    temperature: float = 0.1
    top_p: float = 0.9
    do_sample: bool = True
    pad_token_id: Optional[int] = None
    eos_token_id: Optional[int] = None


class LLMGenerator:
    """Handles LLM-based documentation generation."""
    
    def __init__(self, 
                 model_type: ModelType = ModelType.LOCAL_STARCODER,
                 model_name: Optional[str] = None,
                 device: str = "auto"):
        """Initialize the LLM generator.
        
        Args:
            model_type: Type of model to use
            model_name: Specific model name (optional)
            device: Device to run on ("auto", "cpu", "mps", "cuda")
        """
        self.model_type = model_type
        self.device = self._setup_device(device)
        self.model = None
        self.tokenizer = None
        self.pipeline = None
        
        # Default model names
        if model_name is None:
            model_name = self._get_default_model_name(model_type)
        
        self.model_name = model_name
        self.generation_config = GenerationConfig()
        
        print(f"Initializing LLM: {model_type.value} ({model_name})")
        print(f"Device: {self.device}")
        
        if model_type.value.startswith("local_"):
            self._load_local_model()
        else:
            self._setup_api_model()
    
    def _setup_device(self, device: str) -> str:
        """Setup the appropriate device."""
        if device == "auto":
            if torch.backends.mps.is_available():
                return "mps"  # Apple Silicon
            elif torch.cuda.is_available():
                return "cuda"
            else:
                return "cpu"
        return device
    
    def _get_default_model_name(self, model_type: ModelType) -> str:
        """Get default model name for each type."""
        defaults = {
            ModelType.LOCAL_STARCODER: "bigcode/starcoder2-3b",
            ModelType.LOCAL_CODELLAMA: "codellama/CodeLlama-7b-Instruct-hf",
            ModelType.LOCAL_DEEPSEEK: "deepseek-ai/deepseek-coder-1.3b-base",
            ModelType.API_OPENAI: "gpt-4o-mini",
            ModelType.API_ANTHROPIC: "claude-3-haiku-20240307"
        }
        return defaults[model_type]
    
    def _load_local_model(self):
        """Load local transformers model."""
        if not HAS_TRANSFORMERS:
            raise ImportError("transformers not installed. Run: pip install transformers torch")
        
        try:
            print("Loading tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                pad_token="<|endoftext|>"
            )
            
            # Set pad token if not set
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            print("Loading model...")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
                device_map=self.device if self.device != "mps" else None
            )
            
            # Move to MPS if needed
            if self.device == "mps":
                self.model = self.model.to("mps")
            
            # Update generation config
            self.generation_config.pad_token_id = self.tokenizer.pad_token_id
            self.generation_config.eos_token_id = self.tokenizer.eos_token_id
            
            print(f"Model loaded successfully on {self.device}")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Falling back to smaller model...")
            # Fallback to a smaller, more compatible model
            self._load_fallback_model()
    
    def _load_fallback_model(self):
        """Load a smaller fallback model if the main model fails."""
        fallback_models = [
            "microsoft/DialoGPT-medium",
            "distilgpt2"
        ]
        
        for fallback in fallback_models:
            try:
                print(f"Trying fallback model: {fallback}")
                self.tokenizer = AutoTokenizer.from_pretrained(fallback)
                self.model = AutoModelForCausalLM.from_pretrained(
                    fallback,
                    torch_dtype=torch.float32
                )
                
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                
                if self.device == "mps":
                    self.model = self.model.to("mps")
                
                self.generation_config.pad_token_id = self.tokenizer.pad_token_id
                self.generation_config.eos_token_id = self.tokenizer.eos_token_id
                
                print(f"Fallback model {fallback} loaded successfully")
                break
                
            except Exception as e:
                print(f"Fallback {fallback} also failed: {e}")
                continue
    
    def _setup_api_model(self):
        """Setup API-based model (placeholder for now)."""
        print(f"API model {self.model_type.value} configured")
        print("Note: API integration requires API keys and additional setup")
    
    def generate_text(self, prompt: str, max_length: int = 512) -> str:
        """Generate text using the loaded model."""
        if self.model is None:
            return "Error: Model not loaded"
        
        try:
            # Tokenize input
            inputs = self.tokenizer.encode(prompt, return_tensors="pt")
            
            if self.device == "mps":
                inputs = inputs.to("mps")
            
            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    max_length=min(inputs.shape[1] + max_length, 2048),
                    temperature=self.generation_config.temperature,
                    top_p=self.generation_config.top_p,
                    do_sample=self.generation_config.do_sample,
                    pad_token_id=self.generation_config.pad_token_id,
                    eos_token_id=self.generation_config.eos_token_id,
                    no_repeat_ngram_size=3
                )
            
            # Decode output
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract only the generated part (remove prompt)
            generated_part = generated_text[len(prompt):].strip()
            
            return generated_part
            
        except Exception as e:
            return f"Error generating text: {e}"


class PromptTemplates:
    """Collection of prompt templates for different documentation sections."""
    
    SYSTEM_PROMPT = """You are an expert Python documentation generator. Generate precise, clear, and professional API documentation.

Rules:
- Only output the requested section content
- Be accurate and concise
- Do not invent parameters or behavior not shown in the code
- Use professional tone
- Include type information when available
- For unknown types, use "Unknown" rather than guessing
"""

    DESCRIPTION_TEMPLATE = """Generate a clear description for this Python function.

Code:
{code_signature}

{existing_doc}

Context from related functions:
{context}

Generate ONLY a brief description (1-2 sentences) explaining what this function does:"""

    PARAMETERS_TEMPLATE = """Generate parameter documentation for this function.

Function: {code_signature}

Parameters from code:
{parameters_info}

Context:
{context}

Generate parameter documentation in this format:
- param_name (type): Description

Only document parameters that exist in the function signature. Do not invent parameters."""

    RETURNS_TEMPLATE = """Generate return value documentation.

Function: {code_signature}
Return type hint: {return_type}

Code context:
{context}

Generate ONLY a return description in format:
type: Description

If no return value, output: None"""

    RAISES_TEMPLATE = """Generate exception documentation.

Function: {code_signature}

Detected exceptions from code:
{exceptions}

Code context:
{context}

Generate exception documentation in format:
- ExceptionType: When this exception is raised

Only document exceptions that are actually raised in the code."""

    EXAMPLES_TEMPLATE = """Generate a simple usage example.

Function: {code_signature}

Parameters:
{parameters_info}

Context:
{context}

Generate ONE simple, executable example showing how to use this function:

```python
# Example usage
```

Keep it simple and practical."""


class DocumentationGenerator:
    """Main documentation generation coordinator."""
    
    def __init__(self, 
                 llm_generator: LLMGenerator,
                 embedding_system: EmbeddingSystem):
        """Initialize the documentation generator.
        
        Args:
            llm_generator: LLM for text generation
            embedding_system: Embedding system for context retrieval
        """
        self.llm = llm_generator
        self.embedding_system = embedding_system
        self.templates = PromptTemplates()
    
    def generate_documentation(self, symbol: Symbol) -> GeneratedDoc:
        """Generate complete documentation for a symbol.
        
        Args:
            symbol: Symbol to document
            
        Returns:
            Generated documentation with all sections
        """
        print(f"Generating documentation for: {symbol.name}")
        
        # Retrieve relevant context
        context_chunks = self.embedding_system.retrieve_context(symbol, k=6)
        context_text = self._format_context(context_chunks)
        
        # Generate each section
        sections = []
        
        # 1. Description
        description = self._generate_description(symbol, context_text)
        sections.append(DocSection(name="description", content=description))
        
        # 2. Parameters
        if symbol.parameters:
            parameters = self._generate_parameters(symbol, context_text)
            sections.append(DocSection(name="parameters", content=parameters))
        
        # 3. Returns
        if symbol.return_guess:
            returns = self._generate_returns(symbol, context_text)
            sections.append(DocSection(name="returns", content=returns))
        
        # 4. Raises
        if symbol.raises:
            raises = self._generate_raises(symbol, context_text)
            sections.append(DocSection(name="raises", content=raises))
        
        # 5. Examples
        examples = self._generate_examples(symbol, context_text)
        if examples and "Error" not in examples:
            sections.append(DocSection(name="examples", content=examples))
        
        return GeneratedDoc(
            symbol_id=symbol.id,
            symbol_name=symbol.name,
            sections=sections,
            metadata={
                "model": self.llm.model_name,
                "model_type": self.llm.model_type.value,
                "context_chunks": len(context_chunks),
                "generated_at": time.time()
            }
        )
    
    def _format_context(self, context_chunks: List[Tuple[CodeChunk, float]]) -> str:
        """Format context chunks for prompt inclusion."""
        if not context_chunks:
            return "No additional context available."
        
        context_parts = []
        for chunk, score in context_chunks:
            context_parts.append(f"Related function: {chunk.symbol.name}")
            context_parts.append(f"Relevance: {score:.2f}")
            context_parts.append(f"Context: {chunk.content[:200]}...")
            context_parts.append("---")
        
        return "\n".join(context_parts)
    
    def _generate_description(self, symbol: Symbol, context: str) -> str:
        """Generate description section."""
        existing_doc = symbol.doc_existing[:200] + "..." if symbol.doc_existing and len(symbol.doc_existing) > 200 else symbol.doc_existing or "No existing documentation"
        
        prompt = self.templates.DESCRIPTION_TEMPLATE.format(
            code_signature=symbol.signature,
            existing_doc=existing_doc,
            context=context[:500]  # Limit context length
        )
        
        return self.llm.generate_text(prompt, max_length=128)
    
    def _generate_parameters(self, symbol: Symbol, context: str) -> str:
        """Generate parameters section."""
        params_info = []
        for param in symbol.parameters:
            param_str = f"- {param.name}: {param.type_guess or 'Unknown'}"
            if param.default:
                param_str += f" (default: {param.default})"
            params_info.append(param_str)
        
        prompt = self.templates.PARAMETERS_TEMPLATE.format(
            code_signature=symbol.signature,
            parameters_info="\n".join(params_info),
            context=context[:400]
        )
        
        return self.llm.generate_text(prompt, max_length=256)
    
    def _generate_returns(self, symbol: Symbol, context: str) -> str:
        """Generate returns section."""
        prompt = self.templates.RETURNS_TEMPLATE.format(
            code_signature=symbol.signature,
            return_type=symbol.return_guess or "Unknown",
            context=context[:400]
        )
        
        return self.llm.generate_text(prompt, max_length=128)
    
    def _generate_raises(self, symbol: Symbol, context: str) -> str:
        """Generate raises section."""
        exceptions_list = "\n".join(f"- {exc}" for exc in symbol.raises)
        
        prompt = self.templates.RAISES_TEMPLATE.format(
            code_signature=symbol.signature,
            exceptions=exceptions_list,
            context=context[:400]
        )
        
        return self.llm.generate_text(prompt, max_length=256)
    
    def _generate_examples(self, symbol: Symbol, context: str) -> str:
        """Generate examples section."""
        params_info = []
        for param in symbol.parameters:
            if param.name not in ['self', 'cls']:
                param_str = f"{param.name}: {param.type_guess or 'Unknown'}"
                if param.default:
                    param_str += f" = {param.default}"
                params_info.append(param_str)
        
        prompt = self.templates.EXAMPLES_TEMPLATE.format(
            code_signature=symbol.signature,
            parameters_info="\n".join(params_info),
            context=context[:300]
        )
        
        return self.llm.generate_text(prompt, max_length=256)
    
    def batch_generate(self, symbols: List[Symbol]) -> List[GeneratedDoc]:
        """Generate documentation for multiple symbols."""
        results = []
        total = len(symbols)
        
        for i, symbol in enumerate(symbols, 1):
            print(f"Processing {i}/{total}: {symbol.name}")
            
            try:
                doc = self.generate_documentation(symbol)
                results.append(doc)
            except Exception as e:
                print(f"Error generating docs for {symbol.name}: {e}")
                # Create error doc
                error_doc = GeneratedDoc(
                    symbol_id=symbol.id,
                    symbol_name=symbol.name,
                    sections=[DocSection(name="error", content=f"Generation failed: {e}")],
                    metadata={"error": True}
                )
                results.append(error_doc)
        
        return results

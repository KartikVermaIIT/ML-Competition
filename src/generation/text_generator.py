"""
Open source text generation component for the MMU-RAG system.
Only uses locally downloadable and runnable models.
"""

import logging
import torch
from typing import List, Dict, Optional
from transformers import T5Tokenizer, T5ForConditionalGeneration, AutoTokenizer, AutoModelForCausalLM

logger = logging.getLogger(__name__)


class TextGenerator:
    """Open source text generation using only local models."""
    
    def __init__(self, config: Dict):
        """Initialize the text generator with only local models."""
        self.config = config
        self.generation_config = config['models']['text_generation']
        self.device = self._setup_device()
        
        # Only use local models - no APIs
        self.model_name = self.generation_config['model_name']
        self._load_model()
        
        logger.info(f"Open source text generator initialized with model: {self.model_name}")
    
    def _setup_device(self) -> torch.device:
        """Setup compute device."""
        """Setup compute device."""
        device_config = self.config['system']['device']
        if device_config == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return torch.device(device_config)
    
    def _load_model(self):
        """Load open source model locally."""
        logger.info(f"Loading open source model: {self.model_name}")
        
        # Support both T5 and general transformer models
        if 't5' in self.model_name.lower() or 'flan' in self.model_name.lower():
            self._load_t5_model()
        elif 'gpt' in self.model_name.lower() or 'bloom' in self.model_name.lower() or 'zephyr' in self.model_name.lower():
            self._load_causal_model()
        else:
            # Try T5 first, then causal
            try:
                self._load_t5_model()
            except:
                logger.info("T5 loading failed, trying causal model")
                self._load_causal_model()
        
        logger.info(f"Model loaded successfully on {self.device}")
    
    def _load_t5_model(self):
        """Load T5/Flan-T5 model."""
        from transformers import T5Tokenizer, T5ForConditionalGeneration
        
        self.tokenizer = T5Tokenizer.from_pretrained(self.model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16 if self.device.type == 'cuda' else torch.float32
        )
        
        self.model = self.model.to(self.device)
        self.model_type = 'seq2seq'
    
    def _load_causal_model(self):
        """Load causal language model (GPT-style)."""
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16 if self.device.type == 'cuda' else torch.float32
        )
        
        self.model = self.model.to(self.device)
        self.model_type = 'causal'
    
    def generate(self, query: str, context: List[Dict] = None, max_length: Optional[int] = None) -> str:
        """Generate text response using only local open source models."""
        try:
            # Format context
            context_text = self._format_context(context or [])
            
            # Create prompt  
            prompt = self._create_prompt(query, context_text)
            
            # Generate response with local model only
            response = self._generate_local(prompt, max_length)
            
            logger.info(f"Generated response for query: {query[:50]}...")
            return response
            
        except Exception as e:
            logger.error(f"Generation error: {str(e)}")
            return f"Error generating response: {str(e)}"
    
    def _format_context(self, context: List[Dict]) -> str:
        """Format retrieved context for prompt."""
        if not context:
            return ""
        
        context_parts = []
        seen_texts = set()
        
        for doc in context[:3]:  # Use top 3 to avoid repetition
            text = doc.get('text', '').strip()
            if text and text not in seen_texts:
                seen_texts.add(text)
                context_parts.append(text)
        
        return " ".join(context_parts)
    
    def _create_prompt(self, query: str, context: str) -> str:
        """Create prompt optimized for local open source models."""
        if context:
            if self.model_type == 'seq2seq':
                # Enhanced prompt for T5/Flan-T5 with better instruction format
                prompt = f"""Answer the following question about artificial intelligence, machine learning, or computer science based on the provided context. Give a detailed, informative response.

Context: {context}

Question: {query}

Answer:"""
            else:
                # Enhanced prompt for causal models
                prompt = f"""### Context:
{context}

### Question: 
{query}

### Answer:
Based on the context provided, here is a comprehensive answer:"""
        else:
            if self.model_type == 'seq2seq':
                # Better prompt for T5 without context
                prompt = f"""Answer this question about artificial intelligence, machine learning, or computer science. Provide a detailed and informative explanation.

Question: {query}

Answer:"""
            else:
                # Better prompt for causal models without context
                prompt = f"""### Question: 
{query}

### Answer:
This question is about artificial intelligence and machine learning. Here is a detailed explanation:"""
        
        return prompt
    
    def _generate_local(self, prompt: str, max_length: Optional[int]) -> str:
        """Generate using local open source model."""
        try:
            if self.model_type == 'seq2seq':
                return self._generate_seq2seq(prompt, max_length)
            else:
                return self._generate_causal(prompt, max_length)
        except Exception as e:
            logger.error(f"Local generation error: {str(e)}")
            return "Unable to generate response with local model."
    
    def _generate_seq2seq(self, prompt: str, max_length: Optional[int]) -> str:
        """Generate using T5/Flan-T5 model."""
        # Tokenize
        inputs = self.tokenizer(
            prompt, 
            return_tensors="pt", 
            truncation=True,
            max_length=1024  # Increased for better context
        ).to(self.device)
        
        # Generate with better parameters
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_length or 300,
                min_length=30,  # Ensure substantial responses
                temperature=0.7,  # Balanced creativity
                do_sample=True,
                top_p=0.9,
                top_k=50,  # Add top-k sampling
                repetition_penalty=1.2,
                length_penalty=1.0,  # Encourage longer responses
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                num_beams=2,  # Beam search for better quality
                early_stopping=True
            )
        
        # Decode
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        return self._clean_response(response)
    
    def _generate_causal(self, prompt: str, max_length: Optional[int]) -> str:
        """Generate using causal language model."""
        # Tokenize
        inputs = self.tokenizer(
            prompt, 
            return_tensors="pt", 
            truncation=True,
            max_length=1024,  # Increased for better context
            padding=True
        ).to(self.device)
        
        # Generate with better parameters
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_length or 300,
                min_new_tokens=30,  # Ensure substantial responses
                temperature=0.7,  # Balanced creativity
                do_sample=True,
                top_p=0.9,
                top_k=50,  # Add top-k sampling
                repetition_penalty=1.2,
                length_penalty=1.0,  # Encourage longer responses
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                early_stopping=True
            )
        
        # Decode only the new tokens
        new_tokens = outputs[0][inputs['input_ids'].shape[1]:]
        response = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return self._clean_response(response)
    
    def _clean_response(self, response: str) -> str:
        """Clean up the response."""
        # Remove common artifacts and prompts
        artifacts = [
            "Answer:", "Response:", "</s>", "<s>", "<pad>", "###", 
            "Question:", "Context:", "Based on the context provided,",
            "This question is about artificial intelligence and machine learning.",
            "Here is a detailed explanation:", "Here is a comprehensive answer:"
        ]
        
        for artifact in artifacts:
            response = response.replace(artifact, "").strip()
        
        # Remove repeated phrases
        lines = response.split('\n')
        unique_lines = []
        seen = set()
        
        for line in lines:
            line = line.strip()
            if line and line not in seen and len(line) > 10:
                unique_lines.append(line)
                seen.add(line)
        
        response = ' '.join(unique_lines)
        
        # Ensure proper capitalization and punctuation
        if response:
            response = response.strip()
            if not response[0].isupper():
                response = response[0].upper() + response[1:]
            
            # Ensure it ends with proper punctuation
            if response and response[-1] not in '.!?':
                response += '.'
        
        return response

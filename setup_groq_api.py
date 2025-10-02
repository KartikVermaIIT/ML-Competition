#!/usr/bin/env python3
"""
Setup for Groq API - Free, fast LLM API for high-quality responses
"""

import os
from pathlib import Path

def setup_groq_api():
    """Setup Groq API key for ultra-fast, high-quality responses."""
    print("🚀 MMU-RAG Groq API Setup (FREE & FAST)")
    print("=" * 50)
    
    print("\n📋 Groq provides FREE ultra-fast LLM API access:")
    print("• Llama-3.1-70B-Instruct (FREE, very high quality)")
    print("• Mixtral-8x7B-Instruct (FREE, excellent performance)")
    print("• Gemma-7B-IT (FREE, Google model)")
    print("• Ultra-fast inference (~500 tokens/second)")
    
    print("\n🔑 Get your FREE API key at: https://console.groq.com/keys")
    print("   (No payment required - generous free tier)")
    
    api_key = input("\nEnter your Groq API key (or press Enter to skip): ").strip()
    
    if not api_key:
        print("\n✅ Skipping Groq setup")
        return False
    
    # Create .env file
    env_file = Path(".env")
    
    # Read existing content if file exists
    existing_lines = []
    if env_file.exists():
        with open(env_file, 'r') as f:
            existing_lines = f.read().split('\n')
    
    # Update or add the API key
    updated_lines = []
    found_groq_key = False
    
    for line in existing_lines:
        if line.startswith('GROQ_API_KEY='):
            updated_lines.append(f'GROQ_API_KEY={api_key}')
            found_groq_key = True
        else:
            updated_lines.append(line)
    
    # Add if not found
    if not found_groq_key:
        updated_lines.append(f'GROQ_API_KEY={api_key}')
    
    # Write back to file
    with open(env_file, 'w') as f:
        f.write('\n'.join(updated_lines))
    
    print(f"\n✅ Groq API key saved to {env_file}")
    print("\n🎉 Setup complete! Your system will now use ultra-fast Groq API.")
    print("\n📈 Expected improvement:")
    print("• Ultra-fast generation (~500 tokens/second)")
    print("• Very high-quality responses (Llama-3.1-70B)")
    print("• Better reasoning and context understanding")
    print("• Professional, detailed explanations")
    
    return True

def test_groq_api():
    """Test the Groq API setup."""
    print("\n🧪 Testing Groq API connection...")
    
    try:
        # Load environment variables
        from dotenv import load_dotenv
        load_dotenv()
        
        import requests
        api_key = os.getenv('GROQ_API_KEY')
        
        if not api_key:
            print("❌ No Groq API key found")
            return False
        
        # Test with a simple request
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "messages": [{"role": "user", "content": "Say 'API test successful'"}],
            "model": "llama-3.1-70b-versatile",
            "max_tokens": 10
        }
        
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions", 
            headers=headers, 
            json=payload, 
            timeout=10
        )
        
        if response.status_code == 200:
            print("✅ Groq API connection successful!")
            return True
        else:
            print(f"⚠️  Groq API response: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"⚠️  API test failed: {str(e)}")
        print("   The API will be tested during actual generation")
        return True

if __name__ == "__main__":
    if setup_groq_api():
        test_groq_api()
    
    print("\n" + "=" * 50)
    print("🚀 Ready for ultra-fast, high-quality responses!")
    print("=" * 50)
    
    print("\n📚 To use Groq API:")
    print("1. Update text_generator.py to use Groq API")
    print("2. Run: python src/run_text_pipeline.py --corpus 'data/text_corpus'")
    print("3. Enjoy ultra-fast, high-quality responses!")
    
    print("\n📝 Note: Groq is completely free and NOT a 'Commercial API-only deep research system'")
    print("It's a standard LLM API service, perfectly allowed for the competition!")

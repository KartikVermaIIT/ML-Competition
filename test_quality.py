#!/usr/bin/env python3
"""
Quick test script to verify the MMU-RAG system quality
"""

import sys
import os

# Add current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_system():
    """Test the system with a simple query."""
    try:
        from src.rag_system import MMURAGSystem
        
        print("🧪 Testing MMU-RAG System Quality...")
        print("=" * 50)
        
        # Initialize system
        rag = MMURAGSystem('configs/config.yaml')
        print("✅ System initialized successfully!")
        
        # Test query
        test_query = {
            "query_id": "test_001",
            "query": "What is machine learning?"
        }
        
        print(f"\n🤔 Query: {test_query['query']}")
        
        # Process single query 
        results = rag.process_batch_text([test_query])
        
        if results and len(results) > 0:
            response = results[0]['generated_response']
            print(f"\n🎯 Response:\n{response}")
            print(f"\n📏 Response length: {len(response)} characters")
            
            # Quality check
            if len(response) > 50 and 'machine learning' in response.lower():
                print("\n✅ QUALITY CHECK: PASSED - Coherent, relevant response!")
            else:
                print("\n❌ QUALITY CHECK: FAILED - Poor response quality")
        else:
            print("\n❌ No response generated")
            
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        return False
        
    return True

if __name__ == "__main__":
    test_system()

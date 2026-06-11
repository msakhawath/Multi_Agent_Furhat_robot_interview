# =============================================================
# test_ollama_connection.py
# Run this FIRST to confirm Ollama is working correctly.
# Usage:  python test_ollama_connection.py
# =============================================================

from openai import OpenAI
import time

OLLAMA_BASE_URL = "http://localhost:11434/v1"

print("Testing Ollama connection...")
print("-" * 40)

client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")

# List available models
try:
    models = client.models.list()
    print("✓ Ollama is running!")
    print("\nModels you have downloaded:")
    for m in models.data:
        print(f"   - {m.id}")
except Exception as e:
    print(f"✗ Could not connect to Ollama: {e}")
    print("\nMake sure Ollama is running. Start it with:  ollama serve")
    exit(1)

# Quick response test with first available model
if models.data:
    test_model = models.data[0].id
    print(f"\nTesting quick response with '{test_model}'...")
    try:
        start = time.perf_counter()
        resp = client.chat.completions.create(
            model=test_model,
            messages=[{"role": "user", "content": "Say hello in one sentence."}],
            max_tokens=50,
        )
        ms = int((time.perf_counter() - start) * 1000)
        reply = resp.choices[0].message.content.strip()
        print(f"✓ Response ({ms}ms): {reply}")
        print("\nAll good! You can now run:  python benchmark_slm.py")
    except Exception as e:
        print(f"✗ Model test failed: {e}")
else:
    print("\nNo models found. Pull one with:  ollama pull phi3")

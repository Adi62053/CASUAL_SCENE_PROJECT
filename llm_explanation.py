import json
import os
import sys

try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("OpenAI not installed. Install with: pip install openai")

def generate_explanation_llm(factors, objects, chain):
    """Generate explanation using OpenAI GPT."""
    factor_text = "\n".join([f"- {factor} (confidence {conf:.2f})" for factor, conf in factors])
    chain_text = " → ".join(chain)
    obj_str = " and ".join(str(o) for o in objects) if objects else "unknown objects"

    prompt = f"""
You are an AI that explains anomalies in videos. Given the following causal factors and critical event, produce a clear, concise explanation in plain English.

Critical Event: Collision between objects {obj_str}.

Causal factors:
{factor_text}

Causal chain: {chain_text}.

Explanation:
"""
    try:
        response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
            temperature=0.7
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"OpenAI API error: {e}")
        return None

def generate_explanation_template(factors, objects, chain):
    """Fallback: generate a template-based explanation."""
    obj_str = " and ".join(str(o) for o in objects) if objects else "unknown objects"
    factor_text = "\n".join([f"- {factor}" for factor, _ in factors])
    chain_text = " → ".join(chain)
    return f"""
Event: Collision involving objects {obj_str}.

Causes:
{factor_text}

Causal chain: {chain_text}

Summary: The collision occurred because {', '.join([factor for factor, _ in factors])}. This causal chain indicates that {factors[0][0] if factors else 'unknown factors'} led to the collision.
"""

def main():
    # Get causal factors from user
    print("Enter causal factors as 'factor (confidence)' pairs, separated by commas.")
    print("Example: car_3 excessive speed (0.9), motorcycle path deviation (0.7)")
    factors_input = input("Causal factors: ").strip()
    if not factors_input:
        print("No factors entered. Exiting.")
        return

    factors = []
    for part in factors_input.split(','):
        part = part.strip()
        if '(' in part and ')' in part:
            factor = part[:part.rfind('(')].strip()
            try:
                conf = float(part[part.rfind('(')+1:part.rfind(')')])
            except:
                conf = 0.8
            factors.append((factor, conf))
        else:
            factors.append((part, 0.8))

    # Optional: ask for object IDs
    objects_input = input("Enter object IDs involved (e.g., car_3, motorcycle_5) or press Enter to skip: ").strip()
    objects = [obj.strip() for obj in objects_input.split(',')] if objects_input else []

    # Build causal chain: extract base factors (e.g., "excessive speed") from factor strings
    chain = []
    for factor, _ in factors:
        if 'speed' in factor.lower():
            chain.append('excessive speed')
        elif 'path' in factor.lower():
            chain.append('path deviation')
        else:
            chain.append(factor.lower())
    if chain:
        chain.append('collision')
    else:
        chain = ['unknown factors', 'collision']

    # Ask for API key
    api_key = input("Enter your OpenAI API key (or press Enter to skip): ").strip()
    if api_key and OPENAI_AVAILABLE:
        openai.api_key = api_key
        explanation = generate_explanation_llm(factors, objects, chain)
        if explanation:
            print("\nLLM Explanation:\n", explanation)
        else:
            print("\nFallback explanation:\n", generate_explanation_template(factors, objects, chain))
    else:
        print("\nNo API key or OpenAI not installed. Using template explanation.")
        print(generate_explanation_template(factors, objects, chain))

if __name__ == '__main__':
    main()
from transformers import AutoModelForCausalLM, AutoTokenizer
import sys

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

def main():
    print("=" * 50)
    print("  Loading Qwen2.5-0.5B-Instruct...")
    print("  (First run downloads ~1GB, subsequent runs are fast)")
    print("=" * 50, flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    model.eval()

    print("\n" + "=" * 50)
    print("  Chatbot is ready!")
    print("  Type 'quit' or 'exit' to stop.")
    print("=" * 50 + "\n")

    messages = [
        {"role": "system", "content": "You are a helpful conversational AI assistant."}
    ]

    while True:
        try:
            user_input = input("You: ")
            if user_input.strip().lower() in ("quit", "exit", "q"):
                print("Goodbye!")
                break
            if not user_input.strip():
                continue

            messages.append({"role": "user", "content": user_input})

            # Build prompt using the chat template
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(prompt, return_tensors="pt")

            # Generate response
            output_ids = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )

            # Decode only the new tokens
            new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
            reply = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

            print(f"Bot: {reply}\n")
            messages.append({"role": "assistant", "content": reply})

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")
            sys.exit(1)

if __name__ == "__main__":
    main()

# main.py

"""Main script to initialize the grid, listen for a spoken instruction,
transcribe it with Vosk, and execute the LangChain pipeline."""

from field.initialization import initialize_field
from field.render import render_field
from scripts.chain import full_chain
from scripts.speech_to_text import listen_and_transcribe

def main():
    print("🤖 Welcome to the Robot Navigation System")
    print("📦 Initializing the field...")

    # Initialize and render the grid
    grid = initialize_field(grid_size=10)
    render_field(grid)

    input("🎤 Press Enter when you're ready to speak...")

    # Get transcribed instruction
    #command = listen_and_transcribe()
    command = "reach the red square"
    print(f"📝 Transcribed command: '{command}'")

    if not command:
        print("❌ No command detected.")
        return

    print("🧠 Processing your command...")
    instructions = full_chain(command, grid)

    print("\n✅ Final Robot Instructions:")
    for i, step in enumerate(instructions, 1):
        print(f"{i}. {step}")


if __name__ == "__main__":
    main()
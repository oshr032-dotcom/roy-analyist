from roy import Roys, LM
import torch

# Custom Analyst class to handle model selection and data analysis configurations
class Analyst(Roys):
    def __init__(self, model_id='microsoft/phi-2'):
        # Initialize LM with a capable small model to fit in RAM
        print(f"Initializing Analyst with model: {model_id}")
        lm = LM(model_id=model_id, default_prohibitions=True)
        super().__init__(config={'lm': lm})

def main():
    # Example setup for the multi-agent analyst
    # Using 'microsoft/phi-2' as it is significantly more capable than GPT-2 for coding tasks
    analyst = Analyst(model_id='microsoft/phi-2')

    # Define agents:
    # Coder: Generates python code to solve the task
    # Executor: Runs the generated code

    agents = {
        'Coder': 'c = generate(i)',
        'Executor': 'i = execute(c)'
    }

    analyst.create(agents=agents)

    print("Analyst agent created successfully.")

if __name__ == "__main__":
    main()

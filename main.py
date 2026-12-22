from google import genai
from google.genai import types
import os

# 1. Connect to Gemini
client = genai.Client(
    api_key=os.environ.get("GEMINI_API_KEY")
)

# 2. Create our calculator function
def calculator(operation: str, a: float, b: float):
    """Perform a mathematical calculation.

    Args:
        operation: add, subtract, multiply, or divide.
        a: First number.
        b: Second number.
    """

    if operation == "add":
        return a + b

    elif operation == "subtract":
        return a - b

    elif operation == "multiply":
        return a * b

    elif operation == "divide":
        if b == 0:
            return "Error: Cannot divide by zero."
        return a / b

    else:
        return "Unknown operation."


# 3. Describe the calculator tool to Gemini
calculator_declaration = types.FunctionDeclaration(
    name="calculator",
    description="Perform basic mathematical calculations.",
    parameters_json_schema={
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "enum": ["add", "subtract", "multiply", "divide"]
            },
            "a": {
                "type": "number",
                "description": "First number"
            },
            "b": {
                "type": "number",
                "description": "Second number"
            }
        },
        "required": ["operation", "a", "b"]
    }
)

calculator_tool = types.Tool(
    function_declarations=[calculator_declaration]
)

# 4. Ask Gemini a question
question = "What is 25 multiplied by 16?"

response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=question,
    config=types.GenerateContentConfig(
        tools=[calculator_tool]
    )
)

# 5. Check whether Gemini requested a tool
if response.function_calls:

    function_call = response.function_calls[0]

    print("Gemini requested:", function_call.name)
    print("Arguments:", function_call.args)

    # 6. Execute the requested Python function
    if function_call.name == "calculator":
        result = calculator(**function_call.args)
    else:
        result = "Unknown tool."

    print("Calculator result:", result)

    # 7. Send the tool result back to Gemini
    function_response = types.Part.from_function_response(
        name=function_call.name,
        response={"result": result}
    )

    tool_response_content = types.Content(
        role="user",
        parts=[function_response]
    )

    final_response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=question)]
            ),
            response.candidates[0].content,
            tool_response_content
        ],
        config=types.GenerateContentConfig(
            tools=[calculator_tool]
        )
    )

    print("\nAI final answer:")
    print(final_response.text)

else:
    print(response.text)

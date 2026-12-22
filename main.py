from google import genai

# Connect to Gemini
client = genai.Client()

# Ask the AI a question
response = client.models.generate_content(
    model="gemini-3.8-flash",
    contents="Explain AI agents to a beginner."
)

# Print the answer
print(response.text)

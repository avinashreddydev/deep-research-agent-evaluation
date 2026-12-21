from openai import OpenAI

client = OpenAI()

response = client.chat.completions.create(
    model="openai.gpt-oss-120b-1:0",
    messages=[{"role": "user", "content": "In one sentence, what is Amazon Bedrock?"}],
)

print(response.choices[0].message.content)

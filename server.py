import os
import io
import base64
from fastmcp import FastMCP
from huggingface_hub import InferenceClient

mcp = FastMCP("HF Image Generator")
HF_TOKEN = os.environ.get("HF_TOKEN")
client = InferenceClient(token=HF_TOKEN)

@mcp.tool()
def generate_image(prompt: str) -> str:
    """Generate an image with Hugging Face and return it as a data URI."""
    image = client.text_to_image(
        prompt,
        model="black-forest-labs/FLUX.1-schnell"
    )
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    mcp.run(transport="streamable-http", host="0.0.0.0", port=port)

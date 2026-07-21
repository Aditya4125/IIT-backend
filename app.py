import base64
import io
import json
import os

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image
from google import genai

# ----------------------------
# Load Environment Variables
# ----------------------------
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY not found in .env")

client = genai.Client(api_key=API_KEY)

# ----------------------------
# FastAPI App
# ----------------------------
app = FastAPI(
    title="Image QA API",
    version="1.0",
    docs_url="/swagger",
    redoc_url="/redoc",
)

# ----------------------------
# Enable CORS
# ----------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------
# Request Model
# ----------------------------
class ImageRequest(BaseModel):
    image_base64: str
    question: str


@app.get("/")
def root():
    return {
        "status": "running",
        "endpoint": "/answer-image"
    }


@app.post("/answer-image")
async def answer_image(req: ImageRequest):

    # ----------------------------
    # Decode Base64 Image
    # ----------------------------
    try:

        img = req.image_base64.strip()

        # Handle data:image/png;base64,...
        if "," in img:
            img = img.split(",", 1)[1]

        image_bytes = base64.b64decode(img)

        image = Image.open(io.BytesIO(image_bytes))
        image.load()

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid image: {e}"
        )

    # ----------------------------
    # Prompt
    # ----------------------------
    prompt = f"""
You are an OCR and document understanding assistant.

Answer ONLY the requested value.

Rules:

- Return ONLY valid JSON.
- Format exactly:

{{"answer":"value"}}

Examples

Question:
What is the total?

Output:
{{"answer":"4089.35"}}

Question:
What is the maximum score?

Output:
{{"answer":"98"}}

Question:
Who is the customer?

Output:
{{"answer":"John"}}

Do NOT include:

- markdown
- explanations
- currency symbols
- units
- commas
- extra text

Question:
{req.question}
"""

    # ----------------------------
    # Gemini
    # ----------------------------
    try:

        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=[
                prompt,
                image
            ]
        )

        text = response.text.strip()

        # Try parsing JSON
        try:
            obj = json.loads(text)

            if "answer" in obj:
                return {
                    "answer": str(obj["answer"])
                }

        except Exception:
            pass

        # Clean fallback
        text = (
            text.replace("```json", "")
            .replace("```", "")
            .strip()
        )

        if text.startswith("{"):
            try:
                obj = json.loads(text)
                return {"answer": str(obj["answer"])}
            except:
                pass

        return {
            "answer": text
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
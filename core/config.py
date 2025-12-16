# ======================================================
#   SETUP
# ======================================================
import os
import cohere
from dotenv import load_dotenv

load_dotenv()

COHERE_API_KEY = os.getenv("COHERE_API_KEY")
if not COHERE_API_KEY:
    raise Exception("No se encontró COHERE_API_KEY en .env")

co = cohere.ClientV2(api_key=COHERE_API_KEY)
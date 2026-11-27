# api.py (new file)
from fastapi import FastAPI
from mangum import Mangum
import subprocess
import sys

app = FastAPI()
handler = Mangum(app)

@app.get("/")
def root():
    return {"message": "Use /streamlit for the UI"}
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parents[1]

app = FastAPI(title="Vessel Detection")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/")
def index():
    return FileResponse(ROOT / "index.html")


@app.get("/index.html")
def index_html():
    return FileResponse(ROOT / "index.html")


app.mount(
    "/test_data",
    StaticFiles(directory=ROOT / "test_data"),
    name="test_data",
)

app.mount(
    "/demo_data",
    StaticFiles(directory=ROOT / "demo_data"),
    name="demo_data",
)




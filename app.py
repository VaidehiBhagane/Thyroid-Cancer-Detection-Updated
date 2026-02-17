from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
import uvicorn
from backend.routes import router

app = FastAPI(title="Thyroid Cancer Detection API")

# Mount static files
app.mount("/static", StaticFiles(directory="frontend/static"), name="static")

# Include Routes
app.include_router(router)

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)

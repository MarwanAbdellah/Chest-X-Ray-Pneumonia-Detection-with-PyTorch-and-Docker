from fastapi import FastAPI
import base64
from PIL import Image
import io
from Inference_densenet import inference
from pydantic import BaseModel

app = FastAPI()

class RequestData(BaseModel):
    image: str

@app.post("/predict/")
async def predict(req: RequestData):
    image_data = io.BytesIO(base64.b64decode(req.image))
    img = Image.open(image_data)
    img.load() 
    # Debugging: Print the image to check if it is valid
    print(f"Received image: {img}")
    
    # Get prediction
    prediction = inference(img)

    # Debugging: Print prediction and probability
    print(f"Prediction: {prediction}")
    
    if prediction is None:
        return {"error": "Prediction failed. Please check the model or input image."}
    
    return {"prediction": prediction}

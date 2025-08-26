import comet_ml
from ultralytics import YOLO
import os
import multiprocessing
from dotenv import load_dotenv

if __name__ == '__main__':
    multiprocessing.freeze_support()
    
    # Load environment variables from .env file
    load_dotenv()
    
    name = "ThermalV1-12n_E160P15-640p_cos_lr"
    comet_api_key = os.getenv("COMET_API_KEY")
    
    if not comet_api_key:
        raise ValueError("COMET_API_KEY not found in environment variables. Please check your .env file.")

    # Initialize Comet ML with API key using login()
    comet_ml.login(api_key=comet_api_key)
    exp = comet_ml.Experiment(project_name="solarpanel-fault")
    exp.set_name(name)
    data_path = os.path.join("Dataset", "ThermalV1", "data.yaml")

    model = YOLO(os.path.join("Train", "yolo12n.pt"))
    
    # Train the model
    results = model.train(
        data=data_path,
        name=name,
        device=0,
        epochs=160,
        patience=15,
        imgsz=640,
        batch=0.8,
        save=True,  # Save best model
        val=True,  # Run validation
        plots=True,  # Generate plots
        verbose=True,  # Show detailed progress
        deterministic=True,  # For reproducibility
        cache="disk",
        cos_lr=True
    )
    

    exp.end()

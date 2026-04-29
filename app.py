#gradio app 
import gradio as gr
import pandas as pd
import pickle
import numpy as np

# Load the Model
with open("insurance_rf_pipeline.pkl", "rb") as f:
    model = pickle.load(f)

# The Logic Function
def predict_charges(age, sex, bmi, children, smoker, region):
    
    input_df = pd.DataFrame([[
        age, sex, bmi, children, smoker, region
    
    ]],
      columns=[
        'age', 'sex', 'bmi', 'children', 'smoker', 'region'
    ])
    
    # Predict
    prediction = model.predict(input_df)[0]
    
    # Return formatted result (Clipped 0-5)
    return f"Predicted Charges: {prediction:.2f}"

# The App Interface

inputs = [
    gr.Number(label="Age", value=18),
    gr.Radio(["male", "female"], label="Gender"),
    gr.Number(label="BMI"),
    gr.Number(label="Children"),
    gr.Radio(["False", "True"], label="Smoker"),
    gr.Dropdown(["southeast", "southwest", "northeast", "northwest"], label="Region")
]

app = gr.Interface(
    fn=predict_charges,
      inputs=inputs,
        outputs="text", 
        title="Charge Predictor")

app.launch(share=True)


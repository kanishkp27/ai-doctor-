import os
import gradio as gr
from dotenv import load_dotenv

from brain_of_the_doctor import analyze_image_with_query
from voice_of_the_patient import transcribe_with_groq
from voice_of_the_doctor import text_to_speech_with_gtts

load_dotenv()

system_prompt = """You have to act as a professional doctor. 
With what I see, I think you have... 
Keep answer concise in one paragraph without special characters."""

def process_inputs(audio_filepath, image_filepath):

    # 1️⃣ Speech to text
    speech_text = transcribe_with_groq(audio_filepath)

    # 2️⃣ Image analysis
    if image_filepath:
        doctor_response = analyze_image_with_query(
            query=system_prompt + speech_text,
            model="meta-llama/llama-4-scout-17b-16e-instruct",
            image_path=image_filepath
        )
    else:
        doctor_response = "Please provide an image for medical analysis."

    # 3️⃣ Convert to speech
    output_audio = text_to_speech_with_gtts(
        input_text=doctor_response,
        output_filepath="doctor_reply.mp3"
    )

    return speech_text, doctor_response, output_audio


iface = gr.Interface(
    fn=process_inputs,
    inputs=[
        gr.Audio(sources=["microphone"], type="filepath"),
        gr.Image(type="filepath")
    ],
    outputs=[
        gr.Textbox(label="Speech to Text"),
        gr.Textbox(label="Doctor Response"),
        gr.Audio(type="filepath")
    ],
    title="AI Doctor with Vision and Voice"
)

iface.launch(debug=True)
#http://127.0.0.1:7860
#python gradio_app.py
#pipenv install gradio
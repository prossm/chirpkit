#!/usr/bin/env python3
"""
Simple web UI for ChirpKit: record or upload a sound and see which insect it is.
"""
import sys
import tempfile
import traceback
from pathlib import Path

import gradio as gr
import requests

# Use this repo's ChirpKit, not an installed one
sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))

from chirpkit import InsectClassifier, __version__

classifier = None
model_name = ""


def load_model():
    """Load the default ChirpKit model, downloading it the first time"""
    global classifier, model_name
    candidate = InsectClassifier(auto_download=True)
    if not candidate.load_model():
        return False
    classifier = candidate
    model_name = f"ChirpKit {__version__}, {classifier.backbone} backbone"
    print(f"✅ {model_name}: {classifier.n_classes} species")
    return True


def format_result(result):
    """The text shown for a prediction"""
    top = result['top_predictions'][0]
    info = result['model_info']
    output = f"🦗 Predicted species: {top['common_name']}\n"
    output += f"🔬 Scientific name: {top['scientific_name']}\n"
    output += f"🎯 Confidence: {top['confidence']:.1%}\n"
    output += f"🤖 Model: {info['model_version']} ({info['num_models']} models)\n\n"
    if top['description']:
        output += f"📖 {top['description']}\n\n"
    if top['wikipedia_url']:
        output += f"🔗 {top['wikipedia_url']}\n\n"
    output += "📊 Top 5:\n"
    for p in result['top_predictions']:
        output += f"{p['rank']}. {p['common_name']} ({p['scientific_name']}): {p['confidence']:.1%}\n"
    return output


def download_image(url):
    """Save a species photo to a temporary file (Wikipedia refuses requests without a User-Agent)"""
    if not url:
        return None
    try:
        response = requests.get(url, timeout=10, headers={
            'User-Agent': f'ChirpKit/{__version__} (https://github.com/prossm/chirpkit)'})
        response.raise_for_status()
    except requests.RequestException as e:
        print(f"⚠️  Couldn't download the photo: {e}")
        return None
    with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as f:
        f.write(response.content)
        return f.name


def predict_and_display(audio_file):
    """Identify a recording and return the text and a photo"""
    if classifier is None:
        return "❌ Model not loaded. Please restart the application.", None
    if audio_file is None:
        return "❌ Please record or upload a sound first.", None
    result = classifier.predict(audio_file, top_k=5)
    if not result['success']:
        return f"❌ Couldn't identify this recording: {result['error']}", None
    return format_result(result), download_image(result['top_predictions'][0]['image_url'])


def create_interface():
    """Create the Gradio interface"""
    with gr.Blocks(title="🦗 ChirpKit - Insect Sound Classifier") as interface:
        gr.Markdown("# 🦗 ChirpKit Insect Sound Classifier")
        gr.Markdown("Record insect sounds live or upload audio files (.wav, .mp3) to identify species!")

        # Model status with clickable species count
        if classifier:
            species_labels = classifier.species_labels
            with gr.Row():
                gr.Markdown(f"**Model:** ✅ {model_name}")
                species_btn = gr.Button(
                    f"📋 {len(species_labels)} species",
                    variant="secondary",
                    size="sm"
                )
        else:
            gr.Markdown("**Model Status:** ❌ Not loaded")
            species_btn = None  # Define species_btn for consistency
        
        with gr.Row():
            with gr.Column():
                # Audio input with recording capability
                audio_input = gr.Audio(
                    label="🎤 Record Audio or Upload File",
                    type="filepath",
                    sources=["microphone", "upload"]  # Enable both recording and upload
                )
                
                with gr.Row():
                    # Predict button
                    predict_btn = gr.Button("🔍 Identify Species", variant="primary", size="lg")
                    
                # Instructions
                gr.Markdown("""
                **🎤 Recording Tips:**
                - **Get close**: Position your device 1-3 feet from the insect
                - **Stay quiet**: Minimize background noise and movement
                - **Duration**: Record 2-5 seconds of clear sound
                - **Timing**: Many insects are most active at dawn/dusk
                - **Environment**: Outdoor recordings often work better than indoor
                
                **📁 Upload Tips:**
                - Supported formats: .wav, .mp3, .m4a, .flac
                - Best quality: Uncompressed formats like .wav
                - Length: 2-10 seconds optimal
                """)
            
            with gr.Column():
                # Results
                result_output = gr.Textbox(
                    label="🎯 Prediction Results",
                    lines=10,
                    max_lines=15,
                    placeholder="Upload an audio file and click 'Identify Species' to see results..."
                )
                
                # Species image
                species_image = gr.Image(
                    label="Species Photo",
                    show_label=True,
                    height=300
                )
        
        # Species modal (initially hidden)
        if classifier:
            # Modal components
            with gr.Column(visible=False) as species_modal:
                gr.Markdown("## 🔍 Species Browser")
                
                # Fixed search bar at top
                with gr.Row():
                    search_box = gr.Textbox(
                        label="Search Species",
                        placeholder="Enter a scientific name...",
                        scale=4
                    )
                    search_btn = gr.Button("🔍 Search", scale=1)
                    close_btn = gr.Button("✖️ Close", variant="secondary", scale=1)
                
                # Scrollable species list
                species_list_text = "\n".join([f"{i+1:3d}. {species.replace('_', ' ')}" 
                                              for i, species in enumerate(species_labels)])
                species_display = gr.Textbox(
                    value=species_list_text,
                    label=f"All {len(species_labels)} Species",
                    lines=20,
                    max_lines=20,
                    interactive=False
                )
        
        # Connect the prediction function
        predict_btn.click(
            fn=predict_and_display,
            inputs=[audio_input],
            outputs=[result_output, species_image]
        )
        
        # Modal functionality
        if classifier:
            def show_modal():
                return gr.update(visible=True)
            
            def hide_modal():
                return gr.update(visible=False)
            
            def search_and_update(search_term):
                if not search_term.strip():
                    # Show all species
                    filtered_text = "\n".join([f"{i+1:3d}. {species.replace('_', ' ')}" 
                                             for i, species in enumerate(species_labels)])
                else:
                    # Filter species by scientific name
                    search_term = search_term.lower().strip()
                    filtered_species = []
                    for i, species in enumerate(species_labels):
                        scientific = species.replace('_', ' ').lower()
                        if search_term in scientific:
                            filtered_species.append(f"{i+1:3d}. {species.replace('_', ' ')}")
                    
                    if not filtered_species:
                        filtered_text = "No species found matching your search."
                    else:
                        filtered_text = "\n".join(filtered_species)
                
                return gr.update(value=filtered_text)
            
            # Connect modal events
            species_btn.click(show_modal, outputs=species_modal)
            close_btn.click(hide_modal, outputs=species_modal)
            search_btn.click(search_and_update, inputs=search_box, outputs=species_display)
            search_box.submit(search_and_update, inputs=search_box, outputs=species_display)
    
    return interface

def main():
    """Launch the app"""
    print("🚀 Starting Insect Classifier Web App...")
    
    # Load model
    if not load_model():
        print("❌ Cannot start app - model failed to load")
        return
    
    # Create interface
    interface = create_interface()
    
    print("📱 Access the app at: http://localhost:7860")
    print("🎵 Upload .wav or .mp3 files to test the classifier!")
    
    # Launch with error handling
    try:
        interface.launch(
            server_name="127.0.0.1",
            server_port=7860,
            share=False,
            debug=True,
            show_error=True,
            inbrowser=False  # Don't auto-open browser
        )
    except Exception as e:
        print(f"❌ Error launching interface: {e}")
        traceback.print_exc()

if __name__ == "__main__":
    main()
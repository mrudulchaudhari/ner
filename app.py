from transformers import pipeline
import gradio as gr

# Load NER pipeline
print("Loading model...")

ner_pipeline = pipeline(
    "ner",
    model="dslim/bert-base-NER",
    aggregation_strategy="simple"
)

print("Model loaded successfully!")


# Entity label mapping
label_mapping = {
    "PER": "Person",
    "ORG": "Organization",
    "LOC": "Location",
    "MISC": "Miscellaneous"
}


# Function to detect entities

def detect_entities(text):
    if len(text.strip()) == 0:
        return "Please enter some text."

    entities = ner_pipeline(text)

    if len(entities) == 0:
        return "No entities found."

    result = ""

    for entity in entities:
        entity_type = label_mapping.get(entity['entity_group'], entity['entity_group'])

        result += (
            f"Entity: {entity['word']}\n"
            f"Type: {entity_type}\n"
            f"Confidence: {round(entity['score'], 4)}\n"
            f"{'-' * 40}\n"
        )

    return result


# Gradio Interface
interface = gr.Interface(
    fn=detect_entities,
    inputs=gr.Textbox(
        lines=12,
        placeholder="Enter text here...",
        label="Input Text"
    ),
    outputs=gr.Textbox(
        lines=15,
        label="Detected Entities"
    ),
    title="Named Entity Recognition (NER) by Mrudul",
    description="Detect people, organizations, locations, and other entities using Hugging Face Transformers"
)


# Launch Application
if __name__ == "__main__":
    interface.launch()
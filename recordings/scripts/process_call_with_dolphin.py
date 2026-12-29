import os
import whisper
from pyannote.audio import Pipeline
from pathlib import Path
import datetime
import nltk
from nltk.tokenize import sent_tokenize

# Download NLTK punkt tokenizer
nltk.download('punkt')

# Initialize Whisper model
whisper_model = whisper.load_model("base")  # 'base' is fast; use 'small' or 'medium' for better accuracy

# Function to transcribe audio using Whisper
def transcribe_audio(audio_file_path):
    try:
        print(f"Attempting to transcribe file at: {audio_file_path}")
        if not audio_file_path.exists():
            print(f"Audio file not found: {audio_file_path}")
            return None

        result = whisper_model.transcribe(str(audio_file_path))
        transcription = result["text"]
        if not transcription.strip():
            print("No transcription generated")
            return None
        return transcription
    except Exception as e:
        print(f"Transcription failed: {e}")
        return None

# Function for speaker diarization
def speaker_diarization(audio_file_path, auth_token):
    try:
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=auth_token
        )
        if pipeline is None:
            raise ValueError("Failed to load speaker diarization pipeline")
        diarization = pipeline(str(audio_file_path))
        return diarization
    except Exception as e:
        print(f"Speaker diarization failed: {e}")
        return None

# Function to map sentences to speakers
def map_sentences_to_speakers(diarization, transcription):
    if not transcription:
        return []

    sentences = sent_tokenize(transcription)
    print(f"Debug: Split sentences: {sentences}")

    if diarization is None:
        labeled_sentences = []
        current_speaker = "Employee"  # Assume employee starts
        for sentence in sentences:
            sentence_lower = sentence.lower()
            employee_keywords = ["what can i do for you", "how can i assist", "thank you for calling"]
            customer_keywords = ["i haven't seen", "my account", "can you help me"]

            if any(keyword in sentence_lower for keyword in employee_keywords):
                current_speaker = "Employee"
            elif any(keyword in sentence_lower for keyword in customer_keywords):
                current_speaker = "Customer"
            else:
                current_speaker = "Customer" if current_speaker == "Employee" else "Employee"

            labeled_sentences.append({"speaker": current_speaker, "text": sentence})
        return labeled_sentences

    speakers = {}
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        if speaker not in speakers:
            speakers[speaker] = "Employee" if len(speakers) == 0 else "Customer"

    labeled_sentences = []
    for i, sentence in enumerate(sentences):
        speaker_label = list(speakers.values())[min(i % len(speakers), len(speakers)-1)]
        labeled_sentences.append({"speaker": speaker_label, "text": sentence})
    return labeled_sentences

# Function to extract employee and customer sentences
def extract_speaker_sentences(labeled_sentences):
    employee_sentences = [item["text"] for item in labeled_sentences if item["speaker"] == "Employee"]
    customer_sentences = [item["text"] for item in labeled_sentences if item["speaker"] == "Customer"]
    return employee_sentences, customer_sentences

# Function to identify customer pain points
def identify_pain_points(customer_sentences):
    pain_point_keywords = {
        "multiple shipments": ["multiple", "several", "many", "four", "shipments"],
        "documentation issues": ["invoice", "document", "copy", "bill of lading", "proof of delivery"],
        "email communication": ["email", "send", "sending"],
        "verification": ["check", "confirm", "verify"]
    }
    
    pain_points = []
    for sentence in customer_sentences:
        sentence_lower = sentence.lower()
        for pain_point, keywords in pain_point_keywords.items():
            if any(keyword in sentence_lower for keyword in keywords):
                pain_points.append(pain_point)
    
    # Remove duplicates while preserving order
    unique_pain_points = []
    for point in pain_points:
        if point not in unique_pain_points:
            unique_pain_points.append(point)
    
    return unique_pain_points if unique_pain_points else ["No specific pain points identified"]

# Function to identify customer objections
def identify_objections(customer_sentences):
    objection_keywords = {
        "price objection": ["expensive", "cost", "price", "cheaper"],
        "time objection": ["too long", "wait", "delay", "when"],
        "process objection": ["complicated", "difficult", "confusing", "complex"],
        "trust objection": ["not sure", "doubt", "uncertain", "guarantee"]
    }
    
    objections = []
    for sentence in customer_sentences:
        sentence_lower = sentence.lower()
        for objection, keywords in objection_keywords.items():
            if any(keyword in sentence_lower for keyword in keywords):
                objections.append(objection)
    
    # Remove duplicates while preserving order
    unique_objections = []
    for objection in objections:
        if objection not in unique_objections:
            unique_objections.append(objection)
    
    return unique_objections if unique_objections else ["No specific objections identified"]

def process_call_recording(audio_filename, hf_auth_token):
    script_dir = Path(__file__).parent.resolve()
    audio_file_path = script_dir / "sounds" / audio_filename  # Assumes 'sounds' subfolder

    print(f"Script directory: {script_dir}")
    print(f"Full audio path: {audio_file_path}")

    if not audio_file_path.exists():
        print(f"Error: Audio file {audio_file_path} does not exist")
        return

    print("Transcribing audio...")
    transcription = transcribe_audio(audio_file_path)
    if not transcription:
        print("Failed to transcribe audio. Exiting.")
        return
    print(f"Full Transcription: {transcription}")

    print("Performing speaker diarization...")
    diarization = speaker_diarization(audio_file_path, hf_auth_token)

    labeled_sentences = map_sentences_to_speakers(diarization, transcription)
    employee_sentences, customer_sentences = extract_speaker_sentences(labeled_sentences)
    
    # Identify pain points and objections
    pain_points = identify_pain_points(customer_sentences)
    objections = identify_objections(customer_sentences)

    print("\nEmployee Sentences:")
    for sentence in employee_sentences:
        print(sentence)

    print("\nCustomer Sentences:")
    for sentence in customer_sentences:
        print(sentence)
        
    print("\nCustomer Pain Points:")
    for point in pain_points:
        print(f"- {point}")
        
    print("\nCustomer Objections:")
    for objection in objections:
        print(f"- {objection}")

    output_file = script_dir / f"call_analysis_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(f"Full Transcription:\n{transcription}\n\n")
        f.write("Employee Sentences:\n" + "\n".join(employee_sentences) + "\n\n")
        f.write("Customer Sentences:\n" + "\n".join(customer_sentences) + "\n\n")
        f.write("Customer Pain Points:\n" + "\n".join([f"- {point}" for point in pain_points]) + "\n\n")
        f.write("Customer Objections:\n" + "\n".join([f"- {objection}" for objection in objections]))
    print(f"Results saved to {output_file}")

# Example usage
if __name__ == "__main__":
    audio_file = "./test.wav"  # Match your file name
    placeholder = "XXXXXXXXXXXXXXXXXXXXXXXXXX"
    hf_auth_token = os.environ.get("HF_TOKEN", placeholder).strip()
    if not hf_auth_token or hf_auth_token == placeholder:
        raise SystemExit("Set HF_TOKEN to a Hugging Face read token before running this script.")
    process_call_recording(audio_file, hf_auth_token)

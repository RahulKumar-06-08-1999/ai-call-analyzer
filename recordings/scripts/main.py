import speech_recognition as sr
from ollama import chat, pull
from pyannote.audio import Pipeline
import os
import datetime

# Initialize recognizer for transcription
recognizer = sr.Recognizer()

# Function to transcribe audio
def transcribe_audio(audio_file):
    try:
        with sr.AudioFile(audio_file) as source:
            audio = recognizer.record(source)
        transcription = recognizer.recognize_google(audio)
        return transcription
    except sr.UnknownValueError:
        print("Could not understand audio")
        return None
    except sr.RequestError as e:
        print(f"Transcription request failed: {e}")
        return None
    except FileNotFoundError:
        print(f"Audio file not found: {audio_file}")
        return None

# Function for speaker diarization
def speaker_diarization(audio_file, auth_token):
    try:
        # Make sure you've accepted the user conditions at https://hf.co/pyannote/speaker-diarization
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",  # Updated to newer version
            use_auth_token=auth_token
        )
        if pipeline is None:
            raise ValueError("Failed to load speaker diarization pipeline")
        diarization = pipeline(audio_file)
        return diarization
    except Exception as e:
        print(f"Speaker diarization failed: {e}")
        # Fallback to simple sentence splitting without diarization
        return None

# Function to identify speakers and map sentences to speakers
def map_sentences_to_speakers(diarization, transcription):
    if not transcription:
        return []
    
    # Split transcription into sentences
    sentences = [s.strip() for s in transcription.split('. ') if s.strip()]
    
    # If diarization failed, use a simple heuristic approach
    if diarization is None:
        labeled_sentences = []
        for i, sentence in enumerate(sentences):
            # Simple alternating pattern - first sentence is Employee, second is Customer, etc.
            speaker_label = "Employee" if i % 2 == 0 else "Customer"
            labeled_sentences.append({"speaker": speaker_label, "text": sentence})
        return labeled_sentences
    
    # If diarization succeeded, use it to map speakers
    speakers = {}
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        if speaker not in speakers:
            speakers[speaker] = "Employee" if len(speakers) == 0 else "Customer"
    
    labeled_sentences = []
    for i, sentence in enumerate(sentences):
        if speakers:
            speaker_label = list(speakers.values())[min(i % len(speakers), len(speakers)-1)]
        else:
            speaker_label = "Employee" if i % 2 == 0 else "Customer"
        
        labeled_sentences.append({"speaker": speaker_label, "text": sentence})
    
    return labeled_sentences

# Function to extract employee and customer sentences
def extract_speaker_sentences(labeled_sentences):
    employee_sentences = []
    customer_sentences = []
    
    for item in labeled_sentences:
        if item["speaker"] == "Employee":
            employee_sentences.append(item["text"])
        else:
            customer_sentences.append(item["text"])
    
    return employee_sentences, customer_sentences

# Function to ensure Dolphin model is available
def ensure_dolphin_model():
    try:
        # Check if model exists, if not pull it
        model_name = 'dolphin-mistral'  # Using mixtral instead of mistral
        try:
            # Try to use the model first
            chat(model=model_name, messages=[{'role': 'user', 'content': 'test'}])
            print(f"Model {model_name} is available")
        except Exception:
            # If it fails, pull the model
            print(f"Pulling {model_name} model (this may take a while)...")
            pull(model_name)
        return model_name
    except Exception as e:
        print(f"Failed to ensure Dolphin model: {e}")
        return None

# Function to summarize text using Dolphin model
def summarize_with_dolphin(text, role=None, model_name='dolphin-mistral'):
    if not text:
        return None
    try:
        prompt = f"Summarize this conversation: {text}"
        if role:
            prompt = f"Summarize what the {role} said in this conversation: {text}"
            
        response = chat(
            model=model_name,
            messages=[{'role': 'user', 'content': prompt}]
        )
        return response['message']['content']
    except Exception as e:
        print(f"Failed to summarize with Dolphin model: {e}")
        return None

# Function to analyze sentiment using Dolphin model
def analyze_sentiment_with_dolphin(text, role=None, model_name='dolphin-mistral'):
    if not text:
        return None
    try:
        prompt = f"Analyze the sentiment of this conversation: {text}"
        if role:
            prompt = f"Analyze the sentiment of what the {role} said in this conversation: {text}"
            
        response = chat(
            model=model_name,
            messages=[{'role': 'user', 'content': prompt}]
        )
        return response['message']['content']
    except Exception as e:
        print(f"Failed to analyze sentiment: {e}")
        return None

# Main function to process call recording
def process_call_recording(audio_file, hf_auth_token):
    # Verify audio file exists
    if not os.path.exists(audio_file):
        print(f"Error: Audio file {audio_file} does not exist")
        return

    # Transcribe audio
    print("Transcribing audio...")
    transcription = transcribe_audio(audio_file)
    if not transcription:
        print("Failed to transcribe audio. Exiting.")
        return
    print("Transcription complete.")

    # Perform speaker diarization
    print("Performing speaker diarization...")
    diarization = speaker_diarization(audio_file, hf_auth_token)
    
    # Map sentences to speakers
    labeled_sentences = map_sentences_to_speakers(diarization, transcription)
    
    # Extract employee and customer sentences
    employee_sentences, customer_sentences = extract_speaker_sentences(labeled_sentences)
    
    # Format for display
    formatted_sentences = [f"Speaker: {item['speaker']}, Sentence: {item['text']}" for item in labeled_sentences]
    
    # Ensure Dolphin model is available
    print("Setting up Dolphin model...")
    model_name = ensure_dolphin_model()
    
    # Generate summaries and sentiment analysis
    print("Generating summaries and sentiment analysis...")
    overall_summary = summarize_with_dolphin(transcription, model_name=model_name)
    employee_summary = summarize_with_dolphin(" ".join(employee_sentences), "Employee", model_name=model_name)
    customer_summary = summarize_with_dolphin(" ".join(customer_sentences), "Customer", model_name=model_name)
    
    overall_sentiment = analyze_sentiment_with_dolphin(transcription, model_name=model_name)
    employee_sentiment = analyze_sentiment_with_dolphin(" ".join(employee_sentences), "Employee", model_name=model_name)
    customer_sentiment = analyze_sentiment_with_dolphin(" ".join(customer_sentences), "Customer", model_name=model_name)

    # Print results
    print("\nLabeled Sentences:")
    for line in formatted_sentences:
        print(line)
    
    print("\nEmployee Sentences:")
    for sentence in employee_sentences:
        print(sentence)
    
    print("\nCustomer Sentences:")
    for sentence in customer_sentences:
        print(sentence)
    
    print("\nSummaries:")
    print("Overall:", overall_summary)
    print("Employee:", employee_summary)
    print("Customer:", customer_summary)
    
    print("\nSentiment Analysis:")
    print("Overall:", overall_sentiment)
    print("Employee:", employee_sentiment)
    print("Customer:", customer_sentiment)

    # Save results to a file
    output_file = f"call_analysis_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("Transcription:\n" + (transcription or "No transcription available") + "\n\n")
        
        f.write("Labeled Sentences:\n" + "\n".join(formatted_sentences) + "\n\n")
        
        f.write("Employee Sentences:\n" + "\n".join(employee_sentences) + "\n\n")
        f.write("Customer Sentences:\n" + "\n".join(customer_sentences) + "\n\n")
        
        f.write("Summaries:\n")
        f.write("Overall: " + (overall_summary or "Failed to generate summary") + "\n")
        f.write("Employee: " + (employee_summary or "Failed to generate summary") + "\n")
        f.write("Customer: " + (customer_summary or "Failed to generate summary") + "\n\n")
        
        f.write("Sentiment Analysis:\n")
        f.write("Overall: " + (overall_sentiment or "Failed to analyze sentiment") + "\n")
        f.write("Employee: " + (employee_sentiment or "Failed to analyze sentiment") + "\n")
        f.write("Customer: " + (customer_sentiment or "Failed to analyze sentiment") + "\n")

    print(f"Results saved to {output_file}")

# Example usage
if __name__ == "__main__":
    audio_file = "./sounds/Call02.wav"  # Your updated path
    placeholder = "XXXXXXXXXXXXXXXXXXXXXXXXXX"
    hf_auth_token = os.environ.get("HF_TOKEN", placeholder).strip()
    if not hf_auth_token or hf_auth_token == placeholder:
        raise SystemExit("Set HF_TOKEN to a Hugging Face read token before running this script.")
    process_call_recording(audio_file, hf_auth_token)

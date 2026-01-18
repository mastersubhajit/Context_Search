from flask import Flask, render_template, request, jsonify
from nlp_utils import NLPSearchEngine
import csv
from pathlib import Path

app = Flask(__name__)

# Initialize the NLP search engine
search_engine = NLPSearchEngine()

def load_wordsim353():
    """Load the WordSim353 dataset from CSV file."""
    word_pairs = []
    csv_path = Path('wordsim353/combined.csv')
    
    try:
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                word_pairs.append({
                    'word1': row['Word 1'],
                    'word2': row['Word 2'],
                    'human_score': float(row['Human (mean)'])
                })
        print(f"Loaded {len(word_pairs)} word pairs from WordSim353")
    except FileNotFoundError:
        print(f"Warning: {csv_path} not found")
    except Exception as e:
        print(f"Error loading WordSim353: {e}")
    
    return word_pairs

# Load WordSim353 data at startup
WORDSIM_DATA = load_wordsim353()

@app.route('/')
def index():
    """Render the search page."""
    models = search_engine.get_available_models()
    return render_template('search.html', models=models)

@app.route('/search', methods=['POST'])
def search():
    """Handle search requests and return top 10 similar word pairs."""
    query = request.form.get('query', '').strip()
    model_name = request.form.get('model', None)
    
    if not query:
        return jsonify({'error': 'Please enter a search query', 'results': []})
    
    if not WORDSIM_DATA:
        return jsonify({'error': 'WordSim353 data not loaded. Please add combined.csv to data/ folder', 'results': []})
    
    try:
        results = search_engine.search_wordsim(
            query=query,
            word_pairs=WORDSIM_DATA,
            top_n=10,
            model_name=model_name
        )
        return jsonify({'results': results, 'query': query, 'model': model_name})
    except Exception as e:
        return jsonify({'error': str(e), 'results': []})

@app.route('/models', methods=['GET'])
def get_models():
    """Return list of available embedding models."""
    return jsonify({'models': search_engine.get_available_models()})

if __name__ == '__main__':
    app.run(debug=True, port=8080)
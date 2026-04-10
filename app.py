import os
from flask import Flask, send_from_directory, jsonify, request

# Create the Flask app instance.
app = Flask(__name__, static_folder='frontend/static')

# Get the absolute path to the frontend directory
FRONTEND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'frontend')

# --- API Routes ---
# Your frontend will make API calls. You need to define those routes here.
# For now, this is a placeholder. You should import and register your
# actual API blueprints or routes.
#
# from backend.routes import api_bp
# app.register_blueprint(api_bp, url_prefix='/api')


# --- Frontend Serving ---
# The following routes are for serving your Single Page Application (SPA).
# It assumes your main HTML file is 'frontend/index.html'.
@app.route('/', defaults={'path': ''})
@app.route('/<path:path>')
def serve(path):
    if path != "" and os.path.exists(os.path.join(FRONTEND_DIR, path)):
        return send_from_directory(FRONTEND_DIR, path)
    elif os.path.exists(os.path.join(FRONTEND_DIR, 'index.html')):
        return send_from_directory(FRONTEND_DIR, 'index.html')
    else:
        return "<h1>404 Not Found</h1><p>Could not find <code>frontend/index.html</code>. Please ensure your HTML file is named exactly <code>index.html</code> and is placed inside the <code>frontend</code> folder.</p>", 404

if __name__ == '__main__':
    app.run(debug=True)
"""
Main entry point to run the ML Student Digital Twin System.

Run with: python start.py

Then access:
- ML Student System: http://localhost:5000
"""

import subprocess
import sys
import os

def main():
    print("\n")
    print("=" * 60)
    print("   ML Student Digital Twin System")
    print("=" * 60)
    print("\n")
    print("Starting Flask server...\n")
    print("Access at: http://localhost:5000")
    print("\nPress Ctrl+C to stop the server.\n")
    
    subprocess.run([sys.executable, "backend\\app.py"], cwd=os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nShutting down server...")
        print("Goodbye!")
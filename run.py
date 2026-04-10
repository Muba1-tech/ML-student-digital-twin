"""
Single command to run the ML Student Digital Twin System.
Launches Flask backend on port 5000.
"""

import os
import sys

def main():
    """Run Flask backend."""
    print("\n")
    print("=" * 60)
    print("  ML Student Digital Twin System")
    print("=" * 60)
    print("\n")
    print("Starting Flask backend...\n")
    print("Access at: http://localhost:5000")
    print("\nPress Ctrl+C to stop the server.\n")
    
    os.system("python backend\\app.py")

if __name__ == "__main__":
    main()
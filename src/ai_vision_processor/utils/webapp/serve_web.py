import http.server
import socketserver
import os
from pathlib import Path

PORT = 8500
WEB_FILE = "web_test.html"

class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        super().end_headers()
    
    def do_GET(self):
        # Serve web_test.html for root path
        if self.path == '/':
            self.path = '/' + WEB_FILE
        return super().do_GET()

def main():
    os.chdir(Path(__file__).parent)
    
    with socketserver.TCPServer(("", PORT), Handler) as httpd:
        print(f"Serving web test client at http://localhost:{PORT}")
        print(f"Make sure your API server is running at http://localhost:8000")
        print("Press Ctrl+C to stop")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped")

if __name__ == "__main__":
    main()
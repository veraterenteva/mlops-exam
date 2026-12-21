"""Report whether the current submission matches the processed test set."""

import csv
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


def ready() -> bool:
    try:
        with (
            Path("data/processed/test.csv").open(newline="") as test,
            Path("models/submission.csv").open(newline="") as submission,
        ):
            expected = csv.DictReader(test, strict=True)
            predictions = csv.DictReader(submission, strict=True)
            if predictions.fieldnames != ["PassengerId", "Survived"]:
                return False
            count = 0
            for row, prediction in zip(expected, predictions, strict=True):
                if (
                    not row["PassengerId"]
                    or prediction["PassengerId"] != row["PassengerId"]
                ):
                    return False
                if None in prediction or prediction["Survived"] not in ("0", "1"):
                    return False
                count += 1
            return count > 0
    except OSError, csv.Error, KeyError, ValueError:
        return False


class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path != "/health":
            self.send_error(404)
            return
        healthy = ready()
        self.send_response(200 if healthy else 503)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(
            b'{"status":"ok"}\n' if healthy else b'{"status":"unavailable"}\n'
        )


if __name__ == "__main__":
    HTTPServer(("0.0.0.0", 8000), HealthHandler).serve_forever()

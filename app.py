import json
import os

from flask import Flask, Response, jsonify, render_template, request, stream_with_context
from flask_cors import CORS
import markdown

from agent import ask_bns, stream_bns

app = Flask(__name__)

cors_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
CORS(app, origins=cors_origins if cors_origins != ["*"] else "*")


def render_md(md_text: str) -> str:
    return markdown.markdown(
        md_text,
        extensions=["fenced_code", "tables", "nl2br"],
    )


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok"}), 200


@app.route("/api/ask", methods=["POST"])
def api_ask():
    data = request.get_json(silent=True) or {}
    query = (data.get("query") or "").strip()
    if not query:
        return jsonify({"error": "Please enter a question."}), 400

    try:
        answer_md = ask_bns(query)
        return jsonify({"answer_md": answer_md, "answer_html": render_md(answer_md)})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/ask-stream")
def api_ask_stream():
    query = (request.args.get("query") or "").strip()
    if not query:
        return jsonify({"error": "Please enter a question."}), 400

    def generate():
        try:
            for event in stream_bns(query):
                if event["type"] == "status":
                    payload = json.dumps({"message": event["message"]})
                    yield f"event: status\ndata: {payload}\n\n"
                elif event["type"] == "answer":
                    answer_md = event["content"]
                    payload = json.dumps({
                        "answer_md": answer_md,
                        "answer_html": render_md(answer_md),
                    })
                    yield f"event: done\ndata: {payload}\n\n"
        except Exception as exc:
            payload = json.dumps({"error": str(exc)})
            yield f"event: error_msg\ndata: {payload}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5050"))
    app.run(host="0.0.0.0", port=port, debug=False)

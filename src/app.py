"""Flask web application with user authentication and Emotion Detection dashboard."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from flask import (
    Flask,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.db import (  # noqa: E402
    DEFAULT_DB_PATH,
    authenticate_user,
    clear_user_predictions,
    create_user,
    get_user_by_id,
    get_user_predictions,
    init_db,
    save_prediction,
)
from src.predict import (  # noqa: E402
    BASELINE_VALIDATION_CASES,
    DEFAULT_MODEL_DIR,
    MODEL_FILENAME,
    VECTORIZER_FILENAME,
    predict_emotion,
)
from src.train import DEFAULT_DATA_PATH, train_and_select_best_model  # noqa: E402

SRC_DIR = Path(__file__).resolve().parent
SECRET_FILE_PATH = PROJECT_ROOT / "data" / ".flask_secret"

EMOTION_META: Dict[str, Dict[str, str]] = {
    "Happiness": {"badge": "happiness", "icon": "😊", "desc": "Positive, joyful, or content sentiment"},
    "Sadness": {"badge": "sadness", "icon": "😢", "desc": "Sorrowful, lonely, or discouraged tone"},
    "Anger": {"badge": "anger", "icon": "😠", "desc": "Frustrated, furious, or resentful tone"},
    "Fear": {"badge": "fear", "icon": "😨", "desc": "Anxious, scared, or worried sentiment"},
    "Surprise": {"badge": "surprise", "icon": "😲", "desc": "Astonished, shocked, or amazed reaction"},
}


def _load_or_create_secret_key() -> str:
    """Resolve Flask secret key from environment or persist a local dev key."""
    env_key = os.environ.get("FLASK_SECRET_KEY")
    if env_key:
        return env_key

    SECRET_FILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if SECRET_FILE_PATH.exists():
        return SECRET_FILE_PATH.read_text(encoding="utf-8").strip()

    generated = secrets.token_hex(32)
    SECRET_FILE_PATH.write_text(generated, encoding="utf-8")
    return generated


def ensure_model_ready(model_dir: Path = DEFAULT_MODEL_DIR) -> None:
    """Train and save the ML artifacts automatically if they are missing."""
    model_path = model_dir / MODEL_FILENAME
    vectorizer_path = model_dir / VECTORIZER_FILENAME
    if not model_path.exists() or not vectorizer_path.exists():
        train_and_select_best_model(
            data_path=DEFAULT_DATA_PATH,
            model_dir=model_dir,
        )


def load_model_metadata(model_dir: Path = DEFAULT_MODEL_DIR) -> Optional[Dict[str, Any]]:
    """Load saved training summary metadata if present."""
    metadata_path = model_dir / "model_metadata.json"
    if not metadata_path.exists():
        return None
    try:
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def login_required(view: Callable[..., Any]) -> Callable[..., Any]:
    """Redirect unauthenticated requests to the login page."""
    @wraps(view)
    def wrapped_view(*args: Any, **kwargs: Any) -> Any:
        if g.user is None:
            if request.path.startswith("/api/"):
                return jsonify({"error": "Authentication required."}), 401
            flash("Please sign in to access the Emotion Detector.", "info")
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)

    return wrapped_view


def create_app(
    db_path: Optional[Path] = None,
    model_dir: Optional[Path] = None,
    testing: bool = False,
) -> Flask:
    """Create and configure the Flask Emotion Detection web application."""
    resolved_db_path = Path(
        db_path
        if db_path is not None
        else os.environ.get("DATABASE_PATH", str(DEFAULT_DB_PATH))
    )
    resolved_model_dir = Path(
        model_dir
        if model_dir is not None
        else os.environ.get("MODEL_DIR", str(DEFAULT_MODEL_DIR))
    )

    app = Flask(
        __name__,
        template_folder=str(SRC_DIR / "templates"),
        static_folder=str(SRC_DIR / "static"),
    )
    app.config.update(
        SECRET_KEY=_load_or_create_secret_key() if not testing else "test-secret-key",
        DB_PATH=resolved_db_path,
        MODEL_DIR=resolved_model_dir,
        TESTING=testing,
    )

    init_db(app.config["DB_PATH"])
    ensure_model_ready(app.config["MODEL_DIR"])

    @app.before_request
    def load_logged_in_user() -> None:
        user_id = session.get("user_id")
        if user_id is None:
            g.user = None
        else:
            g.user = get_user_by_id(int(user_id), db_path=app.config["DB_PATH"])
            if g.user is None:
                session.clear()

    @app.route("/health", methods=["GET"])
    def health() -> Any:
        return jsonify({"status": "ok"}), 200

    @app.route("/register", methods=["GET", "POST"])
    def register() -> Any:
        if g.user is not None:
            return redirect(url_for("dashboard"))

        form_data = {"username": "", "email": ""}
        if request.method == "POST":
            username = request.form.get("username", "")
            email = request.form.get("email", "")
            password = request.form.get("password", "")
            confirm_password = request.form.get("confirm_password", "")
            form_data = {"username": username.strip(), "email": email.strip()}

            try:
                user = create_user(
                    username=username,
                    email=email,
                    password=password,
                    confirm_password=confirm_password,
                    db_path=app.config["DB_PATH"],
                )
                session.clear()
                session["user_id"] = user["id"]
                flash(f"Welcome, {user['username']}! Your account is ready.", "success")
                return redirect(url_for("dashboard"))
            except ValueError as exc:
                flash(str(exc), "error")

        return render_template("register.html", form_data=form_data)

    @app.route("/login", methods=["GET", "POST"])
    def login() -> Any:
        if g.user is not None:
            return redirect(url_for("dashboard"))

        identifier = ""
        if request.method == "POST":
            identifier = request.form.get("identifier", "").strip()
            password = request.form.get("password", "")
            user = authenticate_user(
                identifier=identifier,
                password=password,
                db_path=app.config["DB_PATH"],
            )
            if user is None:
                flash("Invalid username/email or password.", "error")
            else:
                session.clear()
                session["user_id"] = user["id"]
                flash(f"Signed in as {user['username']}.", "success")
                next_url = request.args.get("next")
                if next_url and next_url.startswith("/") and not next_url.startswith("//"):
                    return redirect(next_url)
                return redirect(url_for("dashboard"))

        return render_template("login.html", identifier=identifier)

    @app.route("/logout", methods=["POST", "GET"])
    def logout() -> Any:
        session.clear()
        flash("You have been signed out.", "info")
        return redirect(url_for("login"))

    @app.route("/", methods=["GET", "POST"])
    @login_required
    def dashboard() -> Any:
        input_text = ""
        result: Optional[Dict[str, Any]] = None

        if request.method == "POST":
            input_text = request.form.get("text", "")
            try:
                result = predict_emotion(
                    input_text,
                    model_dir=app.config["MODEL_DIR"],
                )
                save_prediction(
                    user_id=g.user["id"],
                    result=result,
                    db_path=app.config["DB_PATH"],
                )
            except (TypeError, ValueError) as exc:
                flash(str(exc), "error")

        history = get_user_predictions(
            user_id=g.user["id"],
            limit=8,
            db_path=app.config["DB_PATH"],
        )
        metadata = load_model_metadata(app.config["MODEL_DIR"])
        return render_template(
            "dashboard.html",
            input_text=input_text,
            result=result,
            history=history,
            metadata=metadata,
            emotion_meta=EMOTION_META,
            baseline_cases=BASELINE_VALIDATION_CASES,
        )

    @app.route("/history/clear", methods=["POST"])
    @login_required
    def clear_history() -> Any:
        clear_user_predictions(user_id=g.user["id"], db_path=app.config["DB_PATH"])
        flash("Prediction history cleared.", "info")
        return redirect(url_for("dashboard"))

    @app.route("/api/predict", methods=["POST"])
    @login_required
    def api_predict() -> Any:
        payload = request.get_json(silent=True) or {}
        text = payload.get("text", "")
        try:
            result = predict_emotion(text, model_dir=app.config["MODEL_DIR"])
            save_prediction(
                user_id=g.user["id"],
                result=result,
                db_path=app.config["DB_PATH"],
            )
            return jsonify(result), 200
        except (TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

    return app


def parse_args() -> argparse.Namespace:
    """Parse server runtime arguments."""
    parser = argparse.ArgumentParser(description="Run the Emotion Detection Flask web app.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", "5000")),
        help="Bind port (default: 5000).",
    )
    parser.add_argument("--debug", action="store_true", help="Enable Flask debug mode.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    application = create_app()
    application.run(host=args.host, port=args.port, debug=args.debug)

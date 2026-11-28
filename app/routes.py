# SPDX-FileCopyrightText: 2026 xhdlphzr
# SPDX-License-Identifier: MIT

"""HTTP routes for the audition desk."""

from __future__ import annotations

import base64
import json
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from flask import (
    Flask,
    Response,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)

from app.assets import favicon_icon
from app.context import get_export_service, get_service
from app.jobs import EventCallback, Job, JobManager
from harmoniatextor.agent.architect import Architect
from harmoniatextor.agent.health import UNKNOWN, check_connection
from harmoniatextor.agent.llm_factory import create_chat_model
from harmoniatextor.agent.loop import AgentLoop
from harmoniatextor.agent.movements import MovementComposer
from harmoniatextor.agent.reviewer import ReviewerAI
from harmoniatextor.checker.rules import BUILTIN_RULES
from harmoniatextor.config import context_window_tokens, current_config, save_config
from harmoniatextor.domain.enums import (
    TOOL_KIND_LABELS,
    VOICE_LABELS,
    WORK_STATUS_LABELS,
)
from harmoniatextor.score.io import from_musicxml, to_musicxml
from harmoniatextor.score.lyrics import strip_hidden_lyrics
from harmoniatextor.service.service import DEFAULT_TITLE

__all__ = ["register_routes"]

_SSE_TIMEOUT = 15


def _json_payload() -> dict[str, Any] | None:
    """Return the request body as a JSON object.

    Returns:
        The parsed object, an empty mapping when the body is missing, or
        ``None`` when the body is not a JSON object.
    """
    payload = request.get_json(silent=True)
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        return None
    return payload


def _load_work(service: Any, work_id: str) -> Any | None:
    """Load a work, returning ``None`` when it does not exist.

    Args:
        service: Composition service.
        work_id: Work identifier.

    Returns:
        The work, or ``None`` when unknown.
    """
    try:
        return service.get_work(work_id)
    except FileNotFoundError:
        return None


def _has_movement(service: Any, work: Any, movement_id: str) -> bool:
    """Return whether a work contains a movement.

    Args:
        service: Composition service.
        work: Owning work.
        movement_id: Movement identifier.

    Returns:
        ``True`` when the movement exists.
    """
    try:
        service.get_movement(work, movement_id)
    except KeyError:
        return False
    return True


def _unknown_work() -> Any:
    """Return the standard 404 response for a missing work.

    Returns:
        The result.
    """
    return jsonify({"ok": False, "error": "unknown work"}), 404


def _unknown_movement() -> Any:
    """Return the standard 404 response for a missing movement.

    Returns:
        The result.
    """
    return jsonify({"ok": False, "error": "unknown movement"}), 404


def register_routes(app: Flask) -> None:
    """Register all routes on the application.

    Args:
        app: Flask application.
    """
    app.extensions["harmonia_jobs"] = JobManager()
    app.extensions["harmonia_llm_status"] = {"status": UNKNOWN}
    _register_pages(app)
    _register_config(app)
    _register_kits(app)
    _register_jobs(app)
    _register_api(app)
    _register_export(app)


def _register_pages(app: Flask) -> None:
    """Register the HTML page routes.

    Args:
        app: Flask application.
    """

    @app.get("/")
    def index() -> str:
        """Render the works index.

        Returns:
            The resulting text.
        """
        service = get_service(app)
        work_ids = service.list_works()
        works = [service.get_work(work_id) for work_id in work_ids]
        genres = service.genres.all()
        generation_states = {
            work_id: service.latest_generation_state(work_id) for work_id in work_ids
        }
        return render_template(
            "index.html",
            works=works,
            genres=genres,
            generation_states=generation_states,
            genre_labels={genre.id: f"genre.{genre.id}" for genre in genres},
            status_labels=WORK_STATUS_LABELS,
            style_kits=service.styles.all(),
            default_style=service.styles.resolve(None).id,
            builtin_style_ids={kit.id for kit in service.styles.builtins.values()},
            rule_options=[
                {"id": rule.rule_id, "name": rule.name} for rule in BUILTIN_RULES
            ],
            technique_options=[
                {
                    "id": technique.id,
                    "name": technique.name,
                    "category": technique.category.value,
                }
                for technique in service.techniques.all()
            ],
        )

    @app.get("/favicon.ico")
    def favicon() -> Any:
        """Serve the application favicon.

        Returns:
            The result.
        """
        icon = favicon_icon()
        if icon is None:
            return Response(status=404)
        return send_file(icon, mimetype="image/png")

    @app.post("/works")
    def create_work() -> Any:
        """Create a work from form data and redirect to it.

        Returns:
            The result.
        """
        service = get_service(app)
        title = request.form.get("title") or DEFAULT_TITLE
        genre = request.form.get("genre") or "plain"
        style = request.form.get("style") or None
        try:
            service.genres.get(genre)
        except KeyError:
            return jsonify({"ok": False, "error": "unknown genre"}), 400
        work = service.create_work(title, genre, style=style)
        return redirect(url_for("work", work_id=work.id))

    @app.get("/works/<work_id>")
    def work(work_id: str) -> Any:
        """Render a work workspace.

        Args:
            work_id: Work identifier.

        Returns:
            The result.
        """
        service = get_service(app)
        loaded = _load_work(service, work_id)
        if loaded is None:
            return Response(status=404)
        if not loaded.movements:
            return redirect(url_for("index"))
        movement_id = request.args.get("movement") or loaded.movements[0].id
        try:
            movement = service.get_movement(loaded, movement_id)
        except KeyError:
            return redirect(url_for("index"))
        revisions = service.store.load_revision_meta(work_id, movement_id)
        themes = service.store.load_themes(work_id, movement_id)
        genres = service.genres.all()
        return render_template(
            "work.html",
            work=loaded,
            movement=movement,
            revisions=revisions,
            themes=themes,
            review=service.latest_review(work_id),
            plan=service.latest_plan(work_id),
            genre_labels={genre.id: f"genre.{genre.id}" for genre in genres},
            status_labels=WORK_STATUS_LABELS,
            voice_labels=VOICE_LABELS,
            tool_labels=TOOL_KIND_LABELS,
            neural_supported=service.neural_vocal_supported(work_id),
            technique_labels={
                item.id: f"technique.{item.id}" for item in service.techniques.all()
            },
        )


def _register_config(app: Flask) -> None:
    """Register the configuration API.

    Args:
        app: Flask application.
    """

    @app.get("/api/config")
    def get_config() -> Response:
        """Return the effective LLM configuration.

        Returns:
            The HTTP response.
        """
        return jsonify(current_config())

    @app.post("/api/config")
    def set_config() -> Any:
        """Persist LLM configuration values.

        Returns:
            The result.
        """
        payload = _json_payload()
        if payload is None:
            return jsonify({"ok": False, "error": "invalid payload"}), 400
        save_config({str(key): value for key, value in payload.items()})
        _llm_state(app)["status"] = UNKNOWN
        return jsonify({"ok": True, "config": current_config()})

    @app.get("/api/llm-status")
    def llm_status() -> Response:
        """Return endpoint connectivity, probing once while unknown.

        Returns:
            The HTTP response.
        """
        state = _llm_state(app)
        if state["status"] == UNKNOWN:
            refresh_llm_status(app)
        return jsonify({"status": state["status"]})

    @app.post("/api/llm-ping")
    def llm_ping() -> Response:
        """Force a connectivity probe of the configured endpoint.

        Returns:
            The HTTP response.
        """
        return jsonify({"status": refresh_llm_status(app)})


def _as_list(value: Any) -> list[str]:
    """Coerce a JSON value into a list of strings.

    Args:
        value: Raw JSON value.

    Returns:
        A list of strings; empty when the value is not a list.
    """
    if not isinstance(value, list):
        return []
    return [str(item) for item in value]


def _register_kits(app: Flask) -> None:
    """Register the style-kit management API.

    Args:
        app: Flask application.
    """

    @app.get("/api/kits")
    def list_kits() -> Response:
        """Return every style kit.

        Returns:
            The HTTP response.
        """
        return jsonify(
            {"kits": [kit.to_dict() for kit in get_service(app).styles.all()]}
        )

    @app.post("/api/kits")
    def create_kit() -> Any:
        """Create a custom style kit.

        Returns:
            The result.
        """
        payload = _json_payload()
        if payload is None:
            return jsonify({"ok": False, "error": "invalid payload"}), 400
        try:
            kit = get_service(app).styles.create(
                str(payload.get("name", "")),
                _as_list(payload.get("rules")),
                _as_list(payload.get("techniques")),
            )
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        return jsonify({"ok": True, "kit": kit.to_dict()})

    @app.put("/api/kits/<kit_id>")
    def rename_kit(kit_id: str) -> Any:
        """Rename a custom style kit.

        Args:
            kit_id: Style-kit identifier.

        Returns:
            The result.
        """
        payload = _json_payload()
        if payload is None:
            return jsonify({"ok": False, "error": "invalid payload"}), 400
        try:
            kit = get_service(app).styles.rename(kit_id, str(payload.get("name", "")))
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except KeyError:
            return jsonify({"ok": False, "error": "unknown kit"}), 404
        return jsonify({"ok": True, "kit": kit.to_dict()})

    @app.delete("/api/kits/<kit_id>")
    def delete_kit(kit_id: str) -> Any:
        """Delete a custom style kit.

        Args:
            kit_id: Style-kit identifier.

        Returns:
            The result.
        """
        try:
            get_service(app).styles.delete(kit_id)
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except KeyError:
            return jsonify({"ok": False, "error": "unknown kit"}), 404
        return jsonify({"ok": True})


def _register_jobs(app: Flask) -> None:
    """Register the background generation and progress routes.

    Args:
        app: Flask application.
    """

    @app.post("/api/generate")
    def generate() -> Any:
        """Create a work and start a fully automatic composer session.

        Returns:
            The result.
        """
        payload = _json_payload()
        if payload is None:
            return jsonify({"ok": False, "error": "invalid payload"}), 400
        prompt = str(payload.get("prompt", "")).strip()
        if not prompt:
            return jsonify({"ok": False, "error": "prompt is required"}), 400
        genre = str(payload.get("genre") or "plain")
        title = str(payload.get("title") or DEFAULT_TITLE)
        style = str(payload.get("style") or "") or None
        service = get_service(app)
        try:
            service.genres.get(genre)
        except KeyError:
            return jsonify({"ok": False, "error": "unknown genre"}), 400
        work = service.create_work(
            title, genre, style=style, prompt=prompt, with_movements=False
        )
        job = _start_architecture_job(app, service, work.id, prompt)
        return jsonify(
            {"ok": True, "job_id": job.id, "work_id": work.id, "movement_id": "m01"}
        )

    @app.post("/api/works/<work_id>/movements/<movement_id>/run")
    def run_work(work_id: str, movement_id: str) -> Any:
        """Continue an existing work with a fully automatic composer session.

        Args:
            work_id: Work identifier.
            movement_id: Movement identifier.

        Returns:
            The result.
        """
        payload = _json_payload()
        if payload is None:
            return jsonify({"ok": False, "error": "invalid payload"}), 400
        prompt = str(payload.get("prompt") or "Continue refining this work.")
        feedback = payload.get("feedback")
        service = get_service(app)
        work = _load_work(service, work_id)
        if work is None:
            return _unknown_work()
        if not _has_movement(service, work, movement_id):
            return _unknown_movement()
        job = _start_agent_job(
            app,
            service,
            work_id,
            movement_id,
            prompt,
            feedback=str(feedback) if feedback else None,
        )
        return jsonify(
            {
                "ok": True,
                "job_id": job.id,
                "work_id": work_id,
                "movement_id": movement_id,
            }
        )

    @app.get("/api/jobs/<job_id>/events")
    def job_events(job_id: str) -> Any:
        """Stream job progress as server-sent events.

        Args:
            job_id: Job identifier.

        Returns:
            The result.
        """
        job = _jobs(app).get(job_id)
        if job is None:
            return jsonify({"ok": False, "error": "unknown job"}), 404
        return Response(_stream(job), mimetype="text/event-stream")


def _jobs(app: Flask) -> JobManager:
    """Return the job manager bound to an app.

    Args:
        app: Flask application.

    Returns:
        The job manager.
    """
    manager: JobManager = app.extensions["harmonia_jobs"]
    return manager


def _llm_state(app: Flask) -> dict[str, str]:
    """Return the mutable endpoint-connectivity state.

    Args:
        app: Flask application.

    Returns:
        The status mapping bound to the application.
    """
    state: dict[str, str] = app.extensions["harmonia_llm_status"]
    return state


def refresh_llm_status(app: Flask) -> str:
    """Probe the configured endpoint and cache the result.

    Args:
        app: Flask application.

    Returns:
        The freshly probed status code.
    """
    state = _llm_state(app)
    state["status"] = check_connection()
    return state["status"]


def _job_result(
    service: Any,
    work_id: str,
    *,
    completed: bool,
    steps: int,
    final_text: str,
    plan: str,
    plan_tree: list[dict[str, Any]],
    review_passed: bool | None,
    review_suggestions: str,
) -> dict[str, Any]:
    """Assemble the shared terminal payload of a composer job.

    Args:
        service: Composition service.
        work_id: Active work.
        completed: Whether the agent run finished.
        steps: Number of agent steps (or movements).
        final_text: The agent's closing text.
        plan: The rendered creation plan.
        plan_tree: The plan as a movement tree.
        review_passed: Reviewer verdict, or ``None``.
        review_suggestions: Reviewer suggestions.

    Returns:
        The job result dictionary.
    """
    service.ensure_title(work_id)
    movements = service.get_work(work_id).movements
    movement_id = movements[0].id if movements else "m01"
    if review_passed is not None:
        service.record_review(work_id, movement_id, review_passed, review_suggestions)
    reports = [service.check(work_id, movement.id) for movement in movements]
    violations = [item for report in reports for item in report.to_dict()["violations"]]
    ok = bool(reports) and all(report.ok for report in reports) and completed
    return {
        "work_id": work_id,
        "movement_id": movement_id,
        "completed": completed,
        "steps": steps,
        "final_text": final_text,
        "plan": plan,
        "plan_tree": plan_tree,
        "review_passed": review_passed,
        "review_suggestions": review_suggestions,
        "ok": ok,
        "violations": violations,
    }


def _start_agent_job(
    app: Flask,
    service: Any,
    work_id: str,
    movement_id: str,
    prompt: str,
    feedback: str | None = None,
    *,
    plan: bool = False,
) -> Job:
    """Create and start an automatic composer job.

    Args:
        app: Flask application.
        service: Composition service.
        work_id: Active work.
        movement_id: Active movement.
        prompt: Composition goal.
        feedback: Optional human audition feedback.
        plan: Whether to run the Step 1 planning phase first.

    Returns:
        The started job.
    """
    job = _jobs(app).create()
    service.start_generation(work_id, prompt)

    def target(emit: EventCallback) -> dict[str, Any]:
        finished = False
        try:
            window = context_window_tokens()
            loop = AgentLoop(
                service,
                create_chat_model(),
                reviewer=ReviewerAI(create_chat_model(), context_window=window),
                context_window=window,
            )
            result = loop.run(
                work_id,
                movement_id,
                prompt,
                feedback=feedback,
                on_event=emit,
                plan=plan,
            )
            finished = True
            return _job_result(
                service,
                work_id,
                completed=result.completed,
                steps=result.steps,
                final_text=result.final_text,
                plan=result.plan or service.latest_plan(work_id) or "",
                plan_tree=[],
                review_passed=result.review_passed,
                review_suggestions=result.review_suggestions,
            )
        finally:
            service.finish_generation(work_id, finished)

    _jobs(app).start(job, target)
    return job


def _start_architecture_job(app: Flask, service: Any, work_id: str, prompt: str) -> Job:
    """Create and start a per-movement architect + composer job.

    Args:
        app: Flask application.
        service: Composition service.
        work_id: Active work.
        prompt: Composition goal.

    Returns:
        The started job.
    """
    job = _jobs(app).create()
    service.start_generation(work_id, prompt)

    def target(emit: EventCallback) -> dict[str, Any]:
        finished = False
        try:
            plan = Architect(service, create_chat_model()).plan(
                work_id, prompt, on_event=emit
            )
            window = context_window_tokens()
            composer = MovementComposer(
                service,
                create_chat_model(),
                reviewer=ReviewerAI(create_chat_model(), context_window=window),
                context_window=window,
            )
            outcome = composer.compose(work_id, prompt, on_event=emit)
            movements = service.get_work(work_id).movements
            finished = True
            return _job_result(
                service,
                work_id,
                completed=outcome.completed,
                steps=len(movements),
                final_text=plan.plan,
                plan=plan.plan,
                plan_tree=plan.tree,
                review_passed=outcome.review_passed,
                review_suggestions=outcome.review_suggestions,
            )
        finally:
            service.finish_generation(work_id, finished)

    _jobs(app).start(job, target)
    return job


def _stream(job: Job) -> Iterator[str]:
    """Yield server-sent events for a job until it finishes.

    Args:
        job: The job to stream.

    Yields:
        SSE-formatted chunks.
    """
    index = 0
    while True:
        with job.condition:
            if index >= len(job.events) and job.status == "running":
                job.condition.wait(timeout=_SSE_TIMEOUT)
            pending = job.events[index:]
            index = len(job.events)
            status = job.status
        if not pending and status == "running":
            yield ": keepalive\n\n"
            continue
        for event in pending:
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        if status != "running":
            break
    payload = {**job.result, "status": job.status}
    yield f"event: done\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _register_api(app: Flask) -> None:
    """Register the JSON and score API routes.

    Args:
        app: Flask application.
    """

    @app.get("/api/works/<work_id>/movements/<movement_id>/score")
    def score(work_id: str, movement_id: str) -> Response:
        """Return the current score as MusicXML.

                Works with composed movements expose the live merged movements; an empty
                work falls back to the movement's latest revision.  A transient failure
                returns an empty MusicXML document so the browser renderer never receives
                an HTML error page.

        Args:
            work_id: Work identifier.
            movement_id: Movement identifier.

        Returns:
            The HTTP response.
        """
        service = get_service(app)
        work = _load_work(service, work_id)
        if work is None:
            return Response(status=404)
        if not _has_movement(service, work, movement_id):
            return Response(status=404)
        mimetype = "application/vnd.recordare.musicxml+xml"
        try:
            xml = service.merged_musicxml(work_id)
            if not xml:
                xml = service.current_musicxml(work_id, movement_id)
            if xml and work.vocal_voices:
                xml = _strip_hidden_lyrics(xml)
            return Response(xml, mimetype=mimetype)
        except Exception:
            app.logger.exception(
                "score rendering failed for %s/%s", work_id, movement_id
            )
            return Response("", mimetype=mimetype)

    @app.get("/api/works/<work_id>/context")
    def work_context(work_id: str) -> Any:
        """Return a work's saved creation plan and user prompt.

        Args:
            work_id: Work identifier.

        Returns:
            The result; both values are empty strings for legacy works that
            predate the fields.
        """
        service = get_service(app)
        work = _load_work(service, work_id)
        if work is None:
            return _unknown_work()
        return jsonify(
            {
                "ok": True,
                "plan": service.latest_plan(work_id) or "",
                "prompt": work.prompt,
                "neural_vocal": service.neural_vocal(work_id),
                "neural_supported": service.neural_vocal_supported(work_id),
            }
        )

    @app.post("/api/works/<work_id>/neural-vocal")
    def set_neural_vocal(work_id: str) -> Any:
        """Enable or disable neural vocals for a work.

        Args:
            work_id: Work identifier.

        Returns:
            The updated setting, or an error response.
        """
        service = get_service(app)
        work = _load_work(service, work_id)
        if work is None:
            return _unknown_work()
        if not service.neural_vocal_supported(work_id):
            return jsonify({"ok": False, "error": "no neural vocal language"}), 400
        payload = _json_payload()
        enabled = payload.get("enabled") if isinstance(payload, dict) else None
        if not isinstance(enabled, bool):
            return jsonify({"ok": False, "error": "invalid neural vocal setting"}), 400
        updated = service.set_neural_vocal(work_id, enabled)
        return jsonify(
            {
                "ok": True,
                "neural_vocal": updated.neural_vocal,
                "neural_supported": True,
                "updated_at": updated.updated_at,
            }
        )

    @app.post("/api/works/<work_id>/movements/<movement_id>/png")
    def save_png(work_id: str, movement_id: str) -> Any:
        """Save a client-rendered staff PNG into the downloads folder.

        Args:
            work_id: Work identifier.
            movement_id: Movement identifier.

        Returns:
            The result.
        """
        service = get_service(app)
        work = _load_work(service, work_id)
        if work is None:
            return _unknown_work()
        if not _has_movement(service, work, movement_id):
            return _unknown_movement()
        payload = _json_payload()
        if payload is None:
            return jsonify({"ok": False, "error": "invalid payload"}), 400
        raw = str(payload.get("data", ""))
        if raw.startswith("data:"):
            _, _, raw = raw.partition(",")
        try:
            data = base64.b64decode(raw, validate=True)
        except ValueError:
            return jsonify({"ok": False, "error": "invalid image data"}), 400
        if not data:
            return jsonify({"ok": False, "error": "empty image data"}), 400
        result = get_export_service(app).export_png(
            work_id, movement_id, _downloads_dir(), data
        )
        return jsonify({"ok": True, "path": str(result.path)})

    @app.post("/api/works/<work_id>/movements/<movement_id>/check")
    def check(work_id: str, movement_id: str) -> Any:
        """Return the symbolic check report.

        Args:
            work_id: Work identifier.
            movement_id: Movement identifier.

        Returns:
            The result.
        """
        service = get_service(app)
        work = _load_work(service, work_id)
        if work is None:
            return _unknown_work()
        if not _has_movement(service, work, movement_id):
            return _unknown_movement()
        return jsonify(service.check(work_id, movement_id).to_dict())

    @app.post("/api/works/<work_id>/movements/<movement_id>/finalize")
    def finalize(work_id: str, movement_id: str) -> Any:
        """Finalise a movement.

        Args:
            work_id: Work identifier.
            movement_id: Movement identifier.

        Returns:
            The result.
        """
        service = get_service(app)
        work = _load_work(service, work_id)
        if work is None:
            return _unknown_work()
        if not _has_movement(service, work, movement_id):
            return _unknown_movement()
        return jsonify(_result_payload(service.finalize(work_id, movement_id)))

    @app.post("/api/works/<work_id>/movements/<movement_id>/rollback")
    def rollback(work_id: str, movement_id: str) -> Any:
        """Roll a movement back to an earlier revision.

        Args:
            work_id: Work identifier.
            movement_id: Movement identifier.

        Returns:
            The result.
        """
        service = get_service(app)
        work = _load_work(service, work_id)
        if work is None:
            return _unknown_work()
        if not _has_movement(service, work, movement_id):
            return _unknown_movement()
        if request.is_json:
            payload = _json_payload()
            raw: Any = (payload or {}).get("seq", 0) if payload is not None else 0
        else:
            raw = request.form.get("seq", 0)
        try:
            seq = int(raw)
        except TypeError, ValueError:
            return jsonify({"ok": False, "error": "invalid seq"}), 400
        return jsonify(_result_payload(service.rollback(work_id, movement_id, seq)))

    @app.post("/api/works/<work_id>/movements/<movement_id>/audit")
    def audit(work_id: str, movement_id: str) -> Any:
        """Record a human audition note.

        Args:
            work_id: Work identifier.
            movement_id: Movement identifier.

        Returns:
            The result.
        """
        service = get_service(app)
        work = _load_work(service, work_id)
        if work is None:
            return _unknown_work()
        if not _has_movement(service, work, movement_id):
            return _unknown_movement()
        payload = _json_payload()
        note = request.form.get("note") or (payload or {}).get("note", "")
        service.record_audit(work_id, movement_id, str(note))
        return jsonify({"ok": True})


def _downloads_dir() -> Path:
    """Return the directory exports are written to.

    Returns:
        ``~/Downloads`` unless ``HARMONIA_DOWNLOADS`` overrides it.
    """
    return Path(os.environ.get("HARMONIA_DOWNLOADS") or (Path.home() / "Downloads"))


def _preview_dir() -> Path:
    """Return the scratch directory used for non-saving preview renders.

    Audio playback and direct browser fetches render here so they never leave
    stray files in the user's downloads folder.

    Returns:
        A preview directory under the system temporary directory.
    """
    return Path(tempfile.gettempdir()) / "harmonia-textor-preview"


def _preview_target(work: Any, namespace: str, fmt: str) -> Path:
    """Return an immutable per-revision preview directory for one render.

    The directory is keyed by the work's update timestamp, the moving namespace
    (movement id or ``all``) and the format.  Repeated browser requests for the
    same revision - including HTTP range requests while audio is playing - find
    the already rendered file instead of overwriting a file that is currently
    being streamed, which would truncate playback.  A new edit changes the
    work's update timestamp and therefore renders into a fresh directory.

    Args:
        work: The work being exported.
        namespace: Movement id, or ``all`` for a whole-work export.
        fmt: Export format.

    Returns:
        The preview directory for this revision and format.
    """
    stamp = "".join(
        character
        for character in str(getattr(work, "updated_at", ""))
        if character.isalnum()
    )
    safe_namespace = (
        "".join(character for character in namespace if character.isalnum()) or "all"
    )
    safe_fmt = "".join(character for character in fmt if character.isalnum()) or "bin"
    return (
        _preview_dir()
        / f"{stamp or 'work'}-{safe_namespace}-{safe_fmt}-v{_AUDIO_RENDER_VERSION}"
    )


#: Marker written only after a preview render finished successfully.  A partial
#: file left by a failed render is never served.
_PREVIEW_MARKER = ".complete"

#: Bump this whenever the audio/vocal rendering pipeline changes, so previews
#: rendered by an older build are not served from the per-revision cache.
_AUDIO_RENDER_VERSION = "8"


def _serve_preview(target: Path) -> Response | None:
    """Return a cached completed preview response for ``target``, if any.

    Args:
        target: Per-revision preview directory.

    Returns:
        The cached response, or ``None`` when the render must run.
    """
    if not target.is_dir() or not (target / _PREVIEW_MARKER).is_file():
        return None
    cached = next(
        (
            item
            for item in target.iterdir()
            if item.is_file() and item.name != _PREVIEW_MARKER
        ),
        None,
    )
    if cached is None:
        return None
    return send_file(cached, as_attachment=True)


def _mark_preview(target: Path) -> None:
    """Record that a preview render finished successfully.

    Args:
        target: Per-revision preview directory.
    """
    target.mkdir(parents=True, exist_ok=True)
    (target / _PREVIEW_MARKER).write_text("", encoding="utf-8")


def _strip_hidden_lyrics(xml: str) -> str:
    """Remove IPA and hidden lyric verses before rendering the staff.

    Args:
        xml: MusicXML to normalise.

    Returns:
        MusicXML without hidden lyric verses.
    """
    score = from_musicxml(xml)
    strip_hidden_lyrics(score)
    return to_musicxml(score)


def _register_export(app: Flask) -> None:
    """Register the export routes.

    Args:
        app: Flask application.
    """

    @app.get("/works/<work_id>/movements/<movement_id>/export/<fmt>")
    def export(work_id: str, movement_id: str, fmt: str) -> Any:
        """Export a movement artifact into the downloads folder.

        Args:
            work_id: Work identifier.
            movement_id: Movement identifier.
            fmt: The export format.

        Returns:
            The result.
        """
        service = get_service(app)
        work = _load_work(service, work_id)
        if work is None:
            return _unknown_work()
        if not _has_movement(service, work, movement_id):
            return _unknown_movement()
        exporter = get_export_service(app)
        save = bool(request.args.get("save"))
        if save:
            result = exporter.export(work_id, movement_id, _downloads_dir(), fmt)
            if not result.ok or result.path is None:
                return jsonify({"ok": False, "error": result.error}), 400
            return jsonify({"ok": True, "path": str(result.path)})
        target = _preview_target(work, movement_id, fmt)
        cached_response = _serve_preview(target)
        if cached_response is not None:
            return cached_response
        result = exporter.export(work_id, movement_id, target, fmt)
        if not result.ok or result.path is None:
            return jsonify({"ok": False, "error": result.error}), 400
        _mark_preview(target)
        return send_file(result.path, as_attachment=True)

    @app.get("/works/<work_id>/export/<fmt>")
    def export_all(work_id: str, fmt: str) -> Any:
        """Export every movement, zipping when there are several.

        Args:
            work_id: Work identifier.
            fmt: The export format.

        Returns:
            The result.
        """
        service = get_service(app)
        work = _load_work(service, work_id)
        if work is None:
            return _unknown_work()
        exporter = get_export_service(app)
        save = bool(request.args.get("save"))
        if save:
            result = exporter.export_work(work_id, fmt, _downloads_dir())
            if not result.ok or result.path is None:
                return jsonify({"ok": False, "error": result.error}), 400
            return jsonify({"ok": True, "path": str(result.path)})
        target = _preview_target(work, "all", fmt)
        cached_response = _serve_preview(target)
        if cached_response is not None:
            return cached_response
        result = exporter.export_work(work_id, fmt, target)
        if not result.ok or result.path is None:
            return jsonify({"ok": False, "error": result.error}), 400
        _mark_preview(target)
        return send_file(result.path, as_attachment=True)


def _result_payload(result: Any) -> dict[str, Any]:
    """Serialise a tool result for JSON responses.

    Args:
        result: A service tool result.

    Returns:
        A JSON-friendly dictionary.
    """
    return {
        "ok": result.ok,
        "message": result.message,
        "error_code": result.error_code,
        "violations": result.report.to_dict()["violations"] if result.report else [],
    }

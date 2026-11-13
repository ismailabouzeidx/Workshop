"""Language adapters for managed external authoring; all imports use the owner port."""

import time

from ..external.models import (
    BrowseAssets,
    BuildScene,
    CritiqueRequest,
    CritiqueVerdict,
    EditScene,
    EnvironmentRequest,
    FetchAsset,
    GenerateEnvironment,
    LoadEnvironmentRequest,
    LookAtScene,
    PreviewRequest,
    SearchAssets,
    VariantRequest,
)
from .runtime import RunCancelled

# A failed job's error goes back to the model, which may correct its code.
# Accepted jobs are never retried implicitly; each attempt is a new job. Scenes are
# built in rounds: unbaked drafts, looked at and revised, then one baked finish.
MAX_GENERATIONS = 8
# Revisions of ready jobs within those; a model that sees photos must look first.
MAX_REVISIONS = 6
# Score at which the critic accepts a scene.
ACCEPT_SCORE = 8

CRITIC_PROMPT = """You are a demanding art director judging a 3D environment built for a robot
simulation. You see photos of the scene rendered with its own lights: the robot's eye at its
start (looking where it will walk), a person's eye from a corner, and a cutaway from above with
roofs removed. Judge only what the photos show against the user's request, as a photograph of a
real place would be judged. Score 1-10: 9-10 looks like a photo of a real, complete, lived-in
place; 7-8 believable with small fixes; 5-6 recognizable but sparse, flat, bare or wrongly
scaled; 4 or less broken (floating, missing walls or floor, objects through each other, empty).
Look for: everything the request names; realistic materials and textures rather than flat
colors; density and variety, with things on surfaces, walls and floors as in real places; real
scale (a Go2 robot is 0.4 m tall); lighting and shadows that read as the requested time and
place; nothing floating, sunk, intersecting or outside; an open path ahead of the robot.
Answer with JSON only: {"score": n, "verdict": "accept" or "revise", "missing": [what the
request asked for that is absent], "problems": [what looks wrong, naming objects and where],
"fixes": [up to 8 concrete changes, each saying what to add, move, remove or retexture and
where], "summary": "one or two sentences"}. Accept only at 8 or more."""
# What the critic looks for, told to a connected agent that has to judge without one.
CRITIC_CRITERIA = (
    "everything the request names; realistic materials and textures rather than flat colors; "
    "density and variety, with things on surfaces, walls and floors as in real places; real "
    "scale (a Go2 robot is 0.4 m tall); lighting and shadows that read as the requested time "
    "and place; nothing floating, sunk, intersecting or outside; an open path ahead of the "
    "robot. Score 1-10 and accept at 8 or more; otherwise list concrete fixes and revise."
)
# Looks at the live Blender scene per run; each is a few CPU-seconds per view.
MAX_LOOKS = 60
# Poly Haven downloads per run; already cached assets count too. A furnished room
# places forty-odd distinct models, plus textures and a sky.
MAX_FETCHES = 64


def compact_snapshot(snapshot):
    # Small models miss the version nested in scene; edits need it at the top.
    return {
        "scene_version": snapshot.scene.version,
        **snapshot.model_dump(mode="json", exclude={"scene": {"entities": {"__all__": {"mesh"}}}}),
    }


def job_receipt(job):
    return job.model_dump(mode="json", exclude={"request": {"authoring_code"}})


def invoke_assets(runtime, name, arguments):
    service = runtime.environments
    if service is None:
        raise ValueError("No external asset service is attached to this project.")
    if name == "list_external_tools":
        if arguments:
            raise ValueError("list_external_tools takes {}.")
        return {"providers": service.registry.describe()}
    if name == "list_materials":
        if arguments:
            raise ValueError("list_materials takes {}.")
        from ..external.materials import catalogue, library_status, load_manifest

        available, message = library_status()
        return {
            "available": available,
            "message": message,
            "attribution": load_manifest().attribution,
            "materials": catalogue() if available else [],
        }
    if name in ("search_assets", "browse_assets", "fetch_asset"):
        import httpx

        from ..external import catalogs

        try:
            if name == "search_assets":
                if isinstance(arguments, dict) and not (
                    str(arguments.get("query") or "").strip() or arguments.get("queries")
                ):
                    # A search with nothing to look for (one model keeps sending these)
                    # becomes a tour of the catalog's sections instead of a dead end.
                    kind = arguments.get("kind")
                    kind = kind if kind in ("models", "textures", "hdris") else "models"
                    return {
                        "kind": kind,
                        "sections": catalogs.categories(kind),
                        "note": f"This search had no query, so these are the catalog's {kind} "
                        "sections; call search_assets with queries=['grass lawn', ...] or "
                        "browse_assets with one of these categories.",
                    }
                request = SearchAssets.model_validate(arguments)
                options = (request.kind, request.limit, request.licenses)
                if request.queries:
                    return {
                        "results": [
                            {"query": q, "assets": catalogs.search(q, *options)}
                            for q in request.queries
                        ]
                    }
                return {"assets": catalogs.search(request.query, *options)}
            if name == "browse_assets":
                request = BrowseAssets.model_validate(arguments)
                if not request.category.strip():
                    return {
                        "kind": request.kind,
                        "sections": catalogs.categories(request.kind, request.licenses),
                    }
                return catalogs.browse(
                    request.category,
                    request.kind,
                    request.offset,
                    request.limit,
                    request.licenses,
                )
            request = FetchAsset.model_validate(arguments)
            ids = list(dict.fromkeys(request.asset_ids))
            with runtime._lock:  # Fetches may run side by side; the cap counts each.
                if runtime._fetches + len(ids) > MAX_FETCHES:
                    raise ValueError(
                        f"A run may fetch {MAX_FETCHES} assets; "
                        f"{MAX_FETCHES - runtime._fetches} remain."
                    )
                runtime._fetches += len(ids)
            fetched, failed = [], []
            for asset_id in ids:
                try:
                    fetched.append(catalogs.fetch(asset_id))
                except httpx.HTTPError as error:
                    source = catalogs.source_of(asset_id)
                    host = source.name if source else "Poly Haven"
                    failed.append({"id": asset_id, "error": f"{host} unreachable ({error})."})
                except (ValueError, KeyError, TypeError) as error:
                    # One asset a source lists oddly must not end the whole run.
                    failed.append({"id": asset_id, "error": str(error) or type(error).__name__})
            if not fetched:
                raise ValueError(" ".join(f"{f['id']}: {f['error']}" for f in failed))
            return {
                "assets": fetched,
                **({"failed": failed} if failed else {}),
                "fetches_left": MAX_FETCHES - runtime._fetches,
            }
        except httpx.HTTPError as error:
            raise ValueError(f"An asset source could not be reached ({error}).") from None
    if name == "list_environments":
        if arguments:
            raise ValueError("list_environments takes {}.")
        return {"jobs": [job_receipt(j) for j in service.jobs()]}
    if name in ("edit_blender_scene", "look_at_blender_scene"):
        return live_scene(runtime, name, arguments)
    if name in ("generate_environment", "build_blender_scene"):
        if name == "build_blender_scene":
            build = BuildScene.model_validate(arguments)
            session = runtime._session
            if session is None or not session.edits:
                raise ValueError(
                    "Nothing to build yet: make the scene with edit_blender_scene first."
                )
            request = GenerateEnvironment(
                description=build.description,
                authoring_code=session.replay(),
                train_seeds=(session.seed,),
                evaluation_seeds=build.evaluation_seeds,
                spawn_points=build.spawn_points,
                look=build.look,
                draft=build.draft,
            )
        else:
            request = GenerateEnvironment.model_validate(arguments)
        revision = False
        if runtime._owned_environment is not None:
            owned = service.get(runtime._owned_environment)
            if owned.status == "ready":
                # A revision must respond to what the model actually saw.
                if runtime._vision and owned.id not in runtime._previews_shown:
                    raise ValueError(
                        f"Look at job {owned.id}'s photos (preview_environment) before revising it."
                    )
                if runtime._revisions >= MAX_REVISIONS:
                    raise ValueError(
                        f"This run already used its {MAX_REVISIONS} revisions. Validate and "
                        "load the best ready job."
                    )
                revision = True
            elif owned.active:
                raise ValueError(f"Job {owned.id} is still running.")
        fits = runtime.generation_fits()
        if fits is not None:
            cycles, cycle = fits
            left = runtime.budget()["left_usd"]
            if cycles < 1:
                raise ValueError(
                    f"Spend left ${left:.2f} does not cover another generation: the model "
                    f"time since the last one cost ${cycle:.2f}. Validate and load the best "
                    "ready job, or report that the budget was too small."
                )
            if request.draft and cycles < 2:
                raise ValueError(
                    f"Spend left ${left:.2f} covers one more generation at the ~${cycle:.2f} "
                    "the last cycle cost: make it draft=false with look='baked' so it can be "
                    "validated and loaded."
                )
        if runtime._generations >= MAX_GENERATIONS:
            raise ValueError(
                f"This run already used its {MAX_GENERATIONS} generation attempts. "
                "Validate and load a ready job, or report the last failure."
            )
        job = service.start(request)
        runtime._owned_environment = job.id
        runtime._generations += 1
        runtime._revisions += revision
        runtime.mark_generation()
        # Durable owner performs generation. This tool waits off the GUI thread
        # and can be cancelled; accepted jobs are never implicitly retried.
        started = time.monotonic()
        try:
            while job.active:
                if runtime._cancel.wait(0.1):
                    service.cancel(job.id)
                    raise RunCancelled("Cancelled environment generation.")
                runtime._observe()
                job = service.get(job.id)
        finally:
            # Blender's time is bounded by the job itself, not the run's hour of model time.
            with runtime._lock:
                runtime._waited += time.monotonic() - started
        receipt = job_receipt(job)
        receipt["generations_left"] = MAX_GENERATIONS - runtime._generations
        if receipt["generations_left"] == 1:
            receipt["advice"] = (
                "One generation attempt is left: make it draft=false with look='baked' so "
                "it can be validated and loaded."
            )
        fits = runtime.generation_fits(completed=True)
        if fits is not None and fits[0] < 2 and "advice" not in receipt:
            receipt["advice"] = (
                f"Spend left ${runtime.budget()['left_usd']:.2f} covers about one more "
                f"generation at the ~${fits[1]:.2f} a cycle has cost: make it draft=false "
                "with look='baked', then validate and load."
            )
        return receipt
    if name == "critique_environment":
        request = CritiqueRequest.model_validate(arguments)
        job = service.get(request.job_id)
        variant = next((v for v in job.variants if v.seed == request.seed), None)
        if job.status != "ready" or variant is None:
            raise ValueError("Choose a variant of a ready job.")
        if job.id in runtime._critiqued:
            raise ValueError(
                f"Job {job.id} already has its verdict: act on it, generate again and "
                "critique the new job."
            )
        look = "photo" if variant.photos else "editor"
        shots = variant.photos if look == "photo" else variant.previews
        if not shots:
            raise ValueError(variant.photo_note or variant.preview_note or "No images to judge.")
        if runtime.hosted and runtime._model_factory is None:
            # A connected agent sees the pictures itself; when Workshop has no model of its
            # own to ask, it says so instead of failing on the missing key.
            try:
                if runtime._connection.hosts_agent:
                    raise ValueError(f"{runtime._connection.label} is the agent itself")
                runtime._connection.validate()
            except ValueError as error:
                return {
                    "job_id": str(job.id),
                    "seed": variant.seed,
                    "look": look,
                    "verdict": None,
                    "note": (
                        f"Workshop has no critic to ask ({error}) so nothing was scored. You "
                        f"have seen this variant's {look} images through preview_environment; "
                        "judge them yourself as the critic would: " + CRITIC_CRITERIA
                    ),
                }
        read = service.photo if look == "photo" else service.preview
        images = [(p.view, read(job.id, variant.seed, p.view)) for p in shots]
        verdict = critique(runtime, job, variant, look, images)
        runtime._critiqued.add(job.id)
        return {"job_id": str(job.id), "seed": variant.seed, "look": look, **verdict}
    if name == "preview_environment":
        request = PreviewRequest.model_validate(arguments)
        job = service.get(request.job_id)
        variant = next((v for v in job.variants if v.seed == request.seed), None)
        if variant is None:
            raise ValueError("Choose a variant of a ready job.")
        look, note = request.look, ""
        if look == "photo" and not variant.photos:
            # Photos exist for a generated job's first training seed; show what there is.
            look = "editor"
            note = variant.photo_note or (
                "This variant has no photos; a generated job photographs its first training seed. "
            )
        shots = variant.photos if look == "photo" else variant.previews
        if not shots:
            raise ValueError(variant.preview_note or "This variant has no previews.")
        return {
            "job_id": str(job.id),
            "seed": variant.seed,
            "look": look,
            "views": [p.view for p in shots],
            "note": note + "The rendered images follow in the next message.",
        }
    if name in ("environment_status", "cancel_environment"):
        request = EnvironmentRequest.model_validate(arguments)
        job = (
            service.cancel(request.job_id)
            if name == "cancel_environment"
            else service.get(request.job_id)
        )
        return job_receipt(job)
    if name == "validate_environment":
        request = VariantRequest.model_validate(arguments)
        return service.validate(request.job_id, request.seed).model_dump(mode="json")
    if name == "load_environment":
        request = LoadEnvironmentRequest.model_validate(arguments)
        command = service.load_command(request.job_id, request.seed, request.scene_version)
        return compact_snapshot(runtime._edit(command))
    raise ValueError("Unknown external asset tool.")


def live_scene(runtime, name, arguments):
    """An edit of the live Blender scene, or a look at it. Blender's time does not count
    against the run's wall-clock limit, as a generation's does not."""
    from ..external.session import SessionStopped

    if name == "edit_blender_scene":
        request = EditScene.model_validate(arguments)
        session = runtime.blender_session()
    else:
        request = LookAtScene.model_validate(arguments)
        session = runtime._session
        if session is None or not session.edits:
            raise ValueError("The scene is empty: build it with edit_blender_scene first.")
        if runtime._looks >= MAX_LOOKS:
            raise ValueError(f"This run already used its {MAX_LOOKS} looks; build the scene.")
    runtime._observe()
    started = time.monotonic()
    try:
        if name == "edit_blender_scene":
            return session.edit(request.code, stop=runtime._cancel.is_set)
        answer, images = session.look(
            request.views,
            [camera.model_dump() for camera in request.cameras],
            request.quality,
            stop=runtime._cancel.is_set,
        )
    except SessionStopped as error:
        raise RunCancelled(str(error)) from None
    finally:
        with runtime._lock:
            runtime._waited += time.monotonic() - started
    runtime._looks += 1
    return {
        "views": [view for view, _ in images],
        "seconds": answer["seconds"],
        "size": [answer["width"], answer["height"]],
        "looks_left": MAX_LOOKS - runtime._looks,
        "note": "The renders follow as images.",
        **({"restarted": answer["note"]} if answer.get("note") else {}),
        # Taken off by LanguageTools before the result is recorded or shown as JSON.
        "_images": images,
    }


def critique(runtime, job, variant, look, images):
    """Ask the connected model, in a fresh context without tools, to judge a variant's
    images against the user's request; its own authorship is not in front of it."""
    import base64
    import json
    import re

    from langchain_core.messages import HumanMessage, SystemMessage

    request = runtime.snapshot().request.prompt
    layout = variant.layout.lines() if variant.layout else ()
    text = (
        f"The user asked for: {request}\n\nThe author's brief: {job.request.description}\n\n"
        + (
            "Measured layout problems: " + "; ".join(layout) + ".\n\n"
            if layout
            else "No floating, sunk, overlapping or stray objects were measured.\n\n"
        )
        + (
            "Cycles photos follow: the robot's eye along its path, a corner at a person's "
            "height, and a cutaway from above."
            if look == "photo"
            else "Only the editor's own renders are available: an overview and the robot's eye. "
            "Textures and lighting are approximate there; judge layout and content."
        )
    )
    blocks = [{"type": "text", "text": text}]
    for _, data in images:
        url = "data:image/jpeg;base64," + base64.b64encode(data).decode()
        blocks.append({"type": "image_url", "image_url": {"url": url}})
    model = runtime._model_factory() if runtime._model_factory else runtime._connection.build()
    messages = [SystemMessage(CRITIC_PROMPT), HumanMessage(content=blocks)]
    # A reasoning model sometimes answers with nothing or with prose; it gets asked again.
    for attempt in range(3):
        reply = model.invoke(messages)
        runtime.charge(reply)
        content = reply.text if isinstance(reply.text, str) else str(reply.content)
        found = re.search(r"\{.*\}", content, re.DOTALL)
        try:
            verdict = CritiqueVerdict.model_validate(
                json.loads(found.group(0) if found else content)
            )
            break
        except (ValueError, TypeError) as error:
            if attempt == 2:
                raise ValueError(
                    f"The critic's reply was not the expected JSON ({error}) three times; "
                    "ask again later."
                ) from None
    if (verdict.verdict == "accept") != (verdict.score >= ACCEPT_SCORE):
        verdict = verdict.model_copy(
            update={"verdict": "accept" if verdict.score >= ACCEPT_SCORE else "revise"}
        )
    return verdict.model_dump(mode="json")

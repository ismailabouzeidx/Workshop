"""Language adapters for managed external authoring; all imports use the owner port."""

from ..external.models import (
    BrowseAssets,
    BuildScene,
    EditScene,
    EnvironmentRequest,
    FetchAsset,
    GenerateEnvironment,
    LoadEnvironmentRequest,
    SearchAssets,
    VariantRequest,
)
from . import approval
from .runtime import RunCancelled

# A failed job's error goes back to the model, which may correct its code.
# Accepted jobs are never retried implicitly; each attempt is a new job. Scenes are
# built in rounds: unbaked drafts, checked by their layout reports and revised, then one
# baked finish.
MAX_GENERATIONS = 8
# Revisions of ready jobs within those.
MAX_REVISIONS = 6
# Poly Haven downloads per run; already cached assets count too. A furnished room
# places forty-odd distinct models, plus textures and a sky.
MAX_FETCHES = 64
# Downloads that run side by side.
FETCHING = 4


def compact_snapshot(snapshot):
    # Small models miss the version nested in scene; edits need it at the top. A group's
    # copies are counted, not listed (list_objects has each one).
    groups = {e.id: len(e.copies) for e in snapshot.scene.entities if e.copies}
    return {
        "scene_version": snapshot.scene.version,
        **snapshot.model_dump(
            mode="json", exclude={"scene": {"entities": {"__all__": {"mesh", "copies"}}}}
        ),
        **({"groups": groups} if groups else {}),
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
                    browse = BrowseAssets.model_validate(
                        {
                            "kind": kind,
                            "licenses": arguments.get("licenses", ()),
                            "source": arguments.get("source"),
                        }
                    )
                    return {
                        "kind": kind,
                        "sections": catalogs.categories(
                            kind, browse.licenses, source=browse.source
                        ),
                        "note": f"This search had no query, so these are the catalog's {kind} "
                        "sections; call search_assets with queries=['grass lawn', ...] or "
                        "browse_assets with one of these categories.",
                    }
                request = SearchAssets.model_validate(arguments)
                options = (request.kind, request.limit, request.licenses)
                if request.queries:
                    return {
                        "results": [
                            {
                                "query": q,
                                "assets": catalogs.search(q, *options, source=request.source),
                            }
                            for q in request.queries
                        ]
                    }
                return {"assets": catalogs.search(request.query, *options, source=request.source)}
            if name == "browse_assets":
                request = BrowseAssets.model_validate(arguments)
                if not request.category.strip():
                    return {
                        "kind": request.kind,
                        "sections": catalogs.categories(
                            request.kind, request.licenses, source=request.source
                        ),
                    }
                return catalogs.browse(
                    request.category,
                    request.kind,
                    request.offset,
                    request.limit,
                    request.licenses,
                    source=request.source,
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

            def one(asset_id):
                try:
                    return catalogs.fetch(asset_id), None
                except httpx.HTTPError as error:
                    source = catalogs.source_of(asset_id)
                    host = source.name if source else "Poly Haven"
                    return None, {"id": asset_id, "error": f"{host} unreachable ({error})."}
                except (ValueError, KeyError, TypeError) as error:
                    # One asset a source lists oddly must not end the whole run.
                    return None, {"id": asset_id, "error": str(error) or type(error).__name__}

            # Downloads take the sources' time, not the run's hour of model time; four go
            # at once (a room's 36 assets took 21 minutes one by one).
            from concurrent.futures import ThreadPoolExecutor

            with runtime.waiting(), ThreadPoolExecutor(max_workers=FETCHING) as pool:
                for found, error in pool.map(one, ids):
                    if found is not None:
                        fetched.append(found)
                    else:
                        failed.append(error)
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
    if name == "edit_blender_scene":
        return live_scene(runtime, arguments)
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
        # Blender's time is bounded by the job itself, not the run's hour of model time.
        with runtime.waiting():
            while job.active:
                if runtime._cancel.wait(0.1):
                    service.cancel(job.id)
                    raise RunCancelled("Cancelled environment generation.")
                runtime._observe()
                job = service.get(job.id)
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
        approval.replacement(runtime, request.job_id, request.seed)
        return compact_snapshot(runtime._edit(command))
    raise ValueError("Unknown external asset tool.")


def live_scene(runtime, arguments):
    """An edit of the live Blender scene. Blender's time does not count against the run's
    wall-clock limit, as a generation's does not."""
    from ..external.session import SessionStopped

    request = EditScene.model_validate(arguments)
    session = runtime.blender_session()
    runtime._observe()
    try:
        with runtime.waiting():
            return session.edit(request.code, stop=runtime._cancel.is_set)
    except SessionStopped as error:
        raise RunCancelled(str(error)) from None

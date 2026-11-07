"""Language adapters for managed external authoring; all imports use the owner port."""

from ..external.models import (
    BrowseAssets,
    EnvironmentRequest,
    FetchAsset,
    GenerateEnvironment,
    LoadEnvironmentRequest,
    PreviewRequest,
    SearchAssets,
    VariantRequest,
)
from .runtime import RunCancelled

# A failed job's error goes back to the model, which may correct its code.
# Accepted jobs are never retried implicitly; each attempt is a new job.
MAX_GENERATIONS = 3
# A model that can see previews may revise a ready job this many times.
MAX_REVISIONS = 2
# Poly Haven downloads per run; already cached assets count too. A furnished room
# places forty-odd distinct models.
MAX_FETCHES = 48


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

        from ..external import polyhaven

        try:
            if name == "search_assets":
                request = SearchAssets.model_validate(arguments)
                if request.queries:
                    return {
                        "results": [
                            {"query": q, "assets": polyhaven.search(q, request.kind, request.limit)}
                            for q in request.queries
                        ]
                    }
                return {"assets": polyhaven.search(request.query, request.kind, request.limit)}
            if name == "browse_assets":
                request = BrowseAssets.model_validate(arguments)
                if not request.category.strip():
                    return {"kind": request.kind, "sections": polyhaven.categories(request.kind)}
                return polyhaven.browse(
                    request.category, request.kind, request.offset, request.limit
                )
            request = FetchAsset.model_validate(arguments)
            ids = list(dict.fromkeys(request.asset_ids))
            if runtime._fetches + len(ids) > MAX_FETCHES:
                raise ValueError(
                    f"A run may fetch {MAX_FETCHES} assets; "
                    f"{MAX_FETCHES - runtime._fetches} remain."
                )
            runtime._fetches += len(ids)
            fetched, failed = [], []
            for asset_id in ids:
                try:
                    fetched.append(polyhaven.fetch(asset_id))
                except httpx.HTTPError as error:
                    failed.append({"id": asset_id, "error": f"Poly Haven unreachable ({error})."})
                except (ValueError, KeyError, TypeError) as error:
                    # One asset Poly Haven lists oddly must not end the whole run.
                    failed.append({"id": asset_id, "error": str(error) or type(error).__name__})
            if not fetched:
                raise ValueError(" ".join(f"{f['id']}: {f['error']}" for f in failed))
            return {"assets": fetched, **({"failed": failed} if failed else {})}
        except httpx.HTTPError as error:
            raise ValueError(f"Poly Haven could not be reached ({error}).") from None
    if name == "list_environments":
        if arguments:
            raise ValueError("list_environments takes {}.")
        return {"jobs": [job_receipt(j) for j in service.jobs()]}
    if name == "generate_environment":
        request = GenerateEnvironment.model_validate(arguments)
        revision = False
        if runtime._owned_environment is not None:
            owned = service.get(runtime._owned_environment)
            if owned.status == "ready" and runtime._vision:
                # A revision must respond to what the model actually saw.
                if owned.id not in runtime._previews_shown:
                    raise ValueError(
                        f"Look at job {owned.id}'s previews (preview_environment) before "
                        "revising it."
                    )
                if runtime._revisions >= MAX_REVISIONS:
                    raise ValueError(
                        f"This run already used its {MAX_REVISIONS} revisions. Validate and "
                        "load the best ready job."
                    )
                revision = True
            elif owned.status != "failed":
                raise ValueError(
                    f"This run already generated job {owned.id} ({owned.status}). "
                    "Validate and load its variants instead of generating again."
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
        # Durable owner performs generation. This tool waits off the GUI thread
        # and can be cancelled; accepted jobs are never implicitly retried.
        while job.active:
            if runtime._cancel.wait(0.1):
                service.cancel(job.id)
                raise RunCancelled("Cancelled environment generation.")
            runtime._observe()
            job = service.get(job.id)
        return job_receipt(job)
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

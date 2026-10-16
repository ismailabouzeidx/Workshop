"""Language adapters for managed external authoring; all imports use the owner port."""

from ..external.models import (
    EnvironmentRequest,
    GenerateEnvironment,
    LoadEnvironmentRequest,
    VariantRequest,
)
from .runtime import RunCancelled


def compact_snapshot(snapshot):
    return snapshot.model_dump(mode="json", exclude={"scene": {"entities": {"__all__": {"mesh"}}}})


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
    if name == "list_environments":
        if arguments:
            raise ValueError("list_environments takes {}.")
        return {"jobs": [job_receipt(j) for j in service.jobs()]}
    if name == "generate_environment":
        request = GenerateEnvironment.model_validate(arguments)
        if runtime._owned_environment is not None:
            raise ValueError("One generation job per agent run; inspect the accepted job.")
        job = service.start(request)
        runtime._owned_environment = job.id
        # Durable owner performs generation. This tool waits off the GUI thread
        # and can be cancelled; accepted jobs are never implicitly retried.
        while job.active:
            if runtime._cancel.wait(0.1):
                service.cancel(job.id)
                raise RunCancelled("Cancelled environment generation.")
            runtime._observe()
            job = service.get(job.id)
        return job_receipt(job)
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

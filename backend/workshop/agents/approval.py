"""Actions that run only after the person approves them, whatever the agent was told.

Each spends something the person pays for beyond the request's model budget, or discards
their work where nothing restores it (the editor has no undo):

- start_training: the request's GPU hours. Asked once per request, for the whole budget;
  later attempts inside that budget are covered.
- load_environment: replaces the scene's terrain and every prop with a generated variant.
- remove_object: deletes an object the scene held before this request. What the run added
  itself it may remove without asking.

The question goes where every question goes: the Agent panel, or over MCP the connected
client's own user through elicitation. Only "Approve" approves. Refusing, any other reply, no
answer within the question's wait (runtime.ANSWER_SECONDS), or an MCP client that cannot ask
its user all refuse, and the tool is rejected before anything changes. The gate sits in the
tool dispatch both agents share, after validation and before the effect, so neither the
model nor text it read in a tool result can start these on its own.
"""

from .models import AskUser

APPROVE = "Approve"
REFUSE = "Refuse"
OPTIONS = (APPROVE, REFUSE)


class Refused(ValueError):
    """The person did not approve; nothing ran. A ValueError, so the call is rejected."""


def require(runtime, action: str, consequence: str) -> None:
    """Ask the person to approve `action`; raise Refused unless they do."""
    answer = runtime.ask(AskUser(question=f"{action}? {consequence}", options=OPTIONS))
    if (answer or "").strip().lower() == APPROVE.lower():
        return
    reason = "refused" if answer else "gave no answer"
    raise Refused(
        f"The person {reason} when asked to approve: {action}. Nothing changed. Do not ask "
        "again in this request; report what you would have done and why."
    )


def training(runtime, request) -> None:
    """Approve the request's training budget before its first attempt."""
    if runtime._training_approved:
        return
    task = request.task or "a custom task"
    hours = runtime.training_budget()["hours"]
    require(
        runtime,
        f"Start training {runtime.selected_id} on {task}",
        f"This request may use up to {hours:g} h of GPU time across its attempts.",
    )
    runtime._training_approved = True


def removal(runtime, entity_id: str) -> None:
    """Approve removing an object the person had before this request."""
    if entity_id in runtime._preexisting:
        require(
            runtime,
            f"Remove {entity_id}, which was in the scene before this request",
            "The editor has no undo.",
        )


def replacement(runtime, job_id, seed) -> None:
    """Approve replacing the scene with a generated environment variant."""
    require(
        runtime,
        f"Replace this scene's terrain and props with generated environment "
        f"{str(job_id)[:8]} (seed {seed})",
        "Everything placed in the scene now is removed, and the editor has no undo.",
    )
